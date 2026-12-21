#!/usr/bin/env python
"""ReDiverse for CausVid-14B (lightx2v/Wan2.1-T2V-14B-CausVid causal_model.pt in the CausVid repo's 14B
CausalWanModel + AR sampler, wan2x.ar_render STUDENTS["causvid14"]; a reconstruction of LightX2V @79842681's
9-step CausVid inference): chunk 1, step 1 only, block l = 35 (the chunk-1 step-1 probe; block 32 and the block-28
onset were the alternatives). Same recipe and code paths as Krea (wan2x.ar_rd_krea: side-effect-free per-block
checkpointing set_checkpointing, Probe, train_step) with the CausVid generator call. The official CausVid code
(CC BY-NC-SA 4.0) is imported from the user's checkout ($CAUSVID_CODE or --code), never copied:

  site   the first generator call: chunk 1 = latent frames 0..2 (4,680 tokens, frame-major input [1, 3, 16, 60, 104]),
         timestep denoising_step_list[0] = 999, current_start 0 / current_end 4680, fresh caches. Training and smoke
         calls use chunk-1-sized KV caches ([1, 4680, 40, 128] per layer: the chunk-1 call writes and reads exactly
         rows 0..4679, so the result equals the official full-length cache; asserted exactly in smoke-fwd) and fresh
         cross-attention caches.
  sigma  FlowMatchScheduler(shift 8, sigma_min 0, extra_one_step).set_timesteps(1000) (the CausVid wrapper); after step 1
         the chunk is re-noised to sigmas[argmin |timesteps - 934|] = 0.93404. tau = the 14B teacher's (UniPC 50,
         shift 3) forward with sigma_out nearest, unique (asserted): tau = 9 (0.94037 -> 0.93190).
  bank / dirs / train / best / smoke-fwd / smoke-train   as wan2x.ar_rd_krea, block 35, set names causvid14_*.

Release adapter: the wan2x.ar_rd layout (GatedLoRA names of ar_rd.lora_targets(35)).

  python -m wan2x.ar_rd_cv14 smoke-fwd | smoke-train | bank --shard i --num-shards n | dirs --prompt-ids ... | train | best
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from rediverse import data, seeds
from rediverse import directions as D
from rediverse.data import VBENCH_300, parse_ids, read_prompts
from wan2x import ar_rd as A
from wan2x import ar_rd_krea as KR                         # set_checkpointing, Probe, train_step, ...
from wan2x import config as C
from wan2x import model as M

HERE = os.path.dirname(os.path.abspath(__file__))

ST = "causvid14"
FAM_NAME = "wan2.1-14b"
BLOCK = 35
SHIFT = 8.0
STEP_LIST = [999, 934, 862, 756, 603, 410, 250, 140, 74]
TAU = 9                                                     # asserted (sigma-matched, unique nearest)
ROWS = A.ROWS
PILOT_CAPS, PILOT_NOISES, STEPS, SAVE_EVERY = A.PILOT_CAPS, A.PILOT_NOISES, A.STEPS, A.SAVE_EVERY


def tools_hash() -> str:
    h = hashlib.sha256()
    for f in ("ar_rd_cv14.py", "ar_rd_krea.py", "ar_rd.py", "ar_render.py", "sdpa_patch.py"):
        h.update(f.encode()); h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


def fam():
    return C.family(FAM_NAME)


def bank_dir() -> str:
    return C.data_dir(FAM_NAME, "targets", f"{ST}_c1_b{BLOCK}_p{PILOT_CAPS}x{PILOT_NOISES}")


def direction_dir() -> str:
    return C.data_dir(FAM_NAME, "directions", f"{ST}_c1_b{BLOCK}")


def train_dir() -> str:
    return C.output_dir(FAM_NAME, "train", f"{ST}_c1_b{BLOCK}")


def adapter_path(step: int = STEPS) -> str:
    return os.path.join(train_dir(), "adapters", f"rediverse_ft_{step:07d}.pth")


def arm_sets() -> dict:
    return {f"{ST}_{k.format(L=BLOCK)}": v for k, v in A.ARMS.items()}


def student_steps():
    s = torch.linspace(1.0, 0.0, 1001)[:-1]
    sig = SHIFT * s / (1 + (SHIFT - 1) * s)
    ts = sig * 1000.0
    i1 = int(torch.argmin((ts - STEP_LIST[1]).abs()))
    return float(sig[i1]), [float(x) for x in STEP_LIST]


def tau() -> dict:
    s1, steps = student_steps()
    return A.nearest_forward(fam(), s1, steps, TAU)


def recipe() -> dict:
    f, tu = fam(), tau()
    return dict(format="wan2x-ar-c1-bank-v1", student=ST, family=f["name"], teacher_repo=f["teacher_repo"],
                teacher_rev=f["teacher_rev"], block=BLOCK, k=tu["k"], t=tu["t"], sigma_in=tu["sigma_in"],
                sigma_out=tu["sigma_out"], student_sigma_after_step1=tu["student_sigma_after_step1"],
                guidance=f["teacher_guidance"], rows=f"latent frames 0..2 ({ROWS} tokens)", dim=f["dim"],
                negative_prompt_sha=hashlib.sha256(f["neg"].encode()).hexdigest()[:16],
                n_captions=PILOT_CAPS, noises_per_caption=PILOT_NOISES,
                seed_rule="rediverse.seeds.train_noise(ci, ni): 1000000 + (10000 + ci) * 100003 + ni, CPU float32")


# ------------------------------------------------------------------------------------------------ the student --
def build_student(dev, code=None):
    """Official pipeline (ar_render.build; CausVid checkout from `code` or $CAUSVID_CODE) + SDPA patch."""
    from wan2x import ar_render, sdpa_patch
    spec = ar_render.STUDENTS[ST]
    pipe, info = ar_render.build(spec, dev, code)
    sw = sdpa_patch.patch()
    if not sw:
        sw = [n for n, m in list(sys.modules.items()) if m is not None and getattr(m, "flash_attention", None)
              is sdpa_patch.sdpa_flash_attention]
    assert sw, "no attention module patched"
    pipe.generator.to(dev)
    s1, steps = student_steps()
    got = [float(x) for x in pipe.denoising_step_list]
    assert got == steps, (got, steps)
    sch = pipe.scheduler
    i1 = int(torch.argmin((sch.timesteps.float().cpu() - got[1]).abs()))
    assert abs(float(sch.sigmas[i1]) - s1) < 1e-5, (float(sch.sigmas[i1]), s1)
    assert pipe.num_frame_per_block == 3
    return pipe, spec, info


class Caller:
    """The official chunk-1 generator call on x [1, 16, 3, 60, 104] (channel-first, as ar_rd_krea.student_input) with
    fresh chunk-1-sized KV caches and fresh cross-attention caches."""

    def __init__(self, pipe, dev):
        self.pipe, self.dev = pipe, dev
        cfg = pipe.generator.model.config
        self.nb, self.h = cfg["num_layers"], cfg["num_heads"]
        self.hd = cfg["dim"] // cfg["num_heads"]

    def caches(self, b=1):
        z = lambda n: torch.zeros([b, n, self.h, self.hd], dtype=torch.bfloat16, device=self.dev)
        kv = [{"k": z(ROWS), "v": z(ROWS)} for _ in range(self.nb)]
        xa = [{"k": z(512), "v": z(512), "is_init": False} for _ in range(self.nb)]
        return kv, xa

    def __call__(self, x, ctx, full_cache=False):
        p = self.pipe
        xf = x.permute(0, 2, 1, 3, 4).contiguous()
        if full_cache:                                         # the official full-length caches (ar_render.build's)
            p._initialize_kv_cache(batch_size=1, dtype=torch.bfloat16, device=self.dev)
            p._initialize_crossattn_cache(batch_size=1, dtype=torch.bfloat16, device=self.dev)
            kv, xa = p.kv_cache1, p.crossattn_cache
        else:
            kv, xa = self.caches()
        ts = torch.ones([1, 3], device=self.dev, dtype=torch.int64) * p.denoising_step_list[0].to(self.dev)
        return p.generator(noisy_image_or_video=xf, conditional_dict={"prompt_embeds": ctx.to(self.dev, torch.bfloat16)},
                           timestep=ts, kv_cache=kv, crossattn_cache=xa, current_start=0, current_end=ROWS)


# --------------------------------------------------------------------------------------------------- bank --
def cmd_bank(a):
    from safetensors.torch import save_file
    from wan2x import bank as WB
    f = fam()
    rec = recipe()
    assert rec["guidance"] == C.TEACHER_TARGET_GUIDANCE, rec["guidance"]
    bdir = bank_dir()
    os.makedirs(bdir, exist_ok=True)
    man = os.path.join(bdir, "manifest.json")
    if os.path.exists(man):
        old = json.load(open(man))
        bad = {k: (old.get(k), v) for k, v in rec.items() if old.get(k) != v}
        assert not bad, f"bank {bdir} recipe mismatch: {bad}"
    else:
        M.write_json(man, dict(rec, code_hash=M.code_hash(), tools_hash=tools_hash()))
    work = [(ci, ni) for ci in range(PILOT_CAPS) for ni in range(PILOT_NOISES)]
    work = [w for j, w in enumerate(work) if j % a.num_shards == a.shard and not os.path.exists(A.entry_path(bdir, *w))]
    print(f"[cv14-bank] block {BLOCK}, forward k={rec['k']} (sigma {rec['sigma_in']:.5f} -> {rec['sigma_out']:.5f}; CausVid-14B "
          f"lands at {rec['student_sigma_after_step1']:.5f}), CFG {rec['guidance']}; shard {a.shard}/{a.num_shards}: {len(work)} -> "
          f"{bdir}", flush=True)
    if not work:
        return
    dev = a.device
    caps = data.captions()
    WB.ensure_train_contexts(f, dev, caps)
    model = M.load_teacher(f, dev)
    neg = M.load_ctx(C.neg_ctx_path(f["name"]), f["neg"]).to(dev)
    meta = {k: str(v) for k, v in rec.items()}
    meta.update(code_hash=M.code_hash(), tools_hash=tools_hash())
    t0 = time.time()
    for n, (ci, ni) in enumerate(work, 1):
        emb = M.load_ctx(C.train_ctx_path(f["name"], ci), caps[ci]).to(dev)
        eps = seeds.train_noise(ci, ni, (1, *f["latent_shape"]))
        h = KR.teacher_entry(model, neg, emb, eps, rec, dev)
        p = A.entry_path(bdir, ci, ni)
        tmp = p + f".tmp{os.getpid()}"
        save_file(dict(h=h, latent=eps[0, :, :3].contiguous()), tmp,
                  metadata=dict(meta, ci=str(ci), ni=str(ni), seed=str(seeds.train_noise_seed(ci, ni))))
        os.replace(tmp, p)
        if n % 5 == 0 or n == len(work):
            el = time.time() - t0
            print(f"  [{n}/{len(work)}] {el / n:.1f} s/entry  eta {(len(work) - n) * el / n / 3600:.2f} h  "
                  f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)


def read_bank():
    from safetensors import safe_open
    bdir = bank_dir()
    man = json.load(open(os.path.join(bdir, "manifest.json")))
    rec = recipe()
    bad = {k: (man.get(k), v) for k, v in rec.items() if man.get(k) != v}
    assert not bad, f"bank {bdir} recipe mismatch: {bad}"
    out = {}
    for ci in range(PILOT_CAPS):
        for ni in range(PILOT_NOISES):
            p = A.entry_path(bdir, ci, ni)
            with safe_open(p, "pt") as f:
                md = f.metadata()
                for key in ("k", "block", "guidance", "teacher_rev", "student", "sigma_out"):
                    assert md[key] == str(man[key]), f"{p}: {key}={md[key]} != manifest {man[key]}"
                assert md["ci"] == str(ci) and md["ni"] == str(ni), p
                out[(ci, ni)] = (f.get_tensor("latent"), f.get_tensor("h"))
    return man, out


# ---------------------------------------------------------------------------------------------- directions --
def cmd_dirs(a):
    A.run_dirs(ST, fam(), BLOCK, tau(), parse_ids(a.prompt_ids), direction_dir(), a.device, tools_hash(), tag="cv14-dirs")


# --------------------------------------------------------------------------------------------------- train --
def _student_with_lora(dev, randomize_b=False):
    pipe, spec, info = build_student(dev)
    gen = pipe.generator
    gen.requires_grad_(False)
    torch.cuda.empty_cache()
    return pipe, spec, info, gen.model


def cmd_train(a):
    f = fam()
    dev = a.device
    out = train_dir()
    adir = os.path.join(out, "adapters")
    resume = os.path.join(out, "resume.pt")
    os.makedirs(adir, exist_ok=True)
    if os.path.exists(adapter_path()):
        print(f"[cv14-train] {adapter_path()} exists; nothing to do", flush=True)
        return
    man, bank = read_bank()
    tu = tau()
    assert man["k"] == tu["k"] and man["block"] == BLOCK, (man["k"], tu["k"], man["block"])
    caps = data.captions()
    lat0 = bank[(0, 0)][0]
    assert torch.equal(lat0, seeds.train_noise(0, 0, (1, *f["latent_shape"]))[0, :, :3]), "bank latent != seed rule"
    ctxs = {}

    def ctx_of(ci):
        if ci not in ctxs:
            ctxs[ci] = M.load_ctx(C.train_ctx_path(f["name"], ci), caps[ci]).to(dev, torch.bfloat16)
        return ctxs[ci]
    ctx_of(0)
    pipe, spec, info, model = _student_with_lora(dev)
    call, probe = Caller(pipe, dev), KR.Probe(model, BLOCK)
    with torch.no_grad():
        x0 = KR.student_input(lat0[None]).to(dev)
        h_tr, h_full = probe.run(call, x0, ctx_of(0)), probe.run(call, x0, ctx_of(0), trunc=False)
        dtr = float((h_tr.float() - h_full.float()).abs().max())
        assert dtr == 0.0, f"truncated != full call ({dtr})"
        tgt0 = bank[(0, 0)][1].to(dev).float()
        mse0 = F.mse_loss(h_tr.float()[0], tgt0).item()
        rel0 = float((h_tr.float()[0] - tgt0).norm() / tgt0.norm())
    print(f"[cv14-train] truncated == full at blocks[{BLOCK}]; pre-LoRA MSE {mse0:.4g} rel-L2 {rel0:.4g}; rms teacher "
          f"{tgt0.pow(2).mean().sqrt().item():.4g} student {h_tr.float().pow(2).mean().sqrt().item():.4g}", flush=True)
    torch.manual_seed(C.TRAIN_SEED)
    loras = A.attach_lora(model, BLOCK)
    params = [p for w in loras.values() for p in (w.lora_A, w.lora_B)]
    for p in params:
        p.requires_grad_(True)
    A.set_gate(loras, 1.0)
    with torch.no_grad():
        d0 = float((probe.run(call, x0, ctx_of(0)).float() - h_tr.float()).abs().max())
    assert d0 == 0.0, f"zero-init LoRA changed the output by {d0}"
    if a.ckpt == "on":
        KR.set_checkpointing(model, True, BLOCK)
    opt = data.make_optimizer(params)
    start = 0
    if os.path.exists(resume):
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        assert set(ck["lora"]) == set(loras)
        with torch.no_grad():
            for n_, w in loras.items():
                w.lora_A.copy_(ck["lora"][n_]["A"]); w.lora_B.copy_(ck["lora"][n_]["B"])
        opt.load_state_dict(ck["opt"])
        start = int(ck["step"])
        print(f"[cv14-train] resumed at step {start}", flush=True)
    plan = list(data.StepSampler(C.TRAIN_SEED, n_caps=PILOT_CAPS, n_noises=PILOT_NOISES).steps(STEPS))
    meta = dict(student=ST, family=f["name"], official=info["ckpt"], site=f"generator.model.blocks.{BLOCK}",
                gate="chunk 1, step 1 only (first generator call)", bank=bank_dir(), bank_manifest=man, tau=tu,
                lora_rank=data.LORA_RANK, lora_alpha=data.LORA_ALPHA, lora_blocks=f"0..{BLOCK}", n_lora=len(loras),
                lora_params=sum(p.numel() for p in params), steps=STEPS, samples_per_step=data.SAMPLES_PER_STEP,
                sampler=f"StepSampler({C.TRAIN_SEED}, n_caps={PILOT_CAPS}, n_noises={PILOT_NOISES})", chunk=1,
                checkpointing=a.ckpt, residual_pre_lora=dict(mse=mse0, rel_l2=rel0), code_hash=M.code_hash(),
                tools_hash=tools_hash(), resumed_from_step=start)
    M.write_json(os.path.join(out, "config.json"), meta)
    print(f"[cv14-train] LoRA r{data.LORA_RANK} on blocks 0..{BLOCK}: {len(loras)} modules, "
          f"{sum(p.numel() for p in params) / 1e6:.1f}M params; {STEPS} steps x {data.SAMPLES_PER_STEP}; ckpt {a.ckpt}", flush=True)

    def save(step):
        p = adapter_path(step)
        torch.save(dict(lora=A.lora_state(loras), step=step, meta=meta), p + ".tmp")
        os.replace(p + ".tmp", p)
        torch.save(dict(step=step, lora=A.lora_state(loras), opt=opt.state_dict()), resume + ".tmp")
        os.replace(resume + ".tmp", resume)
        print(f"[save] {p}", flush=True)

    t_start = time.time()
    for step, sb in enumerate(plan, 1):
        if step <= start:
            continue
        batch = [(ci, [bank[(ci, ni)] for ni in nis]) for ci, nis in data.group_by_caption(data.flatten(sb))]
        t0 = time.time()
        loss, gnorm, n_bad, sp = KR.train_step(probe, call, params, opt, batch, ctx_of, dev)
        if step == 1 or step % C.LOG_EVERY == 0 or step == STEPS:
            dt = time.time() - t0
            print(f"iter {step:4d}/{STEPS}  reg_loss {loss:.6g}  |g| {gnorm:.4g}{'  NONFINITE ' + str(n_bad) if n_bad else ''}"
                  f"  spread s/t {sp:.3f}  {dt:.1f}s/step  peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB"
                  f"  eta {(STEPS - step) * dt / 60:.0f}m", flush=True)
        if step % SAVE_EVERY == 0 or step == STEPS:
            save(step)
    print(f"done in {(time.time() - t_start) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------------------------------------------- best --
def cmd_best(a):
    dev_root = C.dev_dir(FAM_NAME)

    def load(s):
        m = json.load(open(os.path.join(dev_root, s, "metrics_dev.json")))["mean"]
        c = json.load(open(os.path.join(dev_root, s, "color_stats.json")))
        return dict(m, sat_mean=c["sat_mean"], sat_hi=c["sat_hi"])
    S, T = load(ST), load("teacher")
    rows = {}
    for name in arm_sets():                            # the ar_rd.pick_best rule
        r = load(name)
        r["gap"] = (r["dino"] - S["dino"]) / max(T["dino"] - S["dino"], 1e-9)
        r["eligible"] = bool(r["clip"] >= S["clip"] - 0.5 and r["tcons"] >= min(S["tcons"] - 0.015, T["tcons"]) and
                             r["sat_hi"] <= max(S["sat_hi"], T["sat_hi"]) + 0.02 and r["sat_mean"] <= 1.15 * T["sat_mean"])
        rows[name] = r
    el = {n: r for n, r in rows.items() if r["eligible"]}
    under = {n: r for n, r in el.items() if r["gap"] <= 1.3}
    if under:
        best, why = max(under, key=lambda n: under[n]["gap"]), "largest gap <= 130% among eligible"
    elif el:
        best, why = min(el, key=lambda n: abs(el[n]["gap"] - 1.0)), "eligible arm nearest 100%"
    else:
        best, why = f"{ST}_rd2_b{BLOCK}_s200_Bx0.5", "no arm eligible: fallback rd2 FT x 0.5"
    ft, band = arm_sets()[best]
    r = dict(student=ST, best=best, why=why, ft_scale=ft, tf_band=band, adapter=adapter_path() if ft is not None else None,
             tf_dirs=direction_dir() if band is not None else None, student_metrics=S, teacher_metrics=T, arms=rows)
    outp = a.out or A.results_path(ST)
    M.write_json(outp, r)
    print(f"[cv14-best] {best} ({why}; gap {100 * rows[best]['gap']:.0f}%) -> {outp}", flush=True)
    for n_, x in rows.items():
        print(f"  {n_}: gap {100 * x['gap']:.0f}%  CLIP {x['clip']:.2f}  TCons {x['tcons']:.3f}  sat {x['sat_mean']:.3f} "
              f"sat>0.8 {100 * x['sat_hi']:.1f}%  {'eligible' if x['eligible'] else '-'}", flush=True)


# -------------------------------------------------------------------------------------------------- smokes --
def cmd_smoke_fwd(a):
    """Gates bank / dirs: tau; one bank entry (s, peak); chunk-1-sized caches == the official full-length caches
    (block-35 output, exact); truncation == full call; zero-init LoRA == student; the render gate (ar_render.rd_setup,
    random adapter + synthetic TF) opens once per clip and changes chunk 1, on a full official rollout."""
    import types
    from wan2x import ar_render
    f = fam()
    dev = a.device
    res = {}
    rec = recipe()
    res["tau"] = tau()
    print(f"[cv14-smoke] tau: {json.dumps(res['tau'])}", flush=True)
    caps = data.captions()
    from wan2x import bank as WB
    WB.ensure_train_contexts(f, dev, caps[:1])
    texts = read_prompts(VBENCH_300)
    i = C.DEV_PROMPTS[0]
    M.ensure_contexts(f, [i], dev, texts)
    model = M.load_teacher(f, dev)
    neg = M.load_ctx(C.neg_ctx_path(f["name"]), f["neg"]).to(dev)
    emb0 = M.load_ctx(C.train_ctx_path(f["name"], 0), caps[0]).to(dev)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(); t0 = time.time()
    KR.teacher_entry(model, neg, emb0, seeds.train_noise(0, 0, (1, *f["latent_shape"])), rec, dev)
    torch.cuda.synchronize()
    res["bank_entry_s"], res["bank_entry_peak_gib"] = time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"[cv14-smoke] bank entry (k={rec['k']}): {res['bank_entry_s']:.1f} s, peak {res['bank_entry_peak_gib']:.1f} GiB", flush=True)
    del model, neg
    torch.cuda.empty_cache()
    pipe, spec, info, mdl = _student_with_lora(dev)
    res["resident_gib"] = torch.cuda.memory_allocated() / 2 ** 30
    ctx0 = emb0.to(dev, torch.bfloat16)
    call, probe = Caller(pipe, dev), KR.Probe(mdl, BLOCK)
    x0 = KR.student_input(seeds.train_noise(0, 0, (1, *f["latent_shape"]))).to(dev)
    with torch.no_grad():
        h0 = probe.run(call, x0, ctx0)
        hf = probe.run(call, x0, ctx0, trunc=False)
        hl = probe.run(lambda x, c: call(x, c, full_cache=True), x0, ctx0, trunc=False)
    assert float((h0.float() - hf.float()).abs().max()) == 0.0, "truncated != full"
    dl = float((h0.float() - hl.float()).abs().max())
    assert dl == 0.0, f"chunk-1 caches differ from the official full-length caches by {dl}"
    torch.manual_seed(0)
    loras = A.attach_lora(mdl, BLOCK)
    A.set_gate(loras, 1.0)
    with torch.no_grad():
        assert float((probe.run(call, x0, ctx0).float() - h0.float()).abs().max()) == 0.0, "zero-init LoRA changed the output"
        for w in loras.values():
            w.lora_B.normal_(0, 1e-3)
    print(f"[cv14-smoke] truncation exact; chunk-1 caches == official full-length caches; zero-init exact", flush=True)
    adp = os.path.join(train_dir(), "smoke", "random_adapter.pth")
    os.makedirs(os.path.dirname(adp), exist_ok=True)
    torch.save(dict(lora=A.lora_state(loras), step=0, meta=dict(student=ST, lora_blocks=f"0..{BLOCK}", steps=0)), adp)
    del pipe, mdl, loras, call, probe
    torch.cuda.empty_cache()
    pipe, spec, info = build_student(dev)
    pipe.vae.to(dev)
    pipe.text_encoder.forward = lambda text_prompts: {"prompt_embeds": M.load_ctx(C.ctx_path(f["name"], i), texts[i]).to(dev, torch.bfloat16)}
    args = types.SimpleNamespace(student=ST, adapter=adp, ft_scale=1.0, tf_band=2.0)
    rdc = ar_render.rd_setup(args, pipe, f, dev)
    calls = []
    pipe.generator.register_forward_pre_hook(
        lambda _m, _a, kw: calls.append((int(kw.get("current_start", 0)), float(kw["timestep"].max()))), with_kwargs=True)
    U = torch.randn(C.N_DIR, ROWS * f["dim"], generator=torch.Generator().manual_seed(0))
    rdc["U"], rdc["s"] = (U / U.norm(dim=1, keepdim=True)).to(dev, torch.bfloat16), torch.full((C.N_DIR,), 50.0, device=dev)
    full = seeds.wan_latent(seeds.prompt_seed(i, 0), f["frames"]).float()
    noise = full.permute(0, 2, 1, 3, 4).contiguous().to(dev, torch.bfloat16)
    outs = {}
    for tag, (fs, band) in dict(on=(1.0, 2.0), off=(0.0, 0.0)).items():
        args.ft_scale = fs
        rdc["alpha"] = seeds.tf_alphas(i, 0, k=C.N_DIR, a=2.0).to(dev) * (band / 2.0)
        rdc["fired"] = 0
        calls.clear()
        torch.manual_seed(seeds.prompt_seed(i, 0))
        with torch.no_grad():
            _v, lat = pipe.inference(noise=noise, text_prompts=[texts[i]], return_latents=True)
        assert rdc["fired"] == 1, f"gate fired {rdc['fired']} times"
        outs[tag] = lat.float()
        print(f"[cv14-smoke] rollout gate {tag}: {len(calls)} generator calls, first {calls[0]}, gate fired once", flush=True)
    d_c1 = float((outs["on"][:, :3] - outs["off"][:, :3]).abs().mean())
    d_rest = float((outs["on"][:, 3:] - outs["off"][:, 3:]).abs().mean())
    assert d_c1 > 0, "the gated arm did not change chunk 1"
    res.update(gate_chunk1_absdiff=d_c1, gate_later_absdiff=d_rest, n_generator_calls=len(calls))
    M.write_json(os.path.join(train_dir(), "smoke", "smoke_fwd.json"), res)
    print(f"[cv14-smoke] gate on vs off |d| chunk 1 {d_c1:.4f}, later {d_rest:.4f}; {json.dumps(res)}; SMOKE-FWD OK", flush=True)


def cmd_smoke_train(a):
    """Gates train: plain vs side-effect-free checkpointed backward (loss + every LoRA gradient) at depth --eq-depth on
    --eq-samples samples; one full 32-sample checkpointed step at block 35 (s/step, peak); a 1-sample plain full-depth
    step (peak or OOM, for the record)."""
    f = fam()
    dev = a.device
    res = dict(eq_depth=a.eq_depth, eq_samples=a.eq_samples)
    caps = data.captions()
    from wan2x import bank as WB
    WB.ensure_train_contexts(f, dev, caps[:2])
    ctxs = [M.load_ctx(C.train_ctx_path(f["name"], ci), caps[ci]).to(dev, torch.bfloat16) for ci in range(2)]
    pipe, spec, info, mdl = _student_with_lora(dev)
    res["resident_gib"] = torch.cuda.memory_allocated() / 2 ** 30
    call = Caller(pipe, dev)
    torch.manual_seed(0)
    loras = A.attach_lora(mdl, BLOCK)
    with torch.no_grad():
        for w in loras.values():
            w.lora_B.normal_(0, 1e-3)
    A.set_gate(loras, 1.0)
    params = [p for w in loras.values() for p in (w.lora_A, w.lora_B)]
    for p in params:
        p.requires_grad_(True)
    xs = [KR.student_input(seeds.train_noise(ci, ni, (1, *f["latent_shape"]))).to(dev)
          for ci, ni in [(0, 0), (1, 3), (0, 5), (1, 1)][:a.eq_samples]]
    cs = [ctxs[j % 2] for j in range(a.eq_samples)]
    pd = KR.Probe(mdl, a.eq_depth)

    def run(mode):
        KR.set_checkpointing(mdl, mode == "ckpt", BLOCK)
        for p in params:
            p.grad = None
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        losses = []
        for x, c in zip(xs, cs):
            pd.on, pd.h, pd.trunc = True, None, True
            try:
                call(x, c)
            except A.Truncate:
                pass
            finally:
                pd.on = False
            h, pd.h = pd.h, None
            loss = h.float().pow(2).mean()
            (loss / len(xs)).backward()
            losses.append(loss.item())
        g = {i: p.grad.detach().float().clone() for i, p in enumerate(params) if p.grad is not None}
        return losses, g, torch.cuda.max_memory_allocated() / 2 ** 30
    lp, gp, peak_p = run("plain")
    lc, gc, peak_c = run("ckpt")
    assert set(gp) == set(gc) and gp, (len(gp), len(gc))
    num = sum(float((gp[i] - gc[i]).pow(2).sum()) for i in gp) ** 0.5
    den = sum(float(gp[i].pow(2).sum()) for i in gp) ** 0.5
    per = max(float((gp[i] - gc[i]).abs().max()) / max(float(gp[i].abs().max()), 1e-30) for i in gp)
    dlo = max(abs(x - y) / max(abs(x), 1e-30) for x, y in zip(lp, lc))
    res["equivalence"] = dict(losses_plain=lp, losses_ckpt=lc, loss_max_rel=dlo, grad_global_rel=num / den,
                              grad_max_rel_per_tensor=per, n_grad_tensors=len(gp), peak_plain_gib=peak_p, peak_ckpt_gib=peak_c)
    print(f"[cv14-smoke-train] plain vs checkpointed, depth {a.eq_depth}, {a.eq_samples} samples: {res['equivalence']}", flush=True)
    assert dlo < 1e-3 and num / den < 1e-2 and per < 5e-2, res["equivalence"]
    pd.handle.remove()
    del gp, gc
    probe = KR.Probe(mdl, BLOCK)
    KR.set_checkpointing(mdl, True, BLOCK)
    with torch.no_grad():
        A.set_gate(loras, 0.0)
        tgt = (probe.run(call, xs[0], cs[0]).float() * 0.5)[0].to(torch.bfloat16).cpu()
        A.set_gate(loras, 1.0)
    eps0 = seeds.train_noise(0, 0, (1, *f["latent_shape"]))[0, :, :3]
    batch = [(0, [(eps0, tgt)] * 8)] * 4
    opt = data.make_optimizer(params)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(); t0 = time.time()
    loss, g, nb, sp = KR.train_step(probe, call, params, opt, batch, lambda ci: cs[0], dev)
    torch.cuda.synchronize()
    res["train_ckpt"] = dict(s_per_step=time.time() - t0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, loss=loss,
                             gnorm=g, n_bad=nb, samples=data.SAMPLES_PER_STEP)
    print(f"[cv14-smoke-train] full step (ckpt, 32 samples, blocks 0..{BLOCK}): {res['train_ckpt']}", flush=True)
    assert nb == 0 and np.isfinite(g) and g > 0, res["train_ckpt"]
    KR.set_checkpointing(mdl, False, BLOCK)
    opt.zero_grad(set_to_none=True)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        h = probe.run(call, xs[0], cs[0]).float()
        F.mse_loss(h, tgt.to(dev).float()[None]).backward()
        res["plain_full_1sample_peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    except torch.cuda.OutOfMemoryError as e:
        res["plain_full_1sample_peak_gib"] = "OOM: " + str(e).splitlines()[0][:120]
    print(f"[cv14-smoke-train] plain full-depth 1 sample: {res['plain_full_1sample_peak_gib']}", flush=True)
    M.write_json(os.path.join(train_dir(), "smoke", "smoke_train.json"), res)
    print(f"[cv14-smoke-train] {json.dumps(res)}; SMOKE-TRAIN OK", flush=True)


def main():
    ap = argparse.ArgumentParser(description="ReDiverse recipe of CausVid-14B (chunk 1, step 1)")
    ap.add_argument("what", choices=["bank", "dirs", "train", "best", "smoke-fwd", "smoke-train"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--prompt-ids", default=",".join(map(str, C.DEV_PROMPTS)))
    ap.add_argument("--ckpt", default="on", choices=["on", "off"])
    ap.add_argument("--eq-depth", type=int, default=15)
    ap.add_argument("--eq-samples", type=int, default=2)
    ap.add_argument("--code", default=None, help="official CausVid checkout at the pinned commit (default $CAUSVID_CODE)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.code:
        os.environ["CAUSVID_CODE"] = os.path.abspath(a.code)
    {"bank": cmd_bank, "dirs": cmd_dirs, "train": cmd_train, "best": cmd_best, "smoke-fwd": cmd_smoke_fwd,
     "smoke-train": cmd_smoke_train}[a.what](a)


if __name__ == "__main__":
    main()
