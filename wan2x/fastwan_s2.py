#!/usr/bin/env python
"""ReDiverse at FastWan2.2-TI2V-5B's STEP 2 (of 3; FastVideo DMD t = 1000 / 757 / 522 on the shift-8 table).

FastWan has no first-step collapse: at its first forward the block statistics carry no concentrated variance (Conc
ratio <= 0.96, TV ratio 0.85-0.96 vs the teacher), and the decoded x0 after step 1 is only modestly less diverse than
the teacher's. The diversity loss opens at step 2 (decoded x0 at sigma 0.757: Vendi 2.80 / V-JEPA 13.2 vs the
teacher's 3.61 / 19.9). The step-1 recipe (wan2x.bank / train / directions / generate) is therefore moved to step 2:

  site   block l = 22 of FastWan's step-2 forward (input sigma 0.7568, t = 757). The step-2 probe has no concentration
         step (PR ratio > 1 everywhere: DMD's fresh re-noise keeps the activations high-rank; Conc < 1 except block 29),
         so the standard rule has no candidate; l = 22 is the site of a step-2 TF test (the deepest late TV dip; the
         rule's lowest-PR fallback is the adjacent block 21).
  tau    the teacher forward (Wan2.2-TI2V-5B UniPC 50, shift 5) whose sigma_out is nearest FastWan's sigma after
         step 2 (0.522): the step-1 definition (checklist 6) applied to step 2; unique (asserted): tau = 41
         (sigma 0.55679 -> 0.52464).
  bank   pilot 50 captions x 8 noises at the dev geometry (121 frames, 1280x704, 27,280 tokens): noise =
         wan2x.model.clip_noise(train_noise_seed(ci, ni), 2) (initial latent, then the re-noise draws, the dev seed
         rule); target = the teacher's block-22 output at forward tau after tau - 1 CFG-5 steps from the initial latent
         (bf16 [27280, 3072]); input = FastWan's own step-2 input from that noise (step 1 without LoRA, x0 = x - s v,
         re-noise with draw 0 exactly as sample_fastvideo_dmd; bf16). ~178 MB per entry, 71 GB.
  dirs   N = 25 conditional teacher rollouts to forward tau, block 22, top 8 (wan_direction_seed, wan2x.directions).
  train  LoRA r32 / alpha 32 (peft, fp32) on blocks 0..22 (wan2x lora_targets), MSE(step-2 block-22 output on the
         banked input at t = 757, bank target); forward_to_block truncated and checkpointed; 200 steps x 4 x 8 over the
         400 pairs (StepSampler(0, 50, 8)), AdamW 1e-4 (rediverse.data); resume.pt every 25.
  render FT (adapter enabled at step 2 only; --ft-scale multiplies lora_B) and / or TF (alpha s U added to block 22
         at step 2 only); sample_fastvideo_dmd; same noises as the dev sets (clip_noise(prompt_seed(i, k), 2)).

The project-page setting is FT at full strength, no TF (its adapter is not part of the release):

  python -m wan2x.fastwan_s2 smoke
  python -m wan2x.fastwan_s2 bank --shard i --num-shards n
  python -m wan2x.fastwan_s2 dirs --prompt-ids 10,30,60
  python -m wan2x.fastwan_s2 train
  python -m wan2x.fastwan_s2 render --set-name fastwan-5b_s2_ft_b22_s200 \\
      --adapter <outputs>/wan2.2-5b/train/fastwan-5b_s2_b22/adapters/rediverse_ft_0000200.pth   (or the .safetensors)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from rediverse import claims, data, seeds, video_io
from rediverse import directions as D
from rediverse.data import VBENCH_300, parse_ids, read_prompts
from wan2x import config as C
from wan2x import model as M
from wan2x import release as RL
from wan import model as WM

NAME = "fastwan-5b"
ST = C.student(NAME)
FAM = C.family("wan2.2-5b")
BLOCK = 22
STEP = 1                  # 0-based: the second of the three DMD steps
PILOT_CAPS, PILOT_NOISES = 50, 8
STEPS, SAVE_EVERY, CHUNK = data.STEPS, 25, 4
TAG = f"{NAME}_s2_b{BLOCK}"
DRIVER_SHA = hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16]


def bank_dir():
    return C.data_dir(FAM["name"], "targets", f"{TAG}_p{PILOT_CAPS}x{PILOT_NOISES}")


def direction_dir():
    return C.data_dir(FAM["name"], "directions", TAG)


def train_dir():
    return C.output_dir(FAM["name"], "train", TAG)


def adapter_path(step=STEPS):
    return os.path.join(train_dir(), "adapters", f"rediverse_ft_{step:07d}.pth")


def tau2():
    s = M.student_schedule(ST)[STEP]
    ranked = sorted(M.teacher_forwards(FAM), key=lambda r: abs(r["sigma_out"] - s["sigma_out"]))
    assert abs(ranked[0]["sigma_out"] - s["sigma_out"]) < abs(ranked[1]["sigma_out"] - s["sigma_out"]), ranked[:2]
    return dict(ranked[0], student_step=STEP + 1, student_sigma_in=s["sigma_in"], student_sigma_after=s["sigma_out"],
                err=abs(ranked[0]["sigma_out"] - s["sigma_out"]), runner_up=ranked[1]["k"])


def recipe():
    tu = tau2()
    return dict(format="wan2x-fastwan-step2-bank-v1", student=NAME, family=FAM["name"], teacher_rev=FAM["teacher_rev"],
                block=BLOCK, student_step=STEP + 1, k=tu["k"], sigma_in=tu["sigma_in"], sigma_out=tu["sigma_out"],
                student_sigma_after=tu["student_sigma_after"], guidance=FAM["teacher_guidance"], tokens=FAM["tokens"],
                dim=FAM["dim"], n_captions=PILOT_CAPS, noises_per_caption=PILOT_NOISES,
                seed_rule="wan2x.model.clip_noise(train_noise_seed(ci, ni), 2): initial latent, then re-noise draws")


def noise_of(ci, ni):
    init, noises = M.clip_noise(FAM, seeds.train_noise_seed(ci, ni), M.n_renoise(ST))
    return init, noises


def step2_input(student, init, noises, emb, dev):
    """FastWan's step-2 input from (init, noises) exactly as M.sample_fastvideo_dmd (step 1 without LoRA)."""
    s0 = M.student_schedule(ST)[0]
    lat = init.to(dev, torch.float32)
    v = M.call(student, lat, emb, s0["t_net"], dev)
    x0 = (lat.double() - s0["sigma_in"] * v.double()).to(v.dtype)
    n = noises[0].to(dev, v.dtype)
    sn = torch.tensor(s0["sigma_out"], dtype=torch.float32, device=dev)
    return ((1 - sn) * x0 + sn * n).type_as(n)


def entry_path(ci, ni):
    return os.path.join(bank_dir(), f"p{data.ctx_index(ci)}_i{ni:03d}.safetensors")


# ----------------------------------------------------------------------------------------------------- bank --
def cmd_bank(a):
    from safetensors.torch import save_file
    from wan2x import bank as WB
    rec = recipe()
    assert rec["guidance"] == C.TEACHER_TARGET_GUIDANCE == FAM["teacher_guidance"], rec["guidance"]
    os.makedirs(bank_dir(), exist_ok=True)
    man = os.path.join(bank_dir(), "manifest.json")
    if os.path.exists(man):
        old = json.load(open(man))
        bad = {k: (old.get(k), v) for k, v in rec.items() if old.get(k) != v}
        assert not bad, bad
    else:
        M.write_json(man, dict(rec, code_hash=M.code_hash(), driver_sha=DRIVER_SHA))
    work = [(ci, ni) for ci in range(PILOT_CAPS) for ni in range(PILOT_NOISES)]
    work = [w for j, w in enumerate(work) if j % a.num_shards == a.shard and not os.path.exists(entry_path(*w))]
    print(f"[fw2-bank] block {BLOCK}, teacher forward k={rec['k']} (sigma_out {rec['sigma_out']:.5f}; FastWan after step 2 "
          f"{rec['student_sigma_after']:.5f}); shard {a.shard}/{a.num_shards}: {len(work)} -> {bank_dir()}", flush=True)
    if not work:
        return
    dev = a.device
    caps = data.captions()
    WB.ensure_train_contexts(FAM, dev, caps)
    teacher, student = M.load_teacher(FAM, dev), M.load_student(ST, dev)
    neg = M.load_ctx(C.neg_ctx_path(FAM["name"]), FAM["neg"]).to(dev)
    meta = {k: str(v) for k, v in rec.items()}
    meta.update(code_hash=M.code_hash(), driver_sha=DRIVER_SHA)
    t0 = time.time()
    for n, (ci, ni) in enumerate(work, 1):
        emb = M.load_ctx(C.train_ctx_path(FAM["name"], ci), caps[ci]).to(dev)
        init, noises = noise_of(ci, ni)
        with torch.no_grad():
            h, where = M.teacher_tau_activation(FAM, teacher, init, emb, neg, dev, rec["k"], BLOCK, rec["guidance"])
            x2 = step2_input(student, init, noises, emb, dev)
        assert where["k"] == rec["k"] and tuple(h.shape) == (1, FAM["tokens"], FAM["dim"]), (where, tuple(h.shape))
        p = entry_path(ci, ni)
        save_file(dict(h=h[0].contiguous().cpu(), x2=x2[0].contiguous().cpu()), p + f".tmp{os.getpid()}",
                  metadata=dict(meta, ci=str(ci), ni=str(ni), seed=str(seeds.train_noise_seed(ci, ni))))
        os.replace(p + f".tmp{os.getpid()}", p)
        if n % 5 == 0 or n == len(work):
            el = time.time() - t0
            print(f"  [{n}/{len(work)}] {el / n:.1f} s/entry  eta {(len(work) - n) * el / n / 3600:.2f} h  "
                  f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)


def read_bank():
    from safetensors import safe_open
    man = json.load(open(os.path.join(bank_dir(), "manifest.json")))
    rec = recipe()
    bad = {k: (man.get(k), v) for k, v in rec.items() if man.get(k) != v}
    assert not bad, bad
    out = {}
    for ci in range(PILOT_CAPS):
        for ni in range(PILOT_NOISES):
            with safe_open(entry_path(ci, ni), "pt") as f:
                md = f.metadata()
                for key in ("k", "block", "student_step", "guidance", "teacher_rev"):
                    assert md[key] == str(man[key]), (ci, ni, key)
                out[(ci, ni)] = (f.get_tensor("x2"), f.get_tensor("h"))
    return man, out


# ----------------------------------------------------------------------------------------------- directions --
def save_dirs(path, U, s, ev, where, js, *, prompt, prompt_idx):
    """A step-2 direction file (wan2x.directions.save + the student step and this driver's hash)."""
    from wan2x import directions as WD
    return WD.save(path, U, s, ev, where, js, [FAM["tokens"], FAM["dim"]], prompt=prompt, prompt_idx=prompt_idx,
                   k=tau2()["k"], block=BLOCK, student=NAME, fam=FAM, student_step=STEP + 1, driver_sha=DRIVER_SHA)


def cmd_dirs(a):
    from wan2x import directions as WD
    tu = tau2()
    texts = read_prompts(VBENCH_300)
    ids = parse_ids(a.prompt_ids)
    out = direction_dir()
    os.makedirs(out, exist_ok=True)
    todo = [i for i in ids if not D.matches(D.direction_file(out, i, "v"), texts[i], i)]
    print(f"[fw2-dirs] block {BLOCK}, forward k={tu['k']}, conditional, N={C.N_DIRECTION_SAMPLES}; {len(todo)} -> {out}", flush=True)
    if not todo:
        return
    dev = a.device
    M.ensure_contexts(FAM, todo, dev, texts)
    model = M.load_teacher(FAM, dev)
    for i in todo:
        t0 = time.time()
        emb = M.load_ctx(C.ctx_path(FAM["name"], i), texts[i]).to(dev)
        U, s, ev, where, js, _ = WD.estimate(FAM, model, emb, i, tu["k"], BLOCK, dev)
        save_dirs(D.direction_file(out, i, "v"), U, s, ev, where, js, prompt=texts[i], prompt_idx=i)
        print(f"  v{i:03d}: s = {[round(float(x), 4) for x in s]}  {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------------- train --
class Step2Student:
    def __init__(self, dev):
        self.dev = torch.device(dev)
        self.model = M.load_student(ST, self.dev)
        self.t2 = M.student_schedule(ST)[STEP]["t_net"]
        self._h, self._on = {}, False

        def hook(_m, _i, o):
            if self._on:
                self._h["h"] = o
        self.model.blocks[BLOCK].register_forward_hook(hook)

    def activation(self, x2, emb, checkpoint=True):
        self._h.clear()
        self._on = True
        try:
            t = torch.full((x2.shape[0],), self.t2, dtype=torch.float32, device=self.dev)
            WM.forward_to_block(self.model, x2.to(self.dev, M.DTYPE), t, emb.expand(x2.shape[0], -1, -1), BLOCK + 1,
                                checkpoint=checkpoint)
        finally:
            self._on = False
        return self._h.pop("h")

    def attach_lora(self):
        from peft import LoraConfig
        self.model.requires_grad_(False)
        self.model.add_adapter(LoraConfig(r=data.LORA_RANK, lora_alpha=data.LORA_ALPHA, target_modules=C.lora_targets(BLOCK)))
        for n, p in self.model.named_parameters():
            if "lora_" in n:
                p.data = p.data.float()
        self.model.enable_adapters()
        for n, p in self.model.named_parameters():
            p.requires_grad_("lora_" in n)
        return [p for n, p in self.model.named_parameters() if "lora_" in n]

    def lora_state(self):
        return {n: p.detach().float().cpu() for n, p in self.model.named_parameters() if "lora_" in n}


def cmd_train(a):
    dev = a.device
    out = train_dir()
    os.makedirs(os.path.join(out, "adapters"), exist_ok=True)
    resume = os.path.join(out, "resume.pt")
    if os.path.exists(adapter_path()):
        print(f"[fw2-train] {adapter_path()} exists", flush=True)
        return
    man, bank = read_bank()
    caps = data.captions()
    stu = Step2Student(dev)
    ctxs = {}

    def ctx(ci):
        if ci not in ctxs:
            ctxs[ci] = M.load_ctx(C.train_ctx_path(FAM["name"], ci), caps[ci]).to(dev, M.DTYPE)
        return ctxs[ci]
    x20, h0 = bank[(0, 0)]
    with torch.no_grad():
        hs = stu.activation(x20[None], ctx(0), checkpoint=False).float()
        mse0 = F.mse_loss(hs[0], h0.to(dev).float()).item()
    print(f"[fw2-train] pre-LoRA step-2 residual at blocks[{BLOCK}]: MSE {mse0:.4g}; rms teacher {h0.float().pow(2).mean().sqrt():.4g}"
          f" student {hs.pow(2).mean().sqrt():.4g}", flush=True)
    torch.manual_seed(C.TRAIN_SEED)
    params = stu.attach_lora()
    with torch.no_grad():
        d0 = float((stu.activation(x20[None], ctx(0), checkpoint=False).float() - hs).abs().max())
    assert d0 == 0.0, f"zero-init LoRA changed the output by {d0}"
    opt = data.make_optimizer(params)
    start = 0
    if os.path.exists(resume):
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        own = dict(stu.model.named_parameters())
        with torch.no_grad():
            for n, v in ck["lora"].items():
                own[n].data.copy_(v.to(own[n].device, own[n].dtype))
        opt.load_state_dict(ck["opt"])
        start = int(ck["step"])
    plan = list(data.StepSampler(C.TRAIN_SEED, n_caps=PILOT_CAPS, n_noises=PILOT_NOISES).steps(STEPS))
    meta = dict(student=NAME, site=f"blocks.{BLOCK}", student_step=STEP + 1, gate="step 2 only", tau=tau2(),
                bank=os.path.basename(bank_dir()), bank_manifest=man, lora_rank=data.LORA_RANK, lora_alpha=data.LORA_ALPHA,
                lora_blocks=f"0..{BLOCK}", steps=STEPS, chunk=a.chunk, residual_pre_lora=mse0, code_hash=M.code_hash(),
                driver_sha=DRIVER_SHA, resumed_from_step=start)
    M.write_json(os.path.join(out, "config.json"), meta)

    def save(step):
        p = adapter_path(step)
        torch.save(dict(lora=stu.lora_state(), step=step, meta=meta), p + ".tmp"); os.replace(p + ".tmp", p)
        torch.save(dict(step=step, lora=stu.lora_state(), opt=opt.state_dict()), resume + ".tmp"); os.replace(resume + ".tmp", resume)
        print(f"[save] {p}", flush=True)
    t_start = time.time()
    for step, sb in enumerate(plan, 1):
        if step <= start:
            continue
        opt.zero_grad(set_to_none=True)
        acc, n, t0 = 0.0, 0, time.time()
        for ci, nis in data.group_by_caption(data.flatten(sb)):
            for j in range(0, len(nis), a.chunk):
                idx = nis[j:j + a.chunk]
                x2 = torch.stack([bank[(ci, ni)][0] for ni in idx])
                tg = torch.stack([bank[(ci, ni)][1] for ni in idx]).to(dev).float()
                loss = F.mse_loss(stu.activation(x2, ctx(ci)).float(), tg)
                (data.REG_LOSS_WEIGHT * loss * len(idx) / data.SAMPLES_PER_STEP).backward()
                acc += loss.item() * len(idx); n += len(idx)
        gnorm, n_bad = data.clip_and_step(params, opt)
        if step == 1 or step % C.LOG_EVERY == 0 or step == STEPS:
            dt = time.time() - t0
            print(f"iter {step:4d}/{STEPS}  reg_loss {acc / n:.6g}  |g| {gnorm:.4g}{'  NONFINITE ' + str(n_bad) if n_bad else ''}  "
                  f"{dt:.1f}s/step  peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB  eta {(STEPS - step) * dt / 60:.0f}m", flush=True)
        if step % SAVE_EVERY == 0 or step == STEPS:
            save(step)
    print(f"done in {(time.time() - t_start) / 60:.1f} min", flush=True)


# --------------------------------------------------------------------------------------------------- render --
def attach_adapter(model, path, scale):
    """The step-2 adapter (training .pth or release .safetensors; its training meta must name this site) attached
    unmerged in float32 with lora_B x scale, adapters disabled (the gate enables them at step 2 only).
    -> (training step, baked lora_B scale of the file)."""
    sd, header, tm, baked = RL.read(path)
    RL.check_training_meta(tm, path, NAME, BLOCK, tau2()["k"], STEP)
    RL.attach(model, sd, BLOCK, scale)
    model.disable_adapters()
    return header.get("step"), baked


def cmd_render(a):
    dev = a.device
    texts = read_prompts(VBENCH_300)
    ids = parse_ids(a.prompt_ids)
    sdir = os.path.normpath(os.path.join(C.dev_dir(FAM["name"]), a.set_name))
    vdir = os.path.join(sdir, "videos")
    os.makedirs(vdir, exist_ok=True)
    work = [(i, k) for i in ids for k in range(C.DEV_CLIPS) if not os.path.exists(video_io.clip_path(vdir, texts[i], k))]
    print(f"[fw2-render] {a.set_name}: {len(work)} clips (adapter {a.adapter} x{a.ft_scale}, tf {a.tf_band})", flush=True)
    if not work:
        return
    M.ensure_contexts(FAM, ids, dev, texts)
    model = M.load_student(ST, dev)
    ft_step = attach_adapter(model, a.adapter, a.ft_scale)[0] if a.adapter else None
    site = RL.Site(model, BLOCK, STEP, ft=bool(a.adapter))
    prompt_loaded = None
    M.write_json(os.path.join(sdir, f"meta_{os.getpid()}.json"), dict(
        arm=a.set_name, student=NAME, rediverse=dict(step=STEP + 1, block=BLOCK, tau=tau2(), adapter=a.adapter, adapter_step=ft_step,
        ft_scale=a.ft_scale if a.adapter else None, tf_band=a.tf_band, tf_dirs=direction_dir() if a.tf_band is not None else None),
        seed_rule="clip_noise(prompt_seed(i, k), 2) (the dev sets' noises); tf_alphas(i, k)", prompt_ids=ids,
        code_hash=M.code_hash(), driver_sha=DRIVER_SHA))
    t0 = time.time()
    for n, (i, k) in enumerate(work, 1):
        path = video_io.clip_path(vdir, texts[i], k)
        if not claims.claim(path, C.CLAIM_EXPIRY_S):
            continue
        try:
            if a.tf_band is not None and prompt_loaded != i:
                site.U, site.s = D.load_directions(D.direction_file(direction_dir(), i, "v"), C.N_DIR, dev, prompt=texts[i])
                prompt_loaded = i
            emb = M.load_ctx(C.ctx_path(FAM["name"], i), texts[i]).to(dev)
            init, noises = M.clip_noise(FAM, seeds.prompt_seed(i, k), M.n_renoise(ST))
            site.alpha = seeds.tf_alphas(i, k, k=C.N_DIR, a=a.tf_band).to(dev) if a.tf_band is not None else None
            site.start()
            with torch.no_grad():
                z = M.sample_fastvideo_dmd(ST, model, init, noises, emb, dev, step_hook=site.step_hook)
                site.finish()
                v = np.asarray(M.decode(FAM, z, dev))[0]
            video_io.write_mp4(v, path, FAM["fps"])
        except BaseException:
            lock = os.path.join(os.path.dirname(path), ".claims", os.path.basename(path) + ".lock")
            if os.path.exists(lock) and not os.path.exists(path):
                os.remove(lock)
            raise
        print(f"  [{n}/{len(work)}] {(time.time() - t0) / n:.0f} s/clip v{i:03d} #{k}", flush=True)


# ---------------------------------------------------------------------------------------------------- smoke --
def cmd_smoke(a):
    """tau; the banked step-2 input == the sampler's step-2 input (record); forward_to_block at block 22 == the hooked
    full step-2 call; zero-init LoRA == student; one bank entry and one 32-sample training step (s, peak); the render
    gate: FT + TF change only steps >= 2 (step-1 x0 identical, final latents differ)."""
    dev = a.device
    res = dict(tau=tau2())
    print(f"[fw2-smoke] tau: {res['tau']}", flush=True)
    from wan2x import bank as WB
    caps = data.captions()
    WB.ensure_train_contexts(FAM, dev, caps[:1])
    emb = M.load_ctx(C.train_ctx_path(FAM["name"], 0), caps[0]).to(dev)
    neg = M.load_ctx(C.neg_ctx_path(FAM["name"]), FAM["neg"]).to(dev)
    init, noises = noise_of(0, 0)
    res["init_equals_train_noise"] = bool(torch.equal(init, seeds.train_noise(0, 0, (1, *FAM["latent_shape"]))))
    teacher = M.load_teacher(FAM, dev)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad():
        h_t, _ = M.teacher_tau_activation(FAM, teacher, init, emb, neg, dev, res["tau"]["k"], BLOCK, FAM["teacher_guidance"])
    torch.cuda.synchronize()
    res["teacher_part_s"], res["teacher_peak_gib"] = time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30
    del teacher
    torch.cuda.empty_cache()
    stu = Step2Student(dev)
    rec = []
    with torch.no_grad():
        x2 = step2_input(stu.model, init, noises, emb, dev)
        M.sample_fastvideo_dmd(ST, stu.model, init, noises, emb, dev, record=rec)
    d_in = float((x2.float().cpu() - rec[1]).abs().max())
    assert d_in == 0.0, f"banked step-2 input != the sampler's ({d_in})"
    cap = {}
    hk = stu.model.blocks[BLOCK].register_forward_hook(lambda _m, _i, o: cap.__setitem__("h", o))
    with torch.no_grad():
        M.call(stu.model, x2, emb, stu.t2, dev)
    hk.remove()
    with torch.no_grad():
        h_tr = stu.activation(x2, emb.to(M.DTYPE), checkpoint=False)
    d_tr = float((h_tr.float() - cap["h"].float()).abs().max())
    print(f"[fw2-smoke] step-2 input exact; truncated vs full step-2 call max|d| {d_tr:.3e}", flush=True)
    assert d_tr < 1e-2 * float(cap["h"].float().abs().max()), d_tr
    res["trunc_vs_call_maxabs"] = d_tr
    torch.manual_seed(0)
    params = stu.attach_lora()
    with torch.no_grad():
        assert float((stu.activation(x2, emb.to(M.DTYPE), checkpoint=False).float() - h_tr.float()).abs().max()) == 0.0
    opt = data.make_optimizer(params)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
    opt.zero_grad(set_to_none=True)
    for _ in range(data.SAMPLES_PER_STEP // CHUNK):
        loss = F.mse_loss(stu.activation(x2.expand(CHUNK, -1, -1, -1, -1), emb.to(M.DTYPE)).float(),
                          h_t.float().expand(CHUNK, -1, -1))
        (loss * CHUNK / data.SAMPLES_PER_STEP).backward()
    g, nb = data.clip_and_step(params, opt)
    torch.cuda.synchronize()
    res["train_step"] = dict(s_per_step=time.time() - t0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, gnorm=g,
                             n_bad=nb, chunk=CHUNK)
    print(f"[fw2-smoke] train step: {res['train_step']}", flush=True)
    assert nb == 0 and np.isfinite(g) and g > 0
    # render gate: the trained-for-a-step adapter enabled at step 2 only + synthetic TF at step 2 (wan2x.release.Site)
    U = torch.randn(C.N_DIR, FAM["tokens"] * FAM["dim"], generator=torch.Generator().manual_seed(0))
    site = RL.Site(stu.model, BLOCK, STEP, ft=True)
    site.U = (U / U.norm(dim=1, keepdim=True)).to(dev, torch.bfloat16)
    site.s, site.alpha = torch.full((C.N_DIR,), 50.0, device=dev), seeds.tf_alphas(0, 0, k=C.N_DIR, a=2.0).to(dev)
    outs = {}
    for tag in ("on", "off"):
        site.enabled = tag == "on"
        site.start()
        r2 = []
        with torch.no_grad():
            z = M.sample_fastvideo_dmd(ST, stu.model, init, noises, emb, dev, step_hook=site.step_hook, record=r2)
        site.finish()
        outs[tag] = (r2, z.float().cpu(), list(site.log))
    d1 = float((outs["on"][0][1] - outs["off"][0][1]).abs().max())
    dz = float((outs["on"][1] - outs["off"][1]).abs().mean())
    assert d1 == 0.0 and dz > 0, (d1, dz)
    assert [(r["ft"], r["tf"]) for r in outs["on"][2]] == [(False, False), (True, True), (False, False)], outs["on"][2]
    res.update(gate_step1_maxabs=d1, gate_final_absmean=dz, gate_log=outs["on"][2])
    M.write_json(os.path.join(train_dir(), "smoke", "smoke.json"), res)
    print(f"[fw2-smoke] gate: step-1 output identical, final |d| {dz:.4f}; {json.dumps(res)}; SMOKE OK", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["smoke", "bank", "dirs", "train", "render"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--prompt-ids", default=",".join(map(str, C.DEV_PROMPTS)))
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--set-name", default=None)
    ap.add_argument("--adapter", default=None, help="training .pth or release .safetensors (FT at step 2 only)")
    ap.add_argument("--ft-scale", type=float, default=1.0, help="lora_B multiplier")
    ap.add_argument("--tf-band", type=float, default=None, help="TF at step 2: alpha ~ U[-band, band]")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.what == "smoke":
        os.makedirs(os.path.join(train_dir(), "smoke"), exist_ok=True)
    if a.what == "render" and not a.set_name:
        ap.error("render needs --set-name")
    dict(smoke=cmd_smoke, bank=cmd_bank, dirs=cmd_dirs, train=cmd_train, render=cmd_render)[a.what](a)


if __name__ == "__main__":
    main()
