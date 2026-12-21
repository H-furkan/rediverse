#!/usr/bin/env python
"""ReDiverse for Krea realtime 14B (krea/krea-realtime-video @9a2ceea2, AR Self-Forcing distillation of
Wan2.1-T2V-14B, official Modular Diffusers pipeline via wan2x.krea_render.build): chunk 1, step 1 only, block l = 37
(the chunk-1 step-1 probe: concentration step 2.10 -> 2.75 at 37, sustained at 38 / 39). The AR 1.3B recipe of
wan2x.ar_rd (its helpers are imported), adapted to the modular pipeline:

  site   the first transformer call of block_idx 0 (denoise step 0, t = 1000, chunk 1 = latent frames 0..2 =
         4,680 tokens, fresh KV / cross-attention caches as the pipeline builds them). The call's kwargs are captured
         once from the official pipeline (capture_call: a pre-hook clones the fresh caches and aborts), and every
         training / smoke call re-runs transformer(**kwargs) with fresh clones of those caches.
  sigma  Krea: shift 5, sigmas = shift s / (1 + (shift - 1) s), s = linspace(1, 0, 1001)[:-1]; steps =
         zero-padded timesteps[1000 - linspace(1000, 0, 6).long()]; after step 1 the latents are re-noised to
         sigmas[argmin |timesteps - t_1|] = sigmas[200] = 0.95238 (denoise.py add_noise). tau = the 14B teacher's
         (UniPC 50, shift 3) forward with sigma_out nearest that, unique (asserted): tau = 7 (0.95657 -> 0.94859).
  bank   pilot 50 captions x 8 noises; the bidirectional 14B teacher rolled tau - 1 CFG-5 steps on the full 21 frames
         from train_noise(ci, ni), forward tau conditional, truncated after block 37, rows of frames 0..2:
         h [4680, 5120] bf16 (47.9 MB) + eps frames 0..2 fp32.
  dirs   N = 25 conditional teacher rollouts to forward tau, block 37 rows 0..2, top 8.
  train  LoRA r32 / alpha 32 fp32 on blocks 0..37: self-attention q / k / v as three separate pairs on the slices of
         Krea's fused to_qkv (kept fused, as every render), o, cross_attn q / k / v / o, ffn.0, ffn.2; MSE to the
         bank; 200 steps x 4 captions x 8 noises over 400 pairs; chunk 1; per-block activation checkpointing when
         step 1 does not fit (automatic fallback on CUDA OOM, or --ckpt on).
  smoke-fwd    (gates bank / dirs) tau; one bank entry (s, peak); truncation == full call; zero-init LoRA == student;
               the render gate (one opening per clip at block 0 / t = 1000, chunk 1 changed) on a full official rollout.
  smoke-train  (gates train) plain vs side-effect-free checkpointed backward at a depth that fits (loss + every LoRA
               gradient, max relative difference asserted at bf16 tolerance); one full 32-sample step with
               checkpointing (s/step, peak). Krea's block forward mutates its caches, so the checkpointed function
               runs on private copies of the block's entry caches (set_checkpointing).

Release adapter: wan2x.ar_rd layout; the keys blocks.<i>.self_attn.{q,k,v}.lora_{A,B}.weight are the three
FusedQKVLoRA pairs (q, k, v = to_qkv output slices 0, 1, 2), every other key a GatedLoRA of the same name.

  python -m wan2x.ar_rd_krea smoke-fwd | smoke-train | bank --shard i --num-shards n | dirs --prompt-ids ... | train | best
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
import torch.nn as nn
import torch.nn.functional as F

from rediverse import data, seeds
from rediverse import directions as D
from rediverse.data import VBENCH_300, parse_ids, read_prompts
from wan2x import ar_rd as A                               # shared: GatedLoRA, entry_path, ROWS, ...
from wan2x import config as C
from wan2x import model as M

HERE = os.path.dirname(os.path.abspath(__file__))

ST = "krea-realtime-14b"
FAM_NAME = "wan2.1-14b"
BLOCK = 37
SHIFT = 5.0
TAU = 7                                                     # asserted (sigma-matched, unique nearest)
ROWS = A.ROWS
PILOT_CAPS, PILOT_NOISES = A.PILOT_CAPS, A.PILOT_NOISES
STEPS = A.STEPS
SAVE_EVERY = A.SAVE_EVERY


def tools_hash() -> str:
    h = hashlib.sha256()
    for f in ("ar_rd_krea.py", "ar_rd.py", "krea_render.py", "sdpa_patch.py"):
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
    """(sigma after step 1, the 6 Krea timesteps) as before_denoise.WanRTSetTimestepsStep / denoise.add_noise."""
    s = torch.linspace(1.0, 0.0, 1001)[:-1]
    sig = SHIFT * s / (1 + (SHIFT - 1) * s)
    ts = sig * 1000.0
    tz = torch.cat([ts, torch.tensor([0.0])])
    steps = tz[1000 - torch.linspace(1000, 0, 6, dtype=torch.float32).to(torch.long)]
    i1 = int(torch.argmin((ts - steps[1]).abs()))
    return float(sig[i1]), [float(x) for x in steps]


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


# ---------------------------------------------------------------------------------------------- LoRA on Krea --
class FusedQKVLoRA(nn.Module):
    """Krea's fused self-attention to_qkv [3 dim, dim] with three separate float32 LoRA pairs on its q / k / v output
    slices (= separate q / k / v LoRAs on the unfused layers); gate as ar_rd.GatedLoRA (`device` as there)."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, device=None):
        super().__init__()
        self.base = base
        d_out = base.out_features // 3
        dev = base.weight.device if device is None else device
        self.pairs = nn.ModuleList()
        for _ in range(3):
            p = nn.Module()
            p.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=dev))
            p.lora_B = nn.Parameter(torch.zeros(d_out, r, dtype=torch.float32, device=dev))
            nn.init.kaiming_uniform_(p.lora_A, a=5 ** 0.5)
            self.pairs.append(p)
        self.scaling = alpha / r
        self.gate = 0.0

    def forward(self, x):
        y = self.base(x)
        if self.gate == 0.0:
            return y
        xf = x.to(torch.float32)
        d = torch.cat([F.linear(F.linear(xf, p.lora_A), p.lora_B) for p in self.pairs], dim=-1)
        return (y.to(torch.float32) + (self.gate * self.scaling) * d).to(y.dtype)


def lora_names(block: int = BLOCK) -> list[str]:
    out = []
    for i in range(block + 1):
        out += [f"blocks.{i}.self_attn.{p}" for p in "qkvo"] + [f"blocks.{i}.cross_attn.{p}" for p in "qkvo"]
        out += [f"blocks.{i}.ffn.0", f"blocks.{i}.ffn.2"]
    return out


def attach_lora(tr: nn.Module, block: int = BLOCK, device=None):
    """-> (pairs {name: module with lora_A / lora_B}, gated [modules with .gate]); `device` places the LoRA
    parameters (default: the base weights' device)."""
    pairs, gated = {}, []
    for i in range(block + 1):
        blk = tr.blocks[i]
        sa = blk.self_attn
        assert sa.fused_projections and type(sa.to_qkv) is nn.Linear, f"block {i}: self-attention is not fused"
        fq = FusedQKVLoRA(sa.to_qkv, data.LORA_RANK, data.LORA_ALPHA, device=device)
        sa.to_qkv = fq
        gated.append(fq)
        for p, pr in zip("qkv", fq.pairs):
            pairs[f"blocks.{i}.self_attn.{p}"] = pr
        for parent, attr, name in [(sa, "o", f"blocks.{i}.self_attn.o")] + \
                [(blk.cross_attn, p, f"blocks.{i}.cross_attn.{p}") for p in "qkvo"] + \
                [(blk.ffn, "0", f"blocks.{i}.ffn.0"), (blk.ffn, "2", f"blocks.{i}.ffn.2")]:
            base = getattr(parent, attr) if attr not in "02" else parent[int(attr)]
            assert type(base) is nn.Linear, f"{name} is {type(base).__name__}"
            w = A.GatedLoRA(base, data.LORA_RANK, data.LORA_ALPHA, device=device)
            if attr in "02":
                parent[int(attr)] = w
            else:
                setattr(parent, attr, w)
            pairs[name] = w
            gated.append(w)
    assert list(pairs) == lora_names(block) or set(pairs) == set(lora_names(block))
    return pairs, gated


def set_gate(gated, g: float):
    for w in gated:
        w.gate = float(g)


def load_lora(pairs: dict, path: str) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert set(ck["lora"]) == set(pairs), f"{path}: LoRA keys differ ({len(ck['lora'])} vs {len(pairs)})"
    with torch.no_grad():
        for n, w in pairs.items():
            w.lora_A.copy_(ck["lora"][n]["A"]); w.lora_B.copy_(ck["lora"][n]["B"])
    nz = sum(int(w.lora_B.abs().sum() > 0) for w in pairs.values())
    assert nz == len(pairs), f"{path}: only {nz}/{len(pairs)} lora_B are non-zero"
    return ck.get("meta", {})


# ------------------------------------------------------------------------------------------------ the student --
class StopCall(Exception):
    pass


def build_student(dev, drop_unfused=True):
    """Official Krea pipeline (krea_render.build) + SDPA patch. With drop_unfused, the unused unfused self-attention
    q / k / v copies (fuse_projections keeps them) are dropped to save 6.3 GB; the fused path is unchanged."""
    from wan2x import krea_render, sdpa_patch
    pipe, info = krea_render.build(dev)
    sw = sdpa_patch.patch()
    if not sw:
        sw = [n for n, m in list(sys.modules.items()) if m is not None and getattr(m, "flash_attention", None)
              is sdpa_patch.sdpa_flash_attention]
    assert sw, "no Krea attention module patched"
    tr = pipe.transformer
    if drop_unfused:
        for blk in tr.blocks:
            for p in "qkv":
                if hasattr(blk.self_attn, p):
                    delattr(blk.self_attn, p)
    torch.cuda.empty_cache()
    return pipe, info


def capture_call(pipe, emb, noise, dev):
    """kwargs of the first transformer call of block_idx 0 (fresh caches cloned before the call), then abort."""
    from diffusers.modular_pipelines import PipelineState
    from wan2x import krea_render
    tr = pipe.transformer
    box = {}

    def clone(v):
        if torch.is_tensor(v):
            return v.clone()
        if isinstance(v, dict):
            return {k: clone(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return type(v)(clone(x) for x in v)
        return v

    def pre(_m, args, kwargs):
        assert not args, "Krea's transformer is called with keyword arguments only"
        box["kw"] = {k: clone(v) for k, v in kwargs.items()}
        raise StopCall
    h = tr.register_forward_pre_hook(pre, with_kwargs=True)
    try:
        pipe(PipelineState(), prompt_embeds=emb.to(dev, torch.bfloat16), num_inference_steps=krea_render.STEPS,
             num_blocks=krea_render.N_BLOCKS, block_idx=0, generator=torch.Generator(device=dev).manual_seed(0),
             init_latents=noise.to(dev, torch.bfloat16), height=480, width=832, output_type="pt")
        raise RuntimeError("block 0 finished without a transformer call")
    except StopCall:
        pass
    finally:
        h.remove()
    kw = box["kw"]
    assert tuple(kw["x"].shape) == (1, 16, 3, 60, 104), tuple(kw["x"].shape)
    assert float(kw["t"].max()) == float(kw["t"].min()) == student_steps()[1][0], kw["t"]
    assert kw["current_start"] == 0, kw["current_start"]
    return kw


class Caller:
    """transformer(**template) on new inputs (x [B, 16, 3, 60, 104] bf16, context [1, 512, 4096]) with fresh caches."""

    def __init__(self, pipe, template, dev):
        self.tr, self.tpl, self.dev = pipe.transformer, template, dev

    def __call__(self, x, ctx):
        kw = dict(self.tpl)
        b = x.shape[0]
        assert b == 1, "Krea calls are batch 1 (the captured caches are)"
        fresh = lambda v: v.clone() if torch.is_tensor(v) else ({k: fresh(z) for k, z in v.items()} if isinstance(v, dict)
                                                                else (type(v)(fresh(z) for z in v) if isinstance(v, (list, tuple)) else v))
        kw["kv_cache"], kw["crossattn_cache"] = fresh(self.tpl["kv_cache"]), fresh(self.tpl["crossattn_cache"])
        kw["x"], kw["context"] = x, ctx.to(self.dev, torch.bfloat16)
        return self.tr(**kw)


def student_input(eps):
    """eps [1, 16, 21 | 3, 60, 104] fp32 -> Krea chunk-1 latents [1, 16, 3, 60, 104] bf16 (init_latents slice)."""
    return eps[:, :, :3].contiguous().to(torch.bfloat16)


def _private(v):
    """A private copy of a per-block cache entry (tensors cloned, dicts / lists rebuilt, scalars as is)."""
    if torch.is_tensor(v):
        return v.clone()
    if isinstance(v, dict):
        return {k: _private(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(_private(x) for x in v)
    return v


CACHE_KW = ("kv_cache", "crossattn_cache")


def set_checkpointing(tr, on: bool, block: int = BLOCK):
    """Per-block activation checkpointing of blocks 0..block, side-effect-free: Krea's block forward mutates its
    caches (kv_cache k / v slice writes and the python-int global_end_index / local_end_index; crossattn_cache k / v
    and is_init), so a recomputation from the mutated state takes another code path (the 96 vs 85 saved-tensor
    CheckpointError without this). With checkpointing on, the checkpointed function runs on a PRIVATE copy of the
    block's entry caches, made inside the function, so the original forward and its recomputation start from the
    same (caller's, never mutated) state and are the same computation. A training call's caches are discarded after
    the call (Caller builds fresh ones per call), so not writing them back is exact. Off (or no grad): the block's
    own forward on the caller's caches, as in every render."""
    from torch.utils.checkpoint import checkpoint
    for blk in tr.blocks[:block + 1]:
        if not hasattr(blk, "_rd_ckpt_on"):
            f = blk.forward

            def make(_f, _blk):
                def fwd(*a, **k):
                    if not (_blk._rd_ckpt_on and torch.is_grad_enabled()):
                        return _f(*a, **k)
                    state = {n: k[n] for n in CACHE_KW if k.get(n) is not None}
                    rest = {n: v for n, v in k.items() if n not in state}

                    def fn(*a2):
                        return _f(*a2, **rest, **{n: _private(v) for n, v in state.items()})
                    return checkpoint(fn, *a, use_reentrant=False)
                return fwd
            blk.forward = make(f, blk)
        blk._rd_ckpt_on = bool(on)


def checkpointing_on(tr) -> bool:
    return bool(getattr(tr.blocks[0], "_rd_ckpt_on", False))


def enable_checkpointing(tr, block: int = BLOCK):
    set_checkpointing(tr, True, block)


class Probe:
    """Captures blocks[block]'s output of the next call (default l = 37); raises Truncate after it when `trunc`."""

    def __init__(self, tr, block: int = BLOCK):
        self.on, self.h, self.trunc = False, None, True
        self.handle = tr.blocks[block].register_forward_hook(self.hook)

    def hook(self, _m, _i, o):
        if self.on:
            self.h = o[0] if isinstance(o, tuple) else o
            if self.trunc:
                raise A.Truncate

    def run(self, call, x, ctx, trunc=True):
        self.on, self.h, self.trunc = True, None, trunc
        try:
            call(x, ctx)
        except A.Truncate:
            pass
        finally:
            self.on = False
        h, self.h = self.h, None
        assert h is not None and tuple(h.shape[1:]) == (ROWS, fam()["dim"]), None if h is None else tuple(h.shape)
        return h


# --------------------------------------------------------------------------------------------------- bank --
def teacher_entry(model, neg, emb, eps, rec, dev):
    h, where = M.teacher_tau_activation(fam(), model, eps, emb, neg, dev, rec["k"], rec["block"], rec["guidance"])
    assert where["k"] == rec["k"] and abs(where["sigma_out"] - rec["sigma_out"]) < 1e-9, (where, rec)
    assert tuple(h.shape) == (1, fam()["tokens"], fam()["dim"]), tuple(h.shape)
    return h[0, :ROWS].contiguous().cpu()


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
    print(f"[krea-bank] block {BLOCK}, forward k={rec['k']} (sigma {rec['sigma_in']:.5f} -> {rec['sigma_out']:.5f}; Krea lands "
          f"at {rec['student_sigma_after_step1']:.5f}), CFG {rec['guidance']}; shard {a.shard}/{a.num_shards}: {len(work)} -> {bdir}",
          flush=True)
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
        h = teacher_entry(model, neg, emb, eps, rec, dev)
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
    A.run_dirs(ST, fam(), BLOCK, tau(), parse_ids(a.prompt_ids), direction_dir(), a.device, tools_hash(), tag="krea-dirs")


# --------------------------------------------------------------------------------------------------- train --
def train_step(probe, call, params, opt, batch, ctx_of, dev, chunk=1):
    """One optimizer step over `batch` [(ci, [ni..])] of (eps, target) pairs -> (mean loss, |g|, n_bad, spread)."""
    opt.zero_grad(set_to_none=True)
    acc, n, hs, ts = 0.0, 0, [], []
    for ci, items in batch:
        for eps, tgt in items:
            h = probe.run(call, student_input(eps[None]).to(dev), ctx_of(ci)).float()
            t = tgt.to(dev).float()[None]
            loss = F.mse_loss(h, t)
            (data.REG_LOSS_WEIGHT * loss / data.SAMPLES_PER_STEP).backward()
            acc += loss.item()
            n += 1
            hs.append(h.detach()[0, ::16].clone()); ts.append(t[0, ::16])
    gnorm, n_bad = data.clip_and_step(params, opt)
    H, T = torch.stack(hs), torch.stack(ts)
    spread = float((H - H.mean(0, keepdim=True)).pow(2).mean().sqrt() / (T - T.mean(0, keepdim=True)).pow(2).mean().sqrt())
    return acc / n, gnorm, n_bad, spread


def cmd_train(a):
    f = fam()
    dev = a.device
    out = train_dir()
    adir = os.path.join(out, "adapters")
    resume = os.path.join(out, "resume.pt")
    os.makedirs(adir, exist_ok=True)
    if os.path.exists(adapter_path()):
        print(f"[krea-train] {adapter_path()} exists; nothing to do", flush=True)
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
    pipe, info = build_student(dev)
    tr = pipe.transformer
    tr.requires_grad_(False)
    tpl = capture_call(pipe, ctx_of(0), seeds.train_noise(0, 0, (1, *f["latent_shape"])), dev)
    for name in ("text_encoder", "vae"):                     # not used by the chunk-1 call (moved after the capture)
        getattr(pipe, name).to("cpu")
    torch.cuda.empty_cache()
    call = Caller(pipe, tpl, dev)
    probe = Probe(tr)
    with torch.no_grad():
        x0 = student_input(lat0[None]).to(dev)
        h_tr, h_full = probe.run(call, x0, ctx_of(0)), probe.run(call, x0, ctx_of(0), trunc=False)
        dtr = float((h_tr.float() - h_full.float()).abs().max())
        assert dtr == 0.0, f"truncated != full call ({dtr})"
        tgt0 = bank[(0, 0)][1].to(dev).float()
        mse0 = F.mse_loss(h_tr.float()[0], tgt0).item()
        rel0 = float((h_tr.float()[0] - tgt0).norm() / tgt0.norm())
    print(f"[krea-train] truncated == full at blocks[{BLOCK}]; pre-LoRA MSE {mse0:.4g} rel-L2 {rel0:.4g}; rms teacher "
          f"{tgt0.pow(2).mean().sqrt().item():.4g} student {h_tr.float().pow(2).mean().sqrt().item():.4g}", flush=True)
    torch.manual_seed(C.TRAIN_SEED)
    pairs, gated = attach_lora(tr)
    params = [p for w in pairs.values() for p in (w.lora_A, w.lora_B)]
    for p in params:
        p.requires_grad_(True)
    set_gate(gated, 1.0)
    with torch.no_grad():
        d0 = float((probe.run(call, x0, ctx_of(0)).float() - h_tr.float()).abs().max())
    assert d0 == 0.0, f"zero-init LoRA changed the output by {d0}"
    if a.ckpt == "on":
        enable_checkpointing(tr)
    opt = data.make_optimizer(params)
    start = 0
    if os.path.exists(resume):
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        assert set(ck["lora"]) == set(pairs)
        with torch.no_grad():
            for n_, w in pairs.items():
                w.lora_A.copy_(ck["lora"][n_]["A"]); w.lora_B.copy_(ck["lora"][n_]["B"])
        opt.load_state_dict(ck["opt"])
        start = int(ck["step"])
        if ck.get("ckpt"):
            enable_checkpointing(tr)
        print(f"[krea-train] resumed at step {start}", flush=True)
    plan = list(data.StepSampler(C.TRAIN_SEED, n_caps=PILOT_CAPS, n_noises=PILOT_NOISES).steps(STEPS))
    meta = dict(student=ST, family=f["name"], official="krea/krea-realtime-video @9a2ceea2 (modular pipeline)",
                site=f"transformer.blocks.{BLOCK}", gate="chunk 1, step 1 only (block_idx 0, first transformer call)",
                bank=bank_dir(), bank_manifest=man, tau=tu, lora_rank=data.LORA_RANK, lora_alpha=data.LORA_ALPHA,
                lora_blocks=f"0..{BLOCK}", lora_layout="self_attn q/k/v as 3 pairs on fused to_qkv slices; o; cross q/k/v/o; ffn.0/2",
                n_lora=len(pairs), lora_params=sum(p.numel() for p in params), steps=STEPS,
                samples_per_step=data.SAMPLES_PER_STEP, sampler=f"StepSampler({C.TRAIN_SEED}, n_caps={PILOT_CAPS}, n_noises={PILOT_NOISES})",
                chunk=1, residual_pre_lora=dict(mse=mse0, rel_l2=rel0), code_hash=M.code_hash(), tools_hash=tools_hash(),
                resumed_from_step=start)
    M.write_json(os.path.join(out, "config.json"), meta)
    print(f"[krea-train] LoRA r{data.LORA_RANK} on blocks 0..{BLOCK}: {len(pairs)} pairs, {sum(p.numel() for p in params) / 1e6:.1f}M"
          f" params; {STEPS} steps x {data.SAMPLES_PER_STEP} over {PILOT_CAPS}x{PILOT_NOISES}; ckpt {a.ckpt}", flush=True)

    def save(step):
        p = adapter_path(step)
        torch.save(dict(lora=A.lora_state(pairs), step=step, meta=meta), p + ".tmp")
        os.replace(p + ".tmp", p)
        torch.save(dict(step=step, lora=A.lora_state(pairs), opt=opt.state_dict(),
                        ckpt=checkpointing_on(tr)), resume + ".tmp")
        os.replace(resume + ".tmp", resume)
        print(f"[save] {p}", flush=True)

    t_start = time.time()
    for step, sb in enumerate(plan, 1):
        if step <= start:
            continue
        batch = [(ci, [bank[(ci, ni)] for ni in nis]) for ci, nis in data.group_by_caption(data.flatten(sb))]
        assert sum(len(x) for _, x in batch) == data.SAMPLES_PER_STEP
        t0 = time.time()
        try:
            loss, gnorm, n_bad, sp = train_step(probe, call, params, opt, batch, ctx_of, dev)
        except torch.cuda.OutOfMemoryError:
            if a.ckpt != "auto" or checkpointing_on(tr):
                raise
            print("[krea-train] CUDA OOM without checkpointing: enabling per-block activation checkpointing", flush=True)
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            enable_checkpointing(tr)
            loss, gnorm, n_bad, sp = train_step(probe, call, params, opt, batch, ctx_of, dev)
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
    print(f"[krea-best] {best} ({why}; gap {100 * rows[best]['gap']:.0f}%) -> {outp}", flush=True)
    for n_, x in rows.items():
        print(f"  {n_}: gap {100 * x['gap']:.0f}%  CLIP {x['clip']:.2f}  TCons {x['tcons']:.3f}  sat {x['sat_mean']:.3f} "
              f"sat>0.8 {100 * x['sat_hi']:.1f}%  {'eligible' if x['eligible'] else '-'}", flush=True)


# --------------------------------------------------------------------------------------------------- smoke --
def cmd_smoke_fwd(a):
    """Forward-only smoke (gates bank / dirs): tau; one bank entry (s, peak); student build + call capture;
    truncation == full call; zero-init LoRA == student; the render gate on a full official rollout."""
    f = fam()
    dev = a.device
    res = {}
    # (1) one bank entry: time + peak of the 14B teacher (tau - 1 CFG steps + truncated read)
    rec = recipe()
    print(f"[krea-smoke] tau: {json.dumps(tau())}", flush=True)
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
    _h = teacher_entry(model, neg, emb0, seeds.train_noise(0, 0, (1, *f["latent_shape"])), rec, dev)
    torch.cuda.synchronize()
    res["bank_entry_s"], res["bank_entry_peak_gib"] = time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"[krea-smoke] bank entry (k={rec['k']}): {res['bank_entry_s']:.1f} s, peak {res['bank_entry_peak_gib']:.1f} GiB", flush=True)
    del model, neg
    torch.cuda.empty_cache()
    # (2) the student: truncation, zero-init
    pipe, info = build_student(dev)
    tr = pipe.transformer
    tr.requires_grad_(False)
    ctx0 = emb0.to(dev, torch.bfloat16)
    tpl = capture_call(pipe, ctx0, seeds.train_noise(0, 0, (1, *f["latent_shape"])), dev)
    for name in ("text_encoder", "vae"):
        getattr(pipe, name).to("cpu")
    torch.cuda.empty_cache()
    print(f"[krea-smoke] student built + call captured; resident {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
    call, probe = Caller(pipe, tpl, dev), Probe(tr)
    eps = seeds.train_noise(0, 0, (1, *f["latent_shape"]))
    x0 = student_input(eps).to(dev)
    with torch.no_grad():
        h0, hf = probe.run(call, x0, ctx0), probe.run(call, x0, ctx0, trunc=False)
    assert float((h0.float() - hf.float()).abs().max()) == 0.0, "truncated != full"
    torch.manual_seed(0)
    pairs, gated = attach_lora(tr)
    set_gate(gated, 1.0)
    with torch.no_grad():
        assert float((probe.run(call, x0, ctx0).float() - h0.float()).abs().max()) == 0.0, "zero-init LoRA changed the output"
    # (3) the render gate on a full official rollout (random adapter + synthetic TF), gate on vs off
    from wan2x import krea_render
    adp = os.path.join(train_dir(), "smoke", "random_adapter.pth")
    os.makedirs(os.path.dirname(adp), exist_ok=True)
    with torch.no_grad():
        for w in pairs.values():
            w.lora_B.normal_(0, 1e-3)
    torch.save(dict(lora=A.lora_state(pairs), step=0, meta=dict(student=ST, lora_blocks=f"0..{BLOCK}", steps=0)), adp)
    del pipe, tr, pairs, gated, call, probe, tpl
    torch.cuda.empty_cache()
    pipe, info = build_student(dev, drop_unfused=False)        # exactly as krea_render renders
    import types
    args = types.SimpleNamespace(adapter=adp, ft_scale=1.0, tf_band=2.0)
    rdc = rd_setup(args, pipe, dev)
    calls = []
    pipe.transformer.register_forward_pre_hook(
        lambda _m, _a, kw: calls.append((rdc["block"], float(kw["t"].max()), tuple(kw["x"].shape))), with_kwargs=True)
    U = torch.randn(C.N_DIR, ROWS * f["dim"], generator=torch.Generator().manual_seed(0))
    rdc["U"], rdc["s"] = (U / U.norm(dim=1, keepdim=True)).to(dev, torch.bfloat16), torch.full((C.N_DIR,), 50.0, device=dev)
    emb = M.load_ctx(C.ctx_path(f["name"], i), texts[i]).to(dev, torch.bfloat16)
    init = seeds.wan_latent(seeds.prompt_seed(i, 0), f["frames"]).to(dev, torch.bfloat16)
    outs = {}
    for tag, (fs, band) in dict(on=(1.0, 2.0), off=(0.0, 0.0)).items():
        args.ft_scale = fs
        rdc["alpha"] = seeds.tf_alphas(i, 0, k=C.N_DIR, a=2.0).to(dev) * (band / 2.0)
        rdc["fired"] = 0
        calls.clear()
        with torch.no_grad():
            lats = krea_render.rollout(pipe, emb, init, torch.Generator(device=dev).manual_seed(seeds.prompt_seed(i, 0)), f, rdc)
        assert rdc["fired"] == 1, f"gate fired {rdc['fired']} times"
        outs[tag] = torch.cat([x.float() for x in lats], dim=2)
        t1 = [c for c in calls if c[0] == 0][1][1]
        print(f"[krea-smoke] rollout gate {tag}: {len(calls)} transformer calls; block-0 t: "
              f"{[c[1] for c in calls if c[0] == 0]}; gate fired once", flush=True)
    s1, steps = student_steps()
    assert abs(t1 - steps[1]) < 1e-2, (t1, steps)                # the pipeline's second timestep is the one we assume
    d_c1 = float((outs["on"][:, :, :3] - outs["off"][:, :, :3]).abs().mean())
    d_rest = float((outs["on"][:, :, 3:] - outs["off"][:, :, 3:]).abs().mean())
    assert d_c1 > 0, "the gated arm did not change chunk 1"
    res.update(gate_chunk1_absdiff=d_c1, gate_later_absdiff=d_rest, t1=t1, sigma1=s1)
    M.write_json(os.path.join(train_dir(), "smoke", "smoke_fwd.json"), res)
    print(f"[krea-smoke] gate on vs off |d| chunk 1 {d_c1:.4f}, later {d_rest:.4f}; {json.dumps(res)}; SMOKE-FWD OK", flush=True)



def cmd_smoke_train(a):
    """Train-step smoke (gates train): (1) plain vs side-effect-free checkpointed backward on --eq-samples samples at
    depth --eq-depth (a depth whose plain step fits 96 GB; the wrapper is per block, so the same code covers 0..37):
    loss and every LoRA gradient compared, max relative difference reported and asserted at bf16 tolerance;
    (2) one full 32-sample training step at block 37 with checkpointing: s/step and peak; (3) a 1-sample plain
    full-depth step: peak or OOM (for the record)."""
    f = fam()
    dev = a.device
    res = dict(eq_depth=a.eq_depth, eq_samples=a.eq_samples)
    caps = data.captions()
    from wan2x import bank as WB
    WB.ensure_train_contexts(f, dev, caps[:2])
    ctxs = [M.load_ctx(C.train_ctx_path(f["name"], ci), caps[ci]).to(dev, torch.bfloat16) for ci in range(2)]
    pipe, info = build_student(dev)
    tr = pipe.transformer
    tr.requires_grad_(False)
    tpl = capture_call(pipe, ctxs[0], seeds.train_noise(0, 0, (1, *f["latent_shape"])), dev)
    for name in ("text_encoder", "vae"):
        getattr(pipe, name).to("cpu")
    torch.cuda.empty_cache()
    res["resident_gib"] = torch.cuda.memory_allocated() / 2 ** 30
    call = Caller(pipe, tpl, dev)
    torch.manual_seed(0)
    pairs, gated = attach_lora(tr)
    with torch.no_grad():                                      # non-zero B so that every A gets a gradient too
        for w in pairs.values():
            w.lora_B.normal_(0, 1e-3)
    set_gate(gated, 1.0)
    params = [p for w in pairs.values() for p in (w.lora_A, w.lora_B)]
    for p in params:
        p.requires_grad_(True)
    xs = [student_input(seeds.train_noise(ci, ni, (1, *f["latent_shape"]))).to(dev)
          for ci, ni in [(0, 0), (1, 3), (0, 5), (1, 1)][:a.eq_samples]]
    cs = [ctxs[j % 2] for j in range(a.eq_samples)]
    # (1) plain vs checkpointed at depth eq_depth
    pd = Probe(tr, a.eq_depth)
    D_ = f["dim"]

    def run(mode):
        set_checkpointing(tr, mode == "ckpt")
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
            assert h is not None and tuple(h.shape[1:]) == (ROWS, D_), None if h is None else tuple(h.shape)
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
    dl = max(abs(x - y) / max(abs(x), 1e-30) for x, y in zip(lp, lc))
    res["equivalence"] = dict(losses_plain=lp, losses_ckpt=lc, loss_max_rel=dl, grad_global_rel=num / den,
                              grad_max_rel_per_tensor=per, n_grad_tensors=len(gp), peak_plain_gib=peak_p,
                              peak_ckpt_gib=peak_c)
    print(f"[krea-smoke-train] plain vs checkpointed, depth {a.eq_depth}, {a.eq_samples} samples: {res['equivalence']}", flush=True)
    assert dl < 1e-3 and num / den < 1e-2 and per < 5e-2, res["equivalence"]
    pd.handle.remove()
    del gp, gc
    # (2) one full training step at block 37 with checkpointing (targets: 0.5 x the student's own block-37 output)
    probe = Probe(tr)
    set_checkpointing(tr, True)
    with torch.no_grad():
        set_gate(gated, 0.0)
        tgt = (probe.run(call, xs[0], cs[0]).float() * 0.5)[0].to(torch.bfloat16).cpu()
        set_gate(gated, 1.0)
    eps0 = seeds.train_noise(0, 0, (1, *f["latent_shape"]))[0, :, :3]
    batch = [(0, [(eps0, tgt)] * 8)] * 4
    opt = data.make_optimizer(params)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(); t0 = time.time()
    loss, g, nb, sp = train_step(probe, call, params, opt, batch, lambda ci: cs[0], dev)
    torch.cuda.synchronize()
    res["train_ckpt"] = dict(s_per_step=time.time() - t0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, loss=loss,
                             gnorm=g, n_bad=nb, samples=data.SAMPLES_PER_STEP)
    print(f"[krea-smoke-train] full step (ckpt, 32 samples, blocks 0..{BLOCK}): {res['train_ckpt']}", flush=True)
    assert nb == 0 and np.isfinite(g) and g > 0, res["train_ckpt"]
    # (3) for the record: one plain full-depth sample
    set_checkpointing(tr, False)
    opt.zero_grad(set_to_none=True)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        h = probe.run(call, xs[0], cs[0]).float()
        F.mse_loss(h, tgt.to(dev).float()[None]).backward()
        res["plain_full_1sample_peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    except torch.cuda.OutOfMemoryError as e:
        res["plain_full_1sample_peak_gib"] = "OOM: " + str(e).splitlines()[0][:120]
    print(f"[krea-smoke-train] plain full-depth 1 sample: {res['plain_full_1sample_peak_gib']}", flush=True)
    M.write_json(os.path.join(train_dir(), "smoke", "smoke_train.json"), res)
    print(f"[krea-smoke-train] {json.dumps(res)}; SMOKE-TRAIN OK", flush=True)


# ------------------------------------------------------------------------------------------- the render gate --
def rd_setup(args, pipe, dev, dirs=None):
    """Krea ReDiverse arm for krea_render: the gate opens on the first transformer call of block_idx 0 at t = 1000
    (rdc["block"] is set by the render loop before each pipeline call) and closes after it; FT = gated LoRA on
    blocks 0..37 at args.ft_scale, TF = alpha . s . U added to blocks[37]'s output (chunk-1 rows).
    args.adapter: training .pth or release .safetensors (or None). rdc["enabled"] = False finds the site but applies
    nothing (the student alone, e.g. --compare)."""
    tr = pipe.transformer
    t_first = student_steps()[1][0]
    rdc = dict(band=args.tf_band, dirs=(dirs or direction_dir()) if args.tf_band is not None else None, D=D, U=None,
               s=None, alpha=None, fired=0, on=False, block=None, gated=None, enabled=True)
    ad_meta = None
    if args.adapter:
        pairs, gated = attach_lora(tr)
        ad_meta = A.load_any_lora(pairs, args.adapter)
        assert ad_meta.get("student") == ST and ad_meta.get("lora_blocks") == f"0..{BLOCK}", ad_meta.get("student")
        rdc["gated"] = gated

    def pre(_m, _a, kw):
        t = kw.get("t")
        first = rdc["block"] == 0 and t is not None and float(t.max()) == t_first and float(t.min()) == t_first
        rdc["on"] = bool(first and rdc["fired"] == 0)
        if rdc["on"]:
            rdc["fired"] += 1
            assert tuple(kw["x"].shape[2:]) == (3, 60, 104), tuple(kw["x"].shape)
            if not rdc["enabled"]:
                rdc["on"] = False
            elif rdc["gated"] is not None:
                set_gate(rdc["gated"], args.ft_scale)

    def post(_m, _i, _o):
        if rdc["on"] and rdc["gated"] is not None:
            set_gate(rdc["gated"], 0.0)
        rdc["on"] = False
    tr.register_forward_pre_hook(pre, with_kwargs=True)
    tr.register_forward_hook(post)
    if args.tf_band is not None:
        def tf_hook(_m, _i, out):
            if not rdc["on"]:
                return None
            h = out[0] if isinstance(out, tuple) else out
            assert tuple(h.shape[1:]) == (ROWS, fam()["dim"]), tuple(h.shape)
            h = h + D.tf_offset(rdc["alpha"], rdc["s"], rdc["U"]).reshape(h.shape).to(h.dtype)
            return (h, *out[1:]) if isinstance(out, tuple) else h
        tr.blocks[BLOCK].register_forward_hook(tf_hook)
    rdc["meta"] = dict(student=ST, block=BLOCK, gate=f"chunk 1, step 1 (block_idx 0, first transformer call, t {t_first})",
                       adapter=args.adapter, ft_scale=args.ft_scale if args.adapter else None,
                       adapter_step=None if ad_meta is None else ad_meta.get("steps"), tf_band=args.tf_band,
                       tf_dirs=rdc["dirs"], tf_alpha_seed="rediverse.seeds.tf_alphas(prompt_idx, clip)", tools_hash=tools_hash())
    print(f"[krea] ReDiverse {rdc['meta']}", flush=True)
    return rdc


def main():
    ap = argparse.ArgumentParser(description="ReDiverse recipe of Krea realtime 14B (chunk 1, step 1)")
    ap.add_argument("what", choices=["bank", "dirs", "train", "best", "smoke-fwd", "smoke-train"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--prompt-ids", default=",".join(map(str, C.DEV_PROMPTS)))
    ap.add_argument("--ckpt", default="on", choices=["auto", "on", "off"],
                    help="per-block activation checkpointing (on: the plain 14B step does not fit 96 GB)")
    ap.add_argument("--eq-depth", type=int, default=15, help="smoke-train: depth of the plain vs checkpointed check")
    ap.add_argument("--eq-samples", type=int, default=2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    {"bank": cmd_bank, "dirs": cmd_dirs, "train": cmd_train, "best": cmd_best, "smoke-fwd": cmd_smoke_fwd,
     "smoke-train": cmd_smoke_train}[a.what](a)


if __name__ == "__main__":
    main()
