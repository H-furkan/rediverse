#!/usr/bin/env python
"""ReDiverse for the autoregressive (chunk-causal) Wan2.1 Self-Forcing-1.3B student: chunk 1, step 1 only.

Also the helpers shared with the 14B AR students (wan2x.ar_rd_krea, wan2x.ar_rd_cv14): GatedLoRA and its loaders,
the release adapter layout, teacher direction estimation.

Site (= the chunk-1 step-1 probe): the student's first generator call -- chunk 1 = latent frames 0..2
(3 x 1560 = 4,680 tokens), first timestep, empty KV cache. FT and TF act on that call only; chunk 1's later steps, its
t = 0 KV-cache pass and every later chunk run the unchanged student.

  bank   FT target bank, pilot 50 captions x 8 noises (captions 0..49 of prompts/train_captions.txt, noises 0..7):
         eps = rediverse.seeds.train_noise(ci, ni) [1, 16, 21, 60, 104] (CPU float32); the bidirectional teacher (bf16,
         repo UniPC 50, shift 3) is rolled tau - 1 CFG-5 steps (English negative prompt) on the full 21 frames, then
         forward tau is read on the conditional branch, truncated after block l (M.teacher_tau_activation); the entry
         keeps the rows of latent frames 0..2: h [4680, 1536] bf16, plus eps frames 0..2 [16, 3, 60, 104] fp32.
  dirs   TF directions: per VBench prompt N = 25 conditional-only teacher rollouts from
         wan_direction_seed(i, j), j = 100..124, to forward tau, block l, rows of frames 0..2; top K = 8 PCA.
  train  LoRA r32 / alpha 32 (float32) on blocks 0..l of the official causal generator, native module names
         self_attn.{q,k,v,o}, cross_attn.{q,k,v,o}, ffn.0, ffn.2; loss = MSE(student chunk-1 step-1 block-l output,
         bank h); student input = bf16(eps frames 0..2) at the first timestep, the official generator call with fresh
         KV / cross-attention caches, truncated after block l. 200 steps x 4 captions x 8 noises over the 400 pilot
         pairs (rediverse.data.StepSampler(0, n_caps=50, n_noises=8)), AdamW 1e-4, wd 0.01, clip 10 (rediverse.data).
  best   default page arm from the preview sweep + colour stats (rule in pick_best); writes
         <REDIVERSE_OUT>/results/best_<st>.json.
  smoke  GPU smoke of the student side before a chain (cmd_smoke).

tau = the teacher forward whose sigma_out is nearest the student's sigma after its step 1, from the official
FlowMatchScheduler(shift, sigma_min 0, extra_one_step).set_timesteps(1000) + the step list (asserted against the built
pipeline in train), unique nearest asserted; Self-Forcing: tau = 8 (sigma 0.94859 -> 0.94037; the student lands at
0.9375).

Release adapter layout (wan2x/hub): one safetensors file, float32, keys "<module>.lora_A.weight" [r, in] and
"<module>.lora_B.weight" [out, r] for every module of lora_targets(l), bit-equal to the training checkpoint's
lora[<module>]["A"] / ["B"]; load_release_lora reads it into the attached GatedLoRA modules.

  python -m wan2x.ar_rd bank  --student self-forcing --shard 0 --num-shards 2
  python -m wan2x.ar_rd dirs  --student self-forcing --prompt-ids 10,30,60,120,160,180,0,20,80,150,170,240
  python -m wan2x.ar_rd train --student self-forcing
  python -m wan2x.ar_rd best  --student self-forcing
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from wan2x import config as C
from wan2x import model as M

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = 3 * 1560
AR = {
    # l from the chunk-1 step-1 probe (sharpest sustained concentration step 26 -> 27, as DMAD-1.3B); tau asserted
    "self-forcing": dict(family="wan2.1-1.3b", block=27, shift=5.0, steps=[1000, 750, 500, 250], warp=True, tau=8),
}
PILOT_CAPS, PILOT_NOISES = 50, 8
STEPS = data.STEPS
SAVE_EVERY = 25
ARMS = {  # set suffix -> (ft scale or None, tf band or None)
    "ft_b{L}_s200": (1.0, None), "ft_b{L}_s200_Bx0.5": (0.5, None), "tf2_b{L}": (None, 2.0), "tf4_b{L}": (None, 4.0),
    "rd2_b{L}_s200": (1.0, 2.0), "rd4_b{L}_s200": (1.0, 4.0), "rd2_b{L}_s200_Bx0.5": (0.5, 2.0),
    "rd4_b{L}_s200_Bx0.5": (0.5, 4.0),
}


def tools_hash() -> str:
    """Hash of the AR release modules on the Self-Forcing render path (stored in metadata)."""
    h = hashlib.sha256()
    for f in ("ar_rd.py", "ar_render.py", "sdpa_patch.py"):
        h.update(f.encode()); h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


def fam_of(st: str) -> dict:
    return C.family(AR[st]["family"])


def bank_dir(st: str) -> str:
    return C.data_dir(AR[st]["family"], "targets", f"{st}_c1_b{AR[st]['block']}_p{PILOT_CAPS}x{PILOT_NOISES}")


def direction_dir(st: str) -> str:
    return C.data_dir(AR[st]["family"], "directions", f"{st}_c1_b{AR[st]['block']}")


def train_dir(st: str) -> str:
    return C.output_dir(AR[st]["family"], "train", f"{st}_c1_b{AR[st]['block']}")


def adapter_path(st: str, step: int = STEPS) -> str:
    return os.path.join(train_dir(st), "adapters", f"rediverse_ft_{step:07d}.pth")


def results_path(st: str) -> str:
    return os.path.join(data.output_root(), "results", f"best_{st}.json")


def arm_sets(st: str) -> dict:
    L = AR[st]["block"]
    return {f"{st}_{k.format(L=L)}": v for k, v in ARMS.items()}


def student_steps(st: str):
    """(sigma after step 1, step list as the official pipeline holds it) from the official FlowMatchScheduler."""
    s = AR[st]
    base = np.linspace(1.0, 0.0, 1001, dtype=np.float32)[:-1].astype(np.float64)
    sig = s["shift"] * base / (1 + (s["shift"] - 1) * base)
    ts = sig * 1000.0
    steps = [float(x) for x in s["steps"]]
    if s["warp"]:
        tz = np.concatenate([ts, [0.0]])
        steps = [float(tz[1000 - int(x)]) for x in s["steps"]]
    return float(sig[int(np.argmin(np.abs(ts - steps[1])))]), steps


def nearest_forward(fam: dict, s1: float, steps, expected_k: int = None) -> dict:
    """tau: the teacher forward (repo UniPC) whose sigma_out is nearest s1, unique; `expected_k` asserted."""
    ranked = sorted(M.teacher_forwards(fam), key=lambda r: abs(r["sigma_out"] - s1))
    assert abs(ranked[0]["sigma_out"] - s1) < abs(ranked[1]["sigma_out"] - s1), f"no unique nearest forward: {ranked[:2]}"
    out = dict(ranked[0], student_sigma_after_step1=s1, err=abs(ranked[0]["sigma_out"] - s1),
               runner_up=dict(k=ranked[1]["k"], err=abs(ranked[1]["sigma_out"] - s1)), student_steps=steps)
    assert expected_k is None or out["k"] == expected_k, f"tau = {out['k']}, the released recipe uses {expected_k}"
    return out


def tau(st: str) -> dict:
    s1, steps = student_steps(st)
    return nearest_forward(fam_of(st), s1, steps, AR[st].get("tau"))


def recipe(st: str) -> dict:
    fam, tu = fam_of(st), tau(st)
    return dict(format="wan2x-ar-c1-bank-v1", student=st, family=fam["name"], teacher_repo=fam["teacher_repo"],
                teacher_rev=fam["teacher_rev"], block=AR[st]["block"], k=tu["k"], t=tu["t"], sigma_in=tu["sigma_in"],
                sigma_out=tu["sigma_out"], student_sigma_after_step1=tu["student_sigma_after_step1"],
                guidance=fam["teacher_guidance"], rows=f"latent frames 0..2 ({ROWS} tokens)", dim=fam["dim"],
                negative_prompt_sha=hashlib.sha256(fam["neg"].encode()).hexdigest()[:16],
                n_captions=PILOT_CAPS, noises_per_caption=PILOT_NOISES,
                seed_rule="rediverse.seeds.train_noise(ci, ni): 1000000 + (10000 + ci) * 100003 + ni, CPU float32")


def entry_path(bdir: str, ci: int, ni: int) -> str:
    return os.path.join(bdir, f"p{data.ctx_index(ci)}_i{ni:03d}.safetensors")


# ------------------------------------------------------------------------------------------------ LoRA (gated) --
class GatedLoRA(nn.Module):
    """y = base(x) + gate * (alpha / r) * B A x, LoRA in float32 (PEFT init: A kaiming-uniform(a = sqrt 5), B = 0).
    gate = 0 is the unchanged base layer; gate is the FT scale (1, or 0.5 for the B x 0.5 arms) while active.
    `device` places the LoRA parameters (default: the base weight's device; CPU for layout checks on a meta model)."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, device=None):
        super().__init__()
        self.base = base
        dev = base.weight.device if device is None else device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = alpha / r
        self.gate = 0.0

    def forward(self, x):
        y = self.base(x)
        if self.gate == 0.0:
            return y
        d = F.linear(F.linear(x.to(torch.float32), self.lora_A), self.lora_B)
        return (y.to(torch.float32) + (self.gate * self.scaling) * d).to(y.dtype)


def lora_targets(block: int) -> list[str]:
    return [f"blocks.{i}.{a}.{p}" for i in range(block + 1) for a in ("self_attn", "cross_attn") for p in "qkvo"] + \
           [f"blocks.{i}.ffn.{j}" for i in range(block + 1) for j in (0, 2)]


def attach_lora(model: nn.Module, block: int, device=None) -> dict:
    mods = dict(model.named_modules())
    out = {}
    for name in lora_targets(block):
        base = mods[name]
        assert type(base) is nn.Linear, f"LoRA target {name} is {type(base).__name__}, not nn.Linear"
        parent, attr = name.rsplit(".", 1)
        w = GatedLoRA(base, data.LORA_RANK, data.LORA_ALPHA, device=device)
        setattr(mods[parent], attr, w)
        out[name] = w
    return out


def set_gate(loras: dict, g: float):
    for w in loras.values():
        w.gate = float(g)


def lora_state(loras: dict) -> dict:
    return {n: dict(A=w.lora_A.detach().float().cpu(), B=w.lora_B.detach().float().cpu()) for n, w in loras.items()}


def load_lora(loras: dict, path: str) -> dict:
    """A training checkpoint (.pth: {"lora": {name: {"A", "B"}}, "step", "meta"}) into the attached LoRA modules."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert set(ck["lora"]) == set(loras), f"{path}: LoRA keys differ ({len(ck['lora'])} vs {len(loras)})"
    with torch.no_grad():
        for n, w in loras.items():
            w.lora_A.copy_(ck["lora"][n]["A"]); w.lora_B.copy_(ck["lora"][n]["B"])
    nz = sum(int(w.lora_B.abs().sum() > 0) for w in loras.values())
    assert nz == len(loras), f"{path}: only {nz}/{len(loras)} lora_B are non-zero"
    return ck.get("meta", {})


# --------------------------------------------------------------------------------------- release adapter file --
def release_key(name: str, which: str) -> str:
    """Release safetensors key of LoRA module `name`: <name>.lora_A.weight / <name>.lora_B.weight."""
    return f"{name}.lora_{which}.weight"


def release_tensors_from_pth(path: str) -> dict:
    """{release key: tensor} of a training checkpoint, the exact tensors (lora[<module>]["A"] / ["B"])."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    return {release_key(n, w): ck["lora"][n][w] for n in ck["lora"] for w in ("A", "B")}


def read_release_file(path: str):
    """(tensors {key: tensor} on CPU as stored, string metadata) of a release adapter file."""
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        sd = {k: f.get_tensor(k) for k in f.keys()}
    return sd, meta


def load_release_lora(pairs: dict, path: str, sd=None, meta=None) -> dict:
    """A release adapter file into the attached LoRA modules {name: module with lora_A / lora_B} (GatedLoRA, or the
    q / k / v pairs of a fused projection). Every key is consumed, dtypes and shapes must match exactly (float32
    copies, bit-exact), every lora_B must be non-zero. Returns the file's metadata."""
    if sd is None:
        sd, meta = read_release_file(path)
    want = {release_key(n, w) for n in pairs for w in ("A", "B")}
    assert set(sd) == want, (f"{path}: adapter keys differ from the LoRA layout: {len(set(sd) - want)} unexpected "
                             f"(e.g. {sorted(set(sd) - want)[:3]}), {len(want - set(sd))} missing (e.g. {sorted(want - set(sd))[:3]})")
    with torch.no_grad():
        for n, m in pairs.items():
            for w, p in (("A", m.lora_A), ("B", m.lora_B)):
                t = sd[release_key(n, w)]
                assert t.dtype == p.dtype and tuple(t.shape) == tuple(p.shape), (n, w, t.dtype, tuple(t.shape), tuple(p.shape))
                p.copy_(t)
    nz = sum(int(m.lora_B.abs().sum() > 0) for m in pairs.values())
    assert nz == len(pairs), f"{path}: only {nz}/{len(pairs)} lora_B are non-zero"
    return dict(meta or {})


def load_any_lora(pairs: dict, path: str) -> dict:
    """Training checkpoint (.pth) or release file (.safetensors) -> {"student", "lora_blocks", "steps", ...}."""
    if path.endswith(".safetensors"):
        meta = load_release_lora(pairs, path)
        tm = json.loads(meta["training_meta"]) if "training_meta" in meta else {}
        return dict(tm, steps=tm.get("steps", meta.get("step")), release=meta.get("rediverse_release"),
                    baked_lora_B_scale=float(meta.get("rediverse_baked_lora_B_scale", 1.0)))
    return load_lora(pairs, path)


# ----------------------------------------------------------------------------------------------- the student --
class Truncate(Exception):
    pass


def build_student(st: str, dev, code: str = None):
    """Official pipeline (ar_render.build) + SDPA patch, generator on `dev`; schedule asserted against student_steps."""
    from wan2x import ar_render, sdpa_patch
    spec = ar_render.STUDENTS[st]
    pipe, info = ar_render.build(spec, dev, code)
    sw = sdpa_patch.patch()
    if not sw:  # a second build in the same process (smoke): the first build already patched these modules
        sw = [n for n, m in list(sys.modules.items()) if m is not None and hasattr(m, "FLASH_ATTN_2_AVAILABLE")
              and getattr(m, "flash_attention", None) is sdpa_patch.sdpa_flash_attention]
    assert sw, "no attention module patched"
    pipe.generator.to(dev)
    s1, steps = student_steps(st)
    got = [float(x) for x in pipe.denoising_step_list]
    assert len(got) == len(steps) and all(abs(x - y) < 1e-2 for x, y in zip(got, steps)), (got, steps)
    sch = pipe.scheduler
    i1 = int(torch.argmin((sch.timesteps.float().cpu() - got[1]).abs()))
    assert abs(float(sch.sigmas[i1]) - s1) < 1e-5, (float(sch.sigmas[i1]), s1)
    assert pipe.num_frame_per_block == 3 and not getattr(pipe, "independent_first_frame", False)
    return pipe, spec, info


def chunk1_call(pipe, spec, x, emb, dev):
    """The official first generator call: chunk 1 (x [B, 3, 16, 60, 104] bf16) at denoising_step_list[0], fresh caches."""
    b = x.shape[0]
    pipe._initialize_kv_cache(batch_size=b, dtype=torch.bfloat16, device=dev)
    pipe._initialize_crossattn_cache(batch_size=b, dtype=torch.bfloat16, device=dev)
    extra = {} if spec["kind"] == "self_forcing" else {"current_end": ROWS}
    ts = torch.ones([b, 3], device=dev, dtype=torch.int64) * pipe.denoising_step_list[0].to(dev)
    return pipe.generator(noisy_image_or_video=x, conditional_dict={"prompt_embeds": emb.expand(b, -1, -1)}, timestep=ts,
                          kv_cache=pipe.kv_cache1, crossattn_cache=pipe.crossattn_cache, current_start=0, **extra)


def student_input(eps):
    """eps [B, 16, 21, 60, 104] (or frames 0..2 already) fp32 -> chunk-1 generator input [B, 3, 16, 60, 104] bf16."""
    return eps[:, :, :3].permute(0, 2, 1, 3, 4).contiguous().to(torch.bfloat16)


# ---------------------------------------------------------------------------------------------------- bank --
def cmd_bank(a):
    from safetensors.torch import save_file
    from wan2x import bank as WB
    st, fam = a.student, fam_of(a.student)
    rec = recipe(st)
    assert rec["guidance"] == C.TEACHER_TARGET_GUIDANCE, rec["guidance"]
    bdir = bank_dir(st)
    os.makedirs(bdir, exist_ok=True)
    man = os.path.join(bdir, "manifest.json")
    if os.path.exists(man):
        old = json.load(open(man))
        bad = {k: (old.get(k), v) for k, v in rec.items() if old.get(k) != v}
        assert not bad, f"bank {bdir} recipe mismatch: {bad}"
    else:
        M.write_json(man, dict(rec, code_hash=M.code_hash(), tools_hash=tools_hash()))
    work = [(ci, ni) for ci in range(PILOT_CAPS) for ni in range(PILOT_NOISES)]
    work = [w for j, w in enumerate(work) if j % a.num_shards == a.shard and not os.path.exists(entry_path(bdir, *w))]
    print(f"[ar-bank] {st}: block {rec['block']}, forward k={rec['k']} (sigma {rec['sigma_in']:.5f} -> {rec['sigma_out']:.5f};"
          f" student lands at {rec['student_sigma_after_step1']:.5f}), CFG {rec['guidance']}; shard {a.shard}/{a.num_shards}:"
          f" {len(work)} entries -> {bdir}", flush=True)
    if not work:
        return
    dev = a.device
    caps = data.captions()
    WB.ensure_train_contexts(fam, dev, caps)
    model = M.load_teacher(fam, dev)
    neg = M.load_ctx(C.neg_ctx_path(fam["name"]), fam["neg"]).to(dev)
    meta = {k: str(v) for k, v in rec.items()}
    meta.update(code_hash=M.code_hash(), tools_hash=tools_hash())
    t0 = time.time()
    for n, (ci, ni) in enumerate(work, 1):
        emb = M.load_ctx(C.train_ctx_path(fam["name"], ci), caps[ci]).to(dev)
        eps = seeds.train_noise(ci, ni, (1, *fam["latent_shape"]))
        h, where = M.teacher_tau_activation(fam, model, eps, emb, neg, dev, rec["k"], rec["block"], rec["guidance"])
        assert where["k"] == rec["k"] and abs(where["sigma_out"] - rec["sigma_out"]) < 1e-9, (where, rec)
        assert tuple(h.shape) == (1, fam["tokens"], fam["dim"]), tuple(h.shape)
        p = entry_path(bdir, ci, ni)
        tmp = p + f".tmp{os.getpid()}"
        save_file(dict(h=h[0, :ROWS].contiguous().cpu(), latent=eps[0, :, :3].contiguous()), tmp,
                  metadata=dict(meta, ci=str(ci), ni=str(ni), seed=str(seeds.train_noise_seed(ci, ni))))
        os.replace(tmp, p)
        if n % 10 == 0 or n == len(work):
            el = time.time() - t0
            print(f"  [{n}/{len(work)}] {el / n:.1f} s/entry  eta {(len(work) - n) * el / n / 3600:.2f} h", flush=True)


def read_bank_dir(bdir: str, rec: dict):
    """(manifest, {(ci, ni): (eps frames 0..2, h)}) of a bank; its recipe keys asserted against `rec`."""
    from safetensors import safe_open
    man = json.load(open(os.path.join(bdir, "manifest.json")))
    bad = {k: (man.get(k), v) for k, v in rec.items() if man.get(k) != v}
    assert not bad, f"bank {bdir} recipe mismatch: {bad}"
    out = {}
    for ci in range(PILOT_CAPS):
        for ni in range(PILOT_NOISES):
            p = entry_path(bdir, ci, ni)
            with safe_open(p, "pt") as f:
                md = f.metadata()
                for key in ("k", "block", "guidance", "teacher_rev", "student", "sigma_out"):
                    assert md[key] == str(man[key]), f"{p}: {key}={md[key]} != manifest {man[key]}"
                assert md["ci"] == str(ci) and md["ni"] == str(ni), p
                out[(ci, ni)] = (f.get_tensor("latent"), f.get_tensor("h"))
    return man, out


def read_bank(st: str):
    return read_bank_dir(bank_dir(st), recipe(st))


# ---------------------------------------------------------------------------------------------- directions --
def estimate_directions(fam: dict, model, emb, prompt_idx: int, k: int, block: int, dev):
    """ReDiverse-TF directions of one prompt: N = 25 conditional-only teacher rollouts from
    cpu_randn(wan_direction_seed(prompt_idx, j)), j = 100..124, to forward k, blocks[block] output rows of latent
    frames 0..2 (bf16, flattened), top C.N_DIR PCA (rediverse.directions.directions_from_samples).
    emb: the prompt's UMT5 context [1, 512, 4096] bf16. -> (U, s, eigvals, where, sample indices)."""
    js = seeds.direction_sample_indices(C.N_DIRECTION_SAMPLES)
    X = torch.empty(len(js), ROWS * fam["dim"], dtype=torch.bfloat16)
    where = None
    for r, j in enumerate(js):
        eps = seeds.cpu_randn(seeds.wan_direction_seed(prompt_idx, j), (1, *fam["latent_shape"]))
        h, where = M.teacher_tau_activation(fam, model, eps, emb, None, dev, k, block, guidance=None)
        X[r] = h[0, :ROWS].reshape(-1).cpu()
    U, s, ev = D.directions_from_samples(X, C.N_DIR)
    del X
    return U, s, ev, where, js


def save_direction_file(path: str, U, s, ev, where: dict, js, *, prompt_idx: int, prompt: str, k: int, block: int,
                        student: str, fam: dict, tools_hash_: str):
    """The direction file layout of every AR cache (rediverse.directions.save_directions + the estimation record)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    return D.save_directions(path, U, s, ev, prompt_idx=prompt_idx, prompt=prompt, k=k, block=block,
                             sigma_in=where["sigma_in"], sigma_out=where["sigma_out"], guidance="none (conditional only)",
                             n=len(js), sample_indices=js, seed_rule="1000000 + i*100003 + j", shape=[ROWS, fam["dim"]],
                             rows=f"latent frames 0..2 ({ROWS} tokens)", student=student, family=fam["name"],
                             teacher_rev=fam["teacher_rev"], code_hash=M.code_hash(), tools_hash=tools_hash_)


def run_dirs(st: str, fam: dict, block: int, tu: dict, ids, out: str, dev, tools_hash_: str, tag: str = "ar-dirs"):
    """Directions of VBench prompts `ids` into `out`/v{i:03d}.pt (cached contexts under REDIVERSE_DATA)."""
    texts = read_prompts(VBENCH_300)
    os.makedirs(out, exist_ok=True)
    todo = [i for i in ids if not D.matches(D.direction_file(out, i, "v"), texts[i], i)]
    print(f"[{tag}] {st}: block {block}, forward k={tu['k']} (sigma {tu['sigma_in']:.5f} -> {tu['sigma_out']:.5f}), "
          f"conditional only, N={C.N_DIRECTION_SAMPLES}, rows 0..{ROWS - 1}; {len(todo)} prompts -> {out}", flush=True)
    if not todo:
        return
    M.ensure_contexts(fam, todo, dev, texts)
    model = M.load_teacher(fam, dev)
    for i in todo:
        t0 = time.time()
        emb = M.load_ctx(C.ctx_path(fam["name"], i), texts[i]).to(dev)
        U, s, ev, where, js = estimate_directions(fam, model, emb, i, tu["k"], block, dev)
        save_direction_file(D.direction_file(out, i, "v"), U, s, ev, where, js, prompt_idx=i, prompt=texts[i], k=tu["k"],
                            block=block, student=st, fam=fam, tools_hash_=tools_hash_)
        print(f"  v{i:03d}: s = {[round(float(x), 4) for x in s]}  pc1 {float(ev[0] / ev.sum()):.3f}  "
              f"{time.time() - t0:.0f} s", flush=True)


def cmd_dirs(a):
    st, fam = a.student, fam_of(a.student)
    run_dirs(st, fam, AR[st]["block"], tau(st), parse_ids(a.prompt_ids), direction_dir(st), a.device, tools_hash())


# --------------------------------------------------------------------------------------------------- train --
def cmd_train(a):
    st, fam = a.student, fam_of(a.student)
    block = AR[st]["block"]
    dev = a.device
    out = train_dir(st)
    adir = os.path.join(out, "adapters")
    resume = os.path.join(out, "resume.pt")
    os.makedirs(adir, exist_ok=True)
    if os.path.exists(adapter_path(st)):
        print(f"[ar-train] {adapter_path(st)} exists; nothing to do", flush=True)
        return
    man, bank = read_bank(st)
    tu = tau(st)
    assert man["k"] == tu["k"] and man["block"] == block, (man["k"], tu["k"], man["block"])
    caps = data.captions()
    lat0 = bank[(0, 0)][0]
    assert torch.equal(lat0, seeds.train_noise(0, 0, (1, *fam["latent_shape"]))[0, :, :3]), "bank latent != seed rule"
    pipe, spec, info = build_student(st, dev, a.code)
    gen = pipe.generator
    gen.requires_grad_(False)
    blocks = gen.model.blocks
    cap = dict(on=False, h=None, trunc=True)

    def hook(_m, _i, o):
        if cap["on"]:
            cap["h"] = o[0] if isinstance(o, tuple) else o
            if cap["trunc"]:
                raise Truncate
    blocks[block].register_forward_hook(hook)

    def activation(eps, emb, trunc=True):
        cap.update(on=True, h=None, trunc=trunc)
        try:
            chunk1_call(pipe, spec, student_input(eps).to(dev), emb, dev)
        except Truncate:
            pass
        finally:
            cap["on"] = False
        h = cap.pop("h")
        cap["h"] = None
        assert h is not None and tuple(h.shape[1:]) == (ROWS, fam["dim"]), None if h is None else tuple(h.shape)
        return h

    ctxs = {}

    def ctx(ci):
        if ci not in ctxs:
            ctxs[ci] = M.load_ctx(C.train_ctx_path(fam["name"], ci), caps[ci]).to(dev, torch.bfloat16)
        return ctxs[ci]

    # truncation check and pre-LoRA residual on (0, 0)
    with torch.no_grad():
        e0 = lat0[None].to(dev)
        h_tr = activation(e0, ctx(0), trunc=True)
        h_full = activation(e0, ctx(0), trunc=False)
        dtr = float((h_tr.float() - h_full.float()).abs().max())
        assert dtr == 0.0, f"truncated block-{block} output differs from the full call by {dtr}"
        tgt0 = bank[(0, 0)][1].to(dev).float()
        mse0 = F.mse_loss(h_tr.float()[0], tgt0).item()
        rel0 = float((h_tr.float()[0] - tgt0).norm() / tgt0.norm())
    print(f"[ar-train] {st}: truncated == full call at blocks[{block}] (max|diff| {dtr}); pre-LoRA residual MSE {mse0:.4g} "
          f"rel-L2 {rel0:.4g}; rms teacher {tgt0.pow(2).mean().sqrt().item():.4g} student "
          f"{h_tr.float().pow(2).mean().sqrt().item():.4g}", flush=True)
    torch.manual_seed(C.TRAIN_SEED)
    loras = attach_lora(gen.model, block)
    params = [p for w in loras.values() for p in (w.lora_A, w.lora_B)]
    for p in params:
        p.requires_grad_(True)
    set_gate(loras, 1.0)
    with torch.no_grad():                                   # B = 0: the LoRA-attached model is still the student
        d0 = float((activation(e0, ctx(0)).float() - h_tr.float()).abs().max())
    assert d0 == 0.0, f"zero-init LoRA changed the output by {d0}"
    opt = data.make_optimizer(params)
    start = 0
    if os.path.exists(resume):
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        assert set(ck["lora"]) == set(loras)
        with torch.no_grad():
            for n, w in loras.items():
                w.lora_A.copy_(ck["lora"][n]["A"]); w.lora_B.copy_(ck["lora"][n]["B"])
        opt.load_state_dict(ck["opt"])
        start = int(ck["step"])
        print(f"[ar-train] resumed at step {start}", flush=True)
    plan = list(data.StepSampler(C.TRAIN_SEED, n_caps=PILOT_CAPS, n_noises=PILOT_NOISES).steps(STEPS))
    meta = dict(student=st, family=fam["name"], official=os.path.basename(info["ckpt"]), site=f"generator.model.blocks.{block}",
                gate="chunk 1, step 1 only (first generator call)", bank=os.path.basename(bank_dir(st)), bank_manifest=man,
                tau=tu, lora_rank=data.LORA_RANK, lora_alpha=data.LORA_ALPHA, lora_blocks=f"0..{block}", n_lora=len(loras),
                lora_params=sum(p.numel() for p in params), steps=STEPS, samples_per_step=data.SAMPLES_PER_STEP,
                sampler=f"StepSampler({C.TRAIN_SEED}, n_caps={PILOT_CAPS}, n_noises={PILOT_NOISES})", chunk=a.chunk,
                residual_pre_lora=dict(mse=mse0, rel_l2=rel0), code_hash=M.code_hash(), tools_hash=tools_hash(),
                resumed_from_step=start)
    M.write_json(os.path.join(out, "config.json"), meta)
    print(f"[ar-train] LoRA r{data.LORA_RANK} on blocks 0..{block}: {len(loras)} modules, "
          f"{sum(p.numel() for p in params) / 1e6:.1f}M params; {STEPS} steps x {data.SAMPLES_PER_STEP} over "
          f"{PILOT_CAPS}x{PILOT_NOISES} pairs, chunk {a.chunk}", flush=True)

    def save(step):
        p = adapter_path(st, step)
        torch.save(dict(lora=lora_state(loras), step=step, meta=meta), p + ".tmp")
        os.replace(p + ".tmp", p)
        torch.save(dict(step=step, lora=lora_state(loras), opt=opt.state_dict()), resume + ".tmp")
        os.replace(resume + ".tmp", resume)
        print(f"[save] {p}", flush=True)

    t_start = time.time()
    for step, sb in enumerate(plan, 1):
        if step <= start:
            continue
        opt.zero_grad(set_to_none=True)
        acc, n_mine, spreads, t0 = 0.0, 0, [], time.time()
        for ci, nis in data.group_by_caption(data.flatten(sb)):
            for j in range(0, len(nis), a.chunk):
                idx = nis[j:j + a.chunk]
                eps = torch.stack([bank[(ci, ni)][0] for ni in idx]).to(dev)
                tgt = torch.stack([bank[(ci, ni)][1] for ni in idx]).to(dev).float()
                h = activation(eps, ctx(ci)).float()
                loss = F.mse_loss(h, tgt)
                (data.REG_LOSS_WEIGHT * loss * (len(idx) / data.SAMPLES_PER_STEP)).backward()
                acc += loss.item() * len(idx)
                n_mine += len(idx)
                if len(idx) > 1:
                    with torch.no_grad():
                        spreads.append(float((h - h.mean(0, keepdim=True)).pow(2).mean().sqrt() /
                                             (tgt - tgt.mean(0, keepdim=True)).pow(2).mean().sqrt()))
        assert n_mine == data.SAMPLES_PER_STEP, n_mine
        gnorm, n_bad = data.clip_and_step(params, opt)
        if step == 1 or step % C.LOG_EVERY == 0 or step == STEPS:
            dt = time.time() - t0
            sp = sum(spreads) / max(len(spreads), 1)
            print(f"iter {step:4d}/{STEPS}  reg_loss {acc / n_mine:.6g}  |g| {gnorm:.4g}"
                  f"{'  NONFINITE ' + str(n_bad) if n_bad else ''}  spread s/t {sp:.3f}  {dt:.1f}s/step  "
                  f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB  eta {(STEPS - step) * dt / 60:.0f}m", flush=True)
        if step % SAVE_EVERY == 0 or step == STEPS:
            save(step)
    print(f"done in {(time.time() - t_start) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------------------------------------------- best --
def best_rule(st: str, arms: dict, dev_root: str, fallback: str, teacher: str = "teacher") -> dict:
    """Default page arm. Eligible: CLIP >= student - 0.5, TCons >= min(student - 0.015, teacher), sat>0.8 <=
    max(student, teacher) + 2 pp and sat mean <= 1.15 x teacher's. Among eligible arms with DINO gap <= 130% the
    largest gap; else the eligible arm nearest 100%; else `fallback` (rd2 at FT x 0.5). Override by editing the json
    before rendering the page."""
    def load(s):
        m = json.load(open(os.path.join(dev_root, s, "metrics_dev.json")))["mean"]
        c = json.load(open(os.path.join(dev_root, s, "color_stats.json")))
        return dict(m, sat_mean=c["sat_mean"], sat_hi=c["sat_hi"])
    S, T = load(st), load(teacher)
    rows = {}
    for name in arms:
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
        best, why = fallback, "no arm eligible: fallback rd2 FT x 0.5"
    return dict(best=best, why=why, rows=rows, S=S, T=T)


def pick_best(st: str, dev_root: str, teacher: str = "teacher") -> dict:
    r = best_rule(st, arm_sets(st), dev_root, f"{st}_rd2_b{AR[st]['block']}_s200_Bx0.5", teacher)
    ft, band = arm_sets(st)[r["best"]]
    return dict(student=st, best=r["best"], why=r["why"], ft_scale=ft, tf_band=band,
                adapter=adapter_path(st) if ft is not None else None,
                tf_dirs=direction_dir(st) if band is not None else None,
                student_metrics=r["S"], teacher_metrics=r["T"], arms=r["rows"])


def print_best(tag: str, r: dict, out: str):
    print(f"[{tag}] {r['student']}: {r['best']} ({r['why']}; gap {100 * r['arms'][r['best']]['gap']:.0f}%) -> {out}", flush=True)
    for n, x in r["arms"].items():
        print(f"  {n}: gap {100 * x['gap']:.0f}%  CLIP {x['clip']:.2f}  TCons {x['tcons']:.3f}  sat {x['sat_mean']:.3f} "
              f"sat>0.8 {100 * x['sat_hi']:.1f}%  {'eligible' if x['eligible'] else '-'}", flush=True)


def cmd_best(a):
    r = pick_best(a.student, C.dev_dir(AR[a.student]["family"]))
    out = a.out or results_path(a.student)
    M.write_json(out, r)
    print_best("ar-best", r, out)


# --------------------------------------------------------------------------------------------------- smoke --
def cmd_smoke(a):
    """GPU smoke of the student side before the chain: truncation == full call; zero-init LoRA is the student; a
    random LoRA changes block l and back-propagates (finite, non-zero grads through the KV-cache writes); a full
    official rollout with the render gate (ar_render.rd_setup, random adapter + synthetic TF) opens the gate exactly
    once per clip, on the call at current_start 0 and the first timestep, and changes the output vs gate-off."""
    import types
    from wan2x import ar_render
    st, fam = a.student, fam_of(a.student)
    block, dev = AR[st]["block"], a.device
    texts = read_prompts(VBENCH_300)
    i = C.DEV_PROMPTS[0]
    M.ensure_contexts(fam, [i], dev, texts)            # before build (which swaps the official `wan` in)
    pipe, spec, info = build_student(st, dev, a.code)
    gen = pipe.generator
    gen.requires_grad_(False)
    cap = dict(on=False, h=None, trunc=True)

    def hook(_m, _i, o):
        if cap["on"]:
            cap["h"] = o[0] if isinstance(o, tuple) else o
            if cap["trunc"]:
                raise Truncate
    hk = gen.model.blocks[block].register_forward_hook(hook)

    def act(eps, emb, trunc=True):
        cap.update(on=True, h=None, trunc=trunc)
        try:
            chunk1_call(pipe, spec, student_input(eps).to(dev), emb, dev)
        except Truncate:
            pass
        finally:
            cap["on"] = False
        return cap["h"]
    emb = M.load_ctx(C.ctx_path(fam["name"], i), texts[i]).to(dev, torch.bfloat16)
    eps = seeds.train_noise(0, 0, (2, *fam["latent_shape"])).to(dev)
    with torch.no_grad():
        h0, hf = act(eps, emb), act(eps, emb, trunc=False)
    assert float((h0.float() - hf.float()).abs().max()) == 0.0, "truncated != full"
    torch.manual_seed(0)
    loras = attach_lora(gen.model, block)
    set_gate(loras, 1.0)
    with torch.no_grad():
        assert float((act(eps, emb).float() - h0.float()).abs().max()) == 0.0, "zero-init LoRA changed the output"
        for w in loras.values():
            w.lora_B.normal_(0, 1e-3)
    params = [p for w in loras.values() for p in (w.lora_A, w.lora_B)]
    for p in params:
        p.requires_grad_(True)
    h1 = act(eps, emb)
    dh = float((h1.detach().float() - h0.float()).abs().mean())
    F.mse_loss(h1.float(), h0.float()).backward()
    g = torch.stack([p.grad.norm() for p in params if p.grad is not None])
    assert len(g) == len(params) and torch.isfinite(g).all() and float(g.sum()) > 0, "LoRA grads missing / non-finite"
    print(f"[ar-smoke] {st}: truncation exact; zero-init exact; random LoRA |dh| {dh:.3e}; grads finite, |g| {float(g.norm()):.3e}"
          f" over {len(params)} tensors", flush=True)
    for p in params:
        p.requires_grad_(False); p.grad = None
    hk.remove()
    # render gate: random adapter + synthetic TF through ar_render.rd_setup on a fresh pipeline
    tmp = os.path.join(train_dir(st), "smoke")
    os.makedirs(tmp, exist_ok=True)
    adp = os.path.join(tmp, "random_adapter.pth")
    torch.save(dict(lora=lora_state(loras), step=0, meta=dict(student=st, lora_blocks=f"0..{block}", steps=0)), adp)
    del pipe, gen, loras
    torch.cuda.empty_cache()
    pipe, spec, info = build_student(st, dev, a.code)
    pipe.vae.to(dev)
    pipe.text_encoder.forward = lambda text_prompts: {"prompt_embeds": emb}
    args = types.SimpleNamespace(student=st, adapter=adp, ft_scale=1.0, tf_band=2.0)
    rdc = ar_render.rd_setup(args, pipe, fam, dev)
    calls = []
    pipe.generator.register_forward_pre_hook(
        lambda _m, _a, kw: calls.append((int(kw.get("current_start", 0)), float(kw["timestep"].max()))), with_kwargs=True)
    U = torch.randn(C.N_DIR, ROWS * fam["dim"], generator=torch.Generator().manual_seed(0))
    rdc["U"] = (U / U.norm(dim=1, keepdim=True)).to(dev, torch.bfloat16)
    rdc["s"] = torch.full((C.N_DIR,), 50.0, device=dev)
    full = seeds.wan_latent(seeds.prompt_seed(i, 0), fam["frames"]).float()          # [1, 16, 21, 60, 104]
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
        print(f"[ar-smoke] rollout gate {tag}: {len(calls)} generator calls, first {calls[0]}, gate fired once", flush=True)
    d_c1 = float((outs["on"][:, :3] - outs["off"][:, :3]).abs().mean())
    d_rest = float((outs["on"][:, 3:] - outs["off"][:, 3:]).abs().mean())
    assert d_c1 > 0, "the gated arm did not change chunk 1"
    print(f"[ar-smoke] {st}: gate-on vs gate-off latents |d| chunk 1 {d_c1:.4f}, later chunks {d_rest:.4f}; SMOKE OK", flush=True)


def main():
    ap = argparse.ArgumentParser(description="ReDiverse recipe of the Self-Forcing-1.3B student (chunk 1, step 1)")
    ap.add_argument("what", choices=["bank", "dirs", "train", "best", "smoke"])
    ap.add_argument("--student", default="self-forcing", choices=list(AR))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--prompt-ids", default=",".join(map(str, C.DEV_PROMPTS)))
    ap.add_argument("--chunk", type=int, default=2)
    ap.add_argument("--code", default=None, help="official Self-Forcing checkout (default $SELF_FORCING_CODE)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    dict(bank=cmd_bank, dirs=cmd_dirs, train=cmd_train, best=cmd_best, smoke=cmd_smoke)[a.what](a)


if __name__ == "__main__":
    main()
