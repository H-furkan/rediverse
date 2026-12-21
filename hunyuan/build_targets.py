"""ReDiverse-FT target bank: teacher only.

Entry (ci, ni), ci in 0..99 (prompts/train_captions.txt), ni in 0..NOISES_PER_CAPTION-1:
  noise   rediverse.seeds.train_noise(ci, ni, (1, 32, 21, 30, 53)), stored float32 (the student's training input)
  rollout a fresh FlowMatchEuler (shift 5, linspace(1, 0, 51)[:-1]); tau - 1 guided steps (CFG --guidance, default 3,
          the released bank) against "" (cond and uncond as two batch-1 calls), bf16 latents between steps: exactly
          hunyuan.model.sample_teacher(stop_after=tau-1)
  target  hunyuan.model.forward_to_block(lat, timesteps[tau-1] as float32, train context, l + 1): the video stream of
          block l, [33390, 2048] bf16 (conditional branch)
Every entry's safetensors metadata and manifest.json carry the provenance (k, block, sigma_in / sigma_out, the
student's sigma after step 1, guidance, the negative context's sha, sampler, revisions, code hash); train.py
asserts them. The training contexts must already exist (hunyuan.encode_prompts --set train, a separate step).

  python -m hunyuan.build_targets [--block 43] [--tau 12] [--guidance 3] [--shard t --num-shards n]
800 entries x 141 MB = 113 GB (targets/f81_b43_s12_n8_g3); about 61 s per entry on one RTX PRO 6000 (13.6 GPU-h;
the released bank ran as 4 shards of 200 entries, 3.5 h each).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from safetensors.torch import save_file

from hunyuan import config as C
from hunyuan import model as M
from rediverse import data as D
from rediverse.seeds import train_noise, train_noise_seed


def entry_path(d: str, ci: int, ni: int) -> str:
    return os.path.join(d, f"p{D.ctx_index(ci)}_i{ni:03d}.safetensors")


def provenance(block: int, tau: int, guidance: float = C.GUIDANCE_BANK) -> dict:
    """The bank's identity: what train.py asserts against the manifest and every entry."""
    neg = C.ctx_path("neg")
    return dict(backbone=C.BACKBONE, variant=C.VARIANT, block=block, branch="conditional", rows="video stream",
                target_shape=[C.TOKENS, C.DIM], guidance=guidance, negative_prompt=C.NEG_PROMPT,
                neg_ctx_sha=M.file_sha(neg), **M.check_tau(tau),
                sampler="FlowMatchEulerDiscreteScheduler(shift 5) on linspace(1,0,51)[:-1], bf16 latents, fp32 t",
                teacher=f"{C.TEACHER_REPO}@{C.TEACHER_REVISION}", captions=D.N_CAPTIONS,
                noises_per_caption=C.NOISES_PER_CAPTION, latent=list(C.LATENT_SHAPE),
                seed_rule="rediverse.seeds.train_noise(ci, ni): SEED0 + (10000+ci)*100003 + ni, CPU float32")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", type=int, default=C.ANCHOR_BLOCK)
    ap.add_argument("--tau", type=int, default=C.TAU)
    ap.add_argument("--guidance", type=float, default=C.GUIDANCE_BANK, help="teacher CFG of the tau - 1 bank steps")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    block = a.block
    assert 0 <= block < C.N_BLOCKS
    prov = provenance(block, a.tau, a.guidance)          # asserts tau against the real schedules
    out = C.target_dir(block, a.tau, a.guidance)
    os.makedirs(out, exist_ok=True)
    caps = D.captions()
    assert len(caps) == D.N_CAPTIONS
    for ci in range(D.N_CAPTIONS):                       # contexts were encoded in a separate step
        d = torch.load(C.ctx_path("train", ci), map_location="cpu", weights_only=True)
        assert d["text"] == caps[ci], f"context p{D.ctx_index(ci)} holds {d['text'][:40]!r}, not caption {ci}"
    mpath = os.path.join(out, "manifest.json")
    if os.path.exists(mpath):                            # never mix entries of two provenances in one directory
        old = json.load(open(mpath))
        diff = {k: (old.get(k), v) for k, v in prov.items() if old.get(k) != v}
        assert not diff, f"{mpath} has a different provenance: {diff}"
    elif a.shard == 0:
        with open(mpath + ".tmp", "w") as f:
            json.dump(dict(prov, code=M.code_hash()), f, indent=1)
        os.replace(mpath + ".tmp", mpath)
    items = [(ci, ni) for ci in range(D.N_CAPTIONS) for ni in range(C.NOISES_PER_CAPTION)]
    work = [(ci, ni) for j, (ci, ni) in enumerate(items) if j % a.num_shards == a.shard
            and not os.path.exists(entry_path(out, ci, ni))]
    print(f"[targets] block {block} tau {a.tau} (sigma {prov['sigma_in']:.5f} -> {prov['sigma_out']:.5f}; student "
          f"{prov['student_sigma1']:.5f}): {len(work)} entries -> {out}", flush=True)
    if not work:
        return
    model = M.load_transformer("teacher", a.device)
    neg = M.load_ctx(C.ctx_path("neg"), a.device)
    t_tau = M.teacher_scheduler(None).timesteps[a.tau - 1].float()
    meta = {k: json.dumps(v) if not isinstance(v, str) else v for k, v in prov.items()}
    meta.update(code=M.code_hash(), t_tau=f"{float(t_tau):.6f}")
    t0, cur, ctx = time.time(), None, None
    for n, (ci, ni) in enumerate(work, 1):
        p = entry_path(out, ci, ni)
        if os.path.exists(p):
            continue
        if ci != cur:
            ctx, cur = M.load_ctx(C.ctx_path("train", ci), a.device), ci
        z = train_noise(ci, ni, (1,) + C.LATENT_SHAPE)                       # float32 CPU
        with torch.no_grad():
            lat = M.sample_teacher(model, z, ctx, neg, a.device, guidance=a.guidance, stop_after=a.tau - 1)
            h = M.forward_to_block(model, lat, t_tau, ctx, block + 1)          # [1, TOKENS, DIM] video stream
        assert h.shape == (1, C.TOKENS, C.DIM) and torch.isfinite(h).all(), (h.shape, ci, ni)
        tmp = f"{p}.{os.getpid()}.tmp"
        save_file({"target": h[0].to(torch.bfloat16).cpu().contiguous(), "noise": z.contiguous()}, tmp,
                  metadata=dict(meta, ci=str(ci), ni=str(ni), seed=str(train_noise_seed(ci, ni))))
        os.replace(tmp, p)
        el = time.time() - t0
        if n % 8 == 0 or n == len(work):
            print(f"[targets] {n}/{len(work)} (p{D.ctx_index(ci)} i{ni})  {el / n:.1f} s/entry  "
                  f"eta {(len(work) - n) * el / n / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
