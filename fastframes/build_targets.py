#!/usr/bin/env python
"""ReDiverse-FT target bank of FastFrames-L (latent frame 0).

For caption ci (0..99) and noise ni (0..15), latent frame 0 of the paired initial noise (train_noise_seed(ci, ni),
drawn in Wan 2.1's clip layout) runs through the first tau - 1 guided Euler steps of the causal teacher
(48-level grid, CFG 5 against the negative prompt, no context); the conditional block-l output of forward tau is
the target of the student's first forward on that noise.

  data/fastframes-l/targets/f0_b{l}_s{tau}/p{10000+ci}_i{ni:03d}.safetensors
      target [1560, 5120] bf16, noise [1, 1, 16, 60, 104] fp32;  manifest.json

  FF_ANCHOR_BLOCK=<l> python -m fastframes.build_targets --device cuda:0 [--shard i --num-shards n]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from safetensors.torch import save_file

from fastframes import config as C
from fastframes import model as M
from rediverse import data as D
from rediverse.seeds import train_noise_seed


def entry_path(d, ci, ni):
    return os.path.join(d, f"p{D.ctx_index(ci)}_i{ni:03d}.safetensors")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", type=int, default=None)
    ap.add_argument("--tau", type=int, default=C.TAU_FRAME0)
    ap.add_argument("--batch", type=int, default=8, help="noises per teacher forward (x2 rows with CFG)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    block = a.block if a.block is not None else C.anchor_block()
    out = C.target_dir(block, a.tau)
    os.makedirs(out, exist_ok=True)
    caps = D.captions()
    work = [ci for ci in range(D.N_CAPTIONS) if ci % a.num_shards == a.shard
            and not all(os.path.exists(entry_path(out, ci, ni)) for ni in range(C.NOISES_PER_CAPTION))]
    print(f"[targets] block {block} tau {a.tau}: {len(work)} captions -> {out}", flush=True)
    if a.shard == 0:
        with open(os.path.join(out, "manifest.json"), "w") as f:
            json.dump(dict(backbone=C.BACKBONE, block=block, tau=a.tau, frame=0, guidance=C.TEACHER_GUIDANCE,
                           levels=C.TEACHER_LEVELS, shift=C.SHIFT, branch="conditional",
                           captions=D.N_CAPTIONS, noises_per_caption=C.NOISES_PER_CAPTION,
                           seed_rule="frame 0 of randn((1,16,21,60,104), CPU, seed 1_000_000 + (10000+ci)*100003 + ni)",
                           teacher=f"{C.REPO}@{C.REVISION}:{C.TEACHER_INDEX}"), f, indent=1)
    if not work:
        return
    dit = M.load_teacher(a.device)
    neg = M.load_ctx(C.neg_ctx_path(), C.NEG_PROMPT)
    t0 = time.time()
    for n, ci in enumerate(work, 1):
        emb = M.load_ctx(C.ctx_path("train", D.ctx_index(ci)), caps[ci])
        nis = [ni for ni in range(C.NOISES_PER_CAPTION) if not os.path.exists(entry_path(out, ci, ni))]
        for s in range(0, len(nis), a.batch):
            chunk = nis[s:s + a.batch]
            x = torch.cat([M.frame0_noise(train_noise_seed(ci, ni)) for ni in chunk])
            h = M.teacher_frame0(dit, emb, neg, x, a.tau, block).to(torch.bfloat16).cpu()
            for j, ni in enumerate(chunk):
                p = entry_path(out, ci, ni)
                save_file({"target": h[j].contiguous(), "noise": x[j:j + 1].contiguous()}, p + ".tmp")
                os.replace(p + ".tmp", p)
        el = time.time() - t0
        print(f"[targets] caption {ci} ({n}/{len(work)})  {el / n:.1f} s/caption  eta {(len(work) - n) * el / n / 60:.0f} min",
              flush=True)


if __name__ == "__main__":
    main()
