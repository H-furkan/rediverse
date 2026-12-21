#!/usr/bin/env python
"""ReDiverse-TF directions of FastFrames-L: per prompt, the causal teacher's top-K principal directions of the
block-l activation on latent frame 0 at forward k.

N = 25 latents per VBench prompt i (frame 0 of the Wan-layout draw with seed wan_direction_seed(i, j),
j = 100..124) run k - 1 conditional-only Euler steps (no CFG; 48-level grid, no context), in batches of 5; the
block-l output of forward k ([1560, 5120]) of each latent is one sample (rediverse.directions.directions_from_samples).
The FT targets (build_targets) keep CFG 5. The hub script (fastframes/hub/generate_fastframes.py) calls estimate()
for its own prompt with its --prompt-index as i.

  <REDIVERSE_DATA>/fastframes-l/directions/f0_b{l}_k{k}/v{idx:03d}.pt

  FF_ANCHOR_BLOCK=<l> python -m fastframes.estimate_directions --device cuda:0
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from fastframes import config as C
from fastframes import model as M
from rediverse import data as D
from rediverse import directions as R
from rediverse.seeds import direction_sample_indices, wan_direction_seed


def estimate(dit, emb, prompt_idx: int, block: int, k: int = C.TAU_FRAME0, batch: int = C.DIRECTION_BATCH):
    """(U [8, D] bf16, s [8], eigvals [25], seeds) of one prompt from the teacher `dit` and its context `emb`."""
    js = direction_sample_indices(C.N_DIRECTION_SAMPLES)
    X = []
    for s in range(0, len(js), batch):
        x = torch.cat([M.frame0_noise(wan_direction_seed(prompt_idx, j)) for j in js[s:s + batch]])
        h = M.teacher_frame0(dit, emb, None, x, k, block, guidance=None)
        X.append(h.reshape(h.shape[0], -1).to(torch.bfloat16).cpu())
    X = torch.cat(X)
    U, sv, ev = R.directions_from_samples(X, C.N_DIR)
    return U, sv, ev, [wan_direction_seed(prompt_idx, j) for j in js]


def save(path, U, sv, ev, seeds, prompt_idx: int, prompt: str, block: int, k: int = C.TAU_FRAME0):
    """One direction file with the page's metadata keys (rediverse.directions.save_directions)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    return R.save_directions(path, U, sv, ev, prompt_idx=prompt_idx, prompt=prompt, k=k,
                             guidance="none (conditional only)", n=len(seeds), seeds=seeds,
                             shape=[C.FRAME_TOKENS, C.DIM], site=f"blocks.{block}", block=block, frame=0,
                             backbone=C.BACKBONE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", type=int, default=None)
    ap.add_argument("--k", type=int, default=C.TAU_FRAME0, help="teacher forward of the samples")
    ap.add_argument("--prompt-ids", default=",".join(map(str, C.DEV_PROMPTS)))
    ap.add_argument("--batch", type=int, default=C.DIRECTION_BATCH)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    block = a.block if a.block is not None else C.anchor_block()
    out = C.direction_dir(block, a.k)
    os.makedirs(out, exist_ok=True)
    prompts = D.read_prompts(D.VBENCH_300)
    ids = [i for n, i in enumerate(D.parse_ids(a.prompt_ids)) if n % a.num_shards == a.shard
           and not R.matches(R.direction_file(out, i, "v"), prompts[i], i)]
    print(f"[directions] block {block} k {a.k}: {len(ids)} prompts -> {out}", flush=True)
    if not ids:
        return
    dit = M.load_teacher(a.device)
    for i in ids:
        t0 = time.time()
        emb = M.load_ctx(C.ctx_path("vbench", i), prompts[i])
        U, sv, ev, seeds = estimate(dit, emb, i, block, a.k, a.batch)
        save(R.direction_file(out, i, "v"), U, sv, ev, seeds, i, prompts[i], block, a.k)
        print(f"[directions] v{i:03d} pc1 share {float(ev[0] / ev.sum()):.3f}  s {[round(float(v), 3) for v in sv]}"
              f"  {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
