"""ReDiverse-TF directions: per prompt, 25 CONDITIONAL-ONLY teacher rollouts, top-8 PCA at block l, forward tau.

Rollout j (j = 100..124, latent cpu_randn(wan_direction_seed(i, j), (1, 32, 21, 30, 53))): a fresh FlowMatchEuler
(shift 5, linspace(1, 0, 51)[:-1]); k - 1 Euler steps driven by ONE conditional forward each (no negative branch, no
guidance arithmetic), bf16 latents between steps; then forward k = tau truncated after block l
(hunyuan.model.forward_to_block at timesteps[k-1], float32): the block's video stream [33390, 2048], i.e. exactly
the rows the TF hook offsets. Top K = 8 principal directions with rediverse.directions (Gram trick).
About 13 min per prompt on one RTX PRO 6000 (300 teacher forwards), plus the teacher load.

  python -m hunyuan.estimate_directions [--block 43] [--prompt-ids 10,30,...] [--shard t --num-shards n]
Writes data/hunyuan15/directions/b{l}_k{tau}_f81/v{idx:03d}.pt (U [8, 68.4M] bf16, s, eigvals, provenance; 1.1 GB).
The contexts must exist (hunyuan.encode_prompts --set dev / vbench).
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from hunyuan import config as C
from hunyuan import model as M
from rediverse import data as D
from rediverse import directions as R
from rediverse.seeds import cpu_randn, direction_sample_indices, wan_direction_seed

SAMPLER = "FlowMatchEuler shift 5, cond-only Euler, bf16 latents, fp32 t"
BRANCH = "conditional only (no CFG)"


@torch.no_grad()
def cond_rollout_block(model, z, ctx, device, k: int, block: int) -> torch.Tensor:
    """Video stream of block `block` at teacher forward k after k - 1 conditional-only Euler steps: [TOKENS, DIM]."""
    sch = M.teacher_scheduler(device)
    lat = z.to(device, M.model_dtype(model))
    for i in range(k - 1):
        t = sch.timesteps[i]
        v = M.denoise(model, lat, t, ctx)
        lat = sch.step(v, t, lat, return_dict=False)[0]
    return M.forward_to_block(model, lat, sch.timesteps[k - 1].float(), ctx, block + 1)[0]


def estimate(model, ctx, prompt_idx: int, block: int, k: int, device):
    """The N = 25 rollouts of prompt index `prompt_idx` (seeds wan_direction_seed(prompt_idx, 100..124)) and their
    top-8 PCA: (U [8, TOKENS * DIM] bf16, s [8], eigvals [25], sample indices js)."""
    js = direction_sample_indices(C.N_DIRECTION_SAMPLES)
    X = torch.empty(len(js), C.TOKENS * C.DIM, dtype=torch.bfloat16)
    for n, j in enumerate(js):
        h = cond_rollout_block(model, cpu_randn(wan_direction_seed(prompt_idx, j), (1,) + C.LATENT_SHAPE), ctx, device,
                               k, block)
        assert torch.isfinite(h).all()
        X[n] = h.reshape(-1).to(torch.bfloat16).cpu()
    U, s, ev = R.directions_from_samples(X, C.N_DIR)
    return U, s, ev, js


def save(path: str, U, s, ev, js, prompt_idx: int, prompt: str, k: int, block: int, tau: dict, **extra) -> dict:
    """One direction file with the provenance that generate.py and the hub script assert."""
    return R.save_directions(path, U, s, ev, prompt_idx=prompt_idx, prompt=prompt, k=k, n=len(js),
                             seeds=[wan_direction_seed(prompt_idx, j) for j in js], shape=[C.TOKENS, C.DIM],
                             block=block, site=f"transformer_blocks.{block} video stream", branch=BRANCH,
                             variant=C.VARIANT, tau=tau, code=M.code_hash(), sampler=SAMPLER, **extra)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", type=int, default=C.ANCHOR_BLOCK)
    ap.add_argument("--k", type=int, default=C.TF_DIRECTION_FORWARD)
    ap.add_argument("--prompt-ids", default=",".join(map(str, C.DEV_PROMPTS)))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    block = a.block
    tau = M.check_tau(a.k)
    out = C.direction_dir(block, a.k)
    os.makedirs(out, exist_ok=True)
    texts = D.read_prompts(D.VBENCH_300)
    ids = D.parse_ids(a.prompt_ids)
    work = [i for n, i in enumerate(ids) if n % a.num_shards == a.shard
            and not R.matches(R.direction_file(out, i, "v"), texts[i], i)]
    print(f"[directions] block {block} k {a.k}: {len(work)} prompts -> {out}", flush=True)
    if not work:
        return
    model = M.load_transformer("teacher", a.device)
    for i in work:
        t0 = time.time()
        ctx = M.load_ctx(C.ctx_path("vbench", i), a.device)
        assert ctx["text"] == texts[i]
        U, s, ev, js = estimate(model, ctx, i, block, a.k, a.device)
        save(R.direction_file(out, i, "v"), U, s, ev, js, i, texts[i], a.k, block, tau)
        print(f"[directions] v{i:03d}: pc1 share {float(ev[0] / ev.sum()):.3f}, s {[round(float(x), 2) for x in s]} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
