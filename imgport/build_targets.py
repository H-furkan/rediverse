"""ReDiverse-FT target bank of an imgport pair (offline teacher targets, as in the Krea 2 port).

For caption ci (prompts/train_captions.txt, DiffusionDB lines 0-99) and noise ni (0..15) the paired initial latent is
rediverse.seeds.train_noise(ci, ni, latent_shape) (CPU float32 -> model dtype), the tensor imgport.train feeds the
student. The teacher runs tau - 1 guided forwards on its own schedule (the pair's CFG), then the conditional forward
tau, truncated after the deepest requested block. Its image rows at each block are the targets.

    python -m imgport.build_targets --pair flux2klein4b --blocks 12 --k 4 --shard 0 --num-shards 2

Files: <REDIVERSE_DATA>/<pair>/bank_k{tau}_g{g}/b{l:02d}/c{ci:03d}.pt = dict(h [16, N, D] bf16, ...).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

from imgport import core, pairs
from rediverse import data as D
from rediverse.seeds import train_noise

NOISES = D.NOISES_PER_CAPTION


def bank_dir(F, k: int, g: float) -> str:
    return core.data_dir(F, f"bank_k{k}_g{g:g}")


def target_sigmas(F, k: int) -> dict:
    """Teacher forward k (1-based) reads sigmas[k-1], lands at sigmas[k]; vs the student's sigma after step 1."""
    tsg, ssg = F.schedule("teacher")["sigmas"], F.schedule("student")["sigmas"]
    near = 1 + min(range(len(tsg) - 1), key=lambda i: abs(tsg[i + 1] - ssg[1]))
    return dict(k=k, sigma_in=tsg[k - 1], sigma_out=tsg[k], student_sigma1=ssg[1], gap=tsg[k] - ssg[1], nearest_k=near)


@torch.no_grad()
def teacher_targets(F, teacher, x0, ctx, uctx, blocks, k: int, g: float) -> dict:
    x = core.rollout(F, teacher, x0, ctx, uctx, "teacher", g, k - 1)
    return F.forward_to_blocks(teacher, x, ctx, k - 1, "teacher", blocks)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", required=True, choices=pairs.names())
    ap.add_argument("--blocks", default=None, help="comma list of blocks to store (default: the pair's anchor)")
    ap.add_argument("--k", type=int, default=None, help="teacher forward tau (default: the pair's)")
    ap.add_argument("--guidance", type=float, default=None, help="teacher CFG on forwards 1..tau-1 (default: card)")
    ap.add_argument("--caption-ids", default="0-99")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    F = pairs.get(a.pair)
    k = a.k or F.tau
    g = F.guidance["teacher"] if a.guidance is None else a.guidance
    blocks = sorted(int(b) for b in a.blocks.split(",")) if a.blocks else [F.anchor_block]
    assert k >= 1 and all(0 <= b < F.n_blocks for b in blocks), (k, blocks, "set --k/--blocks or IMGPORT_TAU/ANCHOR")
    caps = D.captions()
    ids = [ci for ci in D.parse_ids(a.caption_ids) if ci % a.num_shards == a.shard]
    root = bank_dir(F, k, g)
    bd = {b: os.path.join(root, f"b{b:02d}") for b in blocks}
    for d in bd.values():
        os.makedirs(d, exist_ok=True)
    todo = [ci for ci in ids if not all(os.path.exists(os.path.join(bd[b], f"c{ci:03d}.pt")) for b in blocks)]
    ts = target_sigmas(F, k)
    print(f"[{F.name}-bank] teacher forward {k} (sigma {ts['sigma_in']:.5f} -> {ts['sigma_out']:.5f}; student sigma1 "
          f"{ts['student_sigma1']:.5f}, nearest k {ts['nearest_k']}), guidance {g}, blocks {blocks}: "
          f"{len(todo)}/{len(ids)} captions x {NOISES} -> {root}", flush=True)
    if not todo:
        return
    cdir = core.ctx_dir(F, D.TRAIN_CAPTIONS)
    core.ensure_contexts(F, {ci: caps[ci] for ci in todo}, cdir, a.device, prefix="c")
    uctx = core.to_dev(core.uncond_context(F, a.device), a.device) if g else None
    teacher = F.load_transformer("teacher", a.device)
    ctx0 = core.to_dev(core.load_context(cdir, todo[0], caps[todo[0]], prefix="c"), a.device)
    rel = core.check_truncation(F, teacher, ctx0, a.device, role="teacher")
    print(f"[{F.name}-bank] truncated forward vs hooked full forward: max rel diff {rel:.2e}", flush=True)
    assert rel < 1e-6, rel
    t0, done = time.time(), 0
    for ci in todo:
        ctx = core.to_dev(core.load_context(cdir, ci, caps[ci], prefix="c"), a.device)
        H = {b: torch.empty(NOISES, F.n_img, F.d_model, dtype=F.act_dtype) for b in blocks}
        for n0 in range(0, NOISES, a.batch):
            ns = list(range(n0, min(NOISES, n0 + a.batch)))
            x0 = torch.stack([train_noise(ci, ni, F.latent_shape) for ni in ns]).to(a.device, F.dtype)
            out = teacher_targets(F, teacher, x0, ctx, uctx, blocks, k, g)
            for b in blocks:
                H[b][n0:n0 + len(ns)] = out[b].cpu()
        for b in blocks:
            core.atomic_save(dict(h=H[b], ci=ci, caption=caps[ci], noises=list(range(NOISES)), block=b, k=k,
                                  guidance=g, sigma_in=ts["sigma_in"], sigma_out=ts["sigma_out"],
                                  teacher=list(F.repos["teacher"]), code=core.code_hash()),
                             os.path.join(bd[b], f"c{ci:03d}.pt"))
        done += 1
        el = time.time() - t0
        print(f"  [{done}/{len(todo)}] c{ci:03d} h_std(b{blocks[0]})={float(H[blocks[0]].float().std()):.3f} "
              f"{el / done:.0f}s/caption eta {(len(todo) - done) * el / done / 3600:.2f}h", flush=True)
    gaps = [(b, ci) for ci in ids for b in blocks if not os.path.exists(os.path.join(bd[b], f"c{ci:03d}.pt"))]
    if gaps:
        sys.exit(f"[{F.name}-bank] shard {a.shard}/{a.num_shards} INCOMPLETE: {len(gaps)} files missing, e.g. {gaps[:3]}")
    print(f"[{F.name}-bank] shard {a.shard}/{a.num_shards} done", flush=True)


if __name__ == "__main__":
    main()
