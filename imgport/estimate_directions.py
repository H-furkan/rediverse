"""ReDiverse-TF directions of an imgport pair (paper Sec. 4.2; the Krea 2 recipe).

Per prompt, the top-8 principal directions of the teacher's image rows at block l, teacher forward tau. The teacher is
rolled CONDITIONAL-ONLY (no CFG, as in every released port) on its own schedule from 25 latents drawn on a CPU
generator seeded i * 1000 + j, j = 100..124 (disjoint from the evaluation samples): tau - 1 forwards with Euler
updates, then forward tau truncated after the deepest requested block.

    python -m imgport.estimate_directions --pair flux2klein4b --blocks 12 --prompt-ids 0-99 --shard 0 --num-shards 2

Files: <REDIVERSE_DATA>/<pair>/directions_k{tau}/b{l:02d}/p{i:03d}.pt.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

from imgport import core, pairs
from imgport.build_targets import target_sigmas
from rediverse import data as D
from rediverse.directions import N_DIR, direction_file, directions_from_samples, matches, save_directions
from rediverse.seeds import N_DIRECTION_SAMPLES, cpu_randn, direction_sample_indices, image_direction_seed


@torch.no_grad()
def estimate(F, teacher, ctx, prompt_idx: int, blocks, device, k: int, batch: int, n_lat: int = N_DIRECTION_SAMPLES):
    seeds = direction_sample_indices(n_lat)
    X = {b: torch.empty(n_lat, F.n_img * F.d_model, dtype=torch.bfloat16) for b in blocks}
    for j0 in range(0, n_lat, batch):
        js = seeds[j0:j0 + batch]
        x0 = torch.stack([cpu_randn(image_direction_seed(prompt_idx, j), F.latent_shape) for j in js]).to(device, F.dtype)
        x = core.rollout(F, teacher, x0, ctx, None, "teacher", 0.0, k - 1)
        st = F.forward_to_blocks(teacher, x, ctx, k - 1, "teacher", blocks)
        for b in blocks:
            X[b][j0:j0 + len(js)] = st[b].reshape(len(js), -1).to(torch.bfloat16).cpu()
    return {b: directions_from_samples(X[b], N_DIR) for b in blocks}, seeds


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", required=True, choices=pairs.names())
    ap.add_argument("--blocks", default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--prompts", default=D.GENEVAL_553)
    ap.add_argument("--prompt-ids", default=D.GENEVAL_SUBSET100)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    F = pairs.get(a.pair)
    k = a.k or F.tau
    blocks = [int(b) for b in a.blocks.split(",")] if a.blocks else [F.anchor_block]
    assert k >= 1 and all(0 <= b < F.n_blocks for b in blocks), (k, blocks)
    texts = D.read_prompts(a.prompts)
    ids = [i for i in D.parse_ids(a.prompt_ids) if i % a.num_shards == a.shard]
    root = a.out_dir or core.data_dir(F, f"directions_k{k}")
    bdirs = {b: os.path.join(root, f"b{b:02d}") for b in blocks}
    for d in bdirs.values():
        os.makedirs(d, exist_ok=True)
    for i in ids:
        for b in blocks:
            f = direction_file(bdirs[b], i)
            if os.path.exists(f) and not matches(f, texts[i]):
                sys.exit(f"{f} holds another prompt's directions")
    todo = [i for i in ids if not all(os.path.exists(direction_file(bdirs[b], i)) for b in blocks)]
    ts = target_sigmas(F, k)
    print(f"[{F.name}-dirs] teacher forward {k} (sigma {ts['sigma_in']:.5f} -> {ts['sigma_out']:.5f}; student sigma1 "
          f"{ts['student_sigma1']:.5f}), blocks {blocks}: {len(todo)}/{len(ids)} prompts -> {root}", flush=True)
    if not todo:
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    cdir = core.ctx_dir(F, a.prompts)
    core.ensure_contexts(F, {i: texts[i] for i in todo}, cdir, a.device)
    teacher = F.load_transformer("teacher", a.device)
    rel = core.check_truncation(F, teacher, core.to_dev(core.load_context(cdir, todo[0], texts[todo[0]]), a.device),
                                a.device, role="teacher")
    print(f"[{F.name}-dirs] truncated forward vs hooked full forward: max rel diff {rel:.2e}", flush=True)
    assert rel < 1e-6, rel
    t0, done = time.time(), 0
    for i in todo:
        dirs, seeds = estimate(F, teacher, core.to_dev(core.load_context(cdir, i, texts[i]), a.device), i, blocks,
                               a.device, k, a.batch)
        for b in blocks:
            U, s, ev = dirs[b]
            rec = save_directions(direction_file(bdirs[b], i), U, s, ev, prompt_idx=i, prompt=texts[i], k=k, block=b,
                                  stream="image", arm="teacher", n=len(seeds), seeds=seeds,
                                  shape=(F.n_img, F.d_model), res=F.res, teacher=list(F.repos["teacher"]),
                                  sigma_in=ts["sigma_in"], sigma_out=ts["sigma_out"], code=core.code_hash())
        done += 1
        el = time.time() - t0
        print(f"  [{done}/{len(todo)}] p{i:03d} s1(b{blocks[0]})={float(dirs[blocks[0]][1][0]):.3f} "
              f"pc1={rec['pc1_share']:.3f} {el / done:.1f}s/prompt eta {(len(todo) - done) * el / done / 3600:.2f}h",
              flush=True)
    gaps = [(b, i) for i in ids for b in blocks if not os.path.exists(direction_file(bdirs[b], i))]
    if gaps:
        sys.exit(f"[{F.name}-dirs] shard {a.shard}/{a.num_shards} INCOMPLETE: {len(gaps)} files missing, e.g. {gaps[:3]}")
    print(f"[{F.name}-dirs] shard {a.shard}/{a.num_shards} done", flush=True)


if __name__ == "__main__":
    main()
