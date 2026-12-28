"""ReDiverse-TF directions (optional, not part of the released setting): per prompt, 25 conditional-only teacher
rollouts and the top-8 principal directions of block l's video rows at forward tau (rediverse.directions, Gram
trick).

Rollout j (j = 100..124) starts from cpu_randn(wan_direction_seed(i, j)) and the prompt's audio noise, takes tau - 1 = 5
Euler steps of the teacher's native grid without CFG and reads the block in forward 6: exactly the rows that the
steering edits. About 39 min per prompt on one RTX PRO 6000 (31 min on an H200), 64 GB of host RAM for the PCA, 3.3 GB
per prompt and block.

  python -m kandinsky6.estimate_directions [--blocks 55] [--prompt-ids 10,30,...] [--shard t --num-shards n]
Writes data/kandinsky6-pdd/directions/b{l}_k6/v{idx:03d}.pt (U [8, 205.7 M] bf16, s, eigenvalues, provenance).
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from kandinsky6 import config as C
from kandinsky6 import model as M
from rediverse import data as D
from rediverse import directions as R
from rediverse.seeds import cpu_randn, direction_sample_indices, wan_direction_seed


def estimate(net, ctx, prompt: str, idx: int, files: dict, tau: int = C.TAU, n: int = C.N_DIRECTION_SAMPLES):
    """The directions of prompt index `idx` at the blocks of `files` ({block: path}), all from the same `n` rollouts."""
    t0, js, blocks = time.time(), direction_sample_indices(n), sorted(files)
    X = {b: torch.empty(n, C.TOKENS * C.MODEL_DIM, dtype=M.DTYPE) for b in blocks}
    for q, j in enumerate(js):
        z = cpu_randn(wan_direction_seed(idx, j), C.LATENT_SHAPE).to(M.DTYPE)
        state = M.teacher_state(net, ctx, None, z, M.audio_noise(idx), tau, guidance=None)
        rows = M.teacher_read(net, ctx, state, tau, blocks)
        for b in blocks:
            assert tuple(rows[b].shape) == (1, C.TOKENS, C.MODEL_DIM) and torch.isfinite(rows[b]).all(), (b, rows[b].shape)
            X[b][q] = rows[b][0].reshape(-1).cpu()
    t1 = time.time()
    for b in blocks:
        U, s, ev = R.directions_from_samples(X.pop(b), n_dir=min(C.N_DIR, n - 1))
        os.makedirs(os.path.dirname(os.path.abspath(files[b])), exist_ok=True)
        R.save_directions(files[b], U, s, ev, prompt_idx=idx, prompt=prompt, block=b, k=tau, n=n, shape=[C.TOKENS, C.MODEL_DIM],
                          seeds=[wan_direction_seed(idx, j) for j in js], branch="conditional only (no CFG)",
                          site=f"visual_transformer_blocks.{b} video rows", backbone=C.BACKBONE, tau=M.check_tau(tau),
                          teacher=f"{C.TEACHER_REPO}@{C.TEACHER_REVISION}", fastgen=C.FASTGEN_COMMIT, code=C.code_hash())
        print(f"[directions] prompt {idx} block {b}: first direction {float(ev[0] / ev.sum()):.3f}, first {len(s)} "
              f"{float(ev[:len(s)].sum() / ev.sum()):.3f} of the variance; rollouts {t1 - t0:.0f} s, total {time.time() - t0:.0f} s",
              flush=True)


def check_file(path: str, prompt: str, idx: int, block: int, tau: int = C.TAU):
    """The file must hold the directions of this prompt, prompt index, block and forward."""
    d = torch.load(path, map_location="cpu", mmap=True)
    want = dict(prompt=prompt, prompt_idx=idx, block=block, k=tau, backbone=C.BACKBONE, shape=[C.TOKENS, C.MODEL_DIM])
    bad = {k: (d.get(k), v) for k, v in want.items() if d.get(k) != v}
    if bad:
        raise SystemExit(f"{path} does not hold the directions of this run: {bad}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blocks", default=str(C.ANCHOR_BLOCK))
    ap.add_argument("--tau", type=int, default=C.TAU)
    ap.add_argument("--prompt-ids", default=",".join(map(str, C.DEV_PROMPTS)))
    ap.add_argument("--n", type=int, default=C.N_DIRECTION_SAMPLES)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    texts, blocks = D.read_prompts(D.VBENCH_300), D.parse_ids(a.blocks)
    file = lambda b, i: R.direction_file(C.direction_dir(b, a.tau), i, "v")
    work = {i: {b: file(b, i) for b in blocks if not R.matches(file(b, i), texts[i], i)}
            for i in D.parse_ids(a.prompt_ids)[a.shard::a.num_shards]}
    work = {i: files for i, files in work.items() if files}
    print(f"[directions] blocks {blocks}, tau {a.tau}: prompts {sorted(work)} on {M.check_gpu(a.device)}", flush=True)
    if not work:
        return
    cfg = M.fastgen_config()
    M.set_backend(cfg)
    net = M.load_teacher(a.device, cfg)
    for i, files in work.items():
        ctx = M.load_ctx("vbench", i)
        assert ctx["text"] == texts[i]
        estimate(net, ctx, texts[i], i, files, a.tau, a.n)


if __name__ == "__main__":
    main()
