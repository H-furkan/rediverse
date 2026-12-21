#!/usr/bin/env python
"""ReDiverse-TF directions for a wan2x student (checklist step 9): per VBench prompt, N = 25 CONDITIONAL-ONLY teacher
rollouts (no CFG) from the latents rediverse.seeds.wan_direction_seed(i, j), j = 100..124 (prompt_seed rule, CPU
float32, never an evaluation clip), each to forward tau of the repo UniPC schedule, block-l output; top K = 8 PCA
(rediverse.directions.directions_from_samples). Default prompts: the dev prompts.

  python -m wan2x.directions --student dmad-1.3b [--prompt-ids 10,30,60,120,160,180]
  -> <REDIVERSE_DATA>/<family>/directions/<student>_b<l>/v{idx:03d}.pt

estimate() is also the estimator of wan2x.fastwan_s2 (step-2 site) and of the hub scripts (wan2x.bidir_hub).
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from rediverse import directions as D
from rediverse import seeds
from rediverse.data import VBENCH_300, parse_ids, read_prompts
from wan2x import config as C
from wan2x import model as M

SEED_RULE = "1000000 + i*100003 + j"


def estimate(fam: dict, model, emb, prompt_idx: int, k: int, block: int, device):
    """Top-8 teacher directions of VBench-style prompt index `prompt_idx` (the index seeds the latents) with the UMT5
    context `emb`: N = C.N_DIRECTION_SAMPLES conditional rollouts from wan_direction_seed(prompt_idx, j) to forward k,
    block-`block` output rows [tokens, dim] flattened (bf16). -> (U, s, eigvals, where, sample indices, row shape)."""
    js = seeds.direction_sample_indices(C.N_DIRECTION_SAMPLES)
    X, where, shape = None, None, None
    for r, j in enumerate(js):
        eps = seeds.cpu_randn(seeds.wan_direction_seed(prompt_idx, j), (1, *fam["latent_shape"]))
        h, where = M.teacher_tau_activation(fam, model, eps, emb, None, device, k, block, guidance=None)
        if X is None:
            X = torch.empty(len(js), h[0].numel(), dtype=torch.bfloat16)
            shape = list(h.shape[1:])
        X[r] = h[0].reshape(-1).cpu()
    U, s, ev = D.directions_from_samples(X, C.N_DIR)
    del X
    return U, s, ev, where, js, shape


def save(path: str, U, s, ev, where: dict, js, shape, *, prompt: str, prompt_idx: int, k: int, block: int, student: str,
         fam: dict, **extra):
    """One direction file with the metadata every reader checks (prompt, prompt_idx, k, block, student)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    return D.save_directions(path, U, s, ev, prompt_idx=prompt_idx, prompt=prompt, k=k, block=block,
                             sigma_in=where["sigma_in"], sigma_out=where["sigma_out"], guidance="none (conditional only)",
                             n=len(js), sample_indices=js, seed_rule=SEED_RULE, shape=shape, student=student,
                             family=fam["name"], teacher_rev=fam["teacher_rev"], code_hash=M.code_hash(), **extra)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--student", required=True, choices=sorted(C.L_CHOSEN))
    ap.add_argument("--prompt-ids", default=",".join(map(str, C.DEV_PROMPTS)))
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    st = C.student(a.student)
    fam = C.family(st["family"])
    block, tau = C.L_CHOSEN[a.student], M.tau(st)
    texts = read_prompts(VBENCH_300)
    ids = parse_ids(a.prompt_ids)
    out = C.direction_dir(a.student)
    os.makedirs(out, exist_ok=True)
    todo = [i for i in ids if not D.matches(D.direction_file(out, i, "v"), texts[i], i)]
    print(f"[dirs] {a.student}: block {block}, forward k={tau['k']} (sigma {tau['sigma_in']:.5f} -> {tau['sigma_out']:.5f}),"
          f" conditional only, N={C.N_DIRECTION_SAMPLES}; {len(todo)} prompts -> {out}", flush=True)
    if not todo:
        return
    dev = a.device
    M.ensure_contexts(fam, todo, dev, texts)
    model = M.load_teacher(fam, dev)
    for i in todo:
        t0 = time.time()
        emb = M.load_ctx(C.ctx_path(fam["name"], i), texts[i]).to(dev)
        U, s, ev, where, js, shape = estimate(fam, model, emb, i, tau["k"], block, dev)
        save(D.direction_file(out, i, "v"), U, s, ev, where, js, shape, prompt=texts[i], prompt_idx=i, k=tau["k"],
             block=block, student=a.student, fam=fam)
        print(f"  v{i:03d}: s = {[round(float(x), 4) for x in s]}  pc1 {float(ev[0] / ev.sum()):.3f}  "
              f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
