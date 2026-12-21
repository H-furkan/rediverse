#!/usr/bin/env python
"""umT5-XXL contexts of the FastFrames-L prompt sets (one GPU, a few minutes).

  train    the 100 DiffusionDB training captions -> ctx/train/p{10000+ci:05d}.pt   (ReDiverse-FT bank)
  vbench   VBench-300 prompts (default: the dev set)  -> ctx/vbench/v{idx:03d}.pt
  geneval  GenEval-553 prompts (default: the 20 video probe prompts) -> ctx/geneval/g{idx:03d}.pt
  neg      Wan2.1's negative prompt (teacher CFG)       -> ctx/neg.pt

  python -m fastframes.encode_prompts --set train,vbench,geneval,neg --device cuda:0
"""
from __future__ import annotations

import argparse
import os

from fastframes import config as C
from fastframes import model as M
from rediverse import data as D

PROBE_PROMPTS = os.path.join(D.PROMPTS_DIR, "probe_video20.txt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="train,vbench,geneval,neg")
    ap.add_argument("--vbench-ids", default=",".join(map(str, C.DEV_PROMPTS)))
    ap.add_argument("--geneval-ids", default=PROBE_PROMPTS)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    sets = a.set.split(",")
    jobs = []
    if "train" in sets:
        jobs += [(C.ctx_path("train", D.ctx_index(ci)), t) for ci, t in enumerate(D.captions())]
    if "vbench" in sets:
        vb = D.read_prompts(D.VBENCH_300)
        jobs += [(C.ctx_path("vbench", i), vb[i]) for i in D.parse_ids(a.vbench_ids)]
    if "geneval" in sets:
        ge = D.read_prompts(D.GENEVAL_553)
        jobs += [(C.ctx_path("geneval", i), ge[i]) for i in D.parse_ids(a.geneval_ids)]
    if "neg" in sets:
        jobs.append((C.neg_ctx_path(), C.NEG_PROMPT))
    todo = []
    for p, t in jobs:
        if os.path.exists(p):
            M.load_ctx(p, t)                 # asserts the cached prompt
        else:
            todo.append((p, t))
    print(f"[encode] {len(todo)}/{len(jobs)} contexts to write", flush=True)
    if not todo:
        return
    enc = M.load_text_encoder(a.device)
    for (p, t), e in zip(todo, M.encode(enc, [t for _, t in todo])):
        M.save_ctx(p, t, e)
    print("[encode] done", flush=True)


if __name__ == "__main__":
    main()
