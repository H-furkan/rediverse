#!/usr/bin/env python
"""ReDiverse-TF directions per VBench prompt: the top-8 principal directions of the teacher's block-45 video rows at its
forward TAU = 6 over 25 rollouts (h3.estimate_directions.estimate). Optional steering; the released setting does not use it.

  python -m h3.encode_prompts --set vbench --prompt-ids 0,50
  python -m h3pdd.estimate_directions --prompt-ids 0,50
  -> <REDIVERSE_DATA>/minimax-h3-pdd/directions/b45_k6/v{idx:03d}.pt (3.2 GB per prompt)

About 28 min and 55 GB of host memory per prompt. Several workers can share the directory: prompts are claimed atomically.
"""
from __future__ import annotations

import argparse
import os

from h3 import config as C
from h3 import model as H
from h3.estimate_directions import direction_meta, estimate
from h3pdd import arms as A
from h3pdd import config as P
from h3pdd import model as M
from h3pdd.generate import drain
from rediverse import data
from rediverse.directions import direction_file, save_directions


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", type=int, default=P.ANCHOR_BLOCK)
    ap.add_argument("--prompt-ids", default=",".join(map(str, P.DEV_IDS)))
    ap.add_argument("--n-lat", type=int, default=C.N_DIRECTION_SAMPLES, help="teacher rollouts per prompt")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    ids, texts, out = data.parse_ids(a.prompt_ids), data.read_prompts(data.VBENCH_300), P.direction_dir(a.block)
    os.makedirs(out, exist_ok=True)
    ctxs = {i: M.context(i) for i in ids}
    assert all(ctxs[i]["prompt"] == texts[i] for i in ids)
    prov = dict(A.check_tau(ctxs[ids[0]]), base=f"{P.BASE_REPO}@{P.BASE_REVISION}", code=P.code_hash())
    P.agree(os.path.join(out, "manifest.json"), dict(prov, block=a.block, n_lat=a.n_lat))
    prov.pop("k")
    todo = [(direction_file(out, i, "v"), i) for i in ids]
    if all(os.path.exists(f) for f, _ in todo):
        print("[h3pdd] directions complete", flush=True)
        return
    H.BLOCK = a.block                            # the block h3.model.teacher_states reads
    teacher = M.load_base(a.device)

    def one(f, i):
        U, s, ev, idx = estimate(teacher, ctxs[i], i, a.device, P.TAU, a.n_lat)
        r = save_directions(f, U, s, ev, **direction_meta(i, texts[i], P.TAU, idx), **prov)
        print(f"[h3pdd] v{i:03d} s1 {float(s[0]):.4g} s8 {float(s[-1]):.4g} pc1_share {r['pc1_share']:.3f}", flush=True)
    drain(todo, one, "directions", claim_s=3600, wait_s=7200)


if __name__ == "__main__":
    main()
