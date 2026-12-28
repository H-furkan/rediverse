#!/usr/bin/env python
"""ReDiverse-FT target bank: the teacher's block-45 video rows at its forward TAU = 6, for the 20 training prompts x 20
latents of the H3 recipe (h3.model.teacher_states, the function behind the bank of h3/).

  python -m h3.encode_prompts --set train          # text contexts of the 20 training prompts
  python -m h3pdd.build_targets                     # one worker per GPU; give each its own --offset

Writes <REDIVERSE_DATA>/minimax-h3-pdd/targets/b45_k6/p{idx:03d}_s{i}.pt = {prompt_idx, seed, latent [24, 37, 48, 84]
float32, target [37296, 5376] bf16, block, k, base, code, ...}, 415 MB each, 166 GB in all, and manifest.json. Entries are
claimed atomically; a worker ends only when the whole bank exists.
"""
from __future__ import annotations

import argparse
import os

import torch

from h3 import config as C
from h3 import model as H
from h3pdd import arms as A
from h3pdd import config as P
from h3pdd import model as M
from h3pdd.generate import drain
from rediverse import data


def entry_file(block: int, p: int, i: int) -> str:
    return os.path.join(P.target_dir(block), f"p{p:03d}_s{i}.pt")


def provenance(block: int, ctx) -> dict:
    return dict(block=block, teacher_steps=C.STEPS["teacher"], base=f"{P.BASE_REPO}@{P.BASE_REVISION}", frames=H.NUM_FRAMES,
                stream="video rows (tail slice)", seed_rule="1_000_000 + p * 100003 + i", code=P.code_hash(),
                **A.check_tau(ctx))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", type=int, default=P.ANCHOR_BLOCK)
    ap.add_argument("--offset", type=int, default=0, help="start position in the entry list, so workers do not race")
    ap.add_argument("--prompt-ids", default="", help="subset (smoke tests); default: the 20 training prompts")
    ap.add_argument("--n-latents", type=int, default=C.FT_LATENTS_PER_PROMPT)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    ids = data.parse_ids(a.prompt_ids) if a.prompt_ids else C.ft_prompt_ids()
    ctxs = {p: M.train_context(p) for p in ids}
    prov = provenance(a.block, ctxs[ids[0]])
    P.agree(os.path.join(P.target_dir(a.block), "manifest.json"), dict(prov, prompts=ids, n_latents=a.n_latents))
    work = [(p, i) for i in range(a.n_latents) for p in ids]
    o = a.offset % len(work)
    work = work[o:] + work[:o]
    todo = [(entry_file(a.block, *w), w) for w in work]
    if all(os.path.exists(f) for f, _ in todo):
        print("[h3pdd] bank complete", flush=True)
        return
    H.BLOCK = a.block                            # the block h3.model.teacher_states reads
    teacher = M.load_base(a.device)

    def one(f, w):
        p, i = w
        x0 = H.train_latent(p, i)
        h = H.teacher_states(teacher, x0[None], ctxs[p], a.device, [P.TAU])[0][P.TAU][0].contiguous().cpu()
        assert h.shape == (H.NUM_VIDEO_ROWS, C.HIDDEN) and torch.isfinite(h).all()
        torch.save(dict(prompt_idx=p, seed=i, latent=x0.contiguous(), target=h, **prov), f"{f}.{os.getpid()}.tmp")
        os.replace(f"{f}.{os.getpid()}.tmp", f)
    drain(todo, one, "bank")


if __name__ == "__main__":
    main()
