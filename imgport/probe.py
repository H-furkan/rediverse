#!/usr/bin/env python
"""Probe the variance characteristic of every block of an imgport pair (paper Sec. 3.1, App. A).

Teacher or student gets N noises of one prompt as the input of its first denoising step: one conditional forward at
its OWN first timestep (sigma 1 for both). The probed tensor of each block is its image rows.

  python -m imgport.probe --pair flux2klein4b --arm teacher --n 200 --device cuda:0
  python -m imgport.probe --pair flux2klein4b --arm student --n 200 --device cuda:0
  python -m rediverse.probe_report --teacher <out>/probe_n200/teacher --student <out>/probe_n200/student

Default prompts: prompts/probe_video20.txt (the reference 20-prompt probe set, GenEval ids over all six categories).
Noises: the shared CPU rule of rediverse.probe (seed 1_000_000 + prompt_idx * 100003 + i), in each family's latent
layout (packed tokens for FLUX.2-klein, [C, H, W] for Z-Image).
"""
from __future__ import annotations

import argparse
import os

import torch

from imgport import core, pairs
from rediverse import probe as P
from rediverse.data import GENEVAL_553, PROMPTS_DIR, parse_ids, read_prompts

PROBE20 = PROMPTS_DIR + "/probe_video20.txt"


class Backbone:
    def __init__(self, F, arm: str, device, prompts: dict, adapter: str = None):
        self.F, self.arm, self.device = F, arm, device
        self.name, self.dtype, self.latent_shape = F.name, F.act_dtype, F.latent_shape
        self.collapsed_block = f"block{F.anchor_block:02d}" if F.anchor_block >= 0 else None
        cdir = core.ctx_dir(F, GENEVAL_553)
        core.ensure_contexts(F, prompts, cdir, device)          # text encoder freed before the transformer loads
        self._ctx = {i: core.load_context(cdir, i, t) for i, t in prompts.items()}
        self.model = F.load_transformer(arm, device)
        if adapter:
            assert arm == "student", "--adapter applies to the student"
            self.lora = core.load_lora(F, self.model, adapter)
            self.model.enable_adapters()

    def hooks(self):
        return [(f"block{i:02d}", m) for i, m in enumerate(self.F.block_modules(self.model))]

    def extract(self, name, out):
        return self.F.extract(out)

    def context(self, prompt_idx: int, text: str):
        return core.to_dev(self._ctx[prompt_idx], self.device)

    def forward(self, x, ctx):
        self.F.forward(self.model, x, ctx, 0, self.arm)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", required=True, choices=pairs.names())
    P.add_cli_args(ap, batch=8, n=200)
    ap.add_argument("--adapter", default=None, help="student only: ReDiverse-FT adapter active in the probed forward")
    a = ap.parse_args()
    F = pairs.get(a.pair)
    texts = read_prompts(GENEVAL_553)
    ids = parse_ids(a.prompt_ids) if a.prompt_ids else parse_ids(PROBE20)
    out_dir = a.out_dir or core.output_dir(F, f"probe_n{a.n}", a.arm)
    mine = [i for i in ids if i % a.num_shards == a.shard and not os.path.exists(os.path.join(out_dir, f"p{i:03d}.json"))]
    if not mine:
        print(f"[{F.name}/{a.arm} probe] nothing to do in {out_dir}")
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    bb = Backbone(F, a.arm, a.device, {i: texts[i] for i in mine}, adapter=a.adapter)
    P.run_cli(bb, a, texts, ids, out_dir, extra=dict(pair=F.name, repo=list(F.repos[a.arm]), adapter=a.adapter,
                                                    timestep=F.schedule(a.arm)["timesteps"][0], code=core.code_hash()))


if __name__ == "__main__":
    main()
