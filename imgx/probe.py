#!/usr/bin/env python
"""Step-1 probe of every block of a pair (paper Sec. 3.1, App. A): imgport.probe's Backbone (read-only import)
with the imgx registry and code hash. One conditional forward at the arm's own first timestep (sigma 1 for every pair
here) from the shared probe noises (rediverse.probe); probed tensor = the block's image rows.

  python -m imgw.probe --pair mosssft8 --arm teacher --n 200 --batch-size 1   (imgw binds its registry into this module)
  python -m imgw.probe --pair mosssft8 --arm student --n 200 --batch-size 1
  python -m rediverse.probe_report --teacher <out>/probe_n200/teacher --student <out>/probe_n200/student
"""
from __future__ import annotations

import argparse
import os

import torch

from imgport.probe import PROBE20, Backbone
from imgx import core, pairs
from rediverse import probe as P
from rediverse.data import GENEVAL_553, parse_ids, read_prompts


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
                                                    timestep=F.schedule(a.arm)["timesteps"][0], code=core.code_hash(),
                                                    family=F.meta() if hasattr(F, "meta") else {}))


if __name__ == "__main__":
    main()
