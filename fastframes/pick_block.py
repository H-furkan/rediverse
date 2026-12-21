#!/usr/bin/env python
"""Collapsed block l of FastFrames-L from the frame-0 probe records (paper App. A, "Choosing the collapsed block").

The paper picks l inside the region where the student's participation ratio drops below the teacher's, at the
block where the concentration ratio (student / teacher) makes a clear step up, such that in almost all later blocks
the student stays more concentrated than the teacher. Automated here as:

  candidates  blocks 2..37 with PR ratio < pr_max (0.8) and Conc ratio > 1 in >= 80% of the blocks from b to 37
  l           the candidate with the largest Conc-ratio step r_c[b] - r_c[b-1]
  fallbacks   the block of largest Conc ratio among PR ratio < pr_max; else the block of lowest PR ratio

The rule only proposes a block: l is chosen by eye from the printed table and ratios.png (FastFrames-L: 32), and
written with --write (frame 0 only; an existing anchor_block.txt is kept unless --force). Always writes ratios.tsv,
ratios.png and pick_block.json (the proposal and its inputs) next to the probe records.

  python -m fastframes.pick_block [--frame 0]                       # inspect
  python -m fastframes.pick_block --block <l> --write               # record the chosen l
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from fastframes import config as C
from rediverse import probe_report as PR


def pick(rows, pr_max=0.8, lo=2, hi=37, keep=0.8):
    rp = np.array([r["pr_ratio"] for r in rows]); rc = np.array([r["conc_ratio"] for r in rows])
    cand = [b for b in range(lo, hi + 1) if rp[b] < pr_max and np.mean(rc[b:hi + 1] > 1.0) >= keep]
    if cand:
        b = max(cand, key=lambda b: rc[b] - rc[b - 1])
        return b, "conc step-up inside the PR-drop region", cand
    low = [b for b in range(lo, hi + 1) if rp[b] < pr_max]
    if low:
        return max(low, key=lambda b: rc[b]), "fallback: largest Conc ratio with PR ratio < pr_max", low
    return int(np.argmin(rp[lo:hi + 1]) + lo), "fallback: lowest PR ratio", []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--pr-max", type=float, default=0.8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--write", action="store_true", help="write anchor_block.txt (frame 0 only)")
    ap.add_argument("--block", type=int, default=None, help="the chosen l (default: the rule's proposal)")
    ap.add_argument("--device", default=None, help="ignored (CPU only)")
    a = ap.parse_args()
    base = C.output_dir("probe", f"frame{a.frame:02d}")
    rows, common = PR.summarize(PR.load_arm(os.path.join(base, "teacher")), PR.load_arm(os.path.join(base, "student")))
    rows = sorted(rows, key=lambda r: int(r["block"][5:]))
    b, why, cand = pick(rows, a.pr_max)
    if a.block is not None:
        b, why = a.block, f"chosen by eye (rule proposed {b})"
    print(f"frame {a.frame}: {len(common)} prompts; ratios student / teacher")
    print(f"{'block':<9}{'PR t':>8}{'PR s':>8}{'PR s/t':>9}{'TV s/t':>9}{'Conc s/t':>10}")
    for i, r in enumerate(rows):
        mark = "  <- l" if i == b else ""
        print(f"{r['block']:<9}{r['pr_t']:>8.1f}{r['pr_s']:>8.1f}{r['pr_ratio']:>9.2f}{r['tv_ratio']:>9.2f}"
              f"{r['conc_ratio']:>10.2f}{mark}")
    print(f"l = {b} ({why}); candidates {cand}")
    PR.write_tsv(rows, os.path.join(base, "ratios.tsv"))
    with open(os.path.join(base, "pick_block.json"), "w") as f:
        json.dump(dict(frame=a.frame, block=b, rule=why, candidates=cand, pr_max=a.pr_max, prompts=common,
                       at_block={k: rows[b][k] for k in ("pr_ratio", "tv_ratio", "conc_ratio", "pr_t", "pr_s")}), f, indent=1)
    try:
        PR.plot(rows, rows[b]["block"], os.path.join(base, "ratios.png"), f"FastFrames-L frame {a.frame} ({len(common)} prompts)")
    except Exception as e:  # noqa: BLE001 - matplotlib optional
        print("plot skipped:", e)
    p = C.data_dir("anchor_block.txt")
    if a.write and a.frame == 0 and (a.force or not os.path.exists(p)):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(f"{b}\n")
        print(f"wrote {p}: {b}")
    elif a.write:
        print(f"{p} exists ({open(p).read().strip()}); not overwritten")


if __name__ == "__main__":
    main()
