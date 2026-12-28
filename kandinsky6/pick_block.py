"""Ratio table and a rule-based proposal for the collapsed block l (paper App. A).

The rule of the other video models looks for blocks where the student's participation ratio PR falls below 0.8 of the
teacher's. Here it finds none: with N = 100 noises PR cannot exceed N - 1 = 99, and in blocks 40 to 56, where the student
departs from the teacher, the teacher's PR is close to that cap (above 94), so the PR ratio can hardly show a drop. The
proposal then comes from the concentration ratio alone:

  candidates  blocks b in 2..57 where the teacher's PR is above 0.9 x its cap and the Conc ratio (student / teacher) stays above 1,
              beyond its 95 % interval, in at least 80 % of the blocks from b to 57
  l           the candidate with the largest step of the Conc ratio, r[b] - r[b-1]
This gives l = 55: Conc ratio 1.59, up 0.13 from block 54, the largest step below the output head (total variance ratio
1.47, PR ratio 0.93). It is weaker evidence than a clear PR drop; before training, injecting the teacher's block-55 rows
into the student's first step (two prompts, 8 clips each) restored the teacher's diversity, which supports the choice.
Writes ratios.tsv, ratios.png and pick_block.json next to the probe records (outputs/kandinsky6-pdd/probe/).

  python -m kandinsky6.pick_block
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from kandinsky6 import config as C
from rediverse import probe_report as PR


def pick(rows, pr_cap: float, lo: int = 2, hi: int | None = None):
    """(block, reason, candidates)."""
    hi = len(rows) - 3 if hi is None else hi
    rp, rc = (np.array([r[k] for r in rows]) for k in ("pr_ratio", "conc_ratio"))
    steepest = lambda blocks: max(blocks, key=lambda q: rc[q] - rc[q - 1])
    cand = [q for q in range(lo, hi + 1) if rp[q] < 0.8 and (rc[q:hi + 1] > 1.0).mean() >= 0.8]
    if cand:
        return steepest(cand), "largest step of the Conc ratio inside the PR drop", cand
    above = rc - np.nan_to_num(np.array([r["conc_ci"] for r in rows])) > 1.0
    cand = [q for q in range(lo, hi + 1) if above[q] and above[q:hi + 1].mean() >= 0.8 and rows[q]["pr_t"] > 0.9 * pr_cap]
    if cand:
        return steepest(cand), "largest step of the Conc ratio (PR close to its N - 1 cap)", cand
    return None, "no collapse at the first step", []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default=None, help="unused (accepted so that every stage takes --device)")
    ap.parse_args(argv)
    base = C.output_dir("probe")
    T, S = (PR.load_arm(os.path.join(base, arm)) for arm in ("teacher", "student"))
    rows, common = PR.summarize(T, S)
    cap = next(iter(T[common[0]].values()))["pr_cap"]
    b, why, cand = pick(rows, cap)
    print(f"{len(common)} prompts in both arms; ratios student / teacher (mean of the per-prompt ratios); PR cap {cap}")
    print(f"{'block':<9}{'PR t':>8}{'PR s':>8}{'PR s/t':>8}{'TV s/t':>8}{'Conc s/t':>10}{'step':>8}")
    for i, r in enumerate(rows):
        step = r["conc_ratio"] - rows[i - 1]["conc_ratio"] if i else 0.0
        print(f"{r['block']:<9}{r['pr_t']:>8.1f}{r['pr_s']:>8.1f}{r['pr_ratio']:>8.2f}{r['tv_ratio']:>8.2f}{r['conc_ratio']:>10.2f}"
              f"{step:>+8.2f}{'  <- proposal' if i == b else ''}")
    print(f"l = {b} ({why}); candidates {cand}")
    PR.write_tsv(rows, os.path.join(base, "ratios.tsv"))
    if b is not None:
        PR.plot(rows, rows[b]["block"], os.path.join(base, "ratios.png"), f"Kandinsky 6.0 FastGen-PDD ({len(common)} prompts)")
    with open(os.path.join(base, "pick_block.json"), "w") as f:
        json.dump(dict(proposal=b, reason=why, candidates=cand, pr_cap=cap, prompts=sorted(common)), f, indent=1)


if __name__ == "__main__":
    main()
