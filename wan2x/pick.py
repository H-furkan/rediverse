#!/usr/bin/env python
"""Ratio table and an l proposal from a wan2x probe (teacher / student record dirs), with the rule of the FastFrames
port (candidates = blocks with PR ratio < 0.8 whose Conc ratio stays > 1 in >= 80% of the later blocks; l = the
candidate with the largest Conc-ratio step; fallbacks: the largest Conc ratio with PR ratio < 0.8, else the lowest PR
ratio). The rule only proposes; l is chosen from the table (paper App. A), as in every port. Prints a markdown table
and writes the proposal JSON.

  python -m wan2x.pick --teacher <dir> --student <dir> --out <json>
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from rediverse import probe_report as PR


def pick(rows, pr_max=0.8, lo=2, hi=None, keep=0.8):
    """(block index, reason, candidates) of the rule above over rows[lo..hi] (hi default: the last block)."""
    hi = len(rows) - 1 if hi is None else hi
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pr-max", type=float, default=0.8)
    a = ap.parse_args()
    rows, common = PR.summarize(PR.load_arm(a.teacher), PR.load_arm(a.student))
    n = len(rows)
    b, why, cand = pick(rows, pr_max=a.pr_max, lo=2, hi=n - 1)
    print(f"{len(common)} prompts; ratios student / teacher (mean of per-prompt ratios, +- 95% CI)\n")
    print("| block | PR t | PR s | PR s/t | TV s/t | Conc s/t | Conc step |\n|---|---:|---:|---:|---:|---:|---:|")
    for i, r in enumerate(rows):
        step = r["conc_ratio"] - rows[i - 1]["conc_ratio"] if i else float("nan")
        mark = " **<- proposal**" if i == b else (" (cand)" if i in cand else "")
        print(f"| {r['block']}{mark} | {r['pr_t']:.1f} | {r['pr_s']:.1f} | {r['pr_ratio']:.2f} +-{r['pr_ci']:.2f} | "
              f"{r['tv_ratio']:.2f} +-{r['tv_ci']:.2f} | {r['conc_ratio']:.2f} +-{r['conc_ci']:.2f} | {step:+.2f} |")
    print(f"\nproposal: {rows[b]['block']} ({why}); candidates {[rows[c]['block'] for c in cand]}")
    with open(a.out, "w") as f:
        json.dump(dict(proposal=rows[b]["block"], index=b, rule=why, candidates=[rows[c]["block"] for c in cand],
                       n_prompts=len(common), rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
