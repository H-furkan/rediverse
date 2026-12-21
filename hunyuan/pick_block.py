"""Ratio table and a rule-based proposal for the collapsed block l (paper App. A; fastframes.pick_block's rule).

  candidates  blocks 2..HI with PR ratio < pr_max (0.8) and Conc ratio > 1 in >= 80% of the blocks from b to HI
  proposal    the candidate with the largest Conc-ratio step r_c[b] - r_c[b-1]
  fallbacks   largest Conc ratio among PR ratio < pr_max; else lowest PR ratio
The rule only proposes; l is chosen by eye from the table. On HunyuanVideo-1.5 the rule finds no candidate (the
teacher's PR sits at 193-199, near the N - 1 = 199 cap, so the PR ratios understate the drop) and falls back to 46;
l = 43 was chosen (config.ANCHOR_BLOCK): the largest Conc-ratio step of the model (+0.29), PR ratio 0.91 -> 0.84.
Writes ratios.tsv, ratios.png and pick_block.json next to the probe records (outputs/hunyuan15/probe/).

  python -m hunyuan.pick_block
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from hunyuan import config as C
from rediverse import probe_report as PR

HI = C.N_BLOCKS - 3          # 51: the last blocks feed the output head


def pick(rows, pr_max=0.8, lo=2, hi=HI, keep=0.8):
    rp = np.array([r["pr_ratio"] for r in rows]); rc = np.array([r["conc_ratio"] for r in rows])
    cand = [b for b in range(lo, hi + 1) if rp[b] < pr_max and np.mean(rc[b:hi + 1] > 1.0) >= keep]
    if cand:
        return max(cand, key=lambda b: rc[b] - rc[b - 1]), "conc step-up inside the PR-drop region", cand
    low = [b for b in range(lo, hi + 1) if rp[b] < pr_max]
    if low:
        return max(low, key=lambda b: rc[b]), "fallback: largest Conc ratio with PR ratio < pr_max", low
    return int(np.argmin(rp[lo:hi + 1]) + lo), "fallback: lowest PR ratio", []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default=None, help="unused (accepted so every stage takes --device)")
    a = ap.parse_args()
    base = C.output_dir("probe")
    rows, common = PR.summarize(PR.load_arm(os.path.join(base, "teacher")), PR.load_arm(os.path.join(base, "student")))
    names = [r["block"] for r in rows]
    assert names == [f"block{i:02d}" for i in range(C.N_BLOCKS)], names[:3]
    b, why, cand = pick(rows)
    PR.write_tsv(rows, os.path.join(base, "ratios.tsv"))
    PR.plot(rows, f"block{b:02d}", os.path.join(base, "ratios.png"), f"HunyuanVideo-1.5 / lightx2v ({len(common)} prompts)")
    print(f"{len(common)} prompts in both arms; ratios student / teacher (mean of per-prompt ratios)")
    print(f"{'block':<9}{'PR t':>8}{'PR s':>8}{'PR s/t':>8}{'TV s/t':>8}{'Conc s/t':>9}{'dConc':>7}")
    prev = None
    for r in rows:
        d = r["conc_ratio"] - prev if prev is not None else float("nan")
        prev = r["conc_ratio"]
        mark = "  <- proposal" if r["block"] == f"block{b:02d}" else ""
        print(f"{r['block']:<9}{r['pr_t']:>8.1f}{r['pr_s']:>8.1f}{r['pr_ratio']:>8.2f}{r['tv_ratio']:>8.2f}"
              f"{r['conc_ratio']:>9.2f}{d:>+7.2f}{mark}")
    res = dict(proposal=b, reason=why, candidates=cand, prompts=len(common), hi=HI)
    with open(os.path.join(base, "pick_block.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
