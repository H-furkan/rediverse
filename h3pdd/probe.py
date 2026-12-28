#!/usr/bin/env python
"""Step-1 probe: variance of every block's video rows over N noises of one prompt, first forward at sigma 1
(rediverse.probe). Both arms run on the released base, with the same noises: the base alone first (teacher), then the same
weights with the PDD LoRA bound (student).

  python -m h3.encode_prompts --set train --prompt-ids 0,13,27,34
  python -m h3pdd.probe                       -> outputs/minimax-h3-pdd/probe/{teacher,student}/p{idx:03d}.json
  python -m h3pdd.probe --report              -> outputs/minimax-h3-pdd/probe/{ratios.tsv,ratios.png,pick_block.json}

--stride s keeps every s-th of the 37,296 video rows. The default 61 leaves 612 rows x 5,376 = 3.3 M features per block
and needs about 25 GB of host memory; 25 min per prompt for both arms. The participation ratio (PR) is capped at N - 1.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from h3 import config as C
from h3 import model as H
from h3pdd import config as P
from h3pdd import model as M
from rediverse import probe
from rediverse.data import GENEVAL_553, parse_ids, read_prompts


class Backbone:
    name, collapsed_block = "minimax-h3-pdd", f"block{P.ANCHOR_BLOCK:02d}"

    def __init__(self, arm, model, device, stride):
        self.arm, self.model, self.device, self.stride = arm, model, device, stride
        self.dtype, self.latent_shape = H.DTYPE, H.latent_shape()
        self.steps = C.STEPS["teacher"] if arm == "teacher" else P.STEPS

    def hooks(self):
        return [(f"block{i:02d}", b) for i, b in enumerate(self.model.transformer_blocks)]

    def extract(self, _name, out):
        return out[:, -H.NUM_VIDEO_ROWS::self.stride, :]

    def context(self, i, text):
        ctx = M.train_context(i)
        assert ctx["prompt"] == text, ctx["prompt"]
        return H.dev_ctx(ctx, self.device), H.Schedule(self.steps, ctx, self.device)

    def forward(self, x, ctx):
        d, sched = ctx
        assert sched.sigmas[0] == 1.0
        try:
            H.forward_at(self.model, H.pack(x), d["audio_rows"].unsqueeze(0), d, sched, 0)
        finally:
            if self.arm == "student":                      # a full forward advances PAI's head switch
                self.model._pdd_step_arm.index = 0
                self.model._pdd_step_arm.arm(0)


def verdict(rows, cap: int, lo: int = 2):
    """(verdict, proposed block, candidates) from the student / teacher ratios of all blocks.
    GO: PR ratio < 0.8, and Conc ratio > 1 in >= 80 % of the later blocks. SATURATED: the teacher's PR is above 0.9 of its
    cap N - 1, so PR cannot tell, but the Conc ratio is above 1 beyond its 95 % CI in >= 80 % of the later blocks. Else
    NO-GO. The proposal is the candidate with the largest step of the Conc ratio."""
    hi = len(rows) - 3                                       # 47 of the 50 blocks (0-based)
    rp, rc = np.array([r["pr_ratio"] for r in rows]), np.array([r["conc_ratio"] for r in rows])
    above = rc - np.nan_to_num(np.array([r["conc_ci"] for r in rows])) > 1.0
    go = [b for b in range(lo, hi + 1) if rp[b] < 0.8 and np.mean(rc[b:hi + 1] > 1.0) >= 0.8]
    sat = [b for b in range(lo, hi + 1) if above[b] and above[b:hi + 1].mean() >= 0.8 and rows[b]["pr_t"] > 0.9 * cap]
    for name, cand in (("GO", go), ("SATURATED", sat)):
        if cand:
            return name, max(cand, key=lambda b: rc[b] - rc[b - 1]), cand
    return "NO-GO", None, []


def report(base: str):
    """Verdict, table and figure of base/{teacher,student}."""
    from rediverse import probe_report as R
    T, S = R.load_arm(os.path.join(base, "teacher")), R.load_arm(os.path.join(base, "student"))
    rows, common = R.summarize(T, S)
    cap = next(iter(T[common[0]].values()))["pr_cap"]
    v, b, cand = verdict(rows, cap)
    each = {}
    for p in common:
        v1, b1, c1 = verdict(R.summarize({p: T[p]}, {p: S[p]})[0], cap)
        each[f"p{p:03d}"] = [v1, b1, len(c1)]
    with open(os.path.join(base, "pick_block.json"), "w") as f:
        json.dump(dict(verdict=v, rule_block=b, candidates=cand, pr_cap=cap, prompts=common, per_prompt=each, rows=rows),
                  f, indent=1, default=float)
    R.write_tsv(rows, os.path.join(base, "ratios.tsv"))
    print(f"{'block':<9}{'PR t':>7}{'PR s':>7}{'PR s/t':>8}{'TV s/t':>8}{'Conc s/t':>16}{'step':>8}   (PR cap {cap}, {len(common)} prompts)")
    for i, r in enumerate(rows):
        step = r["conc_ratio"] - rows[i - 1]["conc_ratio"] if i else 0.0
        print(f"{r['block']:<9}{r['pr_t']:>7.1f}{r['pr_s']:>7.1f}{r['pr_ratio']:>8.2f}{r['tv_ratio']:>8.2f}{r['conc_ratio']:>9.2f} +-{r['conc_ci']:<5.2f}"
              f"{step:>+8.2f}{'  <- ' + v if i == b else ''}")
    print(f"[probe] {v}: rule block {b}; candidates {cand}; per prompt {each}", flush=True)
    R.plot(rows, rows[b if b is not None else -1]["block"], os.path.join(base, "ratios.png"),
           f"MiniMax-H3 PDD: student / teacher ({len(common)} prompts)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true", help="table, figure and proposed block from the finished records")
    ap.add_argument("--prompt-ids", default=",".join(map(str, P.PROBE_IDS)), help="GenEval ids")
    ap.add_argument("--n", type=int, default=64, help="noises per prompt")
    ap.add_argument("--batch-size", type=int, default=1, help="noises per forward")
    ap.add_argument("--stride", type=int, default=61)
    ap.add_argument("--ram-gb", type=float, default=24.0, help="host-memory budget for staged activations")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    a.shard, a.num_shards = 0, 1                  # read by rediverse.probe.run_cli; split the work with --prompt-ids
    if a.report:
        return report(P.probe_dir())
    P.agree(P.probe_dir("manifest.json"), dict(n=a.n, stride=a.stride, base=f"{P.BASE_REPO}@{P.BASE_REVISION}",
                                               student=f"{P.ACC_REPO}@{P.ACC_REVISION}", code=P.code_hash()))
    prompts, ids, model = read_prompts(GENEVAL_553), parse_ids(a.prompt_ids), None
    for arm in ("teacher", "student"):
        a.arm = arm
        if model is None:
            model = M.load_base(a.device)
        if arm == "student":
            info = M.apply_pdd(model, a.device)
            print("[probe] pdd", {k: v for k, v in info.items() if k in ("nfe", "lora_modules", "tensors")}, flush=True)
        probe.run_cli(Backbone(arm, model, a.device, a.stride), a, prompts, ids, P.probe_dir(arm),
                      extra=dict(stride=a.stride, sigma_in=1.0, code=P.code_hash(), base=f"{P.BASE_REPO}@{P.BASE_REVISION}",
                                 student=f"{P.ACC_REPO}@{P.ACC_REVISION}" if arm == "student" else None,
                                 audio_seed_rule="424243 + prompt_idx"))


if __name__ == "__main__":
    main()
