#!/usr/bin/env python
"""Probe the variance characteristic of every FastFrames-L / causal-teacher block (paper Sec. 3.1).

Each arm gets N noises of one prompt as the input of its first forward of latent frame `--frame` (t = 1000,
conditional only, no sampler step). The probed tensor of each of the 40 blocks is its output on that frame's
1,560 tokens (D = 7.99 M).

  frame 0   no context (the paper's step-1 probe).
  frame f   both arms attend to the same clean history: latent frames 0..f-1 of the student's clip 0 of the
            prompt (student_rollout from wan_eval_seed-style noise of index 900 + prompt), written into each
            model's own KV cache by its t = 0 pass. Only the noise of frame f varies over the N samples.

  python -m fastframes.probe --arm student --device cuda:0                # 20 GenEval probe prompts, N = 200
  python -m fastframes.probe --arm teacher --frame 4 --device cuda:0
  python -m fastframes.pick_block [--frame f]                            # per-block ratio table, TSV and plot
"""
from __future__ import annotations

import argparse
import os

import torch

from fastframes import config as C
from fastframes import model as M
from rediverse import probe as P
from rediverse.data import GENEVAL_553, PROMPTS_DIR, parse_ids, read_prompts
from rediverse.seeds import prompt_seed

PROBE_PROMPTS = os.path.join(PROMPTS_DIR, "probe_video20.txt")
BATCH = 8
PREFIX_SAMPLE = 900               # the student clip that provides the history of the frame > 0 probes


def prefix_path(prompt_idx: int) -> str:
    return C.data_dir("probe_prefix", f"g{prompt_idx:03d}.pt")


class Backbone:
    name = C.BACKBONE
    dtype = M.DTYPE

    def __init__(self, arm: str, device, frame: int = 0, block: int = None):
        self.arm, self.device, self.frame = arm, device, frame
        self.collapsed_block = f"block{block:02d}" if block is not None else "block-1"
        self.latent_shape = (1, 16, *C.LATENT_HW)
        if arm == "student":
            self.pipe = M.load_student(device)
            self.dit = self.pipe.dit
        else:
            self.pipe = None
            self.dit = M.load_teacher(device)
        self.e0, self.eh = M.time_cond(self.dit, C.T_FIRST, device)

    def hooks(self):
        return [(f"block{i:02d}", b) for i, b in enumerate(self.dit.blocks)]

    @staticmethod
    def extract(name, out):
        return out

    def ensure_prefix(self, prompt_idx, emb):
        """Student clip latents of the history (written by the student arm, read by the teacher arm)."""
        p = prefix_path(prompt_idx)
        if self.pipe is None:                       # teacher: the student arm writes the history (waits <= 2 h)
            import time
            for _ in range(240):
                if os.path.exists(p):
                    break
                time.sleep(30)
        if os.path.exists(p):
            return torch.load(p)
        assert self.pipe is not None, f"{p} missing: run the student probe of frame {self.frame} first"
        noise, trans = M.clip_noise(prompt_seed(prompt_idx, PREFIX_SAMPLE))
        lat, _, _ = M.student_rollout(self.pipe, emb, noise, trans, intervene_frames=())
        os.makedirs(os.path.dirname(p), exist_ok=True)
        torch.save(lat.cpu(), p + ".tmp")
        os.replace(p + ".tmp", p)
        return lat.cpu()

    @torch.no_grad()
    def context(self, prompt_idx: int, text: str) -> dict:
        emb = M.load_ctx(C.ctx_path("geneval", prompt_idx), text)
        dev, f = self.device, self.frame
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            tc = M.text_cache(self.dit, [emb])
            prefix = None
            if f > 0:
                lat = self.ensure_prefix(prompt_idx, emb).to(dev)
                cache = M.kv_cache(self.dit, f, 1, dev)
                e_zero = M.time_cond(self.dit, 0.0, dev)
                for j in range(f):
                    self.dit.forward_frame(lat[:, j:j + 1], *e_zero, tc, cache, j)
                prefix = cache
        return dict(tc=tc, prefix=prefix)

    @torch.no_grad()
    def forward(self, x, ctx):
        b, f, dev = x.shape[0], self.frame, self.device
        tc = [{k: v.expand(b, *v.shape[1:]).contiguous() for k, v in c.items()} for c in ctx["tc"]]
        cache = M.kv_cache(self.dit, f + 1, b, dev)
        if ctx["prefix"] is not None:
            n = f * C.FRAME_TOKENS
            for c, p in zip(cache, ctx["prefix"]):
                c["k"][:, :n] = p["k"]
                c["v"][:, :n] = p["v"]
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            self.dit.forward_frame(x, self.e0, self.eh, tc, cache, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_cli_args(ap, batch=BATCH, n=C.PROBE_N)
    ap.add_argument("--frame", type=int, default=0, help="latent frame whose first forward is probed")
    a = ap.parse_args()
    prompts = read_prompts(GENEVAL_553)
    ids = parse_ids(a.prompt_ids or PROBE_PROMPTS)
    bb = Backbone(a.arm, a.device, a.frame, C.ANCHOR_BLOCK if C.ANCHOR_BLOCK >= 0 else None)
    P.run_cli(bb, a, prompts, ids, a.out_dir or C.output_dir("probe", f"frame{a.frame:02d}", a.arm),
              extra=dict(timestep=C.T_FIRST, frame=a.frame, prefix_sample=PREFIX_SAMPLE if a.frame else None))


if __name__ == "__main__":
    main()
