"""Probe the variance characteristic of every HunyuanVideo-1.5 MMDiT block (paper App. A).

Teacher (480p_t2v) or the lightx2v student gets N noises of one probe prompt as the input of the student's first
forward: the full 81-frame latent at t = 1000, conditional only, one forward through our compacted path
(hunyuan.model.denoise, the parity-checked forward), no sampler step. Probed tensor of each of the 54 blocks: its
VIDEO rows only (the text rows of the joint stream are excluded), restricted to the tokens of latent frames
PROBE_FRAMES (all 30 x 53 positions of each), D = 5 x 1590 x 2048 = 16.3 M per block (the full 21 frames would be
68 M, 27 GB per block at N = 200). The forward itself is the unchanged 81-frame first step.

  python -m hunyuan.probe --arm teacher|student [--shard t --num-shards n]
  python -m hunyuan.pick_block                      # ratio table, ratios.png, rule-based proposal for l
Records: outputs/hunyuan15/probe/<arm>/p###.json (rediverse.probe format), N = 200 on prompts/probe_video20.txt
(contexts: hunyuan.encode_prompts --set probe). About 25 min per prompt and arm on one RTX PRO 6000 (the released
probe ran as 2 jobs of 10 prompts per arm, ~3.9 h each); 150 GB of host RAM for the staged activations.
"""
from __future__ import annotations

import argparse
import os

import torch

from hunyuan import config as C
from hunyuan import model as M
from rediverse import probe as P
from rediverse.data import GENEVAL_553, PROMPTS_DIR, parse_ids, read_prompts

PROBE_PROMPTS = os.path.join(PROMPTS_DIR, "probe_video20.txt")
PROBE_N = 200
PROBE_FRAMES = (0, 5, 10, 15, 20)       # latent frames whose video rows are probed
T_FIRST = 1000.0                        # the student's first timestep (both arms)
RAM_GB = 150.0


class Backbone:
    name = C.BACKBONE
    dtype = M.DTYPE
    collapsed_block = None

    def __init__(self, arm: str, device, frames=PROBE_FRAMES):
        self.device = device
        self.latent_shape = C.LATENT_SHAPE
        self.model = M.load_transformer(arm, device)
        f_tok = C.LATENT_SHAPE[2] * C.LATENT_SHAPE[3]                     # 1590 tokens per latent frame
        self.idx = torch.cat([torch.arange(f * f_tok, (f + 1) * f_tok) for f in frames]).to(device)
        self._ctx = {}

    def load_contexts(self, ids, texts):
        for i in ids:
            c = M.load_ctx(C.ctx_path("probe", i), self.device)
            assert c["text"] == texts[i], (c["text"], texts[i])
            self._ctx[i] = c

    def hooks(self):
        return [(f"block{i:02d}", b) for i, b in enumerate(self.model.transformer_blocks)]

    def extract(self, name, out):
        h = out[0] if isinstance(out, tuple) else out          # (video, text) of the joint block: video rows only
        assert h.shape[1] == C.TOKENS, h.shape
        return h.index_select(1, self.idx)

    def context(self, prompt_idx: int, text: str) -> dict:
        return self._ctx[prompt_idx]

    def forward(self, x, ctx):
        assert x.shape[0] == 1, "batch 1 (compacted forward)"
        M.denoise(self.model, x, T_FIRST, ctx)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_cli_args(ap, batch=1, n=PROBE_N)
    a = ap.parse_args()
    a.ram_gb = RAM_GB if a.ram_gb == P.RAM_BUDGET_GB else a.ram_gb
    assert a.batch_size == 1, "batch 1 only"
    prompts = read_prompts(GENEVAL_553)
    ids = parse_ids(a.prompt_ids or PROBE_PROMPTS)
    bb = Backbone(a.arm, a.device)
    bb.load_contexts(ids, prompts)
    P.run_cli(bb, a, prompts, ids, a.out_dir or C.output_dir("probe", a.arm),
              extra=dict(timestep=T_FIRST, frames=C.FRAMES, probe_latent_frames=list(PROBE_FRAMES),
                         rows="video only", forward="hunyuan.model.denoise (compacted)", code=M.code_hash(),
                         student_shift=C.STUDENT_SHIFT))


if __name__ == "__main__":
    main()
