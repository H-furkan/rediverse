"""Probe the variance characteristic of the 60 fused blocks at the student's first step (paper App. A).

Teacher and student get the same N noises of a prompt as the input of the student's first sampler call (sigma 1,
conditional only, one forward each). Probed tensor of a block: its video rows on latent frames 0, 10, 20, 30 at spatial
stride 2, i.e. 4 x 15 x 27 = 1620 of the 50,220 rows (6.6 M values per block, so that all 60 blocks fit in one pass).
The forward itself is the full 121-frame first step. The initial audio latent is fixed per prompt, the same for all N
noises and both arms.

  python -m kandinsky6.probe --arm teacher|student [--prompt-ids 0,27,...] [--n 100]
  python -m kandinsky6.pick_block                      # ratio table, ratios.png, rule-based proposal for l
Records: outputs/kandinsky6-pdd/probe/<arm>/p###.json (rediverse.probe format). The block was chosen from the 10 prompts of
PROBE_PROMPTS with N = 100 (about 35 min per prompt for the student and 60 min for the teacher on one RTX PRO 6000).
"""
from __future__ import annotations

import argparse

from kandinsky6 import config as C
from kandinsky6 import model as M
from rediverse import probe as P
from rediverse import seeds
from rediverse.data import GENEVAL_553, parse_ids, read_prompts

PROBE_PROMPTS = "0,27,63,131,199,239,313,381,450,518"        # every second prompt of prompts/probe_video20.txt (GenEval ids)
PROBE_N, FRAMES, STRIDE = 100, (0, 10, 20, 30), 2


class Backbone:
    name, dtype, collapsed_block = C.BACKBONE, M.DTYPE, f"block{C.ANCHOR_BLOCK:02d}"

    def __init__(self, arm: str, device):
        cfg = M.fastgen_config()
        M.check_gpu(device)
        if M.is_cuda(device):
            M.set_backend(cfg)
        self.arm, self.device = arm, device
        self.latent_shape = tuple(C.LATENT_SHAPE[1:])
        _, t, h, w = self.latent_shape
        self.grid = (t, h // 2, w // 2)                       # patch 1 x 2 x 2
        self.net = M.load_student(device, cfg)[0] if arm == "student" else M.load_teacher(device, cfg)
        self.net.requires_grad_(False)
        self.first = M.StudentFirstStep(self.net, M.sampler(cfg)) if arm == "student" else None

    def hooks(self):
        return [(f"block{i:02d}", b) for i, b in enumerate(self.net.transformer.visual_transformer_blocks)]

    def extract(self, name, out):
        h = out[0].reshape(-1, *self.grid, out[0].shape[-1])[:, list(FRAMES), ::STRIDE, ::STRIDE]
        return h.reshape(h.shape[0], -1)

    def context(self, i: int, text: str):
        ctx = M.load_ctx("probe", i)
        assert ctx["text"] == text, (ctx["text"], text)
        audio = seeds.cpu_randn(seeds.h3_train_audio_seed(i), (1, C.AUDIO_CHANNELS, C.AUDIO_LENGTH)).to(M.DTYPE)
        return ctx, audio.to(self.device)

    def forward(self, x, ctx):
        assert x.shape[0] == 1, "batch 1 (the contexts are batch 1)"
        last = [C.N_BLOCKS - 1]
        if self.arm == "student":
            return self.first(ctx[0], x, ctx[1], last)
        return M.teacher_read(self.net, ctx[0], M.on_device(self.net, x, ctx[1]), 1, last)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_cli_args(ap, batch=1, n=PROBE_N)
    a = ap.parse_args(argv)
    P.run_cli(Backbone(a.arm, a.device), a, read_prompts(GENEVAL_553), parse_ids(a.prompt_ids or PROBE_PROMPTS),
              a.out_dir or C.output_dir("probe", a.arm),
              extra=dict(rows="video rows of the fused block", latent_frames=list(FRAMES), stride=STRIDE, code=C.code_hash()))


if __name__ == "__main__":
    main()
