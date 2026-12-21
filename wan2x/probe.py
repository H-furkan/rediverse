#!/usr/bin/env python
"""Probe the variance characteristic of every block for a wan2x teacher / student (paper Sec. 3.1, App. A), with the
shared driver rediverse.probe (N noises per prompt, conditional branch, first denoising step, every block's full
output = all video tokens x dim, Gram statistics).

First-step inputs follow each model's own contract on the SAME noises eps (rediverse.probe seed rule):
  teacher        eps at the first UniPC-50 timestep of the repo schedule (999 for Wan2.1-1.3B, shift 3)
  rcm students   upstream x = t0 * eps at the bf16-rounded net timestep (DMAD-1.3B: 0.99688 eps at t = 996);
                 the shared driver hands the noise over in bf16, so the input is bf16(bf16(eps) * t0)
                 (within one bf16 ulp of upstream's bf16(eps * t0))
  fastvideo DMD  eps at t = 1000
The paper's Wan protocol probes 17-frame clips (5 latent frames) at the training resolution; --frames changes it.
Default prompts: the paper's 20 video probe prompts (prompts/probe_video20.txt, GenEval indices).

  python -m wan2x.probe --arm teacher --family wan2.1-1.3b --n 200 --ram-gb 150
  python -m wan2x.probe --arm student --student dmad-1.3b --n 200 --ram-gb 150
"""
from __future__ import annotations

import argparse
import os

import torch

from rediverse import probe as P
from rediverse.data import GENEVAL_553, PROMPTS_DIR, parse_ids, read_prompts
from wan2x import config as C
from wan2x import model as M
from wan import model as WM

PROBE_PROMPTS = os.path.join(PROMPTS_DIR, "probe_video20.txt")
FRAMES = 17
BATCH = 8


class Backbone:
    dtype = M.DTYPE

    def __init__(self, model_name: str, fam_name: str, device, frames: int = FRAMES):
        fam = C.family(C.arm_family(model_name, fam_name))
        assert (frames - 1) % fam["vae_t"] == 0, f"--frames must be {fam['vae_t']}k + 1"
        self.name = fam["name"]
        self.fam, self.device = fam, device
        self.latent_shape = (fam["z"], (frames - 1) // fam["vae_t"] + 1, fam["height"] // fam["vae_s"],
                             fam["width"] // fam["vae_s"])
        self.collapsed_block = "block00"           # no l yet: the record message just prints block 0
        if model_name == "teacher":
            self.t_first = float(M.teacher_scheduler(fam).timesteps[0])
            self.scale = 1.0
            self.st = None
        else:
            self.st = C.student(model_name)
            s0 = M.student_schedule(self.st)[0]
            self.t_first = s0["t_net"]
            self.scale = s0["sigma_in"] if self.st["sampler"] == "rcm" else 1.0
        self.contract = dict(model=model_name, t_first=self.t_first, input_scale=self.scale, frames=frames)
        self.tok, self.enc = M.text_encoder(fam, device)
        self._ctx = {}
        self.model = M.load_teacher(fam, device) if self.st is None else M.load_student(self.st, device)
        self.t = torch.tensor([self.t_first], dtype=torch.float32, device=device)

    def encode(self, items):
        for i, text in items:
            self._ctx[i] = WM.embed(self.tok, self.enc, text, self.device)[0]
        self.tok = self.enc = None
        torch.cuda.empty_cache()

    def hooks(self):
        return [(f"block{i:02d}", b) for i, b in enumerate(self.model.blocks)]

    @staticmethod
    def extract(name, out):
        return out

    def context(self, prompt_idx: int, text: str) -> dict:
        return dict(emb=self._ctx[prompt_idx])

    def forward(self, x, ctx):
        b = x.shape[0]
        if self.scale != 1.0:
            x = (x.float() * self.scale).to(self.dtype)
        self.model(hidden_states=x, timestep=self.t.expand(b), encoder_hidden_states=ctx["emb"].expand(b, -1, -1),
                   return_dict=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_cli_args(ap, batch=BATCH, n=200)                   # shared CLI: --arm teacher|student, --n, --ram-gb, ...
    ap.add_argument("--student", default=None, choices=list(C.STUDENTS), help="required for --arm student")
    ap.add_argument("--family", default=None, choices=list(C.FAMILIES), help="required for --arm teacher")
    ap.add_argument("--frames", type=int, default=FRAMES)
    a = ap.parse_args()
    model_name = "teacher" if a.arm == "teacher" else a.student
    if model_name is None:
        ap.error("--arm student needs --student")
    prompts = read_prompts(GENEVAL_553)
    ids = parse_ids(a.prompt_ids or PROBE_PROMPTS)
    bb = Backbone(model_name, a.family, a.device, a.frames)
    bb.encode([(i, prompts[i]) for i in ids])
    out = a.out_dir or C.output_dir(bb.name, "probe", f"f{a.frames}", model_name)
    P.run_cli(bb, a, prompts, ids, out, extra=dict(bb.contract, code_hash=M.code_hash()))


if __name__ == "__main__":
    main()
