#!/usr/bin/env python
"""Generation for the five arms of one pair: teacher, student, rediverse_ft, rediverse_tf, rediverse.

  teacher       the pair's teacher on its own schedule with its CFG (model card settings)
  student       the distilled student on its own schedule
  rediverse_ft  student + the ReDiverse-FT adapter, active in the first forward only
  rediverse_tf  student + ReDiverse-TF: block-l image rows of the first forward get sum_k alpha_k s_k u_k,
                alpha_k ~ U[-band, band] (8 teacher directions of the prompt)
  rediverse     both

Sample s of prompt i starts from randn(latent_shape) on a CPU generator seeded i * 1000 + s in every arm
(rediverse.seeds.image_eval_seed); TF alphas from seed 7_000_000 + i * 1009 + s. Images:
<out-dir>/images/{i:03d}_s{s}.png; shards are disjoint (i % num_shards).

  python -m imgport.generate --pair flux2klein4b --arm student --prompt-ids 0,11,17,27,28,34 --num-samples 8
  python -m imgport.generate --pair flux2klein4b --check      # custom loop vs the diffusers pipeline
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from PIL import Image

from imgport import core
from imgport.pairs import get as get_pair
from rediverse import data as D
from rediverse.directions import direction_file, load_direction_file, tf_offset
from rediverse.seeds import alpha_record, cpu_randn, image_eval_seed, tf_alphas_batch

ARMS = ("teacher", "student", "rediverse_ft", "rediverse_tf", "rediverse")
FT_ARMS = ("rediverse_ft", "rediverse")
TF_ARMS = ("rediverse_tf", "rediverse")


class Generator:
    def __init__(self, F, arm: str, device, adapter: str = None, block: int = None, guidance: float = None):
        assert arm in ARMS, arm
        self.F, self.arm, self.device = F, arm, device
        self.role = "teacher" if arm == "teacher" else "student"
        self.guidance = F.guidance[self.role] if guidance is None else guidance
        self.model = F.load_transformer(self.role, device)
        self.vae = F.load_vae(device)
        self.ft = arm in FT_ARMS
        if self.ft:
            assert adapter, "--adapter is required for the FT arms"
            self.lora_info = core.load_lora(F, self.model, adapter)
        self.tf = dict(U=None, s=None, alpha=None, step=-1)
        if arm in TF_ARMS:
            assert block is not None and 0 <= block < F.n_blocks, "TF arms need --block"

            def hook(_m, _i, out):
                if self.tf["step"] != 0 or self.tf["U"] is None:
                    return None
                rows = F.extract(out)
                delta = tf_offset(self.tf["alpha"], self.tf["s"], self.tf["U"]).reshape(rows.shape)
                return F.inject(out, delta)
            F.block_modules(self.model)[block].register_forward_hook(hook)

    def set_directions(self, U, s):
        self.tf["U"], self.tf["s"] = U.to(self.device), s.to(self.device)

    @torch.no_grad()
    def sample(self, ctx, uctx, latents, alpha=None):
        F = self.F
        x = latents.to(self.device, F.dtype)
        if self.tf["U"] is not None:
            assert alpha is not None and alpha.shape[0] == x.shape[0]
            self.tf["alpha"] = alpha.to(self.device)
        n = F.steps[self.role]
        for j in range(n):
            self.tf["step"] = j
            if self.ft:
                (self.model.enable_adapters if j == 0 else self.model.disable_adapters)()
            v = F.forward(self.model, x, ctx, j, self.role)
            if self.guidance and uctx is not None:
                v = F.cfg(v, F.forward(self.model, x, uctx, j, self.role), self.guidance)
            x = F.euler(x, v, j, self.role)
        self.tf["step"] = -1
        return x


def save_png(img: Image.Image, path: str):
    tmp = path + f".tmp{os.getpid()}.png"
    img.save(tmp, "PNG")
    os.replace(tmp, path)


def check(F, device, prompt="a photo of a dog", k: int = 5, roles=("student", "teacher")):
    """Custom loop vs the diffusers pipeline: same batch (2), same noise, same text contexts (ours, fed to the pipeline
    as prompt_embeds / negative_prompt_embeds, so text-encoder batch noise is excluded), both roles.

    Run with IMGPORT_FP32=1 (every family then loads its DiT / UNet in fp32): the first conditional denoiser output and
    the states after steps 1..k must then agree to ~1e-5 (the release criterion). Also prints the final latents
    against the pipeline's own floor on the SAME two samples (batch 2 vs two batch-1 runs) and writes
    checks/loop_vs_pipeline[_fp32].jpg (rows: ours / pipeline, student then teacher)."""
    import gc
    torch.backends.cudnn.allow_tf32 = False         # TF32 convolutions (the default) differ between batch sizes
    lat = torch.stack([cpu_randn(image_eval_seed(27, s), F.latent_shape) for s in range(2)])
    rel = lambda a, b: float((a.float().cpu() - b.float().cpu()).norm() / b.float().cpu().norm())
    h = F.load_text(device)
    ctx_c = F.encode(h, [prompt])[0]
    uctx_c = F.encode(h, [""])[0]
    del h
    torch.cuda.empty_cache()
    ctx, uctx = core.to_dev(ctx_c, device), core.to_dev(uctx_c, device)
    rows = []
    for role in roles:
        kk = min(k, F.steps[role])
        p_v0, p_states = F.pipeline_trace(role, ctx, uctx, lat, device, kk)
        ref = F.pipeline_reference(role, ctx, uctx, lat, device)
        ref1 = torch.cat([F.pipeline_reference(role, ctx, uctx, lat[i:i + 1], device) for i in range(lat.shape[0])])
        g = Generator(F, role, device)
        with torch.no_grad():
            x = lat.to(device, F.dtype)
            states, v0 = [], None
            for j in range(kk):
                v = F.forward(g.model, x, ctx, j, role)
                if j == 0:
                    v0 = v.float().cpu()
                if g.guidance:
                    v = F.cfg(v, F.forward(g.model, x, uctx, j, role), g.guidance)
                x = F.euler(x, v, j, role)
                states.append(x.float().cpu())
        steps = " ".join(f"{rel(a, b):.2e}" for a, b in zip(states, p_states))
        print(f"[parity] {F.name} {role} ({F.dtype if F.dtype != torch.float32 else 'fp32'} latents): first conditional "
              f"output {rel(v0, p_v0):.2e} | state after steps 1..{kk}: {steps}", flush=True)
        mine = g.sample(ctx, uctx if g.guidance else None, lat)
        print(f"[check] {F.name} {role}: final latents rel diff custom loop vs pipeline "
              f"{rel(F.to_pipeline_latents(g.vae, mine), ref):.3e} | pipeline floor (batch 2 vs batch 1, same 2 samples) "
              f"{rel(ref1, ref):.3e}", flush=True)
        rows += [F.decode(g.vae, mine), F.decode(g.vae, F.from_pipeline_latents(g.vae, ref.to(device)))]
        del g, mine, ref, ref1, p_v0, p_states, states, x
        gc.collect()
        torch.cuda.empty_cache()
    w = 384
    grid = Image.new("RGB", (w * len(rows[0]), w * len(rows)))
    for r, imgs in enumerate(rows):
        for c, im in enumerate(imgs):
            grid.paste(im.resize((w, w)), (c * w, r * w))
    os.makedirs(core.output_dir(F, "checks"), exist_ok=True)
    tag = ("_fp32" if os.environ.get("IMGPORT_FP32") == "1" else "") + ("" if len(roles) == 2 else "_" + roles[0])
    grid.save(core.output_dir(F, "checks", f"loop_vs_pipeline{tag}.jpg"), quality=90)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--arm", choices=ARMS, default="student")
    ap.add_argument("--prompts", default=D.GENEVAL_553)
    ap.add_argument("--prompt-ids", default=D.GENEVAL_SUBSET100)
    ap.add_argument("--num-samples", type=int, default=16)
    ap.add_argument("--out-dir", default=None, help="default <REDIVERSE_OUT>/<pair>/<arm>")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--block", type=int, default=None, help="collapsed block l (default: the pair's anchor)")
    ap.add_argument("--k", type=int, default=None, help="teacher forward tau of the TF directions (default: the pair's)")
    ap.add_argument("--directions-dir", default=None, help="default <REDIVERSE_DATA>/<pair>/directions_k{tau}/b{l}")
    ap.add_argument("--band", type=float, default=2.0)
    ap.add_argument("--n-dir", type=int, default=8)
    ap.add_argument("--guidance", type=float, default=None)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--check-roles", default="student,teacher")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    F = get_pair(a.pair)
    if a.check:
        check(F, a.device, roles=tuple(a.check_roles.split(",")))
        return
    block = F.anchor_block if a.block is None else a.block
    k = F.tau if a.k is None else a.k
    texts = D.read_prompts(a.prompts)
    ids = [i for i in D.parse_ids(a.prompt_ids) if i % a.num_shards == a.shard]
    out_dir = a.out_dir or core.output_dir(F, a.arm)
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    S = a.num_samples
    todo = [i for i in ids if not all(os.path.exists(os.path.join(img_dir, f"{i:03d}_s{s}.png")) for s in range(S))]
    print(f"[{F.name}-gen] arm {a.arm}: {len(todo)}/{len(ids)} prompts x {S} -> {out_dir}", flush=True)
    if not todo:
        return
    ddir = a.directions_dir or core.data_dir(F, f"directions_k{k}", f"b{block:02d}")
    if a.arm in TF_ARMS:
        miss = [i for i in todo if not os.path.exists(direction_file(ddir, i))]
        if miss:
            sys.exit(f"{len(miss)} direction files missing in {ddir} (first p{miss[0]:03d})")
    cdir = core.ctx_dir(F, a.prompts)
    core.ensure_contexts(F, {i: texts[i] for i in todo}, cdir, a.device)
    gen = Generator(F, a.arm, a.device, adapter=a.adapter, block=block if a.arm in TF_ARMS else None,
                    guidance=a.guidance)
    uctx = core.to_dev(core.uncond_context(F, a.device), a.device) if gen.guidance else None
    meta = dict(pair=F.name, arm=a.arm, role=gen.role, guidance=gen.guidance, steps=F.steps[gen.role],
                schedule=F.schedule(gen.role), block=block if a.arm in TF_ARMS else None, adapter=a.adapter,
                band=a.band, n_dir=a.n_dir, k=k if a.arm in TF_ARMS else None, directions_dir=ddir if a.arm in TF_ARMS else None, res=F.res,
                repo=F.repos[gen.role], code=core.code_hash())
    with open(os.path.join(out_dir, f"meta_{os.getpid()}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    t0, n_img = time.time(), 0
    for i in todo:
        ctx = core.to_dev(core.load_context(cdir, i, texts[i]), a.device)
        if a.arm in TF_ARMS:
            rec = load_direction_file(direction_file(ddir, i))
            assert rec["prompt"] == texts[i] and rec["block"] == block and rec["k"] == k \
                and tuple(rec["shape"]) == (F.n_img, F.d_model), (i, rec["prompt"], rec["block"], rec["k"])
            gen.set_directions(rec["U"][:a.n_dir], rec["s"][:a.n_dir].float())
            del rec
        for s0 in range(0, S, a.batch):
            ss = [s for s in range(s0, min(S, s0 + a.batch))
                  if not os.path.exists(os.path.join(img_dir, f"{i:03d}_s{s}.png"))]
            if not ss:
                continue
            lat = torch.stack([cpu_randn(image_eval_seed(i, s), F.latent_shape) for s in ss])
            alpha = tf_alphas_batch(i, ss, k=a.n_dir, a=a.band) if a.arm in TF_ARMS else None
            for s, im in zip(ss, F.decode(gen.vae, gen.sample(ctx, uctx, lat, alpha))):
                save_png(im, os.path.join(img_dir, f"{i:03d}_s{s}.png"))
            n_img += len(ss)
        if a.arm in TF_ARMS:
            al = tf_alphas_batch(i, list(range(S)), k=a.n_dir, a=a.band)
            f = os.path.join(out_dir, "scales", f"p{i:03d}.json")
            os.makedirs(os.path.dirname(f), exist_ok=True)
            with open(f + f".tmp{os.getpid()}", "w") as fh:
                json.dump({f"{i:03d}_s{s}": alpha_record(al[s]) for s in range(S)}, fh, indent=0)
            os.replace(f + f".tmp{os.getpid()}", f)
        print(f"  p{i:03d} done | {(time.time() - t0) / max(n_img, 1):.2f} s/img | {n_img} imgs", flush=True)
    gaps = [f"{i:03d}_s{s}" for i in ids for s in range(S) if not os.path.exists(os.path.join(img_dir, f"{i:03d}_s{s}.png"))]
    if gaps:
        sys.exit(f"[{F.name}-gen] shard {a.shard}/{a.num_shards} INCOMPLETE: {len(gaps)} missing, e.g. {gaps[:3]}")
    print(f"[{F.name}-gen] shard {a.shard}/{a.num_shards} done", flush=True)


if __name__ == "__main__":
    main()
