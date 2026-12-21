#!/usr/bin/env python
"""Generation for the five arms of one pair (teacher, student, rediverse_ft, rediverse_tf, rediverse), and the
pipeline parity check. The sampler (imgport.generate.Generator) and the seeding are imgport's, unchanged:
sample s of prompt i starts from randn(latent_shape) on a CPU generator seeded i * 1000 + s in every arm
(rediverse.seeds.image_eval_seed); images <out-dir>/images/{i:03d}_s{s}.png; shards are disjoint (i % num_shards).

  python -m imgw.generate --pair mosssft8 --arm student --prompt-ids 0,11,17,27,28,34 --num-samples 8 --batch 1
  IMGPORT_FP32=1 python -m imgw.generate --pair mosssft8 --check          # exits 1 if parity fails
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import torch
from PIL import Image

from imgport.generate import ARMS, TF_ARMS, Generator, save_png
from imgx import core
from imgx.pairs import get as get_pair
from rediverse import data as D
from rediverse.directions import direction_file, load_direction_file
from rediverse.seeds import alpha_record, cpu_randn, image_eval_seed, tf_alphas_batch

# fp32 pass criteria: first conditional output at ~1e-6, states after steps 1..5 close to it
FIRST_MAX, STEP_MAX, TRUNC_MAX = 2e-5, 1e-4, 1e-6


def family_meta(F) -> dict:
    return F.meta() if hasattr(F, "meta") else {}


def check(F, device, prompt="a photo of a dog", k: int = 5, roles=("student", "teacher")) -> bool:
    """imgport.generate.check (same batch 2, same noises, our text contexts fed to the pipeline as prompt embeddings,
    TF32 off for matmul and cuDNN), plus: the truncated forward vs hooks on the full forward, a JSON record with the code
    hash, and a verdict (fp32 only). Returns True when every role passes."""
    torch.backends.cudnn.allow_tf32 = False
    fp32 = os.environ.get("IMGPORT_FP32") == "1"
    lat = torch.stack([cpu_randn(image_eval_seed(27, s), F.latent_shape) for s in range(2)])
    rel = lambda a, b: float((a.float().cpu() - b.float().cpu()).norm() / b.float().cpu().norm())
    h = F.load_text(device)
    ctx_c, uctx_c = F.encode(h, [prompt])[0], F.encode(h, [""])[0]
    del h
    gc.collect()
    torch.cuda.empty_cache()
    ctx, uctx = core.to_dev(ctx_c, device), core.to_dev(uctx_c, device)
    rec = dict(pair=F.name, code=core.code_hash(), fp32=fp32, prompt=prompt, family=family_meta(F), roles={})
    rows, ok = [], True
    for role in roles:
        kk = min(k, F.steps[role])
        p_v0, p_states = F.pipeline_trace(role, ctx, uctx, lat, device, kk)
        ref = F.pipeline_reference(role, ctx, uctx, lat, device)
        ref1 = torch.cat([F.pipeline_reference(role, ctx, uctx, lat[i:i + 1], device) for i in range(lat.shape[0])])
        g = Generator(F, role, device)
        with torch.no_grad():
            trunc = core.check_truncation(F, g.model, ctx, device, role)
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
            mine = g.sample(ctx, uctx if g.guidance else None, lat)
        first = rel(v0, p_v0)
        steps = [rel(a, b) for a, b in zip(states, p_states)]
        final, floor = rel(F.to_pipeline_latents(g.vae, mine), ref), rel(ref1, ref)
        passed = (first <= FIRST_MAX and max(steps) <= STEP_MAX and trunc <= TRUNC_MAX) if fp32 else None
        ok = ok and passed is not False
        rec["roles"][role] = dict(first=first, steps=steps, final=final, floor=floor, truncation=trunc, passed=passed,
                                  guidance=g.guidance, n_steps=F.steps[role], schedule=F.schedule(role),
                                  lora=getattr(F, "lora_info", None) if role == "student" else None)
        print(f"[parity] {F.name} {role} ({'fp32' if fp32 else 'bf16'}): first conditional output {first:.2e} | state "
              f"after steps 1..{kk}: {' '.join(f'{s:.2e}' for s in steps)} | final {final:.3e} vs pipeline floor "
              f"(batch 2 vs batch 1) {floor:.3e} | truncated forward vs hooks {trunc:.1e} | "
              f"{'PASS' if passed else 'FAIL' if passed is False else 'n/a (bf16)'}", flush=True)
        rows += [F.decode(g.vae, mine), F.decode(g.vae, F.from_pipeline_latents(g.vae, ref.to(device)))]
        del g, mine, ref, ref1, p_v0, p_states, states, x
        gc.collect()
        torch.cuda.empty_cache()
    rec["passed"] = ok if fp32 else None
    w = 384
    grid = Image.new("RGB", (w * len(rows[0]), w * len(rows)))
    for r, imgs in enumerate(rows):
        for c, im in enumerate(imgs):
            grid.paste(im.resize((w, w)), (c * w, r * w))
    os.makedirs(core.output_dir(F, "checks"), exist_ok=True)
    tag = ("_fp32" if fp32 else "") + ("" if len(roles) == 2 else "_" + roles[0])
    grid.save(core.output_dir(F, "checks", f"loop_vs_pipeline{tag}.jpg"), quality=90)
    with open(core.output_dir(F, "checks", f"parity{tag}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    return ok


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
    core.assert_tau(F)
    if a.check:
        ok = check(F, a.device, roles=tuple(a.check_roles.split(",")))
        if not ok:
            sys.exit(f"[{F.name}] parity FAILED (see {core.output_dir(F, 'checks')})")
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
                band=a.band, n_dir=a.n_dir, k=k if a.arm in TF_ARMS else None,
                directions_dir=ddir if a.arm in TF_ARMS else None, res=F.res, repo=F.repos[gen.role],
                family=family_meta(F), lora=getattr(F, "lora_info", None) if gen.role == "student" else None,
                batch=a.batch, code=core.code_hash())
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
