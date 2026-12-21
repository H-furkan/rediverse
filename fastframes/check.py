#!/usr/bin/env python
"""Parity and timing checks of the FastFrames-L wrappers (one GPU, ~96 GB).

  student  student_rollout without an intervention == FastFrames.rollout on the same noises (bit-exact);
           student_first_forward (block-l path used by the probe, FT training and the targets) vs the
           cached forward_frame at the same block; one clip timed and written with the pixel decoder.
  teacher  one teacher clip (48 Euler steps x 21 frames, CFG 5) timed and written with the Wan VAE;
           teacher_frame0 batch consistency (batch 3 vs 1 at forward 1).
  ids      identities between separately coded paths: teacher_frame0(n = tau) vs a hook on teacher_rollout's
           frame-0 forward tau (CFG 5, conditional row); with a random non-zero LoRA, student_rollout's LoRA-on
           first forward (text cache with LoRA) vs student_first_forward (the training path), at --blocks.
  noise    a scale for the reference-path effect: FastFrames.rollout twice on the same noises; fused vs
           non-fused x0 after the first forward of frame 0.
  fp32     the tau-target of the bf16 teacher vs the FP32-master teacher under bf16 autocast (how the
           consistency stage ran it): rel. L2 at --blocks for caption 0 x 4 training noises.

  python -m fastframes.check --what student,teacher --prompt-idx 10 --device cuda:0
  python -m fastframes.check --what ids,noise,fp32 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from fastframes import config as C
from fastframes import model as M
from rediverse import data as D
from rediverse.seeds import wan_eval_seed


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / (b.norm() + 1e-12))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", default="student,teacher")
    ap.add_argument("--prompt-idx", type=int, default=C.DEV_PROMPTS[0])
    ap.add_argument("--block", type=int, default=30)
    ap.add_argument("--blocks", default="20,25,28,30,33,36,39")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or C.output_dir("checks")
    os.makedirs(out, exist_ok=True)
    dev = a.device
    torch.cuda.set_device(dev)
    torch.cuda.init()                     # reset_peak_memory_stats needs an initialised device
    prompt = D.read_prompts(D.VBENCH_300)[a.prompt_idx]
    emb = M.load_ctx(C.ctx_path("vbench", a.prompt_idx), prompt)
    neg = M.load_ctx(C.neg_ctx_path(), C.NEG_PROMPT)
    rep = {}
    noise, trans = M.clip_noise(wan_eval_seed(a.prompt_idx, 0))
    if "student" in a.what:
        t0 = time.time()
        pipe = M.load_student(dev)
        rep["student_load_s"] = time.time() - t0
        # 1) parity with the released rollout: feed FastFrames.rollout our noises through its _noise hook
        n_dev, tr_dev = noise.to(dev, torch.bfloat16), trans.to(dev, torch.bfloat16)
        pipe._noise = lambda seed: (n_dev, lambda step, frame: tr_dev[step, :, frame])
        torch.cuda.synchronize(); t0 = time.time()
        ref_lat, ref_feat, ref_mod = pipe.rollout(emb[None].to(dev), seed=0)
        torch.cuda.synchronize(); rep["student_rollout_s"] = time.time() - t0
        lat, feat, mod = M.student_rollout(pipe, emb, noise, trans, intervene_frames=())
        rep["parity_no_intervention_rel"] = rel(lat, ref_lat)
        lat1, _, _ = M.student_rollout(pipe, emb, noise, trans)          # frame-0 first forward on the reference path
        rep["parity_reference_path_frame0_rel"] = rel(lat1, ref_lat)
        rep["parity_reference_path_frame0_rel_f0"] = rel(lat1[:, :1], ref_lat[:, :1])
        # 2) block-l path
        x = noise[:, :1].to(dev, torch.bfloat16)
        store = {}
        with torch.no_grad(), pipe.autocast():
            tt, e0, eh = pipe._time_conditioning(C.T_FIRST)
            tc = pipe.dit.text_cache([emb.to(dev)])
            cache = M.kv_cache(pipe.dit, 1, 1, dev)
            with M.block_capture(pipe.dit, a.block, store):
                pipe.dit.forward_frame(x, e0, eh, tc, cache, 0, fast=None)
            h = M.student_first_forward(pipe.dit, M.embed_context(pipe.dit, emb, 1), x, a.block)
        rep[f"first_forward_b{a.block}_rel"] = rel(h, store["h"])
        torch.cuda.synchronize(); t0 = time.time()
        frames = M.decode_student(pipe, feat, mod)
        torch.cuda.synchronize(); rep["pixel_decode_s"] = time.time() - t0
        M.save_mp4(os.path.join(out, f"student_v{a.prompt_idx:03d}_0.mp4"), frames)
        rep["student_peak_gb"] = torch.cuda.max_memory_allocated(dev) / 2**30
        torch.save(lat.cpu(), os.path.join(out, f"student_v{a.prompt_idx:03d}_0_latents.pt"))
        del pipe
        torch.cuda.empty_cache()
        print(json.dumps(rep, indent=1), flush=True)
    if "teacher" in a.what:
        torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.time()
        dit = M.load_teacher(dev)
        rep["teacher_load_s"] = time.time() - t0
        torch.cuda.synchronize(); t0 = time.time()
        lat = M.teacher_rollout(dit, emb, neg, noise, log=lambda s: print(s, flush=True))
        torch.cuda.synchronize(); rep["teacher_rollout_s"] = time.time() - t0
        rep["teacher_peak_gb"] = torch.cuda.max_memory_allocated(dev) / 2**30
        h1 = M.teacher_frame0(dit, emb, neg, noise[:, :1], 1, a.block)
        h1b = M.teacher_frame0(dit, emb, neg, torch.cat([noise[:, :1]] * 3), 1, a.block)
        rep["teacher_frame0_batch_rel"] = rel(h1b[0:1], h1)
        torch.save(lat.cpu(), os.path.join(out, f"teacher_v{a.prompt_idx:03d}_0_latents.pt"))
        del dit
        torch.cuda.empty_cache()
        vae = M.load_vae(dev)
        torch.cuda.synchronize(); t0 = time.time()
        frames = M.decode_vae(vae, lat)
        torch.cuda.synchronize(); rep["vae_decode_s"] = time.time() - t0
        M.save_mp4(os.path.join(out, f"teacher_v{a.prompt_idx:03d}_0.mp4"), frames)
        if "student" in a.what:
            sl = torch.load(os.path.join(out, f"student_v{a.prompt_idx:03d}_0_latents.pt"))
            M.save_mp4(os.path.join(out, f"student_vae_v{a.prompt_idx:03d}_0.mp4"), M.decode_vae(vae, sl.to(dev)))
    blocks = [int(b) for b in a.blocks.split(",")]
    if "noise" in a.what or "ids" in a.what:
        pipe = M.load_student(dev)
        n_dev, tr_dev = noise.to(dev, torch.bfloat16), trans.to(dev, torch.bfloat16)
        pipe._noise = lambda seed: (n_dev, lambda step, frame: tr_dev[step, :, frame])
        if "noise" in a.what:
            r1, _, _ = pipe.rollout(emb[None].to(dev), seed=0)
            r2, _, _ = pipe.rollout(emb[None].to(dev), seed=0)
            rep["noise_rollout_twice_rel"] = rel(r2, r1)
            x = n_dev[:, :1]
            with torch.no_grad(), pipe.autocast():
                tt, e0, eh = pipe._time_conditioning(C.T_FIRST)
                tc = pipe.dit.text_cache([emb.to(dev)])
                outs = {}
                for nm, fast in (("fused", pipe.fast), ("ref", None)):
                    cache = M.kv_cache(pipe.dit, 1, 1, dev)
                    flow, _ = pipe.dit.forward_frame(x, e0, eh, tc, cache, 0, fast=fast)
                    outs[nm] = pipe.scheduler.flow_to_x0(flow.flatten(0, 1), x.flatten(0, 1), tt.flatten())
            rep["noise_first_forward_x0_fused_vs_ref_rel"] = rel(outs["ref"], outs["fused"])
            print(json.dumps(rep, indent=1), flush=True)
        if "ids" in a.what:
            torch.manual_seed(0)
            lb = max(blocks)
            mods = M.add_lora(pipe.dit, lb)
            for m in mods.values():
                m.lora_B.data.normal_(0, 0.02)
            for b in blocks:
                first = {}

                def hook(_m, _i, o, first=first):
                    first.setdefault("h", o.detach().clone())
                h_ = pipe.dit.blocks[b].register_forward_hook(hook)
                try:
                    M.student_rollout(pipe, emb, noise, trans, lora=mods, block=b)
                finally:
                    h_.remove()
                with torch.no_grad(), pipe.autocast(), M.lora_enabled(mods):
                    ht = M.student_first_forward(pipe.dit, M.embed_context(pipe.dit, emb, 1), n_dev[:, :1], b)
                with torch.no_grad(), pipe.autocast():
                    hb = M.student_first_forward(pipe.dit, M.embed_context(pipe.dit, emb, 1), n_dev[:, :1], b)
                rep[f"ids_lora_rollout_vs_train_b{b}_rel"] = rel(first["h"], ht)
                rep[f"ids_lora_effect_b{b}_rel"] = rel(ht, hb)
            print(json.dumps(rep, indent=1), flush=True)
        del pipe
        torch.cuda.empty_cache()
    if "ids" in a.what or "fp32" in a.what:
        dit = M.load_teacher(dev)
        if "ids" in a.what:
            for b in blocks:
                calls = []

                def hook(_m, _i, o, calls=calls):
                    if len(calls) < C.TAU_FRAME0:
                        calls.append(o[0:1].detach().clone())   # row 0: the conditional branch
                h_ = dit.blocks[b].register_forward_hook(hook)
                try:
                    M.teacher_rollout(dit, emb, neg, noise, frames=1)
                finally:
                    h_.remove()
                ht = M.teacher_frame0(dit, emb, neg, noise[:, :1], C.TAU_FRAME0, b)
                rep[f"ids_teacher_frame0_tau_vs_rollout_b{b}_rel"] = rel(ht, calls[C.TAU_FRAME0 - 1])
            print(json.dumps(rep, indent=1), flush=True)
        if "fp32" in a.what:
            from rediverse.seeds import train_noise_seed
            cap = D.captions()[0]
            ce = M.load_ctx(C.ctx_path("train", D.ctx_index(0)), cap)
            x = torch.cat([M.frame0_noise(train_noise_seed(0, ni)) for ni in range(4)])
            hb = {b: v.float().cpu() for b, v in M.teacher_frame0(dit, ce, neg, x, C.TAU_FRAME0, blocks).items()}
            del dit
            torch.cuda.empty_cache()
            dit = M.load_teacher(dev, dtype=torch.float32)
            hf = {b: v.float().cpu() for b, v in M.teacher_frame0(dit, ce, neg, x, C.TAU_FRAME0, blocks).items()}
            for b in blocks:
                rep[f"fp32_vs_bf16_target_b{b}_rel"] = rel(hb[b], hf[b])
                # scale: spread of the targets across the 4 noises (rel. L2 of each to their mean)
                m = hf[b].mean(0, keepdim=True)
                rep[f"fp32_target_spread_b{b}_rel"] = rel(hf[b], m.expand_as(hf[b]))
        del dit
        torch.cuda.empty_cache()
    print(json.dumps(rep, indent=1), flush=True)
    with open(os.path.join(out, "check.json" if a.what == "student,teacher" else f"check_{a.what.replace(',', '_')}.json"), "w") as f:
        json.dump(rep, f, indent=1)


if __name__ == "__main__":
    main()
