"""Clips of every arm on VBench prompts: teacher (Euler 50, CFG 6), student (lightx2v 4-step, shift 5), student_s9
(shift 9), and the ReDiverse arms on the shift-5 student (config.SWEEP_ARMS): ft (ReDiverse-FT adapter, active at
the first step only), tf2 / tf4 (ReDiverse-TF, alpha ~ U[-band, band] = rediverse.seeds.tf_alphas(i, k)), rd2 / rd3 /
rd4 (both).

  # the released setting (project page): FT x 0.5 (lora_B x 0.5 copy of the step-200 CFG-3 adapter) + TF band 4
  python -m hunyuan.generate --arm rd4 --adapter <rediverse_ft_0000200_x0.5.safetensors> --name rd4ft05_b43_s200_g3
  python -m hunyuan.generate --arm rd4 --adapter <...x0.5...> --name rd4ft05_b43_s200_g3 \
      --prompt-ids 0,20,80,150,170,240 --split more6
  python -m hunyuan.generate --arm student
  python -m hunyuan.generate --arm teacher [--shard t --num-shards n]
Clip k of VBench prompt i starts from hunyuan.model.noise(i, k) in every arm (batch 1). Writes
outputs/hunyuan15/<split>/<name>/videos/<prompt>-<k>.mp4 (VBench naming, 16 fps), latents/v###_k#.pt (final latent,
model dtype), v###_k#.alpha.json (TF arms) and meta.json. Existing clips are skipped; shards split the (prompt, clip)
list deterministically. Contexts come from hunyuan.encode_prompts, directions from hunyuan.estimate_directions.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from hunyuan import config as C
from hunyuan import model as M
from hunyuan import lora as L
from rediverse import data as D
from rediverse import directions as R
from rediverse.seeds import alpha_record, tf_alphas
from rediverse.video_io import clip_path, write_mp4


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=sorted(C.ARMS) + sorted(C.SWEEP_ARMS))
    ap.add_argument("--block", type=int, default=C.ANCHOR_BLOCK, help="collapsed block l (ReDiverse arms)")
    ap.add_argument("--adapter", default=None, help="ReDiverse-FT adapter .safetensors (FT arms; explicit path)")
    ap.add_argument("--directions-dir", default=None, help="default config.direction_dir(l)")
    ap.add_argument("--name", default=None, help="output set name (default: the arm)")
    ap.add_argument("--guidance", type=float, default=C.TEACHER_GUIDANCE, help="teacher CFG (teacher arm only)")
    ap.add_argument("--prompt-ids", default=",".join(map(str, C.DEV_PROMPTS)))
    ap.add_argument("--clips", type=int, default=C.DEV_CLIPS)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    ft, band = C.SWEEP_ARMS.get(a.arm, (False, 0.0))
    mname, sampler, shift = C.ARMS[a.arm] if a.arm in C.ARMS else ("student", "student", C.STUDENT_SHIFT)
    block = None
    if a.arm in C.SWEEP_ARMS:
        assert a.name, f"{a.arm}: pass --name (e.g. {a.arm}_b<l>_s<step>)"
        block = a.block
        M.check_tau(C.TAU)
        assert not ft or a.adapter, f"--adapter is required for {a.arm}"
        ddir = a.directions_dir or C.direction_dir(block)
    texts = D.read_prompts(D.VBENCH_300)
    ids = D.parse_ids(a.prompt_ids)
    out = C.set_dir(a.name or a.arm, a.split)
    vdir, ldir = os.path.join(out, "videos"), os.path.join(out, "latents")
    os.makedirs(vdir, exist_ok=True); os.makedirs(ldir, exist_ok=True)
    items = [(i, k) for i in ids for k in range(a.clips)][a.shard::a.num_shards]
    todo = [(i, k) for i, k in items if not os.path.exists(clip_path(vdir, texts[i], k))]
    print(f"[gen] {a.arm} shard {a.shard}/{a.num_shards}: {len(todo)}/{len(items)} clips to render", flush=True)
    if not todo:
        return
    meta = dict(arm=a.arm, model=mname, sampler=sampler, shift=shift, code=M.code_hash(),
                teacher=f"{C.TEACHER_REPO}@{C.TEACHER_REVISION}",
                student=f"{C.STUDENT_REPO}@{C.STUDENT_REVISION}/{C.STUDENT_FILE}" if mname == "student" else None,
                frames=C.FRAMES, fps=C.FPS, size=[C.HEIGHT, C.WIDTH], latent=list(C.LATENT_SHAPE), dtype=str(M.DTYPE),
                seed_rule="rediverse.seeds.wan_eval_seed(i, k), CPU float32 randn (1, 32, 21, 30, 53)",
                timestep="float32 (sinusoid cast to bf16)", attention="compacted context, unmasked SDPA", batch=1)
    if a.arm in C.SWEEP_ARMS:
        meta.update(block=block, tau=C.TAU, ft=ft, adapter=a.adapter, tf_band=band, directions_dir=ddir if band else None,
                    adapter_gate="adapter enabled per clip, disabled from step 2 (sample_student adapter_gate)",
                    tf="block-l video stream += sum_k alpha_k s_k u_k at step 1, alpha = tf_alphas(i, k, 8, band)")
    if sampler == "teacher":
        meta.update(steps=C.TEACHER_STEPS, guidance=a.guidance, negative_prompt=C.NEG_PROMPT,
                    scheduler="FlowMatchEulerDiscreteScheduler(shift 5) on linspace(1,0,51)[:-1], bf16 latents")
    else:
        sig, ts = M.student_schedule(shift)
        meta.update(steps=len(ts), guidance=1.0, sigmas=sig, timesteps=ts,
                    scheduler="LightX2V HunyuanVideo15StepDistillScheduler (x0 = x - s v; x' = x0 + s' v), bf16 latents")
    mp = os.path.join(out, "meta.json")
    with open(f"{mp}.{os.getpid()}.tmp", "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(f"{mp}.{os.getpid()}.tmp", mp)

    t0 = time.time()
    model = M.load_transformer(mname, a.device)
    neg = M.load_ctx(C.ctx_path("neg"), a.device) if sampler == "teacher" else None
    state = {}
    if ft:
        meta["adapter_meta"] = L.load_adapter(model, a.adapter, block, C.TAU)
        with open(mp, "w") as f:
            json.dump(meta, f, indent=1)
    if band:
        L.tf_hook(model, block, state)
    dirs = {}
    print(f"[gen] {mname} loaded in {time.time() - t0:.0f}s", flush=True)
    for i, k in todo:
        mp4 = clip_path(vdir, texts[i], k)
        if os.path.exists(mp4):
            continue
        ctx = M.load_ctx(C.ctx_path("vbench", i), a.device)
        assert ctx["text"] == texts[i], (ctx["text"], texts[i])
        t1 = time.time()
        z = M.noise(i, k)
        if sampler == "teacher":
            lat = M.sample_teacher(model, z, ctx, neg, a.device, guidance=a.guidance)
        elif a.arm in C.SWEEP_ARMS:
            al = None
            if band:
                if i not in dirs:
                    dfile = R.direction_file(ddir, i, "v")
                    rec = R.load_direction_file(dfile)
                    assert rec["prompt"] == texts[i] and rec["prompt_idx"] == i, dfile
                    assert rec["block"] == block and rec["k"] == C.TF_DIRECTION_FORWARD and rec["variant"] == C.VARIANT, \
                        (dfile, rec["block"], rec["k"], rec.get("variant"))
                    dirs = {i: (rec["U"][:C.N_DIR].to(a.device), rec["s"][:C.N_DIR].to(a.device, torch.float32))}
                U, s = dirs[i]
                al = tf_alphas(i, k, C.N_DIR, band)
                state["off"] = R.tf_offset(al.to(a.device), s, U).reshape(1, C.TOKENS, C.DIM)
            if ft:
                model.enable_adapters()
            lat = M.sample_student(model, z, ctx, a.device, shift=shift,
                                   step_hook=lambda kk: state.__setitem__("step", kk), adapter_gate=ft)
            state["off"] = None
            if al is not None:
                with open(os.path.join(ldir, f"v{i:03d}_k{k}.alpha.json"), "w") as f:
                    json.dump(dict(prompt_idx=i, clip=k, band=band, alpha=alpha_record(al)), f)
        else:
            lat = M.sample_student(model, z, ctx, a.device, shift=shift)
        torch.cuda.synchronize()
        t2 = time.time()
        assert torch.isfinite(lat).all(), f"non-finite latent v{i:03d} k{k}"
        lp = os.path.join(ldir, f"v{i:03d}_k{k}.pt")
        torch.save(lat.cpu(), f"{lp}.{os.getpid()}.tmp"); os.replace(f"{lp}.{os.getpid()}.tmp", lp)
        frames = M.decode(lat, a.device)[0]
        write_mp4(frames, mp4, C.FPS)
        print(f"[gen] {a.arm} v{i:03d} k{k}: sample {t2 - t1:.0f}s decode {time.time() - t2:.0f}s "
              f"frames {frames.shape} mean {frames.mean():.1f} std {frames.std():.1f}", flush=True)
    print(f"[gen] {a.arm} shard {a.shard} done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
