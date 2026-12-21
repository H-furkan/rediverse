"""GPU parity of our forward and samplers vs diffusers' HunyuanVideo15Pipeline, plus bf16 timing and one sample
clip per base arm (teacher, student, student_s9).

fp32 part (TF32 off for matmul and cuDNN; teacher fp32 weights, student bf16 weights upcast): the pipeline is fed
OUR text embeddings and OUR initial latent (VBench prompt 10, clip 0). Reported per model:
  first-forward relative L2 of ours (compacted, unmasked SDPA, fp32 t) vs the pipeline's own transformer calls
  (dense masked attention), cond and uncond; latents after steps 1..5 (teacher) / 1..4 (student) ours vs pipeline;
  the pipeline's noise floor = the same sample in a batch of 2 vs batch 1, at the same points.
  PASS = every first-forward difference <= max(1e-5, 3 x floor).
bf16 part (informational): ours vs model.forward at t = 1000 (exact in bf16), batch floor, per-forward timing
(compacted vs masked), and a full clip per arm (teacher / student / student_s9) with sample and decode times.

  python -m hunyuan.check [--what fp32_teacher,fp32_student,bf16]
Writes outputs/hunyuan15/check/parity.json (+ clips). Exit 1 on a parity failure or a non-finite output.
Needs the contexts of VBench prompt 10 and of "" (hunyuan.encode_prompts --set dev,neg); ~0.5 h on one RTX PRO 6000,
62 GB peak GPU memory (the masked batch-2 reference). Result of the released code: first forward 9.2e-7 / 6.0e-7
(teacher cond / uncond, floor 8.9e-7 / 5.9e-7) and 1.26e-5 (student, floor 6.0e-6); PASS.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time

import torch

from hunyuan import config as C
from hunyuan import model as M
from rediverse import data as D
from rediverse.video_io import write_mp4

PID, CLIP = C.DEV_PROMPTS[0], 0
R: dict = {}


def rel(a, b) -> float:
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


class _Stop(Exception):
    pass


def pipeline(model, guidance: float, device):
    from diffusers import ClassifierFreeGuidance, FlowMatchEulerDiscreteScheduler, HunyuanVideo15Pipeline
    sch = FlowMatchEulerDiscreteScheduler.from_pretrained(M.teacher_dir("scheduler"), subfolder="scheduler")
    gcfg = os.path.join(M.teacher_dir(files=("guider/*",)), "guider", "guider_config.json")
    if os.path.exists(gcfg):
        R.setdefault("guider_repo_config", json.load(open(gcfg)))      # recorded; scale set explicitly below
    guider = ClassifierFreeGuidance(guidance_scale=guidance)
    return HunyuanVideo15Pipeline(text_encoder=None, tokenizer=None, transformer=model, vae=M.vae(device, torch.float32),
                                  scheduler=sch, text_encoder_2=None, tokenizer_2=None, guider=guider)


def run_pipeline(pipe, lat, ctx, neg, n_steps: int, batch: int, sigmas=None):
    """Latents after steps 1..n_steps and the transformer outputs of step 1 (cond, uncond) of the pipeline,
    batch `batch` of the same sample (row 0 returned)."""
    caps, outs = [], []
    orig = pipe.scheduler.step

    def step(*a, **kw):
        o = orig(*a, **kw)
        caps.append(o[0][:1].detach().float().clone())
        if len(caps) >= n_steps:
            raise _Stop
        return o

    pipe.scheduler.step = step
    h = pipe.transformer.register_forward_hook(
        lambda _m, _i, o: outs.append(o[0][:1].detach().float().clone()) if len(outs) < 2 else None)
    rep = lambda v: v.expand(batch, *v.shape[1:]).contiguous()
    kw = dict(prompt_embeds=rep(ctx["emb"]), prompt_embeds_mask=rep(ctx["mask"]), prompt_embeds_2=rep(ctx["emb2"]),
              prompt_embeds_mask_2=rep(ctx["mask2"]))
    if neg is not None:
        kw.update(negative_prompt_embeds=rep(neg["emb"]), negative_prompt_embeds_mask=rep(neg["mask"]),
                  negative_prompt_embeds_2=rep(neg["emb2"]), negative_prompt_embeds_mask_2=rep(neg["mask2"]))
    try:
        pipe(height=C.HEIGHT, width=C.WIDTH, num_frames=C.FRAMES, num_inference_steps=len(sigmas) if sigmas else 50,
             sigmas=sigmas, latents=rep(lat), output_type="latent", **kw)
    except _Stop:
        pass
    finally:
        pipe.scheduler.step = orig
        h.remove()
    return caps, outs


def fp32_part(which: str, device):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    t0 = time.time()
    model = M.load_transformer(which, device, torch.float32)
    print(f"[fp32 {which}] loaded in {time.time() - t0:.0f}s", flush=True)
    ctx = M.load_ctx(C.ctx_path("vbench", PID), device, torch.float32)
    lat = M.noise(PID, CLIP).to(device)
    teacher = which == "teacher"
    neg = M.load_ctx(C.ctx_path("neg"), device, torch.float32) if teacher else None
    res = {}
    # ours
    ours_steps, ours_v = [], []
    t1 = time.time()
    if teacher:
        M.sample_teacher(model, lat, ctx, neg, device, step_cb=lambda i, x, vc, vu: (
            ours_steps.append(x.float().clone()), ours_v.extend([vc.float(), vu.float()] if i == 0 else [])),
            stop_after=5)
        sigmas = None
    else:
        M.sample_student(model, lat, ctx, device, shift=C.STUDENT_SHIFT, step_cb=lambda k, x, v: (
            ours_steps.append(x.float().clone()), ours_v.append(v.float()) if k == 0 else None))
        sigmas = [1.0 - (1000 - s) / 1000.0 for s in C.STUDENT_STEP_LIST]   # base sigmas; the scheduler shifts them
    res["ours_s"] = time.time() - t1
    pipe = pipeline(model, C.TEACHER_GUIDANCE if teacher else 1.0, device)
    n = len(ours_steps)
    p1_steps, p1_v = run_pipeline(pipe, lat, ctx, neg, n, 1, sigmas)
    p2_steps, p2_v = run_pipeline(pipe, lat, ctx, neg, n, 2, sigmas)
    names = ["cond", "uncond"] if teacher else ["cond"]
    for j, nm in enumerate(names):
        res[f"first_forward_{nm}"] = dict(ours_vs_pipe=rel(ours_v[j], p1_v[j]), floor_b2_vs_b1=rel(p2_v[j], p1_v[j]))
    res["steps"] = [dict(step=i + 1, ours_vs_pipe=rel(ours_steps[i], p1_steps[i]),
                         floor_b2_vs_b1=rel(p2_steps[i], p1_steps[i])) for i in range(n)]
    if not teacher:   # LightX2V's x0-form update vs the diffusers scheduler's Euler step, same velocities
        sig, _ = M.student_schedule(C.STUDENT_SHIFT)
        res["student_sigmas"] = sig
    ok = all(res[f"first_forward_{nm}"]["ours_vs_pipe"] <= max(1e-5, 3 * res[f"first_forward_{nm}"]["floor_b2_vs_b1"])
             for nm in names)
    finite = all(torch.isfinite(x).all() for x in ours_steps)
    res["pass"] = bool(ok and finite)
    R[f"fp32_{which}"] = res
    print(f"[fp32 {which}]", json.dumps(res, indent=1), flush=True)
    del pipe, model
    M._VAE.clear()
    gc.collect(); torch.cuda.empty_cache()
    return res["pass"]


def bf16_part(device):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = C.output_dir("check")
    texts = D.read_prompts(D.VBENCH_300)
    ctx = M.load_ctx(C.ctx_path("vbench", PID), device)
    neg = M.load_ctx(C.ctx_path("neg"), device)
    lat = M.noise(PID, CLIP)
    res = {}
    ok = True
    for arm in ("teacher", "student", "student_s9"):
        mname, sampler, shift = C.ARMS[arm]
        if arm != "student_s9":
            t0 = time.time()
            model = M.load_transformer(mname, device)
            res[f"{mname}_load_s"] = time.time() - t0
            with torch.no_grad():
                x = lat.to(device, M.DTYPE)
                a = M.denoise(model, x, 1000.0, ctx).float()
                b = M.model_forward(model, x, 1000.0, ctx).float()
                xb = x.expand(2, -1, -1, -1, -1)
                b2 = M.model_forward(model, xb, 1000.0, ctx)[:1].float()
                torch.cuda.synchronize()
                tt = []
                for fn in (lambda: M.denoise(model, x, 937.5, ctx), lambda: M.model_forward(model, x, 937.5, ctx)):
                    torch.cuda.synchronize(); s = time.time(); fn(); torch.cuda.synchronize(); tt.append(time.time() - s)
            res[f"{mname}_first_forward_bf16"] = dict(ours_vs_model_forward=rel(a, b), floor_b2_vs_b1=rel(b2, b),
                                                      forward_s_compact=tt[0], forward_s_masked=tt[1],
                                                      peak_gb=torch.cuda.max_memory_allocated() / 2**30)
            print(f"[bf16 {mname}]", res[f"{mname}_first_forward_bf16"], flush=True)
        t1 = time.time()
        if sampler == "teacher":
            z = M.sample_teacher(model, lat, ctx, neg, device)
        else:
            z = M.sample_student(model, lat, ctx, device, shift=shift)
        torch.cuda.synchronize()
        t2 = time.time()
        frames = M.decode(z, device)[0]
        t3 = time.time()
        fin = bool(torch.isfinite(z).all())
        ok = ok and fin and frames.std() > 2.0
        write_mp4(frames, os.path.join(out, f"{arm}_v{PID:03d}_k{CLIP}.mp4"), C.FPS)
        res[f"{arm}_clip"] = dict(sample_s=t2 - t1, decode_s=t3 - t2, finite=fin, frame_mean=float(frames.mean()),
                                  frame_std=float(frames.std()), peak_gb=torch.cuda.max_memory_allocated() / 2**30)
        print(f"[bf16 {arm}] clip", res[f"{arm}_clip"], texts[PID][:40], flush=True)
        if arm in ("teacher", "student_s9"):
            del model
            M._VAE.clear(); gc.collect(); torch.cuda.empty_cache()
    R["bf16"] = res
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", default="fp32_teacher,fp32_student,bf16")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    R["gpu"] = torch.cuda.get_device_name(0)
    R["code"] = M.code_hash()
    R["sample"] = dict(prompt=PID, clip=CLIP)
    ok = True
    for w in a.what.split(","):
        if w == "fp32_teacher":
            ok &= fp32_part("teacher", a.device)
        elif w == "fp32_student":
            ok &= fp32_part("student", a.device)
        elif w == "bf16":
            ok &= bf16_part(a.device)
        out = C.output_dir("check")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "parity.json"), "w") as f:
            json.dump(R, f, indent=1, default=str)
    print(f"[check] {'PASS' if ok else 'FAIL'}", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
