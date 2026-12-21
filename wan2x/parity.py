#!/usr/bin/env python
"""GPU parity (checklist step 3): our sampling loops vs the official network / pipeline, fed OUR text embeddings.

Teacher (every family): our UniPC + CFG loop (wan2x.model.sample_teacher, 1-D timesteps) vs diffusers WanPipeline
  (prompt_embeds / negative_prompt_embeds = our contexts, latents = our initial noise, output_type latent,
  expand_timesteps as in the repo's model_index), first conditional forward and latents after steps 1..5
  (the pipeline is interrupted after step 5). Floor: the pipeline at batch 2 (sample 0 + another clip) vs batch 1.
rcm students (DMAD, rCM): our diffusers model + sample_rcm vs the official rcm WanModel + upstream loader + the
  upstream re-noise loop (wan2x.official), same initial noise and injected step noises; first forward and x after
  steps 1..4. Floor: the official net at batch 2 vs batch 1.
FastWan: the official reference is FastVideo's WanDMDPipeline, which is not installed; this reports the load, the
  fp32-vs-bf16 gap of our transcribed loop and the batch floor of our loop (the DiT is the teacher's diffusers class,
  whose parity the teacher section establishes).

Precision: fp32 with TF32 off (cuDNN and matmul) first, then bf16 (the production dtype). Exit 1 when an fp32
first-forward relative difference exceeds 1e-4 (gross mismatch), so afterok dependents only start on a sound port.

  RCM_CODE=<NVlabs/rcm checkout> python -m wan2x.parity --family wan2.1-1.3b --out results/parity_wan2.1-1.3b.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import torch

from rediverse import seeds
from rediverse.data import VBENCH_300, read_prompts
from wan2x import config as C
from wan2x import model as M

PROMPT, CLIP, CLIP_B = 10, 0, 1
N_TEACHER_STEPS = 5


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def set_precision(fp32: bool):
    """TF32 off for cuDNN and matmul in both passes (it only affects float32 math)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def pipeline_run(fam, model, emb, neg, lats, device, n_steps):
    """WanPipeline on `lats` [B, ...] fp32; returns (first conditional transformer output, [latents after step i])."""
    from diffusers import WanPipeline
    sch = M.teacher_scheduler(fam)        # fresh, unset; the pipeline sets its timesteps
    pipe = WanPipeline(tokenizer=None, text_encoder=None, vae=M.vae(fam, device), scheduler=sch, transformer=model,
                       transformer_2=None, boundary_ratio=None, expand_timesteps=fam["name"] == "wan2.2-5b")
    pipe.set_progress_bar_config(disable=True)
    first, steps = {}, []
    def grab(_m, _i, o):          # must return None: a forward hook's return value replaces the module output
        if "v" not in first:
            first["v"] = (o[0] if isinstance(o, tuple) else o).float().cpu()
        return None
    h = model.register_forward_hook(grab)

    def cb(p, i, t, kw):
        steps.append(kw["latents"].float().cpu())
        if i + 1 >= n_steps:
            p._interrupt = True
        return {}
    b = lats.shape[0]
    try:
        with torch.no_grad():
            pipe(prompt=None, prompt_embeds=emb.to(device).expand(b, -1, -1), negative_prompt_embeds=neg.to(device).expand(b, -1, -1),
                 height=fam["height"], width=fam["width"], num_frames=fam["frames"], num_inference_steps=fam["teacher_steps"],
                 guidance_scale=fam["teacher_guidance"], latents=lats.to(device, torch.float32), output_type="latent",
                 callback_on_step_end=cb, callback_on_step_end_tensor_inputs=["latents"])
    finally:
        h.remove()
    return first["v"], steps


def teacher_section(fam, emb, neg, init, init_b, device, dtype):
    model = M.load_teacher(fam, device, dtype)
    rec = []
    t0 = time.time()
    M.sample_teacher(fam, model, init, emb, neg, device, n_steps_run=N_TEACHER_STEPS, record=rec)
    t_ours = time.time() - t0
    v_p, st_p = pipeline_run(fam, model, emb, neg, init, device, N_TEACHER_STEPS)
    v_p2, st_p2 = pipeline_run(fam, model, emb, neg, torch.cat([init, init_b]), device, N_TEACHER_STEPS)
    out = dict(first_forward_rel=rel(rec[0], v_p[:1]),
               steps_rel=[rel(rec[1 + i], st_p[i]) for i in range(N_TEACHER_STEPS)],
               floor_first_forward_rel=rel(v_p2[:1], v_p[:1]),
               floor_steps_rel=[rel(st_p2[i][:1], st_p[i]) for i in range(N_TEACHER_STEPS)],
               s_per_5_steps_ours=round(t_ours, 1))
    del model
    torch.cuda.empty_cache()
    return out


def rcm_section(st, fam, emb, init, noises, init_b, noises_b, device, dtype):
    from wan2x import official
    rep = {}
    ours = M.load_student(st, device, dtype, report=rep)
    rec_o = []
    M.sample_rcm(st, ours, init, noises, emb, device, record=rec_o)
    del ours
    torch.cuda.empty_cache()
    net, lax = official.load_net(st, device, dtype)
    rec_r, rec_r2 = [], []
    _, t_steps = official.official_loop(st, net, init.to(device), noises, emb, dtype, record=rec_r)
    official.official_loop(st, net, torch.cat([init, init_b]).to(device),
                           [torch.cat([a, b]) for a, b in zip(noises, noises_b)], emb, dtype, record=rec_r2)
    n = len(rec_o) - 1
    out = dict(load=rep, rcm_strict_false_report=lax, t_steps_official=t_steps,
               t_net_ours=[s["t_net"] for s in M.student_schedule(st)],
               first_forward_rel=rel(rec_o[0], rec_r[0]), steps_rel=[rel(rec_o[1 + i], rec_r[1 + i]) for i in range(n)],
               floor_first_forward_rel=rel(rec_r2[0][:1], rec_r[0]),
               floor_steps_rel=[rel(rec_r2[1 + i][:1], rec_r[1 + i]) for i in range(n)])
    del net
    torch.cuda.empty_cache()
    return out


def fastwan_section(st, fam, emb, init, noises, init_b, noises_b, device, dtype):
    model = M.load_student(st, device, dtype)
    r1, r2 = [], []
    M.sample_fastvideo_dmd(st, model, init, noises, emb, device, record=r1)
    M.sample_fastvideo_dmd(st, model, torch.cat([init, init_b]), [torch.cat([a, b]) for a, b in zip(noises, noises_b)],
                           emb, device, record=r2)
    del model
    torch.cuda.empty_cache()
    return dict(schedule=M.student_schedule(st), rec=r1,
                floor_first_forward_rel=rel(r2[0][:1], r1[0]), floor_steps_rel=[rel(r2[1 + i][:1], r1[1 + i]) for i in range(len(r1) - 1)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", required=True, choices=list(C.FAMILIES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    dev = a.device
    fam = C.family(a.family)
    texts = read_prompts(VBENCH_300)
    M.ensure_contexts(fam, [PROMPT], dev, texts)
    emb = M.load_ctx(C.ctx_path(fam["name"], PROMPT), texts[PROMPT]).to(dev)
    neg = M.load_ctx(C.neg_ctx_path(fam["name"]), fam["neg"]).to(dev)
    students = [n for n, s in C.STUDENTS.items() if s["family"] == a.family]
    nmax = max(M.n_renoise(C.student(n)) for n in students)
    init, noises = M.clip_noise(fam, seeds.prompt_seed(PROMPT, CLIP), nmax)
    init_b, noises_b = M.clip_noise(fam, seeds.prompt_seed(PROMPT, CLIP_B), nmax)
    rep = dict(family=a.family, code_hash=M.code_hash(), torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
               sample=dict(prompt=PROMPT, clip=CLIP, clip_b=CLIP_B), sections={})
    import diffusers
    rep["diffusers"] = diffusers.__version__
    fail = []
    for prec, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        set_precision(prec == "fp32")
        r = rep["sections"].setdefault(prec, {})
        t0 = time.time()
        r["teacher"] = teacher_section(fam, emb, neg, init, init_b, dev, dtype)
        print(f"[parity] {prec} teacher {json.dumps(r['teacher'])} ({time.time() - t0:.0f} s)", flush=True)
        for n in students:
            st = C.student(n)
            k = M.n_renoise(st)
            t0 = time.time()
            if st["sampler"] == "rcm":
                r[n] = rcm_section(st, fam, emb, init, noises[:k], init_b, noises_b[:k], dev, dtype)
            else:
                r[n] = fastwan_section(st, fam, emb, init, noises[:k], init_b, noises_b[:k], dev, dtype)
            print(f"[parity] {prec} {n} {json.dumps({kk: vv for kk, vv in r[n].items() if kk != 'rec'}, default=str)} "
                  f"({time.time() - t0:.0f} s)", flush=True)
        if prec == "fp32":
            for n, v in r.items():
                if "first_forward_rel" in v and not v["first_forward_rel"] < 1e-4:
                    fail.append(f"{n}: fp32 first-forward rel {v['first_forward_rel']:.2e}")
    for prec in ("fp32", "bf16"):     # FastWan: fp32 vs bf16 of our transcribed loop
        r = rep["sections"][prec]
        for n in students:
            if "rec" in r.get(n, {}):
                r[n]["_rec"] = r[n].pop("rec")
    for n in students:
        if "_rec" in rep["sections"]["fp32"].get(n, {}):
            a32, a16 = rep["sections"]["fp32"][n].pop("_rec"), rep["sections"]["bf16"][n].pop("_rec")
            rep["sections"]["bf16"][n]["vs_fp32_first_forward_rel"] = rel(a16[0], a32[0])
            rep["sections"]["bf16"][n]["vs_fp32_steps_rel"] = [rel(a16[1 + i], a32[1 + i]) for i in range(len(a32) - 1)]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        vid = M.decode(fam, init, dev)          # memory / time of the float32 VAE at full geometry (content irrelevant)
    rep["decode"] = dict(frames=int(vid.shape[1]), s=round(time.time() - t0, 1),
                         peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
    print(f"[parity] decode {rep['decode']}", flush=True)
    rep["failures"] = fail
    M.write_json(a.out, rep)
    print(f"[parity] wrote {a.out}; failures {fail}", flush=True)
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
