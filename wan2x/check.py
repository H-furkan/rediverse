#!/usr/bin/env python
"""CPU smoke test (no GPU): schedules and tau candidates, seed rule, load checks, tiny fp32 parity of the
official rcm network vs our converted diffusers model, truncation bit-exactness, 1-D vs 2-D timesteps (5B),
text-encoder path. Writes one JSON report and exits non-zero on any failed assertion.

  RCM_CODE=<NVlabs/rcm checkout> python -m wan2x.check --out results/cpu_check.json [--skip-text]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback

import torch

from rediverse import seeds
from wan2x import config as C
from wan2x import model as M
from wan import model as WM

DEV = "cpu"
REP: dict = {"code_hash": None, "checks": {}, "failures": []}


def section(name):
    def deco(fn):
        def run(*a, **k):
            t = time.time()
            try:
                out = fn(*a, **k)
                REP["checks"][name] = dict(ok=True, s=round(time.time() - t, 1), **(out or {}))
            except Exception as e:  # noqa: BLE001
                REP["checks"][name] = dict(ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])
                REP["failures"].append(name)
            print(f"[check] {name}: {json.dumps(REP['checks'][name], default=str)[:1500]}", flush=True)
        return run
    return deco


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / (b.norm() + 1e-30))


@section("schedules")
def schedules():
    out = {}
    for name in C.STUDENTS:
        st = C.student(name)
        fam = C.family(st["family"])
        sch = M.student_schedule(st)
        s1 = sch[0]["sigma_out"]
        tf = M.teacher_forwards(fam)
        near = sorted(tf, key=lambda r: abs(r["sigma_out"] - s1))[:3]
        out[name] = dict(student=sch, sigma_after_step1=s1,
                         tau_candidates=[dict(k=r["k"], sigma_in=round(r["sigma_in"], 5), sigma_out=round(r["sigma_out"], 5),
                                              err=round(abs(r["sigma_out"] - s1), 5)) for r in near])
        if st["sampler"] == "rcm":
            other = "float32" if st["timestep_mul"] == "float64" else "float64"
            out[name]["t_net_other_mul"] = [M.bf16_timestep(t, other) for t in st["rf_t"][:-1]]
    return out


@section("seed_rule")
def seed_rule():
    fam = C.family("wan2.1-1.3b")
    init, extra = M.clip_noise(fam, seeds.wan_eval_seed(10, 0), 3)
    ref = seeds.wan_latent(seeds.wan_eval_seed(10, 0), fam["frames"])
    assert torch.equal(init, ref), "wan2.1 initial latent != rediverse.seeds.wan_latent"
    f5 = C.family("wan2.2-5b")
    i5, _ = M.clip_noise(f5, seeds.prompt_seed(10, 0), 2)
    return dict(w21_shape=list(init.shape), w22_shape=list(i5.shape), w22_tokens=f5["tokens"], w21_tokens=fam["tokens"])


def official_net(st):
    """rcm WanModel (official code) + the upstream DMAD loader, fp32 on CPU."""
    from wan2x import official
    return official.load_net(st, "cpu", torch.float32)


def tiny_inputs(z=16, t=2, h=8, w=8, seed=0):
    g = torch.Generator("cpu").manual_seed(seed)
    x = torch.randn(1, z, t, h, w, generator=g)
    ctx = torch.randn(1, C.TEXT_LEN, C.TEXT_DIM, generator=g) * 0.2
    ctx[:, 20:] = 0
    return x, ctx


@section("rcm_students_load_and_tiny_parity")
def rcm_students():
    out = {}
    for name in ("dmad-1.3b", "rcm-1.3b"):
        st = C.student(name)
        rep = {}
        ours = M.load_student(st, DEV, torch.float32, report=rep)
        n_model = len(ours.state_dict())
        assert rep["n_tensors"] == rep["n_converted"] == n_model, (rep["n_tensors"], rep.get("n_converted"), n_model)
        net, lax = official_net(st)
        x, ctx = tiny_inputs()
        res = {}
        for tval in (M.student_schedule(st)[0]["t_net"], 500.0):
            with torch.no_grad():
                v_off = net(x_B_C_T_H_W=x, timesteps_B_T=torch.tensor([[tval]], dtype=torch.float32), crossattn_emb=ctx)
                v_our = M.call(ours, x, ctx, tval, DEV)
            res[str(tval)] = dict(rel=rel(v_our, v_off), maxabs=float((v_our - v_off).abs().max()),
                                  rms_off=float(v_off.pow(2).mean().sqrt()))
        teacher = M.load_teacher(C.family(st["family"]), DEV, torch.float32)
        tsd = teacher.state_dict()
        wdiff = {k: rel(v, tsd[k]) for k, v in list(ours.state_dict().items()) if k in
                 ("blocks.0.attn1.to_q.weight", "blocks.15.ffn.net.0.proj.weight", "proj_out.weight")}
        with torch.no_grad():
            v_t = M.call(teacher, x, ctx, 999.0, DEV)
            v_s = M.call(ours, x, ctx, 999.0, DEV)
        out[name] = dict(load=rep, strict_false_would_drop=lax, tiny_fp32=res, weight_rel_diff_vs_teacher=wdiff,
                         out_rel_diff_vs_teacher=rel(v_s, v_t))
        assert all(r["rel"] < 1e-4 for r in res.values()), f"{name}: official vs ours rel diff {res}"
        del ours, net, teacher
    return out


@section("w21_teacher_truncation")
def w21_trunc():
    fam = C.family("wan2.1-1.3b")
    m = M.load_teacher(fam, DEV, torch.float32)
    x, ctx = tiny_inputs()
    t = torch.tensor([999.0])
    d = {n: WM.assert_truncation_matches(m, x, t, ctx, n) for n in (1, 15, 30)}
    return dict(maxabs=d)


@section("w22_teacher_student")
def w22():
    fam = C.family("wan2.2-5b")
    st = C.student("fastwan-5b")
    t = M.load_teacher(fam, DEV, torch.float32)
    s = M.load_student(st, DEV, torch.float32)
    tk, sk = set(t.state_dict()), set(s.state_dict())
    assert tk == sk, f"key sets differ {sorted(tk ^ sk)[:4]}"
    cfg_t = {k: v for k, v in dict(t.config).items() if not k.startswith("_")}
    cfg_s = {k: v for k, v in dict(s.config).items() if not k.startswith("_")}
    assert cfg_t == cfg_s, f"configs differ: {set(cfg_t.items()) ^ set(cfg_s.items())}"
    from safetensors import safe_open
    with safe_open(os.path.join(M.student_path(st), "transformer", "diffusion_pytorch_model.safetensors"), "pt") as fh:
        skeys = list(fh.keys())
        sdt = sorted({str(fh.get_slice(k).get_dtype()) for k in skeys})
    assert set(skeys) == tk, f"student file keys != model keys: {sorted(set(skeys) ^ tk)[:4]}"
    x, ctx = tiny_inputs(z=48)
    tt = torch.tensor([999.0])
    trunc = {n: WM.assert_truncation_matches(t, x, tt, ctx, n) for n in (1, 30)}
    # 1-D timestep (our call) vs the pipeline's expanded per-token timesteps
    seq = x.shape[2] * (x.shape[3] // 2) * (x.shape[4] // 2)
    with torch.no_grad():
        v1 = t(hidden_states=x, timestep=tt, encoder_hidden_states=ctx, return_dict=False)[0]
        v2 = t(hidden_states=x, timestep=tt.view(1, 1).expand(1, seq).contiguous(), encoder_hidden_states=ctx,
               return_dict=False)[0]
        vs = M.call(s, x, ctx, 1000.0, DEV)
        vt = M.call(t, x, ctx, 1000.0, DEV)
    wd = rel(s.state_dict()["blocks.10.attn1.to_q.weight"].float(), t.state_dict()["blocks.10.attn1.to_q.weight"].float())
    return dict(n_keys=len(tk), student_file_tensors=len(skeys), student_file_dtypes=sdt, trunc_maxabs=trunc,
                ts_1d_vs_2d_rel=rel(v1, v2), ts_1d_vs_2d_maxabs=float((v1 - v2).abs().max()),
                student_vs_teacher_out_rel=rel(vs, vt), weight_rel_diff=wd)


@section("text_encoder_path")
def text_path():
    out = {}
    for fname in ("wan2.1-1.3b",):
        fam = C.family(fname)
        tok, enc = M.text_encoder(fam, DEV)
        emb, n = WM.embed(tok, enc, "a yellow bicycle", DEV)
        out[fname] = dict(shape=list(emb.shape), dtype=str(emb.dtype), seq_len=n, rms=float(emb[:, :n].float().pow(2).mean().sqrt()),
                          zero_tail=bool((emb[:, n:] == 0).all()))
        del enc
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-text", action="store_true")
    ap.add_argument("--only", default=None, help="comma list of sections")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "16")))
    REP["code_hash"] = M.code_hash()
    REP["torch"] = torch.__version__
    import diffusers
    REP["diffusers"] = diffusers.__version__
    fns = dict(schedules=schedules, seed_rule=seed_rule, rcm=rcm_students, w21_trunc=w21_trunc, w22=w22, text=text_path)
    sel = a.only.split(",") if a.only else list(fns)
    if a.skip_text and "text" in sel:
        sel.remove("text")
    for k in sel:
        fns[k]()
    M.write_json(a.out, REP)
    print(f"[check] wrote {a.out}; failures: {REP['failures']}", flush=True)
    sys.exit(1 if REP["failures"] else 0)


if __name__ == "__main__":
    main()
