#!/usr/bin/env python
"""Checks of the PDD student path.

  --what tiny     CPU, float32, a tiny random MiniMax-H3 + a random PDD file: (1) our loop == diffusers' own t2va blocks
                  (set timesteps, pack latents, denoise) driving the same model; (2) our loop == an independent rollout that
                  applies the 4 heads of a block one after the other as 4 small Euler steps on frozen features; (3) both
                  comparisons fail when the heads are armed one block late.
  --what student  one 96 GB GPU, real weights: the load checks of h3pdd.model.apply_pdd, then our loop vs diffusers' blocks on
                  3 clips, against the batch-1 vs batch-2 rounding floor.

  python -m h3pdd.check --what tiny                       # < 1 min; needs PAI's loader file and the two scheduler configs
  python -m h3pdd.check --what student --device cuda:0    # contexts of VBench prompts 50 and 250
Writes outputs/minimax-h3-pdd/check/<what>.json; exit code 1 on failure.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import time
from types import SimpleNamespace

import torch

from h3 import model as H
from h3pdd import config as P
from h3pdd import model as M


def rel(a, b) -> float:
    a, b = a.double().cpu(), b.double().cpu()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


class Velocities:
    """Records the video velocity of every transformer call."""

    def __init__(self, model):
        self.v = []
        self.h = model.register_forward_hook(lambda _m, _i, o: self.v.append(o[0].float().cpu()))

    def close(self):
        self.h.remove()
        return self.v


@torch.no_grad()
def diffusers_rollout(model, x0, ctx, device, steps):
    """diffusers 0.40.0's own MiniMax-H3 t2va blocks, fed our text context and noise. The latent state stays float32
    between steps there (ours is rounded to the model dtype)."""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLatentsStep, MiniMaxH3SetTimestepsStep
    from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3DenoiseStep
    from diffusers.modular_pipelines.modular_pipeline import PipelineState
    sch_v, sch_a = M.schedulers()
    comp = SimpleNamespace(transformer=model, scheduler=sch_v, audio_scheduler=sch_a, _execution_device=torch.device(device),
                           patch_size=H.PATCH, vae_latent_channels=H.LATENT_C, audio_channels=2,
                           audio_latent_channels=ctx["audio_rows"].shape[-1], keyframe_noise_aug=0.999)
    st = PipelineState()
    for k in ("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices"):
        st.set(k, ctx[k].to(device), "denoiser_input_fields")
    st.set("prompt_embeds", ctx["prompt_embeds"].to(device, H.DTYPE))
    st.set("num_inference_steps", steps)
    a = ctx["audio_rows"].float().clone()          # clones: the official loop writes its state in place
    st.set("latents", x0.float().clone())
    st.set("audio_latents", a.reshape(2, H.NUM_AUDIO_LATENTS, -1).permute(0, 2, 1))
    for k, v in (("num_latent_frames", H.LATENT_T), ("latent_height", H.LATENT_H), ("latent_width", H.LATENT_W),
                 ("num_audio_latents", H.NUM_AUDIO_LATENTS), ("num_condition_video_rows", 0), ("num_condition_audio_rows", 0)):
        st.set(k, v)
    for block in (MiniMaxH3SetTimestepsStep(), MiniMaxH3PrepareLatentsStep(), MiniMaxH3DenoiseStep()):
        _, st = block(comp, st)
    return H.unpack(st.get("latents")[None])


@torch.no_grad()
def headwise_rollout(model, x0, ctx, device):
    """PDD from its definition, not from PAI's code: at each block start one forward gives the features h entering the
    output layer; then x += dt_j * (W_j h + b_j) for the block's 4 intervals. Grid written out independently."""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep as T

    def grid(s):
        r = [1 - j / P.N_INTERVALS for j in range(P.N_INTERVALS + 1)]
        sig = [s * x / (1 + (s - 1) * x) for x in r]
        return sig, [sig[j] - sig[j + 1] for j in range(P.N_INTERVALS)]
    (sv, dv), (sa, da) = grid(12.0), grid(3.0)
    d, feats = H.dev_ctx(ctx, device), {}
    hk = model.proj_out.register_forward_pre_hook(lambda _m, i: feats.__setitem__("h", i[0]))
    x, a = H.pack(x0.float().to(device)), ctx["audio_rows"].float().to(device)[None].clone()
    for b in range(P.NFE):
        j0 = b * P.BLOCK_SIZE
        uniq, idx = T.build_row_timesteps(ctx["video_indices"], ctx["audio_indices"], 0, 0, int(ctx["text_indices"].numel()),
                                          1 - sv[j0], 1 - sa[j0], 0.999, 1.0)
        model(hidden_states=x, audio_hidden_states=a, encoder_hidden_states=d["prompt_embeds"], timestep=uniq.to(device),
              timestep_indices=idx.to(device), return_dict=False,
              **{k: d[k] for k in ("token_tags", "position_ids", "video_indices", "audio_indices", "text_indices")})
        h = feats["h"]
        hv, ha = h[:, d["video_indices"]], h[:, d["audio_indices"]]
        for j in range(j0, j0 + P.BLOCK_SIZE):
            x = x + dv[j] * (hv @ model.proj_out.weight[j].T + model.proj_out.bias[j])
            a = a + da[j] * (ha @ model.audio_proj_out.weight[j].T + model.audio_proj_out.bias[j])
    hk.remove()
    return H.unpack(x)


def tiny() -> dict:
    from diffusers import MiniMaxH3Transformer3DModel
    from safetensors.torch import save_file
    H.DTYPE = torch.float32
    H.LATENT_T, H.LATENT_H, H.LATENT_W, H.ROWS_PER_FRAME = 2, 4, 6, 6
    H.NUM_VIDEO_ROWS, H.NUM_AUDIO_LATENTS, H.NUM_AUDIO_ROWS = 12, 5, 10
    torch.manual_seed(0)
    O = M.official()
    base = MiniMaxH3Transformer3DModel(num_attention_heads=2, attention_head_dim=32, hidden_size=48, num_layers=2,
                                       num_refiner_layers=1, ffn_dim=64, text_dim=40, freq_dim=32, time_embed_hidden_dim=48,
                                       time_embed_dim=24, rope_freq_dim=4).float().eval()
    full = copy.deepcopy(base)
    n = O.add_lora(full, O.DEFAULT_PDD_CONFIG["lora_targets"].split(","), 64, 64.0)
    O.attach_parallel_decoder(full, P.N_INTERVALS)
    sd = {k: (torch.randn_like(p) * 0.03 if "lora_" in k else p.detach() + 0.05 * torch.randn_like(p))
          for k, p in full.named_parameters() if "lora_" in k or k.split(".")[0] in ("proj_out", "audio_proj_out")}
    assert n == 2 * 7 + 6 and len(sd) == 2 * n + 4, (n, len(sd))
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "tiny.safetensors")
        save_file({k: v.contiguous() for k, v in sd.items()}, f)
        model = copy.deepcopy(base)
        info = M.apply_pdd(model, "cpu", f, lora_modules=n, tensors=len(sd))
    ntxt = 7
    ctx = dict(prompt_embeds=torch.randn(1, ntxt, 40), audio_rows=torch.randn(H.NUM_AUDIO_ROWS, 32), **H._build_layout(ntxt))
    x0 = torch.randn(1, *H.latent_shape())
    keep = x0.clone(), ctx["audio_rows"].clone(), ctx["prompt_embeds"].clone()
    ours = M.sample(model, x0, ctx, "cpu")
    off = diffusers_rollout(model, x0, ctx, "cpu", P.STEPS)
    assert model._pdd_step_arm.index == 0
    head = headwise_rollout(model, x0, ctx, "cpu")
    assert model._pdd_step_arm.index == 0
    plain = H.sample(base, x0, ctx, "cpu", P.STEPS)
    arm = model._pdd_step_arm
    arm.index = 1
    arm.arm(1)                                     # negative control: one block late
    late = H.sample(model, x0, ctx, "cpu", P.STEPS)
    assert all(torch.equal(p, q) for p, q in zip(keep, (x0, ctx["audio_rows"], ctx["prompt_embeds"]))), "a rollout changed its inputs"
    r = dict(info=info, ours_vs_diffusers=rel(ours, off), ours_vs_headwise=rel(ours, head),
             late_vs_diffusers=rel(late, off), late_vs_headwise=rel(late, head), base_vs_student=rel(plain, ours))
    r["pass"] = r["ours_vs_diffusers"] < 1e-5 and r["ours_vs_headwise"] < 1e-5 and min(
        r["late_vs_diffusers"], r["late_vs_headwise"], r["base_vs_student"]) > 1e-3
    return r


def student(device, tol: float) -> dict:
    """Load checks, then our loop vs diffusers' blocks on 3 clips against the batch-1 vs batch-2 rounding floor."""
    t = time.time()
    model = M.load_base(device)
    r = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, load_s=round(time.time() - t))
    r["pdd"] = M.apply_pdd(model, device)
    r["loaded_gib"] = round(torch.cuda.memory_allocated() / 2**30, 1)
    print("[check] pdd:", {k: v for k, v in r["pdd"].items() if k != "file_metadata"}, r["loaded_gib"], "GiB", flush=True)
    torch.cuda.reset_peak_memory_stats()
    r["clips"], mine = {}, {}
    for i, k in ((50, 0), (50, 1), (250, 0)):
        c, x0 = M.context(i), H.eval_latent(i, k)[None]
        g, t = Velocities(model), time.time()
        a = M.sample(model, x0, c, device)
        s, va = time.time() - t, g.close()
        g = Velocities(model)
        b = diffusers_rollout(model, x0, c, device, P.STEPS)
        vb = g.close()
        assert model._pdd_step_arm.index == 0 and len(va) == len(vb) == P.NFE
        r["clips"][f"v{i:03d}_s{k}"] = dict(seconds=round(s, 1), final=rel(a, b), v=[round(rel(p, q), 4) for p, q in zip(va, vb)])
        mine[i, k] = (a, va[0])
        print(f"[check] v{i:03d}_s{k}", r["clips"][f"v{i:03d}_s{k}"], flush=True)
    r["peak_gib_b1"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    g = Velocities(model)
    two = M.sample(model, torch.stack([H.eval_latent(50, 0), H.eval_latent(50, 1)]), M.context(50), device)
    vt = g.close()
    r["floor"] = dict(final=[rel(two[n:n + 1], mine[50, n][0]) for n in (0, 1)],
                      v1=[rel(vt[0][n:n + 1], mine[50, n][1]) for n in (0, 1)])
    r["ratio_final"] = max(c["final"] for c in r["clips"].values()) / max(r["floor"]["final"])
    r["ratio_v1"] = max(c["v"][0] for c in r["clips"].values()) / max(r["floor"]["v1"])
    r["tolerance"] = tol
    r["pass"] = r["ratio_final"] <= tol and r["ratio_v1"] <= tol
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", choices=("tiny", "student"), required=True)
    ap.add_argument("--tol", type=float, default=2.5, help="--what student: allowed multiple of the rounding floor")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    r = tiny() if a.what == "tiny" else student(a.device, a.tol)
    out = P.output_dir("check", f"{a.what}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(r, f, indent=1)
    print(json.dumps(r, indent=1))
    print(f"[check] {a.what}: {'PASS' if r['pass'] else 'FAIL'}", flush=True)
    sys.exit(not r["pass"])


if __name__ == "__main__":
    main()
