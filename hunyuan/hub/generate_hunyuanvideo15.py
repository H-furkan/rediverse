#!/usr/bin/env python
"""HunyuanVideo-1.5 lightx2v ReDiverse: diverse videos from the lightx2v 4-step HunyuanVideo-1.5 480p T2V student.

Run from the root of a clone of the ReDiverse repository (the HF copy of this file is the same file):
  # the project-page setting (FT x 0.5 + TF band 4), page clips of VBench prompt 30
  python -m hunyuan.hub.generate_hunyuanvideo15 --vbench-id 30 --clips 0-3 --out out_hy --compare
  # any prompt (prompt index 0 seeds noise, TF coefficients and teacher directions)
  python -m hunyuan.hub.generate_hunyuanvideo15 --prompt "a red fox running through fresh snow" --clips 0-3
  # adapter only (no teacher needed)
  python -m hunyuan.hub.generate_hunyuanvideo15 --prompt "a red fox running through fresh snow" --no-tf

Writes <out>/rediverse/i<I>_k<k>.mp4 with the final latents next to it (i<I>_k<k>.pt, bf16 [1, 32, 21, 30, 53]) and,
with --compare, the seed-matched student alone in <out>/student/; <out>/run.json records the settings. 81 frames at
848x480, 16 fps.

What it does (ReDiverse, arXiv:2611.18550), only in the student's first denoising step (sigma 1 -> 0.9375):
  ReDiverse-FT  a rank-32 LoRA (float32, applied unmerged) on both MMDiT streams of blocks 0..43 of the student
                (lightx2v hy1.5_t2v_480p_lightx2v_4step), trained to match block 43 of the teacher HunyuanVideo-1.5
                480p T2V at its forward 12 of 50 (11 CFG-3 steps from the same noise). The shipped file holds the
                project-page strength 0.5 (lora_B x 0.5 baked in), so it is used at --ft-scale 1.
  ReDiverse-TF  the prompt's top-8 principal directions of the teacher's block-43 video stream (N = 25 conditional
                rollouts to forward 12; about 13 min plus the teacher load on one RTX PRO 6000, cached, 1.1 GB per
                prompt); each clip adds sum_k alpha_k s_k u_k to block 43's output, alpha_k ~ U[-4, 4].
Seeds (I = --prompt-index, or --vbench-id): clip k starts from torch.randn((1, 32, 21, 30, 53)) on a CPU generator
seeded with 1_000_000 + I * 100003 + k; alpha = rediverse.seeds.tf_alphas(I, k, 8, band); the direction latents use
the seeds 1_000_000 + I * 100003 + j, j = 100..124. The text condition is the teacher repo's Qwen2.5-VL-7B + ByT5
encoder (HunyuanVideo15Pipeline.encode_prompt); the student samples 4 steps (shift 5, guidance 1) in bf16 and the
VAE of the teacher repo decodes.

Licence: the student and teacher are under the Tencent Hunyuan Community License (its territory excludes the
European Union, the United Kingdom and South Korea; outputs must not be used to improve other AI models); the
adapter is a Model Derivative under the same licence.
Hardware: the project-page clips were rendered on one 96 GB RTX PRO 6000 Blackwell. The text encoder (16 GB), the
teacher (16.7 GB in bf16, only to estimate directions) and the student (16.7 GB + 0.4 GB float32 LoRA) are loaded one
after the other; about 25 s per clip (11 s sampling, 14 s decoding); 64 GB of host RAM.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time

ADAPTER_REPO = "ReDiverse/HunyuanVideo-1.5-lightx2v-ReDiverse"
ADAPTER_FILE = "hunyuanvideo-1.5-lightx2v-rediverse.safetensors"
ADAPTER_REVISION = "5306fa95676589a68d61d7190c3e651c71e7f309"  # the release commit of ADAPTER_REPO, pinned at upload
STUDENT_REPO = "lightx2v/Hy1.5-Distill-Models"
STUDENT_REVISION = "7b9085bb910387ab5edd834b95bfc9f830f8e4c9"
STUDENT_FILE = "hy1.5_t2v_480p_lightx2v_4step.safetensors"
TEACHER_REPO = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v"
TEACHER_REVISION = "286be7ce72277246578a3e3cc2487e95ddae5bcf"
BLOCK, TAU = 43, 12                # collapsed block l, teacher forward tau
PAGE_FT_SCALE = 0.5                # project-page FT strength relative to the trained adapter
PAGE_TF_BAND = 4.0                 # project-page TF band: alpha ~ U[-4, 4]
TITLE = "HunyuanVideo-1.5 lightx2v ReDiverse"


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def resolve_prompt(a):
    """(prompt text, prompt index I) from --vbench-id or --prompt / --prompt-index."""
    from rediverse.data import VBENCH_300, read_prompts
    if a.vbench_id is not None:
        text = read_prompts(VBENCH_300)[a.vbench_id]
        if a.prompt is not None and a.prompt != text:
            raise SystemExit(f"--vbench-id {a.vbench_id} is {text!r}, not --prompt {a.prompt!r}")
        if a.prompt_index is not None and a.prompt_index != a.vbench_id:
            raise SystemExit("--vbench-id sets --prompt-index; pass one of them")
        return text, a.vbench_id
    if a.prompt is None:
        raise SystemExit("pass --prompt TEXT (and optionally --prompt-index I) or --vbench-id i")
    return a.prompt, 0 if a.prompt_index is None else a.prompt_index


def resolve_adapter(path: str = None) -> str:
    """--adapter PATH if given; else ADAPTER_FILE of ADAPTER_REPO at the commit pinned in ADAPTER_REVISION. No unpinned
    download: with ADAPTER_REVISION None it stops and asks for --adapter."""
    if path:
        p = os.path.abspath(os.path.expanduser(path))
        if not os.path.isfile(p):
            raise SystemExit(f"no adapter file at {p}")
        return p
    if ADAPTER_REVISION is None:
        raise SystemExit(f"no revision of {ADAPTER_REPO} is pinned in this script (ADAPTER_REVISION = None): run "
                         f"`hf download {ADAPTER_REPO} --local-dir <dir>` and pass --adapter <dir>/{ADAPTER_FILE}")
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(ADAPTER_REPO, ADAPTER_FILE, revision=ADAPTER_REVISION)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"could not get {ADAPTER_FILE} from {ADAPTER_REPO} ({type(e).__name__}: {e}); "
                         "pass --adapter PATH (the repository is gated: accept its conditions on the model page and "
                         "log in with `hf auth login`)") from e


def adapter_metadata(path: str) -> dict:
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as f:
        return dict(f.metadata() or {})


def baked_scale(meta: dict) -> float:
    """The lora_B scale already multiplied into the file: rediverse_baked_lora_B_scale (Hub file), else lora_B_scale
    (a hunyuan.scale_adapter copy), else 1 (a training adapter). Both keys present must agree."""
    b1, b2 = meta.get("rediverse_baked_lora_B_scale"), meta.get("lora_B_scale")
    if b1 is not None and b2 is not None and float(b1) != float(b2):
        raise SystemExit(f"adapter metadata disagree: rediverse_baked_lora_B_scale {b1} vs lora_B_scale {b2}")
    return float(b1 if b1 is not None else b2 if b2 is not None else 1.0)


def ft_scale_for(meta: dict, requested: float | None) -> tuple[float, float]:
    """(ft_scale applied to lora_B at load, baked scale of the file). Default: the page strength relative to the file,
    PAGE_FT_SCALE / baked, which is exactly 1.0 for the shipped file (lora_B x 0.5 baked in): the page strength is
    then never applied twice."""
    baked = baked_scale(meta)
    if requested is not None:
        return float(requested), baked
    s = PAGE_FT_SCALE / baked
    if baked == PAGE_FT_SCALE:
        assert s == 1.0, (s, baked)
    return s, baked


def cache_dir() -> str:
    return os.path.expanduser(os.environ.get("REDIVERSE_CACHE", os.path.join("~", ".cache", "rediverse")))


def default_directions(prompt: str, idx: int) -> str:
    key = hashlib.sha256(prompt.encode()).hexdigest()[:12]
    return os.path.join(cache_dir(), "directions", "hunyuanvideo15", f"i{idx:03d}_{key}.pt")


def check_direction_file(path: str, prompt: str, idx: int):
    """The cached directions must be those of this prompt, prompt index (seeds of the rollouts), site and forward."""
    import torch
    from hunyuan import config as C
    d = torch.load(path, map_location="cpu", mmap=True)
    want = dict(prompt=prompt, prompt_idx=idx, block=BLOCK, k=TAU, variant=C.VARIANT, shape=[C.TOKENS, C.DIM])
    bad = {key: (d.get(key), v) for key, v in want.items() if d.get(key) != v}
    if tuple(d["U"].shape)[1:] != (C.TOKENS * C.DIM,) or d["U"].shape[0] < C.N_DIR or d["s"].shape[0] < C.N_DIR:
        bad["U/s shape"] = (tuple(d["U"].shape), tuple(d["s"].shape))
    if bad:
        raise SystemExit(f"{path} does not hold the directions of this run: {bad}")


def free_cuda():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode(prompt: str, dev) -> dict:
    """The prompt's context exactly as hunyuan.encode_prompts stores it (CPU: emb, mask, emb2, mask2, text, ...)."""
    from hunyuan import model as M
    pipe = M.text_pipeline(dev)
    d = M.embed(pipe, prompt, dev)
    del pipe
    free_cuda()
    return d


def ctx_on(d: dict, dev) -> dict:
    """hunyuan.model.load_ctx on an in-memory context: embeddings and masks in the model dtype on `dev`."""
    from hunyuan import model as M
    out = {k: d[k].to(dev, M.DTYPE) for k in ("emb", "mask", "emb2", "mask2")}
    out["text"] = d["text"]
    return out


def ensure_directions(path: str, ctx: dict, prompt: str, idx: int, tau: dict, dev) -> float:
    """Estimate the directions with the teacher into `path` unless it holds them already; returns the seconds spent."""
    from hunyuan import estimate_directions as E
    from hunyuan import model as M
    if os.path.isfile(path):
        check_direction_file(path, prompt, idx)
        print(f"[rediverse] directions from {path}", flush=True)
        return 0.0
    t0 = time.time()
    print(f"[rediverse] estimating the teacher directions ({TEACHER_REPO}, 25 conditional rollouts to forward {TAU}, "
          f"block {BLOCK}) -> {path}", flush=True)
    teacher = M.load_transformer("teacher", dev)
    U, s, ev, js = E.estimate(teacher, ctx, idx, BLOCK, TAU, dev)
    del teacher
    free_cuda()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    E.save(path, U, s, ev, js, idx, prompt, TAU, BLOCK, tau, teacher=f"{TEACHER_REPO}@{TEACHER_REVISION}")
    dt = time.time() - t0
    print(f"[rediverse] directions: s = {[round(float(x), 2) for x in s]}, {dt:.0f} s", flush=True)
    return dt


def sample_clip(model, z, ctx, dev, state: dict, ft: bool, off=None):
    """One clip from the initial latent z (CPU float32), exactly the sampling of hunyuan.generate's ReDiverse arms:
    the TF offset `off` ([1, TOKENS, DIM] or None) is added to block l's video stream in step 1 by the hook of
    hunyuan.lora.tf_hook (state["step"] tracks the step), and the adapter (ft=True) is enabled for step 1 and
    disabled from step 2 on (sample_student's adapter gate). ft=False and off=None is the student alone.
    Returns the final latent in the model dtype (bf16)."""
    from hunyuan import config as C
    from hunyuan import model as M
    state["off"] = off
    if ft:
        model.enable_adapters()
    lat = M.sample_student(model, z, ctx, dev, shift=C.STUDENT_SHIFT,
                           step_hook=lambda kk: state.__setitem__("step", kk), adapter_gate=ft)
    state["off"] = None
    return lat


def build_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", default=None, help="prompt text")
    ap.add_argument("--prompt-index", type=int, default=None,
                    help="index I of every seed rule: noise of clip k, TF alphas, direction latents (default 0)")
    ap.add_argument("--vbench-id", type=int, default=None,
                    help="VBench prompt i with --prompt-index i (reproduces the project-page clips of that prompt)")
    ap.add_argument("--clips", default="0-3", help="clip indices k, e.g. 0-3 or 0,2,5")
    ap.add_argument("--adapter", default=None, help=f"local {ADAPTER_FILE} (default: download from {ADAPTER_REPO} at the "
                                                    "commit pinned in ADAPTER_REVISION)")
    ap.add_argument("--ft-scale", type=float, default=None,
                    help=f"lora_B scale applied at load (default: page strength {PAGE_FT_SCALE:g} / the file's baked "
                         "lora_B scale = 1.0 for the shipped file)")
    ap.add_argument("--no-ft", action="store_true", help="no adapter (TF only)")
    ap.add_argument("--tf-band", type=float, default=PAGE_TF_BAND,
                    help=f"TF strength: alpha ~ U[-band, band] (default: the page band {PAGE_TF_BAND:g})")
    ap.add_argument("--no-tf", action="store_true", help="no teacher directions (FT only; no teacher needed)")
    ap.add_argument("--directions", default=None,
                    help="direction file of this prompt (cache); estimated with the teacher when missing "
                         "(default: $REDIVERSE_CACHE or ~/.cache/rediverse, directions/hunyuanvideo15/...)")
    ap.add_argument("--estimate-only", action="store_true", help="estimate / check the directions and exit")
    ap.add_argument("--compare", action="store_true", help="also render the student alone from the same noise")
    ap.add_argument("--save-context", action="store_true", help="also write the text context to <out>/context.pt")
    ap.add_argument("--out", default="out_hunyuanvideo15")
    ap.add_argument("--device", default="cuda:0")
    return ap


def main(argv=None):
    a = build_args().parse_args(argv)
    import torch
    from hunyuan import config as C
    from hunyuan import lora as L
    from hunyuan import model as M
    from rediverse import directions as R
    from rediverse.data import parse_ids
    from rediverse.seeds import alpha_record, tf_alphas, wan_eval_seed
    from rediverse.video_io import write_mp4

    # the constants of this file are the package's released setting
    assert (C.STUDENT_REPO, C.STUDENT_REVISION, C.STUDENT_FILE) == (STUDENT_REPO, STUDENT_REVISION, STUDENT_FILE)
    assert (C.TEACHER_REPO, C.TEACHER_REVISION) == (TEACHER_REPO, TEACHER_REVISION)
    assert (C.ANCHOR_BLOCK, C.TAU, C.TF_DIRECTION_FORWARD) == (BLOCK, TAU, TAU)
    assert (C.PAGE_FT_SCALE, C.PAGE_TF_BAND) == (PAGE_FT_SCALE, PAGE_TF_BAND)
    prompt, idx = resolve_prompt(a)
    clips = parse_ids(a.clips)
    use_ft = not a.no_ft and a.ft_scale != 0.0
    use_tf = not a.no_tf and a.tf_band != 0.0
    adapter = resolve_adapter(a.adapter) if use_ft and not a.estimate_only else None   # before any model load
    dev = a.device
    tau = M.check_tau(TAU)                     # asserted against the real teacher / student schedules
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    run = dict(model=TITLE, prompt=prompt, prompt_index=idx, clips=clips, block=BLOCK, tau=tau,
               student=f"{STUDENT_REPO}@{STUDENT_REVISION}/{STUDENT_FILE}", teacher=f"{TEACHER_REPO}@{TEACHER_REVISION}",
               frames=C.FRAMES, fps=C.FPS, size=[C.HEIGHT, C.WIDTH], shift=C.STUDENT_SHIFT,
               sigmas=M.student_schedule(C.STUDENT_SHIFT)[0], code=M.code_hash(),
               versions=dict(torch=torch.__version__, diffusers=__import__("diffusers").__version__,
                             transformers=__import__("transformers").__version__, peft=__import__("peft").__version__),
               started=time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"[rediverse] {TITLE}: prompt {idx} {prompt!r}, clips {clips}, FT {'on' if use_ft else 'off'}, "
          f"TF {'band ' + format(a.tf_band, 'g') if use_tf else 'off'}; block {BLOCK}, tau {TAU}", flush=True)

    # 1. the text context (teacher repo's Qwen2.5-VL-7B + ByT5, the pipeline's encode_prompt), then freed
    t0 = time.time()
    d = encode(prompt, dev)
    run.update(text_tokens=d["n_tokens"], glyph_tokens=d["n_glyph"], encode_seconds=round(time.time() - t0, 1))
    if a.save_context:
        torch.save(d, os.path.join(out, "context.pt"))
    ctx = ctx_on(d, dev)

    # 2. TF directions (teacher, once per prompt; cached)
    dpath = None
    if use_tf or a.estimate_only:
        dpath = os.path.abspath(os.path.expanduser(a.directions)) if a.directions else default_directions(prompt, idx)
        dt = ensure_directions(dpath, ctx, prompt, idx, tau, dev)
        run.update(directions=dpath, directions_sha256=file_sha256(dpath), directions_seconds=round(dt, 1))
    if a.estimate_only:
        run.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        if torch.cuda.is_available():
            run.update(peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
        json.dump(run, open(os.path.join(out, "run.json"), "w"), indent=1)
        return

    # 3. the student with the step-1 adapter gate and the block-43 TF hook
    t0 = time.time()
    model = M.load_transformer("student", dev)
    if use_ft:
        meta = adapter_metadata(adapter)
        ft_scale, baked = ft_scale_for(meta, a.ft_scale)
        L.load_adapter(model, adapter, BLOCK, TAU, b_scale=ft_scale)          # left disabled
        run.update(adapter=adapter, adapter_sha256=file_sha256(adapter), ft_scale=ft_scale, baked_lora_B_scale=baked,
                   ft_strength=ft_scale * baked, adapter_step=meta.get("step"), bank_guidance=meta.get("bank_guidance"))
    state = {}
    U = s = None
    if use_tf:
        L.tf_hook(model, BLOCK, state)
        rec = R.load_direction_file(dpath)
        U, s = rec["U"][:C.N_DIR].to(dev), rec["s"][:C.N_DIR].to(dev, torch.float32)
        del rec
        run.update(tf_band=a.tf_band)
    run.update(student_load_seconds=round(time.time() - t0, 1))
    ours = use_ft or use_tf
    arms = [("rediverse" if ours else "student", ours)] + ([("student", False)] if a.compare and ours else [])
    run.update(arms=[n for n, _ in arms], alphas={}, noise_seeds={k: wan_eval_seed(idx, k) for k in clips})
    json.dump(run, open(os.path.join(out, "run.json"), "w"), indent=1)

    t0, n = time.time(), 0
    for k in clips:
        for name, on in arms:
            z = M.noise(idx, k)                                                 # CPU float32
            t1 = time.time()
            if on:
                off = None
                if use_tf:
                    al = tf_alphas(idx, k, C.N_DIR, a.tf_band)
                    off = R.tf_offset(al.to(dev), s, U).reshape(1, C.TOKENS, C.DIM)
                    run["alphas"][k] = alpha_record(al)
                lat = sample_clip(model, z, ctx, dev, state, use_ft, off)
            else:                                                               # the student alone
                if use_ft:
                    model.disable_adapters()
                lat = sample_clip(model, z, ctx, dev, state, False, None)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t2 = time.time()
            assert torch.isfinite(lat).all(), f"non-finite latent, clip {k}"
            dd = os.path.join(out, name)
            os.makedirs(dd, exist_ok=True)
            torch.save(lat.cpu(), os.path.join(dd, f"i{idx:03d}_k{k}.pt"))
            frames = M.decode(lat, dev)[0]
            write_mp4(frames, os.path.join(dd, f"i{idx:03d}_k{k}.mp4"), C.FPS)
            n += 1
            print(f"  [{n}] {name} clip {k}: sample {t2 - t1:.0f} s, decode {time.time() - t2:.0f} s -> "
                  f"{dd}/i{idx:03d}_k{k}.mp4", flush=True)
    run.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), seconds_per_clip=round((time.time() - t0) / max(n, 1), 1))
    if torch.cuda.is_available():
        run.update(peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
    json.dump(run, open(os.path.join(out, "run.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
