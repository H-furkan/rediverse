#!/usr/bin/env python
"""FastFrames-L ReDiverse: diverse videos from Apple's autoregressive FastFrames-L (2 steps per latent frame).

  git clone https://github.com/apple-aiml-research/ml-fastframes
  git -C ml-fastframes checkout a65c59240e01cf1de86197fa771ca09b38cf592a
  export FASTFRAMES_CODE=$PWD/ml-fastframes
  # the project-page setting (FT + TF band 4), page clips of VBench prompt 30
  python -m fastframes.hub.generate_fastframes --vbench-id 30 --clips 0-3 --out out_fastframes --compare
  # any prompt (prompt index 0 seeds noise, TF coefficients and teacher directions)
  python -m fastframes.hub.generate_fastframes --prompt "a red fox in the snow" --clips 0-3
  # adapter only (no teacher needed)
  python -m fastframes.hub.generate_fastframes --prompt "a red fox in the snow" --no-tf

Writes <out>/rediverse/i<I>_k<k>.mp4 and its latents i<I>_k<k>.pt ([1, 21, 16, 60, 104] bf16, as on the page) and,
with --compare, the seed-matched student alone in <out>/student/; <out>/run.json records the settings. 81 frames at
832x480, 16 fps, decoded with FastFrames-L's pixel decoder.

What it does (ReDiverse, arXiv:2611.18550), only in the student's first forward (t = 1000) of latent frame 0:
  ReDiverse-FT  a rank-32 LoRA (float32, unmerged) on self- and cross-attention q/k/v/o and both FFN linears of
                blocks 0..32 of the FastFrames-L DiT, trained to match block 32 of the shipped causal teacher
                (fastframes-l-intermediate/causal_teacher, CFG 5) at its forward 12 of 48 on the same noise.
  ReDiverse-TF  the prompt's top-8 principal directions of the causal teacher's block-32 frame-0 activations
                (25 conditional rollouts to forward 12, about 1 min on one GPU plus the teacher load, cached);
                each clip adds sum_k alpha_k s_k u_k to block 32's output, alpha_k ~ U[-4, 4].
That forward runs the reference (non-fused) path of Apple's code; everything else is FastFrames.rollout (KV refiner
context) of the user's ml-fastframes checkout, with the same seed rule as the project page:
  clip k     initial noise and the 3 x 21 re-noising draws from one CPU generator seeded with
             rediverse.seeds.wan_eval_seed(I, k) (fastframes.model.clip_noise)
  TF alphas  rediverse.seeds.tf_alphas(I, k, 8, band)
  directions latents rediverse.seeds.wan_direction_seed(I, j), j = 100..124 (fastframes.estimate_directions)
I = --prompt-index (or --vbench-id). The text condition is the umT5 context of fastframes.model.encode (padding rows
dropped). FastFrames-L and its causal teacher are under Apple's research-only licence (apple-amlr); this adapter is a
Model Derivative under the same terms.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

ADAPTER_REPO = "ReDiverse/FastFrames-L-ReDiverse"
ADAPTER_FILE = "fastframes-l-rediverse.safetensors"
ADAPTER_REVISION = "2f026856095db6ce5fb7880c5ea47bed4ab22e69"  # the release commit of ADAPTER_REPO, pinned at upload
PAGE_FT_SCALE = 1.0                # the project-page FT strength (relative to the trained adapter)
PAGE_TF_BAND = 4.0                 # the project-page TF band
TITLE = "FastFrames-L ReDiverse"


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def cache_dir() -> str:
    return os.environ.get("REDIVERSE_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "rediverse")


def default_directions(prompt: str, idx: int) -> str:
    key = hashlib.sha256(prompt.encode()).hexdigest()[:12]
    return os.path.join(cache_dir(), "directions", "fastframes-l", f"i{idx:03d}_{key}.pt")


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


def build_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", default=None, help="prompt text")
    ap.add_argument("--prompt-index", type=int, default=None,
                    help="index I of every seed rule: noise and re-noise of clip k, TF alphas, direction latents (default 0)")
    ap.add_argument("--vbench-id", type=int, default=None,
                    help="VBench prompt i with --prompt-index i (reproduces the project-page clips of that prompt)")
    ap.add_argument("--clips", default="0-3", help="clip indices k, e.g. 0-3 or 0,2,5")
    ap.add_argument("--adapter", default=None, help=f"local {ADAPTER_FILE} (default: download from {ADAPTER_REPO} at the "
                                                    "commit pinned in ADAPTER_REVISION)")
    ap.add_argument("--ft-scale", type=float, default=None,
                    help=f"multiplies the adapter's alpha / r in the active forward (default: page strength "
                         f"{PAGE_FT_SCALE:g} / the file's baked lora_B scale)")
    ap.add_argument("--no-ft", action="store_true", help="no adapter (TF only)")
    ap.add_argument("--tf-band", type=float, default=PAGE_TF_BAND,
                    help=f"TF strength: alpha ~ U[-band, band] (default: the page band {PAGE_TF_BAND:g})")
    ap.add_argument("--no-tf", action="store_true", help="no teacher directions (FT only; no teacher needed)")
    ap.add_argument("--directions", default=None,
                    help="direction file of this prompt (cache); estimated with the causal teacher when missing "
                         "(default: <REDIVERSE_CACHE or ~/.cache/rediverse>/directions/fastframes-l/...)")
    ap.add_argument("--estimate-only", action="store_true", help="estimate / check the directions and exit")
    ap.add_argument("--compare", action="store_true", help="also render the student alone from the same noise")
    ap.add_argument("--save-context", action="store_true", help="also write the umT5 context to <out>/context.pt")
    ap.add_argument("--out", default="out_fastframes")
    ap.add_argument("--code", default=None,
                    help="checkout of github.com/apple-aiml-research/ml-fastframes at commit "
                         "a65c59240e01cf1de86197fa771ca09b38cf592a (default $FASTFRAMES_CODE)")
    ap.add_argument("--device", default="cuda:0")
    return ap


def write_json(path: str, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def main(argv=None):
    a = build_args().parse_args(argv)
    from fastframes import config as C
    if a.code:
        C.set_code_dir(a.code)
    import torch
    from fastframes import estimate_directions as E
    from fastframes import model as M
    from rediverse import directions as R
    from rediverse.data import parse_ids
    from rediverse.seeds import tf_alphas, wan_eval_seed

    prompt, idx = resolve_prompt(a)
    clips = parse_ids(a.clips)
    use_ft, use_tf = not a.no_ft, not a.no_tf
    adapter = resolve_adapter(a.adapter) if use_ft and not a.estimate_only else None   # before any model load
    dev = a.device
    block, tau = C.RELEASE_BLOCK, C.TAU_FRAME0
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    M.ff()                                       # the Apple checkout (commit checked) before any model load
    run = dict(model=TITLE, prompt=prompt, prompt_index=idx, clips=clips, block=block, tau=tau, frame=0,
               student=f"{C.REPO}@{C.REVISION}:fastframes-l", teacher=f"{C.REPO}@{C.REVISION}:{C.TEACHER_INDEX}",
               apple_code=f"{C.CODE_URL}@{C.CODE_COMMIT}", code_hash=M.code_hash(),
               started=time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"[rediverse] {TITLE}: prompt {idx} {prompt!r}, clips {clips}, FT {'on' if use_ft else 'off'}, "
          f"TF {'band ' + format(a.tf_band, 'g') if use_tf else 'off'}; block {block}, tau {tau}", flush=True)

    # 1. umT5 context. The teacher (directions to estimate) needs it before the student is loaded; otherwise the
    #    student pipeline's own umT5 encoder (FastFrames.from_pretrained) encodes the prompt and is dropped.
    dpath = None
    if use_tf or a.estimate_only:
        dpath = os.path.abspath(a.directions) if a.directions else default_directions(prompt, idx)
    need_teacher = dpath is not None and not os.path.isfile(dpath)
    if a.estimate_only and not need_teacher:
        M.check_direction_file(dpath, prompt, idx, block, tau)
        print(f"[rediverse] directions from {dpath} (nothing to estimate)", flush=True)
        run.update(directions=dpath, directions_sha256=file_sha256(dpath), directions_seconds=0.0)
        write_json(os.path.join(out, "run.json"), run)
        return
    pipe = None
    t0 = time.time()
    if need_teacher or a.estimate_only:
        enc = M.load_text_encoder(dev)
        emb = M.encode(enc, [prompt])[0]
        del enc
        torch.cuda.empty_cache()
    else:
        pipe = M.load_student(dev, text_encoder=True)
        emb = M.encode(pipe.text_encoder, [prompt])[0]
        pipe.text_encoder = None
        torch.cuda.empty_cache()
    print(f"[rediverse] umT5 context {tuple(emb.shape)}, {time.time() - t0:.0f} s", flush=True)
    if a.save_context:
        torch.save(dict(emb=emb, prompt=prompt, prompt_idx=idx), os.path.join(out, "context.pt"))

    # 2. TF directions (causal teacher, once per prompt; cached)
    if dpath is not None:
        dt = 0.0
        if need_teacher:
            t0 = time.time()
            print(f"[rediverse] estimating the teacher directions ({C.N_DIRECTION_SAMPLES} conditional rollouts to "
                  f"forward {tau}, block {block}, latent frame 0) -> {dpath}", flush=True)
            teacher = M.load_teacher(dev)
            t1 = time.time()
            U, sv, ev, seeds = E.estimate(teacher, emb, idx, block, tau)
            E.save(dpath, U, sv, ev, seeds, idx, prompt, block, tau)
            del teacher
            torch.cuda.empty_cache()
            dt = time.time() - t0
            print(f"[rediverse] directions: s = {[round(float(x), 3) for x in sv]}, teacher load {t1 - t0:.0f} s, "
                  f"rollouts + PCA {time.time() - t1:.0f} s", flush=True)
            run.update(directions_teacher_load_seconds=round(t1 - t0, 1), directions_rollout_seconds=round(time.time() - t1, 1))
        else:
            print(f"[rediverse] directions from {dpath}", flush=True)
        M.check_direction_file(dpath, prompt, idx, block, tau)
        run.update(directions=dpath, directions_sha256=file_sha256(dpath), directions_seconds=round(dt, 1))
    if a.estimate_only:
        write_json(os.path.join(out, "run.json"), run)
        return

    # 3. the student (FastFrames.rollout) with the intervention at the first forward of latent frame 0
    if pipe is None:
        pipe = M.load_student(dev)
    lora = None
    if use_ft:
        meta = M.check_adapter(adapter, block, tau)
        lora = M.load_adapter(pipe.dit, adapter)
        baked = float(meta.get("rediverse_baked_lora_B_scale", 1.0))
        ft_scale = a.ft_scale if a.ft_scale is not None else PAGE_FT_SCALE / baked
        for m in lora.values():
            m.scale *= ft_scale
        run.update(adapter=adapter, adapter_sha256=file_sha256(adapter), ft_scale=ft_scale, baked_lora_B_scale=baked,
                   lora_modules=len(lora))
    U = s = None
    if use_tf:
        U, s = R.load_directions(dpath, C.N_DIR, dev, prompt=prompt)
        run.update(tf_band=a.tf_band)
    arms = [("rediverse" if (use_ft or use_tf) else "student", True)]
    if a.compare and (use_ft or use_tf):
        arms.append(("student", False))
    run.update(arms=[n for n, _ in arms])
    write_json(os.path.join(out, "run.json"), run)
    t0, n = time.time(), 0
    for k in clips:
        noise, trans = M.clip_noise(wan_eval_seed(idx, k))
        for name, on in arms:
            off = None
            if on and use_tf:
                alpha = tf_alphas(idx, k, C.N_DIR, a.tf_band).to(dev)
                off = R.tf_offset(alpha, s, U).reshape(1, C.FRAME_TOKENS, C.DIM)
            lat, feats, mods = M.student_rollout(pipe, emb, noise, trans, lora=lora if on else None, tf_offset=off,
                                                 block=block, intervene_frames=C.INTERVENE_FRAMES)
            d = os.path.join(out, name)
            os.makedirs(d, exist_ok=True)
            torch.save(lat.cpu(), os.path.join(d, f"i{idx:03d}_k{k}.pt"))
            M.save_mp4(os.path.join(d, f"i{idx:03d}_k{k}.mp4"), M.decode_student(pipe, feats, mods))
            n += 1
            print(f"  [{n}] {name} clip {k}: {(time.time() - t0) / n:.0f} s/clip -> {d}/i{idx:03d}_k{k}.mp4", flush=True)
    run.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), seconds_per_clip=round((time.time() - t0) / max(n, 1), 1))
    write_json(os.path.join(out, "run.json"), run)


if __name__ == "__main__":
    main()
