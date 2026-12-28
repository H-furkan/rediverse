#!/usr/bin/env python
"""Kandinsky 6.0 FastGen-PDD ReDiverse: diverse videos from the 8-step PDD student of Kandinsky 6.0 Pro.

Run from the root of a clone of the ReDiverse repository (the HF copy of this file is the same file):
  # once: FastGen at the pinned commit plus one added configuration file, in third_party/FastGen-k6
  bash kandinsky6/setup_fastgen.sh
  # prompt and seeds of the second example on the model card, next to the student alone from the same noise
  python -m kandinsky6.hub.generate_kandinsky6_pdd --prompt "A robot riding a bicycle on the beach" --prompt-index 610 \
      --clips 0,1,2,3 --compare --out out_k6
  # any prompt
  python -m kandinsky6.hub.generate_kandinsky6_pdd --prompt "a red fox running through fresh snow" --clips 0-3

Writes <out>/rediverse/i<I>_k<k>.mp4 (864x480, 121 frames, 24 fps, with the soundtrack the model generates) with the final
latents next to it (i<I>_k<k>.pt: video [1, 16, 31, 60, 108], audio [1, 40, 218], bf16) and, with --compare, the seed-matched
student alone in <out>/student/; <out>/run.json records the settings.

What it does (ReDiverse, arXiv:2611.18550), only in the first of the student's 8 sampling steps:
  ReDiverse-FT  a rank-32 LoRA (float32, applied unmerged) on the video stream of blocks 0..55 of the student
                (kandinskylab/Kandinsky-6.0-FastGen-PDD), trained to match block 55 of the teacher Kandinsky 6.0 Pro at its
                forward 6 of 50 (5 CFG-5 steps from the same noise). This is the released setting.
  ReDiverse-TF  off by default; --tf-band B adds sum_k alpha_k s_k u_k to block 55's video rows, with the prompt's top-8
                teacher directions u_k, s_k and alpha_k ~ U[-B, B]. The directions take the teacher 31 to 39 min per prompt
                (3.3 GB, cached). It adds diversity and, at the strengths we tried (2 and 4), lowers text alignment.
The other seven steps, the text encoders and the decoders are untouched. The audio stream carries no adapter, but it is
coupled to the video stream, so the soundtrack changes with the video; its quality was not evaluated.
Seeds (I = --prompt-index, or --vbench-id): clip k starts from torch.randn((1, 16, 31, 60, 108)) on a CPU generator seeded
with 1_000_000 + I * 100003 + k; the initial audio latent is torch.randn((1, 40, 218)) with seed 434_243 + I, the same for all
clips of a prompt index. From the same text context an H100 and an H200 gave bit-identical latents in the clips we compared, an
RTX PRO 6000 gave a different clip. The script encodes the prompt on your GPU, and small differences in that encoding can change
the clip too, so your clips need not equal the previews on the model card.

Models: the student repository holds only its transformer. The teacher repository supplies the text encoders and decoders,
and FastGen builds the network from the teacher's transformer before it loads the student's weights, so both repositories
are downloaded (70 GB + 90 GB); the teacher itself is only run to estimate directions (--tf-band).
Licence: student, teacher and adapter are MIT; FastGen is Apache-2.0.
Hardware: one GPU with 80 GB of memory (peak 67 GiB) and about 80 GB of host RAM. The text encoder, the student and the
decoder run one after the other. A clip takes 103 s of sampling + 15 s of decoding on an H100 (H200: 100 + 14 s, RTX PRO 6000:
128 + 18 s); loading the student takes 2 to 6 minutes.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import time

ADAPTER_REPO = "ReDiverse/Kandinsky-6.0-FastGen-PDD-ReDiverse"
ADAPTER_FILE = "kandinsky-6.0-fastgen-pdd-rediverse.safetensors"
ADAPTER_REVISION = "12d354fa523cfea85397957f14339fcd56865772"            # the release commit of ADAPTER_REPO, pinned at upload
STUDENT_REPO = "kandinskylab/Kandinsky-6.0-FastGen-PDD"
STUDENT_REVISION = "71d07c9a959b81de97adddcd9fb3005fcaf452c3"
TEACHER_REPO = "kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers"
TEACHER_REVISION = "7be18aed6fbd64653c0c4872fddfe4a3e3e109f5"
BLOCK, TAU = 55, 6                 # collapsed block l, teacher forward tau
TITLE = "Kandinsky 6.0 FastGen-PDD ReDiverse"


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
        texts = read_prompts(VBENCH_300)
        if not 0 <= a.vbench_id < len(texts):
            raise SystemExit(f"--vbench-id takes 0 to {len(texts) - 1}; use --prompt and --prompt-index for other prompts")
        text = texts[a.vbench_id]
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
        raise SystemExit(f"could not get {ADAPTER_FILE} from {ADAPTER_REPO} ({type(e).__name__}: {e}); pass --adapter PATH") from e


def adapter_metadata(path: str) -> dict:
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as f:
        return dict(f.metadata() or {})


def default_directions(prompt: str, idx: int) -> str:
    root = os.path.expanduser(os.environ.get("REDIVERSE_CACHE", os.path.join("~", ".cache", "rediverse")))
    key = hashlib.sha256(prompt.encode()).hexdigest()[:12]
    return os.path.join(root, "directions", "kandinsky6-pdd", f"i{idx:03d}_{key}.pt")


def get_context(a, prompt: str, idx: int) -> dict:
    """The prompt's text context: encoded here, or --context FILE, whose text must be the prompt."""
    from kandinsky6 import model as M
    if a.context:
        ctx = M.read_ctx(a.context)
        if ctx["text"] != prompt:
            raise SystemExit(f"{a.context} is the context of {ctx['text']!r}, not of {prompt!r}")
        return ctx
    M.plain_backend()
    enc = M.load_text_encoder(a.device)
    ctx = M.encode_text(enc, prompt, idx)
    del enc
    M.free(a.device)
    return ctx


def get_directions(path: str, ctx: dict, prompt: str, idx: int, device) -> float:
    """Estimate the prompt's directions with the teacher into `path` unless it holds them already; returns the seconds."""
    from kandinsky6 import estimate_directions as E
    from kandinsky6 import model as M
    if os.path.isfile(path):
        E.check_file(path, prompt, idx, BLOCK, TAU)
        print(f"[rediverse] directions from {path}", flush=True)
        return 0.0
    t0 = time.time()
    print(f"[rediverse] estimating the directions of block {BLOCK} with the teacher (25 rollouts) -> {path}", flush=True)
    cfg = M.fastgen_config()
    M.set_backend(cfg)
    teacher = M.load_teacher(device, cfg)
    E.estimate(teacher, ctx, prompt, idx, {BLOCK: path}, TAU)
    del teacher
    M.free(device)
    return time.time() - t0


def build_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", default=None, help="prompt text")
    ap.add_argument("--prompt-index", type=int, default=None,
                    help="index I of every seed rule: noise of clip k, TF coefficients, direction latents (default 0)")
    ap.add_argument("--vbench-id", type=int, default=None, help="VBench prompt i with --prompt-index i")
    ap.add_argument("--clips", default="0-3", help="clip indices k, e.g. 0-3 or 0,1,2,5")
    ap.add_argument("--adapter", default=None, help=f"local {ADAPTER_FILE} (default: download from {ADAPTER_REPO} at the "
                                                    "commit pinned in ADAPTER_REVISION)")
    ap.add_argument("--ft-scale", type=float, default=1.0, help="strength of the adapter (lora_B x this; released: 1)")
    ap.add_argument("--no-ft", action="store_true", help="no adapter")
    ap.add_argument("--tf-band", type=float, default=0.0,
                    help="ReDiverse-TF strength B: alpha ~ U[-B, B] (released: 0 = off, no teacher run)")
    ap.add_argument("--directions", default=None,
                    help="direction file of this prompt (cache); estimated with the teacher when missing "
                         "(default: $REDIVERSE_CACHE or ~/.cache/rediverse, directions/kandinsky6-pdd/...)")
    ap.add_argument("--compare", action="store_true", help="also render the student alone from the same noise")
    ap.add_argument("--context", default=None, help="use this saved text context of the prompt instead of encoding it")
    ap.add_argument("--save-context", action="store_true", help="also write the text context to <out>/context.pt")
    ap.add_argument("--latents-only", action="store_true", help="do not decode: write the final latents only")
    ap.add_argument("--out", default="out_kandinsky6")
    ap.add_argument("--device", default="cuda:0")
    return ap


def main(argv=None):
    a = build_args().parse_args(argv)
    import torch
    from kandinsky6 import config as C
    from kandinsky6 import lora as L
    from kandinsky6 import model as M
    from rediverse.data import parse_ids
    from rediverse.seeds import alpha_record, h3_eval_audio_seed, tf_alphas, wan_eval_seed

    # the constants of this file are the package's released setting
    assert (C.STUDENT_REPO, C.STUDENT_REVISION) == (STUDENT_REPO, STUDENT_REVISION)
    assert (C.TEACHER_REPO, C.TEACHER_REVISION) == (TEACHER_REPO, TEACHER_REVISION)
    assert (C.ANCHOR_BLOCK, C.TAU) == (BLOCK, TAU)
    prompt, idx = resolve_prompt(a)
    clips, dev = parse_ids(a.clips), a.device
    use_ft, use_tf = not a.no_ft and a.ft_scale != 0.0, a.tf_band != 0.0
    adapter = resolve_adapter(a.adapter) if use_ft else None          # before any model is loaded
    fastgen = C.use_fastgen()
    ours, out = use_ft or use_tf, os.path.abspath(a.out)
    arms = [("rediverse" if ours else "student", ours)] + ([("student", False)] if a.compare and ours else [])
    run = dict(model=TITLE, prompt=prompt, prompt_index=idx, clips=clips, arms=[n for n, _ in arms], block=BLOCK,
               tau=M.check_tau(TAU), student=f"{STUDENT_REPO}@{STUDENT_REVISION}", teacher=f"{TEACHER_REPO}@{TEACHER_REVISION}",
               fastgen=C.FASTGEN_COMMIT, frames=C.FRAMES, fps=C.FPS, size=[C.HEIGHT, C.WIDTH], steps=C.STUDENT_STEPS,
               noise_seeds={k: wan_eval_seed(idx, k) for k in clips}, audio_seed=h3_eval_audio_seed(idx),
               ft_scale=a.ft_scale if use_ft else None, tf_band=a.tf_band if use_tf else None, alphas={}, code=C.code_hash(),
               gpu=M.check_gpu(dev), versions={m: __import__(m).__version__ for m in ("torch", "diffusers", "transformers")},
               started=time.strftime("%Y-%m-%d %H:%M:%S"))
    save_run = lambda: M.write_json(os.path.join(out, "run.json"), **run)
    lat_path = lambda name, k: os.path.join(out, name, f"i{idx:03d}_k{k}.pt")
    print(f"[rediverse] {TITLE}: prompt {idx} {prompt!r}, clips {clips}, FT {a.ft_scale if use_ft else 'off'}, "
          f"TF {f'band {a.tf_band:g}' if use_tf else 'off'}; FastGen {fastgen}", flush=True)

    # 1. the text context, and the teacher's directions if ReDiverse-TF is on
    t0 = time.time()
    ctx = get_context(a, prompt, idx)
    run.update(text_tokens=int(ctx["mask"].sum()), context_seconds=round(time.time() - t0, 1))
    if a.save_context:
        M.save_atomic(ctx, os.path.join(out, "context.pt"))
    U = s = None
    if use_tf:
        path = os.path.abspath(os.path.expanduser(a.directions)) if a.directions else default_directions(prompt, idx)
        run.update(directions=os.path.basename(path), directions_seconds=round(get_directions(path, ctx, prompt, idx, dev), 1))
        from rediverse.directions import load_directions
        U, s = load_directions(path, device=dev, prompt=prompt)

    # 2. the student; the adapter and the steering act in its first network call only
    t0 = time.time()
    cfg = M.fastgen_config()
    M.set_backend(cfg)
    net, _ = M.load_student(dev, cfg)
    smp, lora = M.sampler(cfg), None
    if use_ft:
        lora = L.load_adapter(net.transformer, adapter, BLOCK, TAU, strength=a.ft_scale)
        run.update(adapter=os.path.basename(adapter), adapter_sha256=file_sha256(adapter),
                   adapter_step=adapter_metadata(adapter).get("step"))
    run.update(student_load_seconds=round(time.time() - t0, 1), sampling_seconds={})
    save_run()
    for k in clips:
        for name, on in arms:
            t1 = time.time()
            offset = None
            if on and use_tf:
                al = tf_alphas(idx, k, C.N_DIR, a.tf_band)
                offset, run["alphas"][k] = L.tf_offset(U, s, al), alpha_record(al)
            with L.first_step(net.transformer, lora if on else None, offset, BLOCK) as n:
                lat = M.sample_student(net, smp, ctx, M.video_noise(idx, k), M.audio_noise(idx))
            assert n == dict(calls=C.STUDENT_STEPS, adapter_on=int(on and use_ft), edits=int(offset is not None)), n
            assert tuple(lat["video"].shape) == C.LATENT_SHAPE and torch.isfinite(lat["video"]).all(), f"clip {k}"
            M.save_atomic(lat, lat_path(name, k))
            run["sampling_seconds"][f"{name} k{k}"] = round(time.time() - t1, 1)
            print(f"[rediverse] {name} clip {k}: sampled in {time.time() - t1:.0f} s", flush=True)
    run.update(peak_gpu_gib=round(M.peak_gib(dev), 1))
    save_run()
    del net, lora, smp, U, s
    M.free(dev)

    # 3. the decoders of the teacher repository
    if not a.latents_only:
        M.plain_backend()
        pipe = M.load_decoder(dev)
        for k in clips:
            for name, _ in arms:
                lat = torch.load(lat_path(name, k), map_location="cpu")
                mp4 = lat_path(name, k)[:-3] + ".mp4"
                M.write_clip(mp4, *M.decode(pipe, lat["video"], lat["audio"]))
                print(f"[rediverse] -> {mp4}", flush=True)
    run.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    save_run()


if __name__ == "__main__":
    main()
