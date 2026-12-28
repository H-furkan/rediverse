#!/usr/bin/env python
"""MiniMax-H3 PDD ReDiverse: diverse videos from the 8-step PDD student of MiniMax-H3 (Acc-LoRA by Alibaba PAI).

Released for research purposes and governed by the MiniMax H3 Community License (MiniMax H3, the PDD Acc-LoRA and this
adapter are MiniMax H3 Works): its Applicable Territory excludes the European Union, the United Kingdom, the Republic of
Korea and the United States of America, and the licence does not allow use outside that territory. Read h3pdd/README.md
before downloading.

Run from the root of the ReDiverse repository, in the video environment (envs/requirements-video.txt):
  # the released setting (adapter at full strength), the clips of VBench prompt 87 on the model page
  python -m h3pdd.hub.generate_h3pdd --vbench-id 87 --clips 0-3 --out out_h3pdd --compare
  # any prompt (prompt index 0 seeds the noise)
  python -m h3pdd.hub.generate_h3pdd --prompt "a red fox running through deep snow" --clips 0-3

Writes <out>/rediverse/i<I>_k<k>.mp4 (+ the final latents .pt) and, with --compare, the seed-matched student alone in
<out>/student/; <out>/run.json records the settings. 124 frames at 1344x768, 24 fps, no audio track.

What it does (ReDiverse-FT, arXiv:2611.18550), only in the student's first forward (of 8): a rank-32 LoRA (float32,
unmerged) on attn.to_q/k/v/out.0, ff.net.0.proj, ff.net.2 of transformer blocks 0..45, trained to match block 45 of the
teacher (MiniMax-H3 without the PDD LoRA, 50 steps) at its forward 6 (landing at sigma 0.98851; the student's first step
lands at 0.98824). The other 7 forwards run the student unchanged.

Noise: clip k starts from seed h3_eval_seed(I, k) = 1_000_000 + (10000 + I) * 100003 + k, the audio rows of all clips from
h3_eval_audio_seed(I), with I = --prompt-index (or --vbench-id).

Weights (pinned in h3/config.py and h3pdd/config.py; about 145 GB, downloaded on first use into the Hugging Face cache):
the MiniMax-H3 transformer, text encoder, VAE, tokenizer and schedulers, and PAI's PDD Acc-LoRA with its loader
minimax_h3_pdd.py, which is imported from that repository. The text encoder, the student and the VAE each run alone on
the GPU; the student with the adapter peaks at 75.3 GiB (measured on an H200).
"""
from __future__ import annotations

import argparse
import json
import os
import time

ADAPTER_REPO = "ReDiverse/MiniMax-H3-PDD-ReDiverse"
ADAPTER_FILE = "minimax-h3-pdd-rediverse.safetensors"
ADAPTER_REVISION = "63ac7810432adcc1ba657e23855e8914de3ae500"            # the release commit of ADAPTER_REPO, pinned at upload
TITLE = "MiniMax-H3 PDD ReDiverse"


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


def adapter_header(path: str, block: int) -> dict:
    """Metadata of the adapter file, checked against the student before any model is loaded."""
    from safetensors import safe_open

    from h3pdd.arms import check_adapter
    try:
        with safe_open(path, "pt") as f:
            meta = dict(f.metadata() or {})
        check_adapter(meta, block)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"{path} is not an adapter for this model: {e}") from e
    return meta


def load_context(path: str, prompt: str, idx: int) -> dict:
    """A context written by --save-context (or h3.encode_prompts), checked against the prompt and its audio noise."""
    import torch

    from h3 import model as H
    from rediverse import seeds
    ctx = H.load_ctx(path)
    if ctx["prompt"].strip() != prompt.strip() or ctx["prompt_idx"] != idx:
        raise SystemExit(f"{path} holds prompt {ctx['prompt_idx']} {ctx['prompt']!r}, not {idx} {prompt!r}")
    if not torch.equal(ctx["audio_rows"], seeds.h3_audio_noise(seeds.h3_eval_audio_seed(idx), H.NUM_AUDIO_ROWS)):
        raise SystemExit(f"{path}: the audio noise is not that of evaluation prompt {idx}")
    return ctx


def render(ctx, idx: int, clips, arms, adapter: str, ft_scale: float, block: int, out: str, dev) -> dict:
    """Final latents <out>/<arm>/i<I>_k<k>.pt of every clip and arm. All arms of a clip start from the same noise."""
    import torch

    from h3 import model as H
    from h3pdd import arms as A
    from h3pdd import model as M
    cuda, t0 = str(dev).startswith("cuda"), time.time()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    model, info = M.load_student(dev)
    lora = A.load_ft(model, adapter, block, dev, ft_scale) if adapter else None
    hooks = {"student": A.gate(model), "rediverse": A.gate(model, lora)}
    load_s = time.time() - t0
    print(f"[rediverse] student ready in {load_s:.0f} s", flush=True)
    secs = []
    for k in clips:
        x0 = H.eval_latent(idx, k)[None]
        for name in arms:
            t, n = time.time(), lora.fired if lora else 0
            if lora:
                lora.enabled = False
            lat = M.sample(model, x0, ctx, dev, hooks[name])[0].cpu()
            ran = (lora.fired - n) if lora else 0
            assert ran == (len(lora.names) if name == "rediverse" else 0), "the adapter ran outside the first forward"
            os.makedirs(os.path.join(out, name), exist_ok=True)
            torch.save(lat, os.path.join(out, name, f"i{idx:03d}_k{k}.pt"))
            secs.append(time.time() - t)
            print(f"  [{len(secs)}/{len(clips) * len(arms)}] {name} clip {k}: {secs[-1]:.0f} s", flush=True)
    return dict(student_checks={k: info[k] for k in ("nfe", "lora_modules", "tensors", "video_sigmas")},
                adapter_modules=len(lora.names) if lora else 0, load_seconds=round(load_s, 1),
                seconds_per_clip=round(sum(secs) / len(secs), 1), gpu=torch.cuda.get_device_name(0) if cuda else "cpu",
                peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1) if cuda else None)


def build_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", default=None, help="prompt text")
    ap.add_argument("--prompt-index", type=int, default=None, help="index I of the seed rules (default 0)")
    ap.add_argument("--vbench-id", type=int, default=None,
                    help="VBench prompt i with --prompt-index i (starts from the same noise as our clips of that prompt)")
    ap.add_argument("--clips", default="0-3", help="clip indices k, e.g. 0-3 or 0,2,5")
    ap.add_argument("--adapter", default=None, help=f"local {ADAPTER_FILE} (default: download from {ADAPTER_REPO} at the "
                                                    "commit pinned in ADAPTER_REVISION)")
    ap.add_argument("--ft-scale", type=float, default=None,
                    help="strength of the adapter (default: 1, the released setting)")
    ap.add_argument("--no-ft", action="store_true", help="no adapter: the student alone")
    ap.add_argument("--compare", action="store_true", help="also render the student alone from the same noise")
    ap.add_argument("--save-context", action="store_true", help="also write the text context to <out>/context.pt")
    ap.add_argument("--context", default=None, help="text context file of this prompt; the text encoder is not loaded")
    ap.add_argument("--no-video", action="store_true", help="write the final latents only")
    ap.add_argument("--out", default="out_h3pdd")
    ap.add_argument("--device", default="cuda:0")
    return ap


def write_json(path: str, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def main(argv=None):
    a = build_args().parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")     # read when torch first uses the GPU
    from h3pdd import config as P
    prompt, idx = resolve_prompt(a)
    use_ft, block = not a.no_ft, P.ANCHOR_BLOCK
    adapter = resolve_adapter(a.adapter) if use_ft else None
    import torch

    from h3 import config as C
    from h3 import model as H
    from rediverse.data import parse_ids
    clips = parse_ids(a.clips)
    baked = float(adapter_header(adapter, block).get("rediverse_baked_lora_B_scale", 1.0)) if use_ft else 1.0
    ft_scale = a.ft_scale if a.ft_scale is not None else P.RELEASE_FT_SCALE / baked
    arms = (["student"] if a.compare or not use_ft else []) + (["rediverse"] if use_ft else [])
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    run = dict(model=TITLE, prompt=prompt, prompt_index=idx, clips=clips, arms=arms, block=block, tau=P.TAU,
               base=f"{P.BASE_REPO}@{P.BASE_REVISION}", student=f"{P.ACC_REPO}@{P.ACC_REVISION}:{P.ACC_FILE}",
               code_hash=P.code_hash(), torch=torch.__version__, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    if use_ft:
        run.update(adapter=adapter, adapter_sha256=P.file_sha256(adapter), ft_scale=ft_scale, baked_lora_B_scale=baked)
    write_json(os.path.join(out, "run.json"), run)
    print(f"[rediverse] {TITLE}: prompt {idx} {prompt!r}, clips {clips}, adapter "
          f"{'x ' + format(ft_scale, 'g') if use_ft else 'off'}", flush=True)

    # 1. text context: the Qwen3-VL encoder runs alone on the GPU and is dropped
    t0 = time.time()
    if a.context:
        ctx = load_context(a.context, prompt, idx)
    else:
        from h3.encode_prompts import prompt_context
        ctx = prompt_context(prompt, idx, a.device)
    print(f"[rediverse] text context {tuple(ctx['prompt_embeds'].shape)}, {time.time() - t0:.0f} s", flush=True)
    if a.save_context:
        torch.save(ctx, os.path.join(out, "context.pt"))

    # 2. the student, with the adapter in its first forward; everything it holds is freed when render returns
    run.update(render(ctx, idx, clips, arms, adapter, ft_scale, block, out, a.device))
    write_json(os.path.join(out, "run.json"), run)
    H.free()

    # 3. the VAE
    if not a.no_video:
        from rediverse.video_io import write_mp4
        dec = H.Decoder(a.device)
        for k in clips:
            for name in arms:
                f = os.path.join(out, name, f"i{idx:03d}_k{k}")
                write_mp4(dec(torch.load(f + ".pt")[None].to(a.device)), f + ".mp4", C.FPS)
                print(f"[rediverse] {f}.mp4", flush=True)
    run.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(os.path.join(out, "run.json"), run)


if __name__ == "__main__":
    main()
