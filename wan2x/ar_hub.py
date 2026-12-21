"""Shared driver of the autoregressive Wan student hub scripts (wan2x/hub/generate_{sforce,krea,causvid14}.py).

One prompt, clips k: ReDiverse at chunk 1 / step 1 of the student's official pipeline, exactly as the project-page
renders (wan2x.ar_render / wan2x.krea_render with the gate of ar_render.rd_setup / ar_rd_krea.rd_setup):

  FT  the released LoRA (float32, unmerged) on blocks 0..l, active in the student's first generator call only, at
      --ft-scale (default: the page strength relative to the shipped file, page / rediverse_baked_lora_B_scale)
  TF  sum_k alpha_k s_k u_k added to block l's output in that call; alpha = rediverse.seeds.tf_alphas(I, k, 8, band),
      (U, s) = the prompt's top-8 teacher directions (--directions FILE, estimated with the teacher when missing:
      N = 25 conditional rollouts from wan_direction_seed(I, j), j = 100..124, to the sigma-matched forward tau,
      block-l output rows of latent frames 0..2, PCA; wan2x.ar_rd.estimate_directions)
  noise  clip k: initial latent rediverse.seeds.wan_latent(prompt_seed(I, k)); the pipeline's re-noise RNG seeded with
      prompt_seed(I, k) (torch.manual_seed for the official Self-Forcing / CausVid pipelines, a CUDA generator for
      Krea). I = --prompt-index (or --vbench-id), the index of every seed rule.
  text  the UMT5 context of the Wan2.1 teacher (wan.model.embed), in place of the pipeline's own encoder
  decode  the float32 diffusers Wan VAE (wan2x.model.decode)

Outputs: <out>/<arm>/i<I>_k<k>.mp4 and the float32 latents [1, 16, 21, 60, 104] next to it (i<I>_k<k>.pt); arm
"rediverse" (or "student" with --no-ft --no-tf), plus "student" with --compare (same pipeline, gate disabled, same
noise); <out>/run.json records the settings and code hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import types


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def parse_clips(spec: str) -> list[int]:
    from rediverse.data import parse_ids
    return parse_ids(spec)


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


def resolve_adapter(spec: dict, path: str = None) -> str:
    """--adapter PATH if given; else the adapter file of the Hub repository at the commit pinned in the hub script's
    ADAPTER_REVISION. No unpinned download: with ADAPTER_REVISION None it stops and asks for --adapter."""
    if path:
        p = os.path.abspath(os.path.expanduser(path))
        if not os.path.isfile(p):
            raise SystemExit(f"no adapter file at {p}")
        return p
    if spec.get("adapter_revision") is None:
        raise SystemExit(f"no revision of {spec['adapter_repo']} is pinned in this script (ADAPTER_REVISION = None): "
                         f"run `hf download {spec['adapter_repo']} --local-dir <dir>` and pass "
                         f"--adapter <dir>/{spec['adapter_file']}")
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(spec["adapter_repo"], spec["adapter_file"], revision=spec["adapter_revision"])
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"could not get {spec['adapter_file']} from {spec['adapter_repo']} ({type(e).__name__}: {e}); "
                         f"pass --adapter PATH") from e


def recipe(spec: dict):
    """(recipe module, student name, block l, tau record (asserted against spec), tools_hash)."""
    if spec["recipe"] == "ar_rd":
        from wan2x import ar_rd as R
        st = spec["student"]
        return R, st, R.AR[st]["block"], R.tau(st), R.tools_hash()
    if spec["recipe"] == "ar_rd_krea":
        from wan2x import ar_rd_krea as R
    else:
        from wan2x import ar_rd_cv14 as R
    return R, R.ST, R.BLOCK, R.tau(), R.tools_hash()


def default_directions(spec: dict, prompt: str, idx: int) -> str:
    from wan2x.ar_render import cache_dir
    key = hashlib.sha256(prompt.encode()).hexdigest()[:12]
    return os.path.join(cache_dir(), "directions", spec["name"], f"i{idx:03d}_{key}.pt")


def check_direction_file(path: str, prompt: str, idx: int, st: str, block: int, k: int, dim: int):
    """The cached directions must be those of this prompt, prompt index, student site and teacher forward."""
    import torch
    from wan2x.ar_rd import ROWS
    d = torch.load(path, map_location="cpu", mmap=True)
    want = dict(prompt=prompt, prompt_idx=idx, student=st, block=block, k=k)
    bad = {key: (d.get(key), v) for key, v in want.items() if d.get(key) != v}
    if tuple(d["U"].shape[1:]) != (ROWS * dim,) and tuple(d["U"].shape[1:]) != (ROWS, dim):
        bad["U.shape"] = (tuple(d["U"].shape), (ROWS, dim))
    if bad:
        raise SystemExit(f"{path} does not hold the directions of this run: {bad}")


def ensure_directions(spec, fam, emb, prompt, idx, path, dev, R, st, block, tu, tools_hash_) -> tuple[str, float]:
    """Estimate (U, s) with the teacher into `path` unless it holds them already. -> (path, seconds spent)."""
    import torch
    from wan2x import ar_rd as A
    from wan2x import config as C
    from wan2x import model as M
    if os.path.isfile(path):
        check_direction_file(path, prompt, idx, st, block, tu["k"], fam["dim"])
        print(f"[rediverse] directions from {path}", flush=True)
        return path, 0.0
    t0 = time.time()
    print(f"[rediverse] estimating the teacher directions ({fam['teacher_repo']}, {C.N_DIRECTION_SAMPLES} conditional rollouts to "
          f"forward {tu['k']}, block {block}) -> {path}", flush=True)
    teacher = M.load_teacher(fam, dev)
    U, s, ev, where, js = A.estimate_directions(fam, teacher, emb, idx, tu["k"], block, dev)
    assert where["k"] == tu["k"], (where, tu)
    A.save_direction_file(path, U, s, ev, where, js, prompt_idx=idx, prompt=prompt, k=tu["k"], block=block, student=st,
                          fam=fam, tools_hash_=tools_hash_)
    del teacher
    torch.cuda.empty_cache()
    dt = time.time() - t0
    print(f"[rediverse] directions: s = {[round(float(x), 3) for x in s]}, {dt:.0f} s", flush=True)
    return path, dt


def build_args(spec: dict, description: str):
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", default=None, help="prompt text")
    ap.add_argument("--prompt-index", type=int, default=None,
                    help="index I of every seed rule: noise and re-noise of clip k, TF alphas, direction latents (default 0)")
    ap.add_argument("--vbench-id", type=int, default=None,
                    help="VBench prompt i with --prompt-index i (reproduces the project-page clips of that prompt)")
    ap.add_argument("--clips", default="0-3", help="clip indices k, e.g. 0-3 or 0,2,5")
    ap.add_argument("--adapter", default=None,
                    help=f"local {spec['adapter_file']} (default: download from {spec['adapter_repo']} at the commit "
                         "pinned in the script's ADAPTER_REVISION)")
    ap.add_argument("--ft-scale", type=float, default=None,
                    help=f"LoRA gate in the active call (default: page strength {spec['page_ft_scale']} / the file's "
                         "baked lora_B scale)")
    ap.add_argument("--no-ft", action="store_true", help="no adapter (TF only)")
    ap.add_argument("--tf-band", type=float, default=spec["page_tf_band"],
                    help=f"TF strength: alpha ~ U[-band, band] (default: the page band {spec['page_tf_band']:g})")
    ap.add_argument("--no-tf", action="store_true", help="no teacher directions (FT only; no teacher needed)")
    ap.add_argument("--directions", default=None,
                    help="direction file of this prompt (cache); estimated with the teacher when missing "
                         "(default: ~/.cache/rediverse/directions/...)")
    ap.add_argument("--estimate-only", action="store_true", help="estimate / check the directions and exit")
    ap.add_argument("--compare", action="store_true", help="also render the student alone from the same noise")
    ap.add_argument("--save-context", action="store_true", help="also write the UMT5 context to <out>/context.pt")
    ap.add_argument("--out", default=f"out_{spec['name']}")
    if spec.get("code_env"):
        ap.add_argument("--code", default=None,
                        help=f"checkout of {spec['code_url']} at commit {spec['code_commit']} (default ${spec['code_env']})")
    ap.add_argument("--device", default="cuda:0")
    return ap


def main(spec: dict, description: str, argv=None):
    """spec: name, title, recipe ("ar_rd" | "ar_rd_krea" | "ar_rd_cv14"), student, family, renderer ("official" |
    "krea"), adapter_repo / adapter_file / adapter_revision, page_ft_scale, page_tf_band, block, tau,
    [code_env, code_url, code_commit]."""
    a = build_args(spec, description).parse_args(argv)
    import torch
    from rediverse import directions as D
    from rediverse import video_io
    from wan2x import config as C
    from wan2x import model as M
    prompt, idx = resolve_prompt(a)
    clips = parse_clips(a.clips)
    use_ft, use_tf = not a.no_ft, not a.no_tf
    adapter = resolve_adapter(spec, a.adapter) if use_ft and not a.estimate_only else None   # before any model load
    dev = a.device
    fam = C.family(spec["family"])
    R, st, block, tu, th = recipe(spec)
    assert block == spec["block"] and tu["k"] == spec["tau"], (block, tu["k"], spec)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    run = dict(model=spec["title"], prompt=prompt, prompt_index=idx, clips=clips, student=st, block=block,
               tau=dict(k=tu["k"], sigma_in=tu["sigma_in"], sigma_out=tu["sigma_out"],
                        student_sigma_after_step1=tu["student_sigma_after_step1"]),
               code_hash=M.code_hash(), tools_hash=th, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"[rediverse] {spec['title']}: prompt {idx} {prompt!r}, clips {clips}, FT {'on' if use_ft else 'off'}, "
          f"TF {'band ' + format(a.tf_band, 'g') if use_tf else 'off'}; block {block}, tau {tu['k']}", flush=True)

    # 1. the teacher's UMT5 context of the prompt (before the official code's own `wan` package is loaded)
    tok, enc = M.text_encoder(fam, dev)
    emb, seq_len = M.WM.embed(tok, enc, prompt, dev)
    del tok, enc
    torch.cuda.empty_cache()
    if a.save_context:
        torch.save(dict(encoder_hidden_states=emb.cpu(), seq_len=seq_len, prompt=prompt, prompt_idx=idx),
                   os.path.join(out, "context.pt"))

    # 2. TF directions (teacher, once per prompt; cached)
    dpath = None
    if use_tf or a.estimate_only:
        dpath = os.path.abspath(a.directions) if a.directions else default_directions(spec, prompt, idx)
        dpath, dt = ensure_directions(spec, fam, emb, prompt, idx, dpath, dev, R, st, block, tu, th)
        run.update(directions=dpath, directions_sha256=file_sha256(dpath), directions_seconds=round(dt, 1))
    if a.estimate_only:
        M.write_json(os.path.join(out, "run.json"), run)
        return

    # 3. the student's official pipeline with the chunk-1 step-1 gate
    ft_scale, meta = None, {}
    if use_ft:
        if adapter.endswith(".safetensors"):
            from safetensors import safe_open
            with safe_open(adapter, framework="pt", device="cpu") as f:
                meta = dict(f.metadata() or {})
        baked = float(meta.get("rediverse_baked_lora_B_scale", 1.0))
        ft_scale = a.ft_scale if a.ft_scale is not None else spec["page_ft_scale"] / baked
        run.update(adapter=adapter, adapter_sha256=file_sha256(adapter), ft_scale=ft_scale, baked_lora_B_scale=baked)
    band = a.tf_band if use_tf else None
    run.update(tf_band=band)
    ns = types.SimpleNamespace(student=st, adapter=adapter, ft_scale=1.0 if ft_scale is None else ft_scale, tf_band=band)
    if spec["renderer"] == "official":
        from wan2x import ar_render
        rspec = ar_render.STUDENTS[st]
        pipe, info = ar_render.build(rspec, dev, getattr(a, "code", None))
        swapped = ar_render.patch_attention(rspec, dev)
        pipe.generator.to(dev)
        pipe.vae.to(dev)
        ctx = ar_render.install_context(pipe)
        ctx["emb"] = emb.to(dev, torch.bfloat16)
        rdc = ar_render.rd_setup(ns, pipe, fam, dev, dirs=dpath) if (adapter or band is not None) else None
        run.update(official=f"{rspec['repo_url']} @ {rspec['commit']}", checkpoint="/".join(rspec["ckpt"]))

        def render(k):
            return ar_render.render_clip(pipe, fam, rdc, prompt, idx, k, dev)
    else:
        from wan2x import ar_rd_krea, krea_render
        pipe, info = krea_render.build(dev)
        swapped = krea_render.patch_attention(dev)
        rdc = ar_rd_krea.rd_setup(ns, pipe, dev, dirs=dpath) if (adapter or band is not None) else None
        e = emb.to(dev, torch.bfloat16)
        run.update(official=f"{krea_render.KREA[0]} modular pipeline @ {krea_render.KREA[1]}")

        def render(k):
            return krea_render.render_clip(pipe, fam, rdc, e, idx, k, dev)
    run.update(sdpa_swaps=swapped)
    if rdc is not None and band is not None:
        rdc["U"], rdc["s"] = D.load_directions(dpath, C.N_DIR, dev, prompt=prompt)
    arms = [("rediverse" if rdc is not None else "student", True)]
    if a.compare and rdc is not None:
        arms.append(("student", False))
    run.update(arms=[n for n, _ in arms])
    M.write_json(os.path.join(out, "run.json"), run)
    t0, n = time.time(), 0
    for k in clips:
        for name, on in arms:
            if rdc is not None:
                rdc["enabled"] = on
            z, v = render(k)
            d = os.path.join(out, name)
            os.makedirs(d, exist_ok=True)
            torch.save(z.cpu(), os.path.join(d, f"i{idx:03d}_k{k}.pt"))
            video_io.write_mp4(v, os.path.join(d, f"i{idx:03d}_k{k}.mp4"), fam["fps"])
            n += 1
            print(f"  [{n}] {name} clip {k}: {(time.time() - t0) / n:.0f} s/clip -> {d}/i{idx:03d}_k{k}.mp4", flush=True)
    run.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), seconds_per_clip=round((time.time() - t0) / max(n, 1), 1))
    M.write_json(os.path.join(out, "run.json"), run)
