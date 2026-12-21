"""Shared driver of the bidirectional Wan student hub scripts (wan2x/hub/generate_dmad.py; the FastWan branch serves the
research port, whose adapter is not released).

One prompt, clips k: ReDiverse at the page site of the student's own sampler (wan2x.model), exactly as the project-page
renders (wan2x.generate for DMAD-1.3B, wan2x.fastwan_s2 render for FastWan2.2-TI2V-5B):

  site   one student step only (DMAD: step 1 of 4, FastWan: step 2 of 3) at block l (wan2x.release.Site)
  FT     the released LoRA (float32, unmerged, peft) on blocks 0..l, enabled in the site step's call only, lora_B x
         --ft-scale (default: the page strength relative to the shipped file, page / rediverse_baked_lora_B_scale)
  TF     sum_k alpha_k s_k u_k added to block l's output in that call; alpha = rediverse.seeds.tf_alphas(I, k, 8, band),
         (U, s) = the prompt's top-8 teacher directions (--directions FILE, estimated with the teacher when missing:
         N = 25 conditional rollouts from wan_direction_seed(I, j), j = 100..124, to the sigma-matched forward tau,
         block-l output, PCA; wan2x.directions.estimate)
  noise  clip k: wan2x.model.clip_noise(prompt_seed(I, k)) -- the initial latent first, then the sampler's re-noise
         draws, one CPU generator. I = --prompt-index (or --vbench-id), the index of every seed rule.
  text   the UMT5 context of the teacher repo (wan.model.embed), as the page renders
  decode the float32 diffusers Wan VAE (wan2x.model.decode)

Outputs: <out>/<arm>/i<I>_k<k>.mp4 and the float32 latents next to it (i<I>_k<k>.pt); arm "rediverse" (or "student"
with --no-ft and no TF), plus "student" with --compare (same model and noise, gate disabled); <out>/run.json records
the settings and code hash.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import os
import time


def cache_dir() -> str:
    return os.environ.get("REDIVERSE_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "rediverse")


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


def parse_clips(spec: str) -> list[int]:
    from rediverse.data import parse_ids
    return parse_ids(spec)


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


def site_of(spec: dict):
    """(student, family, block l, site step (0-based), tau record) of the spec, asserted against the package."""
    from wan2x import config as C
    from wan2x import model as M
    st = C.student(spec["student"])
    fam = C.family(st["family"])
    pins = dict(student_repo=st["repo"], student_rev=st["rev"], teacher_repo=fam["teacher_repo"], teacher_rev=fam["teacher_rev"])
    bad = {k: (spec[k], v) for k, v in pins.items() if spec[k] != v}
    assert not bad, f"pinned revisions differ from wan2x.config: {bad}"
    if spec["site_step"] == 0:                         # the step-1 recipe (wan2x.bank / train / directions / generate)
        block, step, tu = C.L_CHOSEN[st["name"]], 0, M.tau(st)
    else:                                              # FastWan's step-2 recipe
        from wan2x import fastwan_s2 as FS
        assert st["name"] == FS.NAME, st["name"]
        block, step, tu = FS.BLOCK, FS.STEP, FS.tau2()
    assert (block, step, tu["k"]) == (spec["block"], spec["site_step"], spec["tau"]), (block, step, tu["k"], spec)
    return st, fam, block, step, tu


def default_directions(spec: dict, prompt: str, idx: int) -> str:
    key = hashlib.sha256(prompt.encode()).hexdigest()[:12]
    return os.path.join(cache_dir(), "directions", spec["name"], f"i{idx:03d}_{key}.pt")


def check_direction_file(path: str, prompt: str, idx: int, st: str, block: int, k: int, step: int, n_feat: int):
    """The cached directions must be those of this prompt, prompt index, student site and teacher forward."""
    import torch
    d = torch.load(path, map_location="cpu", mmap=True)
    want = dict(prompt=prompt, prompt_idx=idx, student=st, block=block, k=k)
    bad = {key: (d.get(key), v) for key, v in want.items() if d.get(key) != v}
    if d.get("student_step", 1) != step + 1:
        bad["student_step"] = (d.get("student_step", 1), step + 1)
    if d["U"].reshape(d["U"].shape[0], -1).shape[1] != n_feat:
        bad["U.shape"] = (tuple(d["U"].shape), n_feat)
    if bad:
        raise SystemExit(f"{path} does not hold the directions of this run: {bad} (file value, expected)")


def ensure_directions(spec, fam, emb, prompt, idx, path, dev, st, block, step, tu) -> float:
    """Estimate (U, s) with the teacher into `path` unless it holds them already. -> seconds spent."""
    import torch
    from wan2x import config as C
    from wan2x import directions as WD
    from wan2x import model as M
    if os.path.isfile(path):
        check_direction_file(path, prompt, idx, st["name"], block, tu["k"], step, fam["tokens"] * fam["dim"])
        print(f"[rediverse] directions from {path}", flush=True)
        return 0.0
    t0 = time.time()
    print(f"[rediverse] estimating the teacher directions ({fam['teacher_repo']}, {C.N_DIRECTION_SAMPLES} conditional "
          f"rollouts to forward {tu['k']}, block {block}) -> {path}", flush=True)
    teacher = M.load_teacher(fam, dev)
    U, s, ev, where, js, shape = WD.estimate(fam, teacher, emb, idx, tu["k"], block, dev)
    assert where["k"] == tu["k"], (where, tu)
    extra = dict(student_step=step + 1) if step else {}
    WD.save(path, U, s, ev, where, js, shape, prompt=prompt, prompt_idx=idx, k=tu["k"], block=block, student=st["name"],
            fam=fam, **extra)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    dt = time.time() - t0
    print(f"[rediverse] directions: s = {[round(float(x), 3) for x in s]}, {dt:.0f} s", flush=True)
    return dt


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
                         "pinned in the script's ADAPTER_REVISION); a wan2x "
                         "training checkpoint (.pth) of the same site works too")
    ap.add_argument("--ft-scale", type=float, default=None,
                    help=f"lora_B multiplier (default: page strength {spec['page_ft_scale']:g} / the file's baked "
                         "lora_B scale)")
    ap.add_argument("--no-ft", action="store_true", help="no adapter" + (" (TF only)" if spec["page_tf_band"] else ""))
    band = spec["page_tf_band"]
    ap.add_argument("--tf-band", type=float, default=band,
                    help="TF strength: alpha ~ U[-band, band] " + (f"(default: the page band {band:g})" if band else
                                                                   "(default: off, as the page setting)"))
    ap.add_argument("--no-tf", action="store_true", help="no teacher directions (FT only; no teacher needed)")
    ap.add_argument("--directions", default=None,
                    help="direction file of this prompt (cache); estimated with the teacher when missing "
                         "(default: ~/.cache/rediverse/directions/...)")
    ap.add_argument("--estimate-only", action="store_true", help="estimate / check the directions and exit")
    ap.add_argument("--compare", action="store_true", help="also render the student alone from the same noise")
    ap.add_argument("--save-context", action="store_true", help="also write the UMT5 context to <out>/context.pt")
    ap.add_argument("--context", default=None,
                    help="UMT5 context file of this prompt (a --save-context output) instead of encoding the prompt")
    ap.add_argument("--out", default=f"out_{spec['name']}")
    ap.add_argument("--device", default="cuda:0")
    return ap


def main(spec: dict, description: str, argv=None):
    """spec: name, title, student, student_repo / student_rev, teacher_repo / teacher_rev, block, site_step (0-based),
    tau, adapter_repo / adapter_file / adapter_revision, release_name, page_ft_scale, page_tf_band (None: no TF)."""
    a = build_args(spec, description).parse_args(argv)
    import numpy as np
    import torch
    from rediverse import directions as D
    from rediverse import seeds, video_io
    from wan2x import config as C
    from wan2x import model as M
    from wan2x import release as RL
    prompt, idx = resolve_prompt(a)
    clips = parse_clips(a.clips)
    band = None if a.no_tf else a.tf_band
    use_ft = not a.no_ft
    adapter = resolve_adapter(spec, a.adapter) if use_ft and not a.estimate_only else None   # before any model load
    dev = a.device
    st, fam, block, step, tu = site_of(spec)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    run = dict(model=spec["title"], prompt=prompt, prompt_index=idx, clips=clips, student=st["name"],
               student_repo=st["repo"], student_rev=st["rev"], teacher_repo=fam["teacher_repo"], teacher_rev=fam["teacher_rev"],
               block=block, student_step=step + 1, tau={key: tu[key] for key in ("k", "sigma_in", "sigma_out")},
               code_hash=M.code_hash(), started=time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"[rediverse] {spec['title']}: prompt {idx} {prompt!r}, clips {clips}, FT {'on' if use_ft else 'off'}, "
          f"TF {'band ' + format(band, 'g') if band is not None else 'off'}; student step {step + 1}, block {block}, "
          f"tau {tu['k']}", flush=True)

    # 1. the teacher's UMT5 context of the prompt
    if a.context:
        emb = M.load_ctx(a.context, prompt).to(dev)
        seq_len = None
        run.update(context=os.path.abspath(a.context), context_sha256=file_sha256(a.context))
    else:
        tok, enc = M.text_encoder(fam, dev)
        emb, seq_len = M.WM.embed(tok, enc, prompt, dev)
        del tok, enc
        gc.collect()
        torch.cuda.empty_cache()
    if a.save_context:
        torch.save(dict(encoder_hidden_states=emb.cpu(), seq_len=seq_len, prompt=prompt, prompt_idx=idx),
                   os.path.join(out, "context.pt"))

    # 2. TF directions (teacher, once per prompt; cached)
    dpath = None
    if band is not None or a.estimate_only:
        dpath = os.path.abspath(a.directions) if a.directions else default_directions(spec, prompt, idx)
        dt = ensure_directions(spec, fam, emb, prompt, idx, dpath, dev, st, block, step, tu)
        run.update(directions=dpath, directions_sha256=file_sha256(dpath), directions_seconds=round(dt, 1))
    if a.estimate_only:
        M.write_json(os.path.join(out, "run.json"), run)
        return

    # 3. the student with the gate at the site step
    model = M.load_student(st, dev)
    ft_scale = None
    if use_ft:
        sd, header, tm, baked = RL.read(adapter)
        RL.check_training_meta(tm, adapter, st["name"], block, tu["k"], step)
        default_scale = spec["page_ft_scale"] / baked
        if header.get("rediverse_release") == spec["release_name"]:
            # the shipped file: the default must apply the page strength exactly once
            assert abs(baked * default_scale - spec["page_ft_scale"]) < 1e-12 and default_scale == spec["shipped_ft_scale"], \
                (baked, default_scale, spec)
        ft_scale = default_scale if a.ft_scale is None else a.ft_scale
        info = RL.attach(model, sd, block, ft_scale)
        del sd
        print(f"[rediverse] adapter {adapter}: {info['tensors']} tensors, {info['nonzero_lora_B']} non-zero lora_B; "
              f"baked lora_B scale {baked:g} x --ft-scale {ft_scale:g} = strength {baked * ft_scale:g}", flush=True)
        run.update(adapter=adapter, adapter_sha256=file_sha256(adapter), ft_scale=ft_scale, baked_lora_B_scale=baked,
                   ft_strength=baked * ft_scale)
    run.update(tf_band=band)
    site = RL.Site(model, block, step, ft=use_ft)
    if band is not None:
        site.U, site.s = D.load_directions(dpath, C.N_DIR, dev, prompt=prompt)
    rd = use_ft or band is not None
    arms = [("rediverse" if rd else "student", True)]
    if a.compare and rd:
        arms.append(("student", False))
    run.update(arms=[n for n, _ in arms])
    M.write_json(os.path.join(out, "run.json"), run)
    t0, n = time.time(), 0
    logs = {}
    for k in clips:
        for name, on in arms:
            site.enabled = on
            site.alpha = seeds.tf_alphas(idx, k, k=C.N_DIR, a=band).to(dev) if (band is not None and on) else None
            init, noises = M.clip_noise(fam, seeds.prompt_seed(idx, k), M.n_renoise(st))
            site.start()
            with torch.no_grad():
                z = M.sample_student(st, model, init, noises, emb, dev, step_hook=site.step_hook)
                site.finish()
                v = np.asarray(M.decode(fam, z, dev))[0]
            assert v.shape[0] == fam["frames"], f"decoded {v.shape[0]} frames"
            logs[f"{name}_k{k}"] = list(site.log)
            d = os.path.join(out, name)
            os.makedirs(d, exist_ok=True)
            torch.save(z.float().cpu(), os.path.join(d, f"i{idx:03d}_k{k}.pt"))
            video_io.write_mp4(v, os.path.join(d, f"i{idx:03d}_k{k}.mp4"), fam["fps"])
            n += 1
            print(f"  [{n}] {name} clip {k}: {(time.time() - t0) / n:.0f} s/clip -> {d}/i{idx:03d}_k{k}.mp4", flush=True)
    run.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), seconds_per_clip=round((time.time() - t0) / max(n, 1), 1),
               gate_log=logs, peak_gpu_gib=(round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                                            if torch.cuda.is_available() else None))
    M.write_json(os.path.join(out, "run.json"), run)
