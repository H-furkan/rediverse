#!/usr/bin/env python
"""FastFrames-L dev-set clips for every arm (teacher, student, rediverse_ft, rediverse_tf, rediverse).

Clip k of VBench prompt i starts from clip_noise(wan_eval_seed(i, k)) (initial noise + the student's re-noising
draws; the teacher uses the initial noise only), so all arms share their initial noise. ReDiverse-TF draws its
coefficients from tf_alphas(i, k) (alpha ~ U[-band, band]); FT and TF act on the first student forward of latent
frame 0 at block l (config.INTERVENE_FRAMES).

  <out>/<arm>/videos/<prompt>-<k>.mp4     H.264 (OpenH264, QP 20), 81 frames, 16 fps, 832x480
  <out>/<arm>/frames16/v{i:03d}_{k}.npz   frames linspace(0, 80, 16).round() as uint8 [16, 480, 832, 3]
  <out>/<arm>/latents/v{i:03d}_{k}.pt     the clip's latents [1, 21, 16, 60, 104] bf16
Student arms decode with the pixel decoder; --also-vae additionally writes <arm>_vae/ (Wan VAE on the same
latents, a decoder-matched comparison with the teacher). The teacher decodes with the VAE. The adapter's metadata
and the direction files must name the run's site (block l, tau / k = 12, latent frame 0).

  FF_ANCHOR_BLOCK=<l> python -m fastframes.generate --arm rediverse --adapter <file> --device cuda:0 [--shard i --num-shards n]
  # the project-page setting (FT + TF band 4, l = 32), dev prompts x 8 clips
  FF_ANCHOR_BLOCK=32 python -m fastframes.generate --arm rediverse --band 4 --name rediverse_b4 --adapter <file>
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from fastframes import config as C
from fastframes import model as M
from rediverse import data as D
from rediverse import directions as R
from rediverse.seeds import tf_alphas, wan_eval_seed
from rediverse.video_io import clip_path

IDX16 = np.linspace(0, C.FRAMES - 1, 16).round().astype(int)


def paths(root, arm, prompt, i, k):
    a = os.path.join(root, arm)
    return (clip_path(os.path.join(a, "videos"), prompt, k), os.path.join(a, "frames16", f"v{i:03d}_{k}.npz"),
            os.path.join(a, "latents", f"v{i:03d}_{k}.pt"))


def write(root, arm, prompt, i, k, frames, lat=None):
    """mp4, then latents, then frames16 (the completion marker) last; temporary names are per process."""
    mp4, f16, lp = paths(root, arm, prompt, i, k)
    for p in (mp4, f16, lp):
        os.makedirs(os.path.dirname(p), exist_ok=True)
    fr = frames.numpy() if hasattr(frames, "numpy") else frames
    M.save_mp4(mp4, fr)
    tag = f"{os.getpid()}.tmp"
    if lat is not None:
        torch.save(lat.cpu(), f"{lp}.{tag}")
        os.replace(f"{lp}.{tag}", lp)
    np.savez(f"{f16}.{tag}.npz", frames=fr[IDX16], prompt=prompt)
    os.replace(f"{f16}.{tag}.npz", f16)


STALE_CLAIM_S = 45 * 60          # a claim without its output after this long is taken over (teacher clip ~9 min)


def claim(root, name, i, k) -> bool:
    """Atomically claim clip (i, k) so several workers (jobs) can share one set; True when this worker owns it.

    A new claim is an O_EXCL create. An existing claim is taken over only when it is stale (older than
    STALE_CLAIM_S without the clip's output) or belongs to this SLURM job (requeued); the takeover itself is an
    O_EXCL create of '<claim>.takeover.<mtime of the stale claim>', so exactly one worker wins it."""
    d = os.path.join(root, name, "claims")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"v{i:03d}_{k}.claim")
    me = f"{os.environ.get('SLURM_JOB_ID', '')}:{os.uname().nodename}:{os.getpid()}"
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, me.encode()); os.close(fd)
        return True
    except FileExistsError:
        pass
    try:
        owner, mtime = open(p).read(), os.path.getmtime(p)
    except OSError:
        return False
    mine = owner.split(":")[0] == os.environ.get("SLURM_JOB_ID", "-")
    if not mine and time.time() - mtime <= STALE_CLAIM_S:
        return False
    try:
        fd = os.open(f"{p}.takeover.{int(mtime)}", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, me.encode()); os.close(fd)
    except FileExistsError:
        return False
    tmp = f"{p}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        f.write(me)
    os.replace(tmp, p)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=C.ARMS)
    ap.add_argument("--name", default=None, help="output set name (default: the arm)")
    ap.add_argument("--prompt-ids", default=",".join(map(str, C.DEV_PROMPTS)))
    ap.add_argument("--clips", type=int, default=C.DEV_CLIPS)
    ap.add_argument("--block", type=int, default=None)
    ap.add_argument("--adapter", default=None, help="ReDiverse-FT adapter (.safetensors) of the FT arms")
    ap.add_argument("--directions-dir", default=None)
    ap.add_argument("--band", type=float, default=C.TF_BAND)
    ap.add_argument("--n-dir", type=int, default=C.N_DIR)
    ap.add_argument("--intervene-frames", default=",".join(map(str, C.INTERVENE_FRAMES)))
    ap.add_argument("--lora-scale", type=float, default=1.0, help="multiplies the FT adapter's alpha / r (FT strength)")
    ap.add_argument("--clip-major", action="store_true",
                    help="render clip k of every prompt before clip k + 1 (a partial run covers all prompts)")
    ap.add_argument("--also-vae", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    root = a.out or C.output_dir("dev")
    name = a.name or a.arm
    prompts = D.read_prompts(D.VBENCH_300)
    jobs = [(i, k) for i in D.parse_ids(a.prompt_ids) for k in range(a.clips)]
    if a.clip_major:
        jobs.sort(key=lambda j: (j[1], j[0]))
    jobs = [j for n, j in enumerate(jobs) if n % a.num_shards == a.shard
            and not os.path.exists(paths(root, name, prompts[j[0]], *j)[1])]
    print(f"[generate {name}] {len(jobs)} clips -> {root}/{name}", flush=True)
    if not jobs:
        return
    dev = a.device
    neg = M.load_ctx(C.neg_ctx_path(), C.NEG_PROMPT)
    frames_iv = tuple(int(x) for x in a.intervene_frames.split(",") if x != "")
    block = None
    meta = dict(arm=a.arm, name=name, intervene_frames=list(frames_iv), band=a.band, n_dir=a.n_dir,
                adapter=a.adapter, directions_dir=a.directions_dir, clips=a.clips, decoder="vae" if a.arm == "teacher" else "pixel",
                code_hash=M.code_hash())
    if a.arm == "teacher":
        dit = M.load_teacher(dev)
        vae = M.load_vae(dev)
    else:
        pipe = M.load_student(dev)
        vae = M.load_vae(dev) if a.also_vae else None
        lora = None
        if a.arm in C.FT_ARMS or a.arm in C.TF_ARMS:
            block = a.block if a.block is not None else C.anchor_block()
        if a.arm in C.FT_ARMS:
            a.adapter = a.adapter or C.output_dir("train", f"b{block}_s{C.TAU_FRAME0}", "adapters",
                                                  f"rediverse_ft_{C.TRAIN_STEPS:07d}.safetensors")
            M.check_adapter(a.adapter, block)
            lora = M.load_adapter(pipe.dit, a.adapter)
            for m in lora.values():
                m.scale *= a.lora_scale
            meta.update(adapter=a.adapter, lora_scale=a.lora_scale)
        ddir = a.directions_dir or (C.direction_dir(block) if a.arm in C.TF_ARMS else None)
        meta.update(block=block, directions_dir=ddir)
    os.makedirs(os.path.join(root, name), exist_ok=True)
    with open(os.path.join(root, name, "config.json"), "w") as f:
        json.dump(meta, f, indent=1)
    t0 = time.time()
    dirs = {}
    waiting = set()
    for n, (i, k) in enumerate(jobs, 1):
        if a.arm in C.TF_ARMS and not os.path.exists(R.direction_file(ddir, i, "v")):
            waiting.add(i)                         # directions not estimated yet: leave the clip to another worker
            continue
        if os.path.exists(paths(root, name, prompts[i], i, k)[1]) or not claim(root, name, i, k):
            continue
        emb = M.load_ctx(C.ctx_path("vbench", i), prompts[i])
        noise, trans = M.clip_noise(wan_eval_seed(i, k))
        if a.arm == "teacher":
            lat = M.teacher_rollout(dit, emb, neg, noise)          # its KV caches are freed on return
            torch.cuda.empty_cache()
            write(root, name, prompts[i], i, k, M.decode_vae(vae, lat), lat)
        else:
            off = None
            if a.arm in C.TF_ARMS:
                if i not in dirs:
                    M.check_direction_file(R.direction_file(ddir, i, "v"), prompts[i], i, block)
                    U, s = R.load_directions(R.direction_file(ddir, i, "v"), a.n_dir, dev, prompt=prompts[i])
                    dirs[i] = (U, s)
                U, s = dirs[i]
                alpha = tf_alphas(i, k, a.n_dir, a.band).to(dev)
                off = R.tf_offset(alpha, s, U).reshape(1, C.FRAME_TOKENS, C.DIM)
            lat, feats, mods = M.student_rollout(pipe, emb, noise, trans, lora=lora if a.arm in C.FT_ARMS else None,
                                                 tf_offset=off, block=block, intervene_frames=frames_iv)
            if vae is not None:                    # before the main set's completion marker
                write(root, name + "_vae", prompts[i], i, k, M.decode_vae(vae, lat))
            write(root, name, prompts[i], i, k, M.decode_student(pipe, feats, mods), lat)
        el = time.time() - t0
        print(f"[generate {name}] v{i:03d}-{k} ({n}/{len(jobs)})  {el / n:.0f} s/clip  eta {(len(jobs) - n) * el / n / 60:.0f} min",
              flush=True)
    if waiting:
        print(f"[generate {name}] skipped prompts without directions (another worker renders them): {sorted(waiting)}",
              flush=True)


if __name__ == "__main__":
    main()
