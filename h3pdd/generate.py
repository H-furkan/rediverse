#!/usr/bin/env python
"""Clips of the PDD student or one of its ReDiverse arms on VBench prompts: latents first, then mp4s.

  python -m h3pdd.generate                                            # the student alone, 6 development prompts x 8 clips
  python -m h3pdd.generate --name ft --ft <adapter.safetensors>       # + ReDiverse-FT (released setting: --ft-scale 1)
  python -m h3pdd.generate --name rd1 --ft <adapter.safetensors> --tf-band 1      # + ReDiverse-TF (h3pdd.estimate_directions)

Clip k of VBench prompt i starts from h3.model.eval_latent(i, k) in every arm, the noise of h3.generate, so
`python -m h3.generate --arm teacher` renders the seed-matched teacher clips. Text contexts come from
`python -m h3.encode_prompts --set vbench`. Writes outputs/minimax-h3-pdd/clips/<name>/{latents/v###_s#.pt,
videos/<prompt>-<k>.mp4} (124 frames, 1344x768, 24 fps, no audio), arm.json and one meta file per worker.

Several workers (one per GPU) can run the same command: every clip is claimed atomically, a claim whose clip has not
appeared after CLAIM_S seconds is retaken, and a worker ends only when the whole set exists. A set is never continued
with another adapter, strength or band.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from h3 import config as C
from h3 import model as H
from h3pdd import arms as A
from h3pdd import config as P
from h3pdd import model as M
from rediverse import data
from rediverse.claims import claim
from rediverse.directions import direction_file, load_direction_file
from rediverse.video_io import vbench_name, write_mp4

CLAIM_S, WAIT_S = 1200, 2400          # a clip takes 1-2 min to sample and 20 s to decode


def drain(todo, work, what, claim_s: float = CLAIM_S, wait_s: float = WAIT_S) -> int:
    """work(path, item) for every (path, item) not made or claimed by another worker; waits for the others' items."""
    n, last = 0, time.time()
    while True:
        left = [(f, it) for f, it in todo if not os.path.exists(f)]
        if not left:
            print(f"[h3pdd] {what}: all {len(todo)} present, {n} made here", flush=True)
            return n
        took = False
        for f, it in left:
            if not os.path.exists(f) and claim(f, claim_s):
                t = time.time()
                work(f, it)
                n += 1
                took, last = True, time.time()
                print(f"[h3pdd] {what} {n}: {os.path.basename(f)[:60]} {time.time() - t:.0f} s", flush=True)
        if not took:
            assert time.time() - last < wait_s, f"{what}: still missing {[os.path.basename(f) for f, _ in left][:5]}"
            time.sleep(10)


def latents(a, out_dir: str, items) -> None:
    """The missing latents of a set: the student, plus FT (--ft) and / or TF (--tf-band) in its first forward."""
    lats = [(P.latent_file(out_dir, i, k), (i, k)) for i, k in items]
    if all(os.path.exists(f) for f, _ in lats):
        return
    t0, secs, dev, ids, scales, cur = time.time(), [], a.device, sorted({i for i, _ in items}), {}, {}
    model, info = M.load_student(dev)
    lora = A.load_ft(model, a.ft, a.block, dev, a.ft_scale) if a.ft else None
    tf = A.TF(model, a.block, a.tf_band) if a.tf_band else None
    hook, ctxs = A.gate(model, lora, tf), {i: M.context(i) for i in ids}
    print(f"[h3pdd] student ready in {time.time() - t0:.0f} s, ft {a.ft or None} x {a.ft_scale}, tf band {a.tf_band}, "
          f"block {a.block}", flush=True)

    def one(f, it):
        i, k = it
        if tf is not None:
            if cur.get("i") != i:                                    # one prompt's directions (3.2 GB) on the GPU at a time
                cur.clear()
                tf.offset = None
                r = load_direction_file(direction_file(P.direction_dir(a.block), i, "v"))
                cur.update(i=i, rec=dict(r, U=r["U"].to(dev), s=r["s"].to(dev)))
            scales[f"v{i:03d}_s{k}"] = tf.set(cur["rec"], i, k)
        n, t = (lora.fired if lora else 0, tf.fired if tf else 0), time.time()
        lat = M.sample(model, H.eval_latent(i, k)[None], ctxs[i], dev, hook)[0].cpu()
        secs.append(time.time() - t)
        assert (lora is None or lora.fired - n[0] == len(lora.names)) and (tf is None or tf.fired - n[1] == 1), \
            "an edit ran outside forward 0"
        torch.save(lat, f"{f}.{os.getpid()}.tmp")
        os.replace(f"{f}.{os.getpid()}.tmp", f)
    drain(lats, one, "latents")
    cuda = str(dev) != "cpu"
    meta = dict(arm_record(a), prompts="prompts/vbench_300.txt", num_samples=a.clips, frames=C.NUM_FRAMES, fps=C.FPS,
                forwards=P.NFE, resolution=f"{C.WIDTH}x{C.HEIGHT}", seed_rule="1_000_000 + (10000 + i) * 100003 + k",
                tf_alphas=scales, pdd=info,
                worker=dict(gpu=torch.cuda.get_device_name(0) if cuda else "cpu", torch=torch.__version__, clips=len(secs),
                            sec_per_clip=round(sum(secs) / max(1, len(secs)), 1),
                            peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1) if cuda else None))
    with open(os.path.join(out_dir, f"meta_{os.uname().nodename}_{os.getpid()}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("[h3pdd] worker", meta["worker"], flush=True)


def arm_record(a) -> dict:
    """What a set was rendered with; a rerun with anything else is refused instead of mixing two arms."""
    dirs = None
    if a.tf_band:
        with open(os.path.join(P.direction_dir(a.block), "manifest.json")) as f:
            dirs = json.load(f)
    return dict(block=a.block, tau=P.TAU, ft_sha256=P.file_sha256(a.ft) if a.ft else None,
                ft_scale=a.ft_scale if a.ft else None, tf_band=a.tf_band, directions=dirs,
                base=f"{P.BASE_REPO}@{P.BASE_REVISION}", student=f"{P.ACC_REPO}@{P.ACC_REVISION} {P.ACC_FILE}",
                code=P.code_hash())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="", help="output set below outputs/minimax-h3-pdd/clips/ (default: student)")
    ap.add_argument("--ft", default="", help="ReDiverse-FT adapter .safetensors")
    ap.add_argument("--ft-scale", type=float, default=P.RELEASE_FT_SCALE)
    ap.add_argument("--tf-band", type=float, default=0.0, help="ReDiverse-TF band (0: off)")
    ap.add_argument("--block", type=int, default=P.ANCHOR_BLOCK, help="block l of the adapter and of the TF offset")
    ap.add_argument("--prompt-ids", default=",".join(map(str, P.DEV_IDS)), help="VBench ids, e.g. 0,50 or 0-9")
    ap.add_argument("--clips", type=int, default=P.DEV_CLIPS, help="clips per prompt")
    ap.add_argument("--offset", type=int, default=0, help="start position in the clip list, so workers do not race")
    ap.add_argument("--latents-only", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    edited, name = bool(a.ft or a.tf_band), a.name or "student"
    if edited == (name == "student"):
        ap.error("a ReDiverse arm needs its own --name; the plain student is always 'student'")
    ids, texts = data.parse_ids(a.prompt_ids), data.read_prompts(data.VBENCH_300)
    if a.tf_band:
        miss = [i for i in ids if not os.path.exists(direction_file(P.direction_dir(a.block), i, "v"))]
        if miss:
            ap.error(f"no directions for prompts {miss}: run h3pdd.estimate_directions")
    out_dir = P.output_dir("clips", name)
    P.agree(os.path.join(out_dir, "arm.json"), arm_record(a))
    vid_dir = os.path.join(out_dir, "videos")
    os.makedirs(os.path.join(out_dir, "latents"), exist_ok=True)
    os.makedirs(vid_dir, exist_ok=True)
    items = [(i, k) for i in ids for k in range(a.clips)]
    o = a.offset % len(items)
    items = items[o:] + items[:o]
    latents(a, out_dir, items)
    if a.latents_only:
        return
    H.free()                             # the student, before the VAE is loaded
    dec = H.Decoder(a.device)
    drain([(os.path.join(vid_dir, vbench_name(texts[i], k)), (i, k)) for i, k in items],
          lambda f, it: write_mp4(dec(torch.load(P.latent_file(out_dir, *it))[None].to(a.device)), f, C.FPS), "videos")


if __name__ == "__main__":
    main()
