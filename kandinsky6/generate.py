"""Clips of every arm on VBench prompts: teacher (50 steps, CFG 5), student (8 PDD steps) and the ReDiverse arms on the
student: ft (ReDiverse-FT, the released setting), ft05 (lora_B x 0.5), tf2 / tf4 (ReDiverse-TF, alpha ~ U[-2, 2] /
U[-4, 4]) and rd2 / rd4 (both parts).

  python -m kandinsky6.generate --arm student
  python -m kandinsky6.generate --arm teacher [--shard t --num-shards n]
  python -m kandinsky6.generate --arm ft --adapter <rediverse_ft_0000200.safetensors>
Clip k of VBench prompt i starts from the same noise in every arm. All latents are sampled first, then decoded. Writes
outputs/kandinsky6-pdd/<split>/<name>/latents/v###_k#.pt (final video and audio latents, settings) and
videos/<prompt>-<k>.mp4 (VBench naming, with the soundtrack). Existing files are skipped; a new adapter needs its own
--name. Per clip: student and ReDiverse arms 126 s on an RTX PRO 6000 (H100 103 s), teacher 26 min; decoding 15 to 20 s.
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from kandinsky6 import config as C
from kandinsky6 import lora as L
from kandinsky6 import model as M
from rediverse import data as D
from rediverse import directions as R
from rediverse.seeds import alpha_record, h3_eval_audio_seed, tf_alphas, wan_eval_seed
from rediverse.video_io import clip_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=["teacher", "student", *C.ARMS])
    ap.add_argument("--adapter", default=None, help="ReDiverse-FT adapter .safetensors (arms with the adapter)")
    ap.add_argument("--block", type=int, default=C.ANCHOR_BLOCK, help="collapsed block l (ReDiverse arms)")
    ap.add_argument("--name", default=None, help="output set name (default: the arm)")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--prompt-ids", default=",".join(map(str, C.DEV_PROMPTS)))
    ap.add_argument("--clips", type=int, default=C.DEV_CLIPS)
    ap.add_argument("--latents-only", action="store_true", help="do not decode")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    strength, band = C.ARMS.get(a.arm, (None, 0.0))
    assert strength is None or a.adapter, f"--adapter is required for {a.arm}"
    texts, out = D.read_prompts(D.VBENCH_300), C.output_dir(a.split, a.name or a.arm)
    lat_path = lambda i, k: os.path.join(out, "latents", f"v{i:03d}_k{k}.pt")
    mp4_path = lambda i, k: clip_path(os.path.join(out, "videos"), texts[i], k)
    items = [(i, k) for i in D.parse_ids(a.prompt_ids) for k in range(a.clips)][a.shard::a.num_shards]
    todo = [e for e in items if not os.path.exists(lat_path(*e))]
    print(f"[generate] {a.arm} -> {out}, shard {a.shard}/{a.num_shards}: {len(todo)} of {len(items)} clips to sample on "
          f"{M.check_gpu(a.device)}", flush=True)
    meta = dict(arm=a.arm, block=a.block if a.arm in C.ARMS else None, strength=strength, tf_band=band or None,
                adapter=os.path.basename(a.adapter) if strength else None, teacher=f"{C.TEACHER_REPO}@{C.TEACHER_REVISION}",
                student=f"{C.STUDENT_REPO}@{C.STUDENT_REVISION}", fastgen=C.FASTGEN_COMMIT, code=C.code_hash())
    if todo:
        cfg = M.fastgen_config()
        M.set_backend(cfg)
        smp, lora, neg, held = M.sampler(cfg), None, None, None
        if a.arm == "teacher":
            net, neg = M.load_teacher(a.device, cfg), M.load_ctx("neg")
        else:
            net = M.load_student(a.device, cfg)[0]
        if strength:
            lora = L.load_adapter(net.transformer, a.adapter, a.block, strength=strength)
        for i, k in todo:
            t0 = time.time()
            ctx, offset, al = M.load_ctx("vbench", i), None, None
            assert ctx["text"] == texts[i]
            if band:
                if held is None or held[0] != i:
                    held = None                                                # free the previous prompt's 3.3 GB first
                    held = (i, *R.load_directions(R.direction_file(C.direction_dir(a.block), i, "v"), device=a.device,
                                                  prompt=texts[i]))
                al = tf_alphas(i, k, C.N_DIR, band)
                offset = L.tf_offset(held[1], held[2], al)
            z, za = M.video_noise(i, k), M.audio_noise(i)
            if a.arm == "teacher":
                lat = M.sample_teacher(net, smp, ctx, neg, z, za)
            else:
                with L.first_step(net.transformer, lora, offset, a.block) as n:
                    lat = M.sample_student(net, smp, ctx, z, za)
                assert n == dict(calls=C.STUDENT_STEPS, adapter_on=int(lora is not None), edits=int(offset is not None)), n
            assert tuple(lat["video"].shape) == C.LATENT_SHAPE and torch.isfinite(lat["video"]).all(), (i, k)
            M.save_atomic(dict(lat, meta=dict(meta, prompt=texts[i], prompt_idx=i, clip=k, video_seed=wan_eval_seed(i, k),
                                              audio_seed=h3_eval_audio_seed(i), alpha=None if al is None else alpha_record(al))),
                          lat_path(i, k))
            print(f"[generate] {a.arm} v{i:03d} k{k}: {time.time() - t0:.0f} s, peak {M.peak_gib(a.device):.1f} GiB", flush=True)
        del net, lora, held, smp
        M.free(a.device)
    todo = [] if a.latents_only else [e for e in items if not os.path.exists(mp4_path(*e))]
    if todo:
        M.plain_backend()
        pipe = M.load_decoder(a.device)
        os.makedirs(os.path.join(out, "videos"), exist_ok=True)
        for i, k in todo:
            d = torch.load(lat_path(i, k), map_location="cpu")
            M.write_clip(mp4_path(i, k), *M.decode(pipe, d["video"], d["audio"]))
            print(f"[generate] decoded v{i:03d} k{k}", flush=True)


if __name__ == "__main__":
    main()
