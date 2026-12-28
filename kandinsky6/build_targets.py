"""ReDiverse-FT target bank: the teacher's block-l video rows at forward tau for every training pair (batch 1).

Entry (ci, ni), caption ci < 50 and noise ni < 8:
  data/kandinsky6-pdd/states/bank_k6/c{ci}_i{ni}.safetensors    x_{tau-1} after 5 Euler steps with CFG 5, and the two noises
                                                                (13 MB; does not depend on the block)
  data/kandinsky6-pdd/targets/b{l}_k6/c{ci}_i{ni}.safetensors   target = block-l video rows of the conditional forward tau,
                                                                [50220, 4096] bf16 (411 MB)
Existing files are kept, shards split the pairs, and another block reuses the states (12 s instead of 172 s per entry).
400 entries take 170 GB and 19 GPU-hours on RTX PRO 6000 cards (peak 64 GB); build all of them on one GPU type.

  python -m kandinsky6.build_targets [--block 55] [--shard t --num-shards n]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from safetensors.torch import load_file, save_file

from kandinsky6 import config as C
from kandinsky6 import model as M
from rediverse import data as D


def entry(ci: int, ni: int) -> str:
    return f"c{ci:03d}_i{ni:02d}.safetensors"


def provenance(tau: int, block: int | None, negative: str) -> dict:
    """What a state (block None) or target file is made of; compared on every use of the bank."""
    p = dict(M.check_tau(tau), backbone=C.BACKBONE, teacher=f"{C.TEACHER_REPO}@{C.TEACHER_REVISION}", fastgen=C.FASTGEN_COMMIT,
             sampler=f"FastGen's native sampler: Euler, {C.TEACHER_STEPS} steps, shift {C.SHIFT:g}, CFG {C.TEACHER_GUIDANCE:g}",
             negative_prompt=negative,
             noise=f"video seeds.train_noise(ci, ni); audio seeds.cpu_randn({C.TRAIN_AUDIO_SEED0} + ci); both rounded to bf16")
    if block is not None:
        p.update(block=block, target="video rows of the block, conditional call of forward tau", shape=[C.TOKENS, C.MODEL_DIM])
    return p


def check_manifest(d: str, prov: dict, write: bool = False):
    """d/manifest.json must equal `prov`; with write=True it is created when missing."""
    p = os.path.join(d, "manifest.json")
    if write and not os.path.exists(p):
        M.write_json(p, **prov)
    assert os.path.exists(p), f"no bank at {d}"
    with open(p) as f:
        old = json.load(f)
    diff = {k: (old.get(k), v) for k, v in json.loads(json.dumps(prov)).items() if old.get(k) != v}
    assert not diff, f"{p} describes another bank: {diff}"


def save_tensors(path: str, tensors: dict):
    tmp = f"{path}.{os.getpid()}.tmp"
    save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, tmp)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", type=int, default=C.ANCHOR_BLOCK)
    ap.add_argument("--tau", type=int, default=C.TAU)
    ap.add_argument("--captions", type=int, default=C.BANK_CAPTIONS)
    ap.add_argument("--noises", type=int, default=C.BANK_NOISES)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    neg = M.load_ctx("neg")
    sdir, tdir = C.state_dir("bank", a.tau), C.target_dir(a.block, a.tau)
    check_manifest(sdir, provenance(a.tau, None, neg["text"]), write=True)
    check_manifest(tdir, provenance(a.tau, a.block, neg["text"]), write=True)
    pairs = [(ci, ni) for ci in range(a.captions) for ni in range(a.noises)][a.shard::a.num_shards]
    todo = [e for e in pairs if not os.path.exists(os.path.join(tdir, entry(*e)))]
    print(f"[bank] block {a.block}, tau {a.tau}, shard {a.shard}/{a.num_shards}: {len(todo)} of {len(pairs)} entries to do on "
          f"{M.check_gpu(a.device)}", flush=True)
    if not todo:
        return
    captions, cfg = D.captions(), M.fastgen_config()
    M.set_backend(cfg)
    net = M.load_teacher(a.device, cfg)
    for ci, ni in todo:
        t0 = time.time()
        ctx = M.load_ctx("train", ci)
        assert ctx["text"] == captions[ci]
        noise, path = dict(video=M.train_video(ci, ni), audio=M.train_audio(ci)), os.path.join(sdir, entry(ci, ni))
        if os.path.exists(path):
            s = load_file(path)
            assert all(torch.equal(s[f"noise_{k}"], v[0]) for k, v in noise.items()), f"{path}: other noise"
            state = {k: s[f"state_{k}"][None] for k in noise}
        else:
            state = M.teacher_state(net, ctx, neg, noise["video"], noise["audio"], a.tau)
            assert all(torch.isfinite(v).all() for v in state.values()), path
            save_tensors(path, {f"{w}_{k}": d[k][0] for w, d in (("state", state), ("noise", noise)) for k in noise})
        h = M.teacher_read(net, ctx, state, a.tau, [a.block])[a.block][0]
        assert tuple(h.shape) == (C.TOKENS, C.MODEL_DIM) and h.dtype == M.DTYPE and torch.isfinite(h).all(), h.shape
        save_tensors(os.path.join(tdir, entry(ci, ni)), {"target": h})
        print(f"[bank] caption {ci} noise {ni}: {time.time() - t0:.0f} s, peak {M.peak_gib(a.device):.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
