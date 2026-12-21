#!/usr/bin/env python
"""ReDiverse-FT target bank for a wan2x student (checklist step 8) and its reader.

For each training caption ci (prompts/train_captions.txt, 100 DiffusionDB lines) and noise ni (16 per caption):
the student's training noise eps = rediverse.seeds.train_noise(ci, ni) [1, *latent_shape] (CPU float32); the teacher
(bf16, repo UniPC 50) is rolled tau - 1 CFG-guided steps (guidance C.TEACHER_TARGET_GUIDANCE against the family's
negative prompt) from eps, then forward tau is run on the conditional branch and truncated after block l. One entry:
  <bank>/p{10000+ci}_i{ni:03d}.safetensors   h [tokens, dim] bf16 (block-l output), latent [*latent_shape] fp32 (eps)
with string metadata (k, block, sigma_in/out, guidance, negative prompt, sampler, teacher revision, code hash, seed).
manifest.json repeats the recipe; readers assert it (load_manifest / Cache).

  python -m wan2x.bank --student dmad-1.3b --shard 0 --num-shards 4        (one worker per GPU; resumes)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import torch

from rediverse import data, seeds
from wan2x import config as C
from wan2x import model as M

FORMAT = "wan2x-bank-v1"


def entry_path(bdir: str, ci: int, ni: int) -> str:
    return os.path.join(bdir, f"p{data.ctx_index(ci)}_i{ni:03d}.safetensors")


def recipe(st: dict) -> dict:
    """Everything a reader asserts. tau is recomputed from the schedules, never taken from the bank."""
    fam = C.family(st["family"])
    tau = M.tau(st)
    return dict(format=FORMAT, student=st["name"], family=fam["name"], teacher_repo=fam["teacher_repo"],
                teacher_rev=fam["teacher_rev"], block=C.L_CHOSEN[st["name"]], k=tau["k"], t=tau["t"],
                sigma_in=tau["sigma_in"], sigma_out=tau["sigma_out"],
                student_sigma_after_step1=tau["student_sigma_after_step1"], guidance=fam["teacher_guidance"],
                negative_prompt_sha=hashlib.sha256(fam["neg"].encode()).hexdigest()[:16],
                sampler=f"UniPC {fam['teacher_steps']} (repo flow shift {fam['teacher_shift']}), CFG on forwards "
                        f"1..k-1, conditional read at forward k, truncated after block l",
                latent_shape=list(fam["latent_shape"]), tokens=fam["tokens"], dim=fam["dim"],
                n_captions=C.bank_size(st["name"])[0], noises_per_caption=C.bank_size(st["name"])[1],
                seed_rule="rediverse.seeds.train_noise(ci, ni): 1000000 + (10000 + ci) * 100003 + ni, CPU float32")


def load_manifest(bdir: str, st: dict) -> dict:
    man = json.load(open(os.path.join(bdir, "manifest.json")))
    want = recipe(st)
    bad = {k: (man.get(k), v) for k, v in want.items() if man.get(k) != v}
    assert not bad, f"bank {bdir} does not match the recipe: {bad}"
    return man


def ensure_train_contexts(fam: dict, device, caps):
    todo = [ci for ci in range(len(caps)) if not os.path.exists(C.train_ctx_path(fam["name"], ci))]
    M.ensure_contexts(fam, [], device, {})                      # negative prompt
    if not todo:
        return
    from wan import model as WM
    tok, enc = M.text_encoder(fam, device)
    for ci in todo:
        emb, n = WM.embed(tok, enc, caps[ci], device)
        M._save_ctx(C.train_ctx_path(fam["name"], ci), emb, seq_len=n, prompt=caps[ci], caption_idx=ci,
                    prompt_idx=data.ctx_index(ci), teacher_repo=fam["teacher_repo"], teacher_rev=fam["teacher_rev"])
    del enc
    torch.cuda.empty_cache()
    print(f"[bank] encoded {len(todo)} training captions", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--student", required=True, choices=sorted(C.L_CHOSEN))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    st = C.student(a.student)
    fam = C.family(st["family"])
    rec = recipe(st)
    # tau is the teacher forward whose sigma_out is nearest the student's sigma after step 1, recomputed here
    s1 = rec["student_sigma_after_step1"]
    ranked = sorted(M.teacher_forwards(fam), key=lambda r: abs(r["sigma_out"] - s1))
    assert rec["k"] == ranked[0]["k"] and abs(ranked[0]["sigma_out"] - s1) < abs(ranked[1]["sigma_out"] - s1), \
        f"k={rec['k']} is not the unique nearest-sigma forward: {ranked[:2]}"
    assert rec["guidance"] == fam["teacher_guidance"] == C.TEACHER_TARGET_GUIDANCE, (rec["guidance"], fam["teacher_guidance"])
    bdir = C.bank_dir(a.student)
    os.makedirs(bdir, exist_ok=True)
    man_path = os.path.join(bdir, "manifest.json")
    if os.path.exists(man_path):
        load_manifest(bdir, st)
    else:
        M.write_json(man_path, dict(rec, code_hash=M.code_hash()))
    caps = data.captions()
    assert len(caps) == data.N_CAPTIONS, len(caps)
    n_caps, n_noises = C.bank_size(a.student)
    work = [(ci, ni) for ci in range(n_caps) for ni in range(n_noises)]
    work = [w for j, w in enumerate(work) if j % a.num_shards == a.shard and not os.path.exists(entry_path(bdir, *w))]
    print(f"[bank] {a.student}: block {rec['block']}, forward k={rec['k']} (sigma {rec['sigma_in']:.5f} -> "
          f"{rec['sigma_out']:.5f}; student lands at {rec['student_sigma_after_step1']:.5f}), CFG {rec['guidance']}; "
          f"shard {a.shard}/{a.num_shards}: {len(work)} entries -> {bdir}", flush=True)
    if not work:
        return
    dev = a.device
    ensure_train_contexts(fam, dev, caps)
    model = M.load_teacher(fam, dev)
    neg = M.load_ctx(C.neg_ctx_path(fam["name"]), fam["neg"]).to(dev)
    from safetensors.torch import save_file
    meta = {k: str(v) for k, v in rec.items() if not isinstance(v, (list, dict))}
    meta["code_hash"] = M.code_hash()
    t0 = time.time()
    for n, (ci, ni) in enumerate(work, 1):
        emb = M.load_ctx(C.train_ctx_path(fam["name"], ci), caps[ci]).to(dev)
        eps = seeds.train_noise(ci, ni, (1, *fam["latent_shape"]))
        h, where = M.teacher_tau_activation(fam, model, eps, emb, neg, dev, rec["k"], rec["block"], rec["guidance"])
        assert where["k"] == rec["k"] and abs(where["sigma_out"] - rec["sigma_out"]) < 1e-9, (where, rec)
        assert tuple(h.shape) == (1, fam["tokens"], fam["dim"]), tuple(h.shape)
        p = entry_path(bdir, ci, ni)
        tmp = p + f".tmp{os.getpid()}"
        save_file(dict(h=h[0].contiguous().cpu(), latent=eps[0].contiguous()), tmp,
                  metadata=dict(meta, ci=str(ci), ni=str(ni), seed=str(seeds.train_noise_seed(ci, ni))))
        os.replace(tmp, p)
        if n % 10 == 0 or n == len(work):
            el = time.time() - t0
            print(f"  [{n}/{len(work)}] {el / n:.1f} s/entry  eta {(len(work) - n) * el / n / 3600:.2f} h", flush=True)


class Cache:
    """Bank reader with a host-RAM cache: batch(ci, nis) -> (eps [k, *latent] fp32, h [k, tokens, dim] bf16).
    Every entry's metadata is checked against the recipe on first read."""

    def __init__(self, bdir: str, st: dict, max_gib: float):
        self.bdir, self.st = bdir, st
        self.man = load_manifest(bdir, st)
        self.max_bytes, self.used, self.mem, self.hits, self.misses = max_gib * 2 ** 30, 0, {}, 0, 0

    def _read(self, ci: int, ni: int):
        from safetensors import safe_open
        p = entry_path(self.bdir, ci, ni)
        with safe_open(p, "pt") as f:
            md = f.metadata()
            for key in ("k", "block", "guidance", "teacher_rev", "student", "sigma_out"):
                assert md[key] == str(self.man[key]), f"{p}: {key}={md[key]} != manifest {self.man[key]}"
            assert md["ci"] == str(ci) and md["ni"] == str(ni), (p, md["ci"], md["ni"])
            return f.get_tensor("latent"), f.get_tensor("h")

    def get(self, ci: int, ni: int):
        key = (ci, ni)
        if key in self.mem:
            self.hits += 1
            return self.mem[key]
        self.misses += 1
        lat, h = self._read(ci, ni)
        nbytes = lat.numel() * 4 + h.numel() * 2
        if self.used + nbytes <= self.max_bytes:
            self.mem[key] = (lat, h)
            self.used += nbytes
        return lat, h

    def batch(self, ci: int, nis):
        items = [self.get(ci, ni) for ni in nis]
        return torch.stack([x[0] for x in items]), torch.stack([x[1] for x in items])

    def missing(self, pairs):
        return [(ci, ni) for ci, ni in pairs if not os.path.exists(entry_path(self.bdir, ci, ni))]


if __name__ == "__main__":
    main()
