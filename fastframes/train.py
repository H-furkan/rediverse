#!/usr/bin/env python
"""ReDiverse-FT on FastFrames-L: a LoRA on blocks 0..l, active at the student's first forward of latent frame 0.

The student's block-l output at t = 1000 on latent frame 0 of noise (ci, ni) is regressed (plain MSE over all
1,560 x 5,120 values) onto the target bank entry (fastframes.build_targets). Recipe of rediverse.data: 100
captions x 16 noises, 200 steps of 4 captions x 8 noises, AdamW 1e-4 / wd 0.01, clipping 10, LoRA r 32 / alpha 32
on self- and cross-attention q/k/v/o and both FFN linears (10 per block). The forward stops after block l, so
blocks l+1..39 are dropped; blocks are gradient-checkpointed.

  FF_ANCHOR_BLOCK=<l> python -m fastframes.train --device cuda:0
  FF_ANCHOR_BLOCK=<l> torchrun --standalone --nproc_per_node 2 -m fastframes.train
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from safetensors.torch import load_file

from fastframes import config as C
from fastframes import model as M
from fastframes.build_targets import entry_path
from rediverse import data as D


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", type=int, default=None)
    ap.add_argument("--tau", type=int, default=C.TAU_FRAME0)
    ap.add_argument("--steps", type=int, default=C.TRAIN_STEPS)
    ap.add_argument("--chunk", type=int, default=C.CHUNK)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    rank, world = D.dist_init()
    dev = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}" if world > 1 else a.device
    torch.cuda.set_device(dev)
    block = a.block if a.block is not None else C.anchor_block()
    tdir = C.target_dir(block, a.tau)
    out = a.out or C.output_dir("train", f"b{block}_s{a.tau}")
    os.makedirs(os.path.join(out, "adapters"), exist_ok=True)
    log = (lambda s: print(s, flush=True)) if rank == 0 else (lambda s: None)
    caps = D.captions()
    man = json.load(open(os.path.join(tdir, "manifest.json")))
    bad = {k: (man.get(k), v) for k, v in dict(block=block, tau=a.tau, frame=0, backbone=C.BACKBONE).items()
           if man.get(k) != v}
    assert not bad, f"{tdir}/manifest.json does not match this run: {bad} (bank, run)"

    # bank: every rank holds all entries in host RAM (1,600 x 16 MB)
    t0 = time.time()
    bank = {}
    for ci in range(D.N_CAPTIONS):
        for ni in range(C.NOISES_PER_CAPTION):
            sd = load_file(entry_path(tdir, ci, ni))
            bank[ci, ni] = (sd["noise"], sd["target"])
    log(f"[train] bank {len(bank)} entries from {tdir} in {time.time() - t0:.0f} s")

    pipe = M.load_student(dev, fast_ops=False)
    dit = pipe.dit
    del pipe
    dit.blocks = dit.blocks[:block + 1]
    torch.cuda.empty_cache()
    torch.manual_seed(C.TRAIN_SEED)           # LoRA A init (drawn on the GPU): identical on every rank ...
    torch.cuda.manual_seed_all(C.TRAIN_SEED)
    mods = M.add_lora(dit, block)
    params = [p for m in mods.values() for p in (m.lora_A, m.lora_B)]
    if world > 1:                              # ... and broadcast from rank 0 regardless
        import torch.distributed as dist
        for p in params:
            dist.broadcast(p.data, src=0)
    for p in dit.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    log(f"[train] LoRA: {len(mods)} modules, {sum(p.numel() for p in params) / 1e6:.1f} M params, blocks 0..{block}")
    opt = D.make_optimizer(params)
    ctx_cache = {}

    def context(ci, b):
        if ci not in ctx_cache:
            with torch.no_grad():
                ctx_cache[ci] = dit.embed_text([M.load_ctx(C.ctx_path("train", D.ctx_index(ci)), caps[ci]).to(dev)])
        return ctx_cache[ci].expand(b, -1, -1)

    def residual(ci, ni):
        x, tgt = bank[ci, ni]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False), M.lora_enabled(mods):
            h = M.student_first_forward(dit, context(ci, 1), x.to(dev, torch.bfloat16), block)
        h, tgt = h.float()[0], tgt.to(dev).float()
        return float(((h - tgt) ** 2).mean()), float((h - tgt).norm() / tgt.norm())

    mse0, rel0 = residual(0, 0)
    log(f"[train] pre-LoRA residual on caption 0, noise 0: MSE {mse0:.6g}, relative L2 {rel0:.4f}")
    D.write_run_meta(os.path.join(out, "config.json"), D.run_meta(C.BACKBONE, dict(
        block=block, tau=a.tau, frame=0, world=world, chunk=a.chunk, steps=a.steps, targets=tdir,
        lora_targets=list(C.LORA_TARGETS), n_lora_modules=len(mods), pre_lora_mse=mse0, pre_lora_rel=rel0)))

    # resume (scav_high jobs can be requeued): LoRA, AdamW state and step from resume.pt; the sampler is
    # deterministic, so replaying `start` steps restores its position
    resume = os.path.join(out, "resume.pt")
    start = 0
    if os.path.exists(resume):
        ck = torch.load(resume, map_location="cpu")
        for n, m in mods.items():
            m.lora_A.data.copy_(ck["lora"][f"{n}.lora_A"])
            m.lora_B.data.copy_(ck["lora"][f"{n}.lora_B"])
        opt.load_state_dict(ck["opt"])
        start = int(ck["step"])
        log(f"[train] resumed at step {start} from {resume}")
    sampler = D.StepSampler(seed=C.TRAIN_SEED)
    for _ in range(start):
        sampler.step()
    t0 = time.time()
    for step, batches in enumerate(sampler.steps(a.steps - start), start + 1):
        mine = D.group_by_caption(D.shard_for_rank(batches, rank, world))
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        with M.lora_enabled(mods):
            for ci, nis in mine:
                for s in range(0, len(nis), a.chunk):
                    ch = nis[s:s + a.chunk]
                    x = torch.cat([bank[ci, ni][0] for ni in ch]).to(dev, torch.bfloat16)
                    tgt = torch.stack([bank[ci, ni][1] for ni in ch]).to(dev)
                    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        h = M.student_first_forward(dit, context(ci, len(ch)), x, block, grad=True)
                    loss = torch.nn.functional.mse_loss(h.float(), tgt.float())
                    (loss * len(ch) / D.SAMPLES_PER_STEP * world).backward()
                    tot += float(loss) * len(ch)
        D.dist_allreduce_grads(params, world)
        gnorm, nbad = D.clip_and_step(params, opt)
        tot = D.dist_allreduce_scalar(tot, world) * world / D.SAMPLES_PER_STEP
        if step % C.LOG_EVERY == 0 or step == 1:
            el = time.time() - t0
            done = step - start
            log(f"[train] step {step}/{a.steps} loss {tot:.6g} gnorm {gnorm:.3g}{' nonfinite ' + str(nbad) if nbad else ''}"
                f"  {el / done:.1f} s/step  eta {(a.steps - step) * el / done / 60:.0f} min")
        if rank == 0 and (step % C.SAVE_EVERY == 0 or step == a.steps):
            # adapter first, then resume.pt: a preemption between the two re-runs this step instead of skipping it
            M.save_adapter(os.path.join(out, "adapters", f"rediverse_ft_{step:07d}.safetensors"), mods,
                           dict(rank=C.LORA_RANK, alpha=C.LORA_ALPHA, block=block, tau=a.tau, frame=0, step=step,
                                backbone=C.BACKBONE))
            torch.save(dict(step=step, lora=M.lora_state(mods), opt=opt.state_dict()), resume + ".tmp")
            os.replace(resume + ".tmp", resume)
    if rank == 0:
        mse1, rel1 = residual(0, 0)
        log(f"[train] post-LoRA residual on caption 0, noise 0: MSE {mse1:.6g}, relative L2 {rel1:.4f}")
    D.dist_barrier(world)


if __name__ == "__main__":
    main()
