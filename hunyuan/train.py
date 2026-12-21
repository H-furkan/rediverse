"""ReDiverse-FT training on the lightx2v HunyuanVideo-1.5 student.

The student, loaded exactly as generated (hunyuan.model.load_transformer("student"): bf16, our attention
processor), gets the bank noise in bf16 at t = 1000.0 (float32, unscaled: the first step of the shift-5 sampler) and
runs the compacted forward with per-block gradient checkpointing up to block l; its video stream is regressed (plain
MSE over all 33,390 x 2,048 values) onto the bank target. Batch 1 per forward. LoRA (hunyuan.lora, float32) on both
MMDiT streams of blocks 0..l. Recipe of rediverse.data: 200 steps of 4 captions x 8 noises (the bank's 8 noises per
caption, so every pair is used 8 times), AdamW 1e-4 / wd 0.01, clipping 10, rank 32 / alpha 32; LoRA init seeded and
broadcast from rank 0; gradients averaged over ranks (any world size dividing 32 gives the same step).
Resume (rerun the same command after a preemption): adapter, then resume.pt (step, LoRA, AdamW state) every
SAVE_EVERY steps; the sampler is deterministic and replayed to the saved step.
Diagnostics: the pre-/post-LoRA residual on (caption 0, noise 0), the step-1 gradient norm, and at every save the
student/teacher spread ratio on caption 0 (RMS deviation from the mean over its 8 noises, student / target).

  python -m hunyuan.train [--block 43] [--guidance 3]
  torchrun --standalone --nproc_per_node 4 -m hunyuan.train      # the released run: 4 GPUs, 87.5 s/step, 4.9 h
Reads the bank of hunyuan.build_targets with the same --block / --tau / --guidance (default: the released CFG-3 bank
targets/f81_b43_s12_n8_g3); writes outputs/hunyuan15/train/b43_s12_g3/{config.json, adapters/, resume.pt}.
The released adapter is adapters/rediverse_ft_0000200.safetensors scaled by hunyuan.scale_adapter --scale 0.5.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from hunyuan import config as C
from hunyuan import lora as L
from hunyuan import model as M
from hunyuan.build_targets import entry_path, provenance
from rediverse import data as D

T_FIRST = 1000.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", type=int, default=C.ANCHOR_BLOCK)
    ap.add_argument("--tau", type=int, default=C.TAU)
    ap.add_argument("--guidance", type=float, default=C.GUIDANCE_BANK, help="teacher CFG of the bank to train on")
    ap.add_argument("--steps", type=int, default=C.TRAIN_STEPS)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    rank, world = D.dist_init()
    dev = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}" if world > 1 else a.device
    if str(dev).startswith("cuda"):
        torch.cuda.set_device(dev)
    log = (lambda s: print(s, flush=True)) if rank == 0 else (lambda s: None)
    block = a.block
    tdir = C.target_dir(block, a.tau, a.guidance)
    out = a.out or C.train_dir(block, a.tau, a.guidance)
    os.makedirs(os.path.join(out, "adapters"), exist_ok=True)

    # the bank must be the one this run asks for: manifest + every entry's metadata, and all entries present
    prov = provenance(block, a.tau, a.guidance)
    man = json.load(open(os.path.join(tdir, "manifest.json")))
    diff = {k: (man.get(k), v) for k, v in prov.items() if man.get(k) != v}
    assert not diff, f"bank manifest differs from this run: {diff}"
    entries = {(ci, ni): entry_path(tdir, ci, ni) for ci in range(D.N_CAPTIONS) for ni in range(C.NOISES_PER_CAPTION)}
    miss = [p for p in entries.values() if not os.path.exists(p)]
    assert not miss, f"{len(miss)} bank entries missing, e.g. {miss[:2]}"
    if rank == 0:
        for p in entries.values():
            with safe_open(p, "pt") as f:
                md = f.metadata()
            assert int(md["block"]) == block and int(md["k"]) == a.tau and md["variant"] == C.VARIANT, (p, md)
            assert md["neg_ctx_sha"] == prov["neg_ctx_sha"], p
    caps = D.captions()

    def entry(ci, ni):
        sd = load_file(entries[ci, ni])
        return sd["noise"], sd["target"]

    model = M.load_transformer("student", dev)
    params = L.add_lora(model, block, seed=C.TRAIN_SEED)
    if world > 1:
        import torch.distributed as dist
        for p in params:
            dist.broadcast(p.data, src=0)
    log(f"[train] LoRA {len(params) // 2} modules on blocks 0..{block}, {sum(p.numel() for p in params) / 1e6:.1f} M "
        f"params (fp32); world {world}; bank {tdir}")
    opt = D.make_optimizer(params)
    ctxs = {}

    def ctx(ci):
        if ci not in ctxs:
            ctxs[ci] = M.load_ctx(C.ctx_path("train", ci), dev)
        return ctxs[ci]

    def student_h(ci, z, grad: bool):
        with torch.set_grad_enabled(grad):
            return M.forward_to_block(model, z.to(dev, M.DTYPE), T_FIRST, ctx(ci), block + 1, checkpoint=grad)

    def residual(ci, ni):
        z, tgt = entry(ci, ni)
        with torch.no_grad():
            h = student_h(ci, z, False)[0].float()
        tgt = tgt.to(dev).float()
        return float(((h - tgt) ** 2).mean()), float((h - tgt).norm() / tgt.norm())

    def spread(ci=0):
        hs, ts = [], []
        with torch.no_grad():
            for ni in range(C.NOISES_PER_CAPTION):
                z, tgt = entry(ci, ni)
                hs.append(student_h(ci, z, False)[0].float().cpu()); ts.append(tgt.float())
        H, T = torch.stack(hs), torch.stack(ts)
        return float((H - H.mean(0)).norm() / (T - T.mean(0)).norm())

    model.disable_adapters()
    mse0, rel0 = residual(0, 0) if rank == 0 else (float("nan"),) * 2
    sp_base = spread() if rank == 0 else float("nan")
    model.enable_adapters()
    log(f"[train] pre-LoRA residual (0,0): MSE {mse0:.6g} rel L2 {rel0:.4f}; student/teacher spread (caption 0) {sp_base:.3f}")
    if rank == 0:
        D.write_run_meta(os.path.join(out, "config.json"), D.run_meta(C.BACKBONE, dict(
            bank=prov, block=block, tau=a.tau, world=world, batch=1, steps=a.steps, t_first=T_FIRST,
            noises_per_caption=C.NOISES_PER_CAPTION, uses_per_pair=a.steps * D.SAMPLES_PER_STEP // (D.N_CAPTIONS * C.NOISES_PER_CAPTION),
            lora_targets=L.target_modules(block), lora_dtype="float32", text_side_lora=True,
            text_only_at_anchor_excluded=list(C.TEXT_ONLY_AT_ANCHOR), code=M.code_hash(),
            pre_lora_mse=mse0, pre_lora_rel=rel0, spread_ratio_base=sp_base)))

    resume = os.path.join(out, "resume.pt")
    start = 0
    if os.path.exists(resume):
        ck = torch.load(resume, map_location="cpu")
        assert ck["block"] == block and ck["tau"] == a.tau, (ck["block"], ck["tau"])
        assert ck.get("code") == M.code_hash(), (f"{resume} was written by code {ck.get('code')}, this is "
                                                 f"{M.code_hash()}: clear {out} before rerunning after a code change")
        L.load_lora_state(model, ck["lora"])
        opt.load_state_dict(ck["opt"])
        start = int(ck["step"])
        log(f"[train] resumed at step {start} from {resume}")
    sampler = D.StepSampler(seed=C.TRAIN_SEED, n_noises=C.NOISES_PER_CAPTION)
    for _ in range(start):
        sampler.step()
    t0 = time.time()
    for step, batches in enumerate(sampler.steps(a.steps - start), start + 1):
        mine = D.shard_for_rank(batches, rank, world)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for ci, ni in mine:
            z, tgt = entry(ci, ni)
            h = student_h(ci, z, True)
            loss = torch.nn.functional.mse_loss(h[0].float(), tgt.to(dev).float())
            (loss / D.SAMPLES_PER_STEP * world).backward()
            tot += float(loss)
        if step == start + 1:                             # first step of this run: every LoRA tensor got a grad
            nog = [i for i, p in enumerate(params) if p.grad is None]
            assert not nog, f"{len(nog)} of {len(params)} LoRA tensors have no grad at step {step}"
        D.dist_allreduce_grads(params, world)
        gnorm, nbad = D.clip_and_step(params, opt)
        tot = D.dist_allreduce_scalar(tot, world) * world / D.SAMPLES_PER_STEP
        if step % C.LOG_EVERY == 0 or step == 1:
            el, done = time.time() - t0, step - start
            log(f"[train] step {step}/{a.steps} loss {tot:.6g} gnorm {gnorm:.4g}{' nonfinite ' + str(nbad) if nbad else ''}"
                f"  {el / done:.1f} s/step  eta {(a.steps - step) * el / done / 60:.0f} min")
        if step % C.SAVE_EVERY == 0 or step == a.steps:
            if rank == 0:
                sp = spread()
                # adapter first, then resume.pt: a preemption between the two re-runs this step instead of skipping it
                L.save_adapter(os.path.join(out, "adapters", f"rediverse_ft_{step:07d}.safetensors"), model,
                               dict(block=block, tau=a.tau, step=step, backbone=C.BACKBONE, code=M.code_hash(), bank_guidance=a.guidance,
                                    spread_ratio=f"{sp:.4f}", bank=os.path.basename(tdir)))
                torch.save(dict(step=step, block=block, tau=a.tau, code=M.code_hash(), lora=L.lora_state(model),
                                opt=opt.state_dict()),
                           resume + ".tmp")
                os.replace(resume + ".tmp", resume)
                log(f"[train] step {step}: saved adapter; student/teacher spread (caption 0) {sp:.3f} (base {sp_base:.3f})")
            D.dist_barrier(world)
    if rank == 0:
        mse1, rel1 = residual(0, 0)
        log(f"[train] post-LoRA residual (0,0): MSE {mse1:.6g} rel L2 {rel1:.4f}")
    D.dist_barrier(world)


if __name__ == "__main__":
    main()
