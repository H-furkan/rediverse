"""ReDiverse-FT training for an imgport pair (paper Sec. 4.1, App. D.2; the Krea 2 recipe).

Student with a LoRA (r 32, alpha 32, B = 0) on every nn.Linear of blocks 0..l. Loss on the image rows of block l:
the student's first forward from the paired initial latent vs the bank target (imgport.build_targets).

  loss = mse : MSE(h_s, h_t) (paper Eq. 1)      loss = norm : 0.5 * MSE(h_s, h_t) / Var(h_t), per latent

Recipe (rediverse.data): 100 captions x 16 noises, 4 captions x 8 noises = 32 pairs per step, 200 steps, AdamW 1e-4
(wd 0.01), grads clipped at 10, fp32 LoRA on the bf16 model; data parallel under torchrun (world in {1, 2, 4, 8}).

  torchrun --nproc_per_node 2 -m imgport.train --pair flux2klein4b --block 12 --run b12_mse
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

import torch
import torch.nn.functional as Fn

from imgport import core, pairs
from imgport.build_targets import bank_dir
from rediverse import data as D
from rediverse.seeds import train_noise


class Bank:
    """Per-caption target files, read into host RAM at start (mmap on Lustre is I/O-bound)."""

    def __init__(self, d: str, cis, preload: bool = True, log=print):
        self.d, self._open = d, {}
        if preload:
            from concurrent.futures import ThreadPoolExecutor
            t0 = time.time()
            with ThreadPoolExecutor(8) as ex:
                for ci, rec in zip(cis, ex.map(lambda c: torch.load(os.path.join(d, f"c{c:03d}.pt"), map_location="cpu"), cis)):
                    self._open[ci] = rec
            log(f"[train] preloaded {len(cis)} target files in {time.time() - t0:.0f}s")

    def rows(self, ci: int, nis) -> torch.Tensor:
        if ci not in self._open:
            self._open[ci] = torch.load(os.path.join(self.d, f"c{ci:03d}.pt"), map_location="cpu", mmap=True)
        return self._open[ci]["h"][nis]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", required=True, choices=pairs.names())
    ap.add_argument("--block", type=int, default=None, help="collapsed block l (loss site, last LoRA block)")
    ap.add_argument("--lora-last", type=int, default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--guidance", type=float, default=None)
    ap.add_argument("--loss", choices=("mse", "norm"), default="mse")
    ap.add_argument("--rank", type=int, default=D.LORA_RANK)
    ap.add_argument("--steps", type=int, default=D.STEPS)
    ap.add_argument("--lr", type=float, default=D.LR)
    ap.add_argument("--chunk", type=int, default=4, help="noises of one caption per forward/backward")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run", required=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-preload", action="store_true")
    a = ap.parse_args()
    F = pairs.get(a.pair)
    block = F.anchor_block if a.block is None else a.block
    k = a.k or F.tau
    g = F.guidance["teacher"] if a.guidance is None else a.guidance
    lora_last = block if a.lora_last is None else a.lora_last
    out = core.output_dir(F, "train", a.run)
    adapters = os.path.join(out, "adapters")
    bdir = os.path.join(bank_dir(F, k, g), f"b{block:02d}")

    rank, world = D.dist_init()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dev = torch.device("cuda", torch.cuda.current_device())
    assert D.SAMPLES_PER_STEP % world == 0, world
    is_main = rank == 0
    if is_main and os.path.isdir(adapters) and os.listdir(adapters) and not a.overwrite:
        sys.exit(f"{adapters} is not empty; pass --overwrite or another --run")
    os.makedirs(adapters, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(a.seed)
    random.seed(a.seed)

    caps = D.captions()
    plan = list(D.StepSampler(a.seed).steps(a.steps))
    cis = sorted({ci for st in plan for ci, _ in D.flatten(st)})
    missing = [ci for ci in cis if not os.path.exists(os.path.join(bdir, f"c{ci:03d}.pt"))]
    assert not missing, f"bank {bdir} lacks captions {missing[:5]} ({len(missing)})"
    log = (lambda m: print(m, flush=True)) if is_main else (lambda m: None)
    bank = Bank(bdir, cis, preload=not a.no_preload, log=log)
    rec0 = torch.load(os.path.join(bdir, f"c{cis[0]:03d}.pt"), map_location="cpu", mmap=True)
    assert (rec0["k"], rec0["block"], float(rec0["guidance"])) == (k, block, float(g)), \
        f"bank {bdir} holds k={rec0['k']} block={rec0['block']} g={rec0['guidance']}, run asked k={k} block={block} g={g}"
    del rec0
    cdir = core.ctx_dir(F, D.TRAIN_CAPTIONS)
    ctxs = {ci: core.load_context(cdir, ci, caps[ci], prefix="c") for ci in cis}

    model = F.load_transformer("student", dev)
    rel = core.check_truncation(F, model, core.to_dev(ctxs[cis[0]], dev), dev, role="student")
    assert rel < 1e-6, f"truncation check failed: {rel}"
    with torch.no_grad():
        x0 = train_noise(cis[0], 0, F.latent_shape)[None].to(dev, F.dtype)
        h0 = F.forward_to_blocks(model, x0, core.to_dev(ctxs[cis[0]], dev), 0, "student", [block])[block].float()
        t0_ = bank.rows(cis[0], [0]).to(dev).float()
        residual = dict(mse=float(Fn.mse_loss(h0, t0_)), var_t=float(t0_.var()), var_s=float(h0.var()),
                        cos=float(Fn.cosine_similarity(h0.flatten(), t0_.flatten(), dim=0)))
    info = core.attach_lora(model, F.lora_targets(model, lora_last), rank=a.rank, alpha=a.rank)
    params = [p for p in model.parameters() if p.requires_grad]
    if world > 1:
        import torch.distributed as dist
        for p in params:
            dist.broadcast(p.data, src=0)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=D.WEIGHT_DECAY, betas=D.BETAS, eps=D.EPS)
    meta = D.run_meta("imgport", dict(pair=F.name, teacher=list(F.repos["teacher"]), student=list(F.repos["student"]),
                                      block=block, lora_last=lora_last, k=k, guidance=g, loss=a.loss, lr=a.lr,
                                      steps=a.steps, rank=a.rank, chunk=a.chunk, world=world, seed=a.seed, lora=info,
                                      residual_pre_lora=residual, bank=bdir, gate="adapter active in student step 1 only",
                                      code=core.code_hash()))
    if is_main:
        D.write_run_meta(os.path.join(out, "config.json"), meta)
        log(f"[train] {F.name} block {block}, LoRA 0..{lora_last}: {info['n_modules']} modules, "
            f"{info['n_params'] / 1e6:.1f}M params | loss {a.loss} | world {world} | residual {residual}")

    def save(step: int):
        if is_main:
            from safetensors.torch import save_file
            path = os.path.join(adapters, f"rediverse_ft_{step:07d}.safetensors")
            save_file(core.lora_state_dict(model), path + ".tmp",
                      metadata={"step": str(step), "block": str(block), "lora_last": str(lora_last),
                                "rank": str(a.rank), "pair": F.name})
            os.replace(path + ".tmp", path)
            log(f"[save] {path}")

    model.train()
    n_step = D.SAMPLES_PER_STEP
    t_start = time.time()
    for step, step_batches in enumerate(plan, 1):
        opt.zero_grad(set_to_none=True)
        acc, n_mine, t0, sp_s, sp_t = 0.0, 0, time.time(), 0.0, 0.0
        for ci, nis in D.group_by_caption(D.shard_for_rank(step_batches, rank, world)):
            ctx = core.to_dev(ctxs[ci], dev)
            for j in range(0, len(nis), a.chunk):
                idx = nis[j:j + a.chunk]
                x = torch.stack([train_noise(ci, ni, F.latent_shape) for ni in idx]).to(dev, F.dtype)
                h_t = bank.rows(ci, idx).to(dev, non_blocking=True).float()
                h_s = F.forward_to_blocks(model, x, ctx, 0, "student", [block], checkpoint=True)[block].float()
                if a.loss == "mse":
                    loss = Fn.mse_loss(h_s, h_t)
                else:
                    per = ((h_s - h_t) ** 2).flatten(1).mean(1) / h_t.flatten(1).var(1).clamp_min(1e-8)
                    loss = 0.5 * per.mean()
                (loss * (len(idx) * world / n_step)).backward()
                acc += float(loss) * len(idx)
                n_mine += len(idx)
                if len(idx) > 1:
                    with torch.no_grad():
                        sp_s += float(h_s.var(0).mean()) * len(idx)
                        sp_t += float(h_t.var(0).mean()) * len(idx)
                del h_s, h_t, loss, x
        assert n_mine == n_step // world, (n_mine, n_step, world)
        D.dist_allreduce_grads(params, world)
        gnorm, n_bad = D.clip_and_step(params, opt)
        dt = time.time() - t0
        if step % 5 == 0 or step == 1:
            reg = D.dist_allreduce_scalar(acc / n_mine, world)
            ratio = D.dist_allreduce_scalar(sp_s / max(sp_t, 1e-12), world)
            if is_main:
                peak = torch.cuda.max_memory_allocated() / 2 ** 30
                log(f"iter {step:4d}/{a.steps}  loss {reg:.6g}  |g| {gnorm:.3g}{'  NONFINITE ' + str(n_bad) if n_bad else ''}"
                    f"  spread s/t {ratio:.3f}  {dt:.1f}s/step  peak {peak:.1f} GiB  eta {(a.steps - step) * dt / 60:.0f}m")
        if step % a.save_every == 0 or step == a.steps:
            save(step)
    D.dist_barrier(world)
    if world > 1:
        import torch.distributed as dist
        dist.destroy_process_group()
    log(f"done in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
