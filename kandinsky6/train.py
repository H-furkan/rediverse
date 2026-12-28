"""ReDiverse-FT training of the Kandinsky 6.0 FastGen-PDD student.

The student's first sampler call (kandinsky6.model.StudentFirstStep, conditional, truncated after block l) runs on the
bank's noise; its video rows are regressed onto the bank target with a plain MSE. Batch 1 per forward, per-block
checkpointing with the block inputs in pinned host memory. LoRA (kandinsky6.lora, float32) on the video stream of blocks
0..l. Recipe of rediverse.data: 200 steps of 32 pairs (4 captions x 8 noises), AdamW 1e-4 / wd 0.01, clipping 10, rank
32 / alpha 32; with 50 x 8 bank pairs every pair is used 16 times. The pairs of a step are split over the ranks and the
LoRA gradients averaged, so every world size that divides 32 runs the same recipe.

  python prompts/download_train_captions.py
  python -m kandinsky6.encode_prompts --set neg,train
  python -m kandinsky6.build_targets                                             # 170 GB; shards over several GPUs
  torchrun --standalone --nproc_per_node 8 -m kandinsky6.train                   # one GPU of 96 GB per rank
One pair takes 66 s on an RTX PRO 6000, i.e. 4.5 min per step on 8 GPUs and 15 h for 200 steps; peak 77 GB per GPU and
about 80 GB of host RAM per rank while the student loads. Rerun the same command after an interruption: it continues
from resume.pt (LoRA + AdamW state, every RESUME_EVERY steps) and gives the same bits as an uninterrupted run on the
same hardware and world size. Writes outputs/kandinsky6-pdd/train/b{l}_k6/{config.json, train_log.jsonl, resume.pt,
adapters/rediverse_ft_{step:07d}.safetensors}. Logged: residual of pair (0, 0) before and after training, gradient
norms, and at every save the student / teacher spread ratio on caption 0 (RMS deviation of the rows from their mean over
its 8 noises).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime
import json
import os
import time

import torch

from kandinsky6 import config as C
from kandinsky6 import lora as L
from kandinsky6 import model as M
from kandinsky6.build_targets import check_manifest, entry, provenance
from rediverse import data as D


def dist_setup(device):
    """(rank, world, device): one process per GPU under torchrun (gloo on the CPU, for kandinsky6.check)."""
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world == 1:
        return 0, 1, device
    import torch.distributed as dist
    if M.is_cuda(device):
        device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if M.is_cuda(device) else "gloo", timeout=datetime.timedelta(minutes=45))
    return dist.get_rank(), world, device


def reduce_sum(t, world: int):
    if world > 1:
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
    return t


class Bank:
    """The targets, each read whole by a background thread one pair ahead."""

    def __init__(self, tdir: str):
        self.tdir, self.pool, self.pending = tdir, cf.ThreadPoolExecutor(1), {}

    def _read(self, ci, ni):
        t = M.read_safetensors(os.path.join(self.tdir, entry(ci, ni)))["target"]
        assert tuple(t.shape) == (C.TOKENS, C.MODEL_DIM) and t.dtype == M.DTYPE, (ci, ni, t.shape, t.dtype)
        return t

    def prefetch(self, ci, ni):
        if (ci, ni) not in self.pending:
            self.pending[ci, ni] = self.pool.submit(self._read, ci, ni)

    def target(self, ci, ni):
        f = self.pending.pop((ci, ni), None)
        return f.result() if f is not None else self._read(ci, ni)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", type=int, default=C.ANCHOR_BLOCK)
    ap.add_argument("--tau", type=int, default=C.TAU)
    ap.add_argument("--steps", type=int, default=C.TRAIN_STEPS)
    ap.add_argument("--captions", type=int, default=C.BANK_CAPTIONS)
    ap.add_argument("--noises", type=int, default=C.BANK_NOISES)
    ap.add_argument("--save-every", type=int, default=C.SAVE_EVERY)
    ap.add_argument("--resume-every", type=int, default=C.RESUME_EVERY)
    ap.add_argument("--stop-after", type=int, default=0, help="end this run after so many steps (a rerun continues)")
    ap.add_argument("--tag", default="", help="suffix of the output directory")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    rank, world, dev = dist_setup(a.device)
    log = (lambda s: print(f"[train] {s}", flush=True)) if rank == 0 else (lambda s: None)
    n_pairs = D.SAMPLES_PER_STEP
    assert n_pairs % world == 0 and a.noises % world in (0, a.noises), f"world size {world} does not fit the recipe"
    out, tdir, captions = C.train_dir(a.block, a.tau, a.tag), C.target_dir(a.block, a.tau), D.captions()
    prov = provenance(a.tau, a.block, M.load_ctx("neg")["text"])
    check_manifest(tdir, prov)
    missing = [e for e in ((ci, ni) for ci in range(a.captions) for ni in range(a.noises))
               if not os.path.exists(os.path.join(tdir, entry(*e)))]
    assert not missing, f"{len(missing)} bank entries are missing, e.g. {missing[:3]}: run kandinsky6.build_targets"
    bank = Bank(tdir)

    cfg = M.fastgen_config()
    gpu = M.check_gpu(dev)
    if M.is_cuda(dev):
        M.set_backend(cfg)
    net, _ = M.load_student(dev, cfg, gradient_checkpointing=True)            # on every rank at once: FastGen builds it collectively
    net.requires_grad_(False)
    L.enable_checkpointing(net)
    first = M.StudentFirstStep(net, M.sampler(cfg))
    ctxs = {ci: M.load_ctx("train", ci) for ci in range(a.captions)}
    assert all(ctxs[ci]["text"] == captions[ci] for ci in ctxs)

    def rows(ci, ni, grad):
        return first(ctxs[ci], M.train_video(ci, ni), M.train_audio(ci), [a.block], grad=grad)[a.block][0]

    def residual(ci, ni):
        h, t = rows(ci, ni, False).float(), bank.target(ci, ni).to(dev).float()
        return float(((h - t) ** 2).mean()), float((h - t).norm() / t.norm())

    def spread(fn):
        """|| rows - their mean over the noises of caption 0 ||, the noises split over the ranks."""
        mine = range(a.noises)[rank::world] if a.noises % world == 0 else (range(a.noises) if rank == 0 else [])
        kept, tot = [fn(ni).detach().to("cpu", M.DTYPE) for ni in mine], torch.zeros(C.TOKENS, C.MODEL_DIM, device=dev)
        for r in kept:
            tot += r.to(dev).float()
        mean, sq = reduce_sum(tot, world) / a.noises, torch.zeros(1, dtype=torch.float64, device=dev)
        for r in kept:
            sq += (r.to(dev).float() - mean).double().pow(2).sum()
        return float(reduce_sum(sq, world)) ** 0.5

    lora = L.LoRA(net.transformer, a.block, seed=C.TRAIN_SEED)
    params = lora.params()
    for p in params:
        if world > 1:
            torch.distributed.broadcast(p.data, src=0)
    opt = D.make_optimizer(params)
    lora.enabled = False
    mse0, rel0 = residual(0, 0) if rank == 0 else (0.0, 0.0)
    spread_t = spread(lambda ni: bank.target(0, ni))
    ratio0 = spread(lambda ni: rows(0, ni, False)) / spread_t
    lora.enabled = True
    log(f"world {world} on {gpu}; {len(lora.names)} LoRA modules on blocks 0..{a.block}, {sum(p.numel() for p in params) / 1e6:.1f} M "
        f"parameters; residual (0, 0): MSE {mse0:.6g}, relative L2 {rel0:.4f}; spread ratio {ratio0:.4f}")

    resume, start = os.path.join(out, "resume.pt"), 0
    ident = dict(block=a.block, tau=a.tau, captions=a.captions, noises=a.noises, seed=C.TRAIN_SEED, steps=a.steps)
    if os.path.exists(resume):
        ck = torch.load(resume, map_location="cpu", weights_only=True)
        assert ck["ident"] == ident, f"{resume} belongs to another run: {ck['ident']}"
        lora.load_state(ck["lora"])
        opt.load_state_dict(ck["opt"])
        start = int(ck["step"])
        log(f"resumed at step {start}")
    elif rank == 0:
        D.write_run_meta(os.path.join(out, "config.json"), D.run_meta(C.BACKBONE, dict(
            ident, bank=prov, world=world, batch=1, lora_targets=list(C.LORA_SUFFIXES), lora_dtype="float32",
            student=f"{C.STUDENT_REPO}@{C.STUDENT_REVISION}", residual_mse_before=mse0, residual_rel_before=rel0,
            spread_ratio_before=ratio0, gpu=gpu, code=C.code_hash())))

    def record(**kw):
        if rank == 0:
            with open(os.path.join(out, "train_log.jsonl"), "a") as f:
                f.write(json.dumps(kw) + "\n")

    steps = D.StepSampler(seed=C.TRAIN_SEED, n_caps=a.captions, n_noises=a.noises)
    for _ in range(start):                                                    # replay the deterministic pair order
        steps.step()
    end = min(a.steps, start + a.stop_after) if a.stop_after else a.steps
    for step in range(start + 1, end + 1):
        t0 = time.time()
        mine, tot = D.shard_for_rank(steps.step(), rank, world), torch.zeros(1, dtype=torch.float64, device=dev)
        opt.zero_grad(set_to_none=True)
        for q, (ci, ni) in enumerate(mine):
            if q + 1 < len(mine):
                bank.prefetch(*mine[q + 1])
            loss = torch.nn.functional.mse_loss(rows(ci, ni, True).float(), bank.target(ci, ni).to(dev).float())
            (loss * (world / n_pairs)).backward()             # averaged over the ranks below: the mean over the 32 pairs
            tot += loss.detach().double()
        assert all(p.grad is not None for p in params), "a LoRA tensor got no gradient"
        D.dist_allreduce_grads(params, world)
        gnorm, bad = D.clip_and_step(params, opt)
        loss = float(reduce_sum(tot, world)) / n_pairs
        record(step=step, loss=loss, gnorm=gnorm, nonfinite=bad, seconds=round(time.time() - t0, 1), world=world,
               peak_gib=round(M.peak_gib(dev), 1))
        log(f"step {step}/{a.steps}: loss {loss:.6g}, gradient norm {gnorm:.4g}{f', NONFINITE {bad}' if bad else ''}, "
            f"{time.time() - t0:.0f} s, peak {M.peak_gib(dev):.1f} GiB")
        save = step % a.save_every == 0 or step == a.steps
        if save:
            ratio = spread(lambda ni: rows(0, ni, False)) / spread_t
            log(f"step {step}: spread ratio {ratio:.4f} (before training {ratio0:.4f})")
            record(step=step, spread_ratio=ratio, spread_ratio_before=ratio0)
            if rank == 0:
                lora.save(os.path.join(out, "adapters", f"rediverse_ft_{step:07d}.safetensors"),
                          dict(tau=a.tau, step=step, captions=a.captions, noises=a.noises, code=C.code_hash()))
        if rank == 0 and (save or step % a.resume_every == 0 or step == end):
            M.save_atomic(dict(step=step, ident=ident, lora=lora.state(), opt=opt.state_dict()), resume)
        D.dist_barrier(world)
    if rank == 0 and end == a.steps > start:
        mse1, rel1 = residual(0, 0)
        record(step=end, residual_mse=mse1, residual_rel=rel1)
        log(f"done; residual (0, 0): MSE {mse1:.6g}, relative L2 {rel1:.4f}")
    lora.remove()
    if world > 1:
        D.dist_barrier(world)
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
