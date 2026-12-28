#!/usr/bin/env python
"""ReDiverse-FT on the PDD student: the H3 recipe of h3.train on the student's own first forward.

h_s = block-l video rows of the student's first forward (h3pdd.arms.FirstForward, ReDiverse LoRA on), h_t = the bank entry
of the same latent (teacher forward TAU). Loss per latent 0.5 * MSE(h_s, h_t) / Var(h_t). One step = 4 prompts x 2 latents,
mean over the 8 pairs, in h3.train's order (prompts round-robin, the latent window moves by 2 per pass); 200 steps, LoRA
r = 32, alpha = 32 on blocks 0..l, AdamW 1e-4, weight decay 0.01, gradient clipping at 10. The 8 pairs are split over 1, 2,
4 or 8 GPUs and the gradients averaged by hand, so the recipe does not depend on the GPU count.

  python -m h3pdd.train                                                   # one GPU
  torchrun --standalone --nproc_per_node 4 -m h3pdd.train                 # every process must see all GPUs

Reads the bank of h3pdd.build_targets; writes outputs/minimax-h3-pdd/train/b45_k6/: adapters/rediverse_ft_{step:07d}.safetensors
every 50 steps (step 200 is the released adapter), resume.pt every --resume-every steps (a restarted run continues from
it), train_log.jsonl, config.json. Every start compares the training forward with the unmodified student's own first
forward and stops if they differ.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import time

import torch

from h3 import config as C
from h3 import model as H
from h3pdd import arms as A
from h3pdd import config as P
from h3pdd import model as M
from h3pdd.build_targets import entry_file, provenance
from rediverse import data

PAIRS = C.CAPTIONS_PER_STEP * C.SAMPLES_PER_PROMPT
LOCK_WAIT_S = 300                      # a restarted job may begin before its first run's lock is gone


def dist_setup(device):
    """(rank, world, device); ranks that cannot reach each other fail within 3 minutes."""
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world == 1:
        return 0, 1, device
    import torch.distributed as dist
    cpu = device == "cpu"
    dev = "cpu" if cpu else f"cuda:{int(os.environ['LOCAL_RANK'])}"
    if not cpu:
        torch.cuda.set_device(dev)
    dist.init_process_group("gloo" if cpu else "nccl", timeout=datetime.timedelta(minutes=30))
    t = torch.ones(1, device=dev)
    dist.all_reduce(t, group=dist.new_group(timeout=datetime.timedelta(minutes=3)))
    assert float(t) == world, float(t)
    return dist.get_rank(), world, dev


def total(t, world):
    if world > 1:
        torch.distributed.all_reduce(t)
    return t


def lock(path):
    """The run directory belongs to this process until it ends; a second trainer stops here."""
    f, t = open(path, "a"), time.time()
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except BlockingIOError:
            assert time.time() - t < LOCK_WAIT_S, f"{path}: another job is training in this directory"
            time.sleep(5)


def same_everywhere(world, step, params, opt, dev):
    """Every rank is at the same step with the same adapter and optimizer moments."""
    if world == 1:
        return
    zero = torch.zeros((), dtype=torch.float64, device=dev)
    ms = [opt.state[q][k] for q in params for k in ("exp_avg", "exp_avg_sq") if q in opt.state]
    v = torch.stack([zero + step,
                     sum((q.detach().double().sum() for q in params), zero),
                     sum((q.detach().double().pow(2).sum() for q in params), zero),
                     sum((m.double().sum() for m in ms), zero)])
    lo, hi = v.clone(), v.clone()
    torch.distributed.all_reduce(lo, op=torch.distributed.ReduceOp.MIN)
    torch.distributed.all_reduce(hi, op=torch.distributed.ReduceOp.MAX)
    assert torch.equal(lo, hi), f"ranks differ (step, adapter, norm, moments): {lo.tolist()} .. {hi.tolist()}"


def step_pairs(it: int, ids: list, n_lat: int) -> list:
    """The 8 (prompt, latent) pairs of step it (1-based), in the order of h3.train."""
    out = []
    for n in range((it - 1) * C.CAPTIONS_PER_STEP, it * C.CAPTIONS_PER_STEP):
        rot = n // len(ids) * C.SAMPLES_PER_PROMPT
        out += [(ids[n % len(ids)], (rot + j) % n_lat) for j in range(C.SAMPLES_PER_PROMPT)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", type=int, default=P.ANCHOR_BLOCK)
    ap.add_argument("--steps", type=int, default=C.MAX_ITER - 1)
    ap.add_argument("--save-every", type=int, default=C.SAVE_EVERY)
    ap.add_argument("--resume-every", type=int, default=5)
    ap.add_argument("--stop-after", type=int, default=0, help="end this run after n steps (it can be resumed)")
    ap.add_argument("--tag", default="", help="suffix of the output directory")
    ap.add_argument("--prompt-ids", default="", help="smoke tests: the bank's prompt subset")
    ap.add_argument("--n-latents", type=int, default=C.FT_LATENTS_PER_PROMPT)
    ap.add_argument("--max-pairs", type=int, default=PAIRS, help="smoke tests: use only the first n pairs of a step")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    rank, world, dev = dist_setup(a.device)
    cuda = dev != "cpu"
    log = (lambda s: print(f"[train] {s}", flush=True)) if rank == 0 else (lambda s: None)
    assert a.max_pairs % world == 0, f"{a.max_pairs} pairs over {world} ranks"
    out, ids = P.train_dir(a.block, a.tag), sorted(data.parse_ids(a.prompt_ids) if a.prompt_ids else C.ft_prompt_ids())
    os.makedirs(os.path.join(out, "adapters"), exist_ok=True)
    held = lock(os.path.join(out, ".lock")) if rank == 0 else None
    ctxs = {p: M.train_context(p) for p in ids}

    # ---- the bank: complete, built for this block / tau / base; its latents are the seeds' own
    with open(os.path.join(P.target_dir(a.block), "manifest.json")) as f:
        man = json.load(f)
    want = json.loads(json.dumps(dict(provenance(a.block, ctxs[ids[0]]), prompts=ids, n_latents=a.n_latents)))
    want.pop("code")
    assert {k: v for k, v in dict(man, prompts=sorted(man["prompts"])).items() if k != "code"} == want, (man, want)
    miss = [(p, i) for p in ids for i in range(a.n_latents) if not os.path.exists(entry_file(a.block, p, i))]
    assert not miss, f"{len(miss)} bank entries missing, e.g. {miss[:3]}"

    def entry(p, i, **how):
        e = torch.load(entry_file(a.block, p, i), map_location="cpu", **how)
        assert (e["prompt_idx"], e["seed"]) == (p, i), (p, i)
        assert all(e[k] == man[k] for k in ("block", "k", "base", "code", "sigma_out")), (p, i)
        assert e["target"].shape == (H.NUM_VIDEO_ROWS, C.HIDDEN) and e["target"].dtype == H.DTYPE, (p, i, e["target"].shape)
        return e
    for p, i in [(p, i) for p in ids for i in range(a.n_latents)][rank::world]:
        entry(p, i, mmap=True)                                       # all headers now, not when a step first needs one

    def target(p, i):
        e = entry(p, i)
        assert torch.equal(e["latent"], H.train_latent(p, i)), (p, i)
        return e["target"].to(dev)

    # ---- the student, cut down to its first forward; checked against the unmodified sampler path
    t0 = time.time()
    model, info = M.load_student(dev)
    fs = A.FirstForward(model, a.block, dev)
    c0, x0 = ctxs[ids[0]], H.train_latent(ids[0], 0)[None]
    ref = A.sampler_rows(model, x0, c0, a.block, dev)
    strip = fs.strip(c0)
    lora = A.LoRA(model, a.block, dev, seed=C.TRAIN_SEED)
    parity = float((fs(x0, c0).float() - ref.float()).norm() / ref.float().norm())
    del ref
    assert parity < 1e-4, f"training forward differs from the sampler's: rel {parity}"
    log(f"world {world}, student ready in {time.time() - t0:.0f} s, {strip}; first forward vs the unmodified student: rel {parity:.2e}")
    params = lora.params()
    if world > 1:
        for q in params:
            torch.distributed.broadcast(q.data, src=0)
    opt = data.make_optimizer(params)

    def spread(rows) -> float:
        """sqrt(sum_i |h_i - mean|^2) over the first prompt's latents 0..7, split over the ranks."""
        n = min(8, a.n_latents)
        hs = [rows(i).detach().float() for i in range(n)[rank::world]]
        mean = total(sum(hs) if hs else torch.zeros(H.NUM_VIDEO_ROWS, C.HIDDEN, device=dev), world) / n
        sq = sum(((h - mean).double().pow(2).sum() for h in hs), torch.zeros((), dtype=torch.float64, device=dev))
        return float(total(sq, world)) ** 0.5

    def student_spread() -> float:
        return spread(lambda i: fs(H.train_latent(ids[0], i)[None], c0)[0])
    sp_t = spread(lambda i: target(ids[0], i))

    # ---- resume
    ident = dict(block=a.block, tau=P.TAU, prompts=ids, n_latents=a.n_latents, steps=a.steps, max_pairs=a.max_pairs,
                 seed=C.TRAIN_SEED, bank_code=man["code"], code=P.code_hash())
    resume, start = os.path.join(out, "resume.pt"), 0
    if os.path.exists(resume):
        ck = torch.load(resume, map_location="cpu")
        assert ck["ident"] == ident, {k: (ck["ident"].get(k), v) for k, v in ident.items() if ck["ident"].get(k) != v}
        lora.load_state(ck["lora"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
        log(f"resumed after step {start} (saved at world {ck['world']})")
        del ck
    else:
        sp0 = student_spread()
        log(f"spread over 8 latents, student / target: {sp0 / sp_t:.3f} before training")
        if rank == 0:
            data.write_run_meta(os.path.join(out, "config.json"), dict(
                ident, world=world, pdd=info, strip=strip, parity=parity, bank=man, spread_ratio_before=sp0 / sp_t,
                recipe=dict(loss="0.5 * MSE / Var(target) per latent, mean over the step's pairs", rank=lora.rank,
                            alpha=lora.alpha, modules=len(lora.names), lr=data.LR, weight_decay=data.WEIGHT_DECAY,
                            betas=data.BETAS, eps=data.EPS, grad_clip=data.GRAD_CLIP)))
    same_everywhere(world, start, params, opt, dev)
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    # ---- training
    end, t_run = min(a.steps, start + a.stop_after) if a.stop_after else a.steps, time.time()
    for it in range(start + 1, end + 1):
        t1 = time.time()
        opt.zero_grad(set_to_none=True)
        acc = torch.zeros(5, dtype=torch.float64, device=dev)
        for p, i in step_pairs(it, ids, a.n_latents)[:a.max_pairs][rank::world]:
            t = target(p, i).float()
            h = fs(H.train_latent(p, i)[None], ctxs[p], grad=True)[0].float()
            assert h.shape == t.shape == (H.NUM_VIDEO_ROWS, C.HIDDEN), (h.shape, t.shape)
            raw = torch.nn.functional.mse_loss(h, t)
            reg = raw / t.var().clamp_min(1e-6)
            (C.REG_LOSS_WEIGHT * reg * world / a.max_pairs).backward()                 # averaged over the ranks below
            acc += torch.stack([reg, raw, raw.sqrt() / t.std(), h.std(), t.std()]).detach().double()
            del t, h, raw, reg
        if it == start + 1:
            assert all(q.grad is not None for q in params), "a LoRA tensor has no gradient"
        data.dist_allreduce_grads(params, world)
        gnorm, bad = data.clip_and_step(params, opt)
        m = dict(zip(("reg_loss", "raw_mse", "rel", "h_std_student", "h_std_teacher"), (total(acc, world) / a.max_pairs).tolist()))
        m.update(it=it, grad_norm=gnorm, nonfinite=bad, s=round(time.time() - t1, 1),
                 peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1) if cuda else 0)
        saving = it % a.save_every == 0 or it == a.steps
        if saving:
            same_everywhere(world, it, params, opt, dev)
            m["spread_ratio"] = student_spread() / sp_t
        if rank == 0:
            with open(os.path.join(out, "train_log.jsonl"), "a") as f:
                f.write(json.dumps(m) + "\n")
            if saving:
                lora.save(os.path.join(out, "adapters", f"rediverse_ft_{it:07d}.safetensors"),
                          dict(step=it, code=ident["code"], bank_code=man["code"]))
            if saving or it % a.resume_every == 0 or it == end:
                tmp = f"{resume}.{os.uname().nodename}.{os.getpid()}"
                torch.save(dict(step=it, ident=ident, world=world, lora=lora.state(), opt=opt.state_dict()), tmp)
                os.replace(tmp, resume)
        log(f"{it}/{a.steps} loss {m['reg_loss']:.4f} rel {m['rel']:.4f} |g| {gnorm:.3f} {m['s']:.0f} s peak {m['peak_gib']} GiB "
            f"eta {(end - it) * (time.time() - t_run) / (it - start) / 3600:.2f} h"
            + (f" NONFINITE {bad}" if bad else "") + (f" spread {m['spread_ratio']:.3f}" if saving else ""))
        data.dist_barrier(world)
    log(f"done: step {end} of {a.steps} -> {out}")
    if world > 1:
        torch.distributed.destroy_process_group()
    if held:
        held.close()


if __name__ == "__main__":
    main()
