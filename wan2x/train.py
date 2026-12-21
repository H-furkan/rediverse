#!/usr/bin/env python
"""ReDiverse-FT training for a wan2x student (checklist step 10; adapted from wan/train.py).

    loss = MSE(h_student, h_teacher)   at block l (C.L_CHOSEN), over all video tokens

h_student: the student's block-l output at its FIRST step, on its own contract input (rcm students: (eps in float64)
* t0 in bf16 at the bf16-rounded net timestep, e.g. DMAD-1.3B 0.99688 eps at t = 996), with a rank-32 / alpha-32
LoRA on attn1/attn2 to_q/to_k/to_v/to_out.0 and ffn.net.0.proj/ffn.net.2 of blocks 0..l (LoRA in float32 on the
bf16 student). The forward is truncated after block l and checkpointed per block. h_teacher: the bank entry of the
same (caption, noise) pair (wan2x.bank). Recipe from rediverse/data.py: 200 steps of 4 captions x 8 noises
(StepSampler(seed 0)), AdamW 1e-4, weight decay 0.01, clipping 10, plain MSE. Adapter active at step 1 only.

Data parallel under torchrun as wan/train.py: identical sampler on every rank, pairs [rank::world], chunk loss
weighted n * world / 32, LoRA gradients all-reduced (mean), LoRA init broadcast from rank 0. Logs the step-1 gradient
norm and the student / teacher spread ratio (across-noise std of the block-l output within each chunk).

  torchrun --standalone --nproc_per_node 2 -m wan2x.train --student dmad-1.3b
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time


def _pin_local_gpu():
    if "LOCAL_RANK" in os.environ:
        pool = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",") if g]
        lr = int(os.environ["LOCAL_RANK"])
        assert lr < len(pool), f"LOCAL_RANK {lr} but only {len(pool)} GPUs in CUDA_VISIBLE_DEVICES"
        os.environ["CUDA_VISIBLE_DEVICES"] = pool[lr]


_pin_local_gpu()

import torch                                        # noqa: E402
import torch.nn.functional as F                     # noqa: E402

from rediverse import data, seeds                   # noqa: E402
from wan2x import bank as B                         # noqa: E402
from wan2x import config as C                       # noqa: E402
from wan2x import model as M                        # noqa: E402
from wan import model as WM                         # noqa: E402


class Student:
    def __init__(self, st: dict, device: str, verbose: bool = True):
        self.st, self.fam = st, C.family(st["family"])
        self.block = C.L_CHOSEN[st["name"]]
        self.n_run = self.block + 1
        self.device = torch.device(device)
        self.verbose = verbose
        self.model = M.load_student(st, self.device)
        self._h, self._capture = {}, False

        def hook(_m, _i, o):
            if self._capture:
                self._h["h"] = o
        self.model.blocks[self.block].register_forward_hook(hook)
        self.lora_params = []
        self._graph_checked = False
        self.t_net = M.student_schedule(st)[0]["t_net"]

    def say(self, msg):
        if self.verbose:
            print(f"[wan2x-train] {msg}", flush=True)

    def activation(self, eps, emb, checkpoint=True):
        """First-step student forward on its contract input from unit noise eps [B, ...] (fp32), truncated after l."""
        x, t_net = M.student_first_input(self.st, eps.to(self.device))
        self._h.clear()
        self._capture = True
        try:
            t = torch.full((x.shape[0],), t_net, dtype=torch.float32, device=self.device)
            WM.forward_to_block(self.model, x, t, emb.expand(x.shape[0], -1, -1), self.n_run, checkpoint=checkpoint)
        finally:
            self._capture = False
        return self._h.pop("h")

    def verify_truncation(self, emb):
        x = torch.randn(1, *self.fam["latent_shape"], device=self.device).to(M.DTYPE)
        t = torch.full((1,), self.t_net, dtype=torch.float32, device=self.device)
        d = WM.assert_truncation_matches(self.model, x, t, emb, self.n_run)
        self.say(f"truncated forward == model.forward at blocks[{self.block}] (max|diff| = {d:.3e})")

    def residual(self, emb, eps, target):
        with torch.no_grad():
            h_s = self.activation(eps, emb, checkpoint=False).float()
            h_t = target.to(self.device).float()
            mse = F.mse_loss(h_s, h_t).item()
            rel = ((h_s - h_t).norm() / h_t.norm()).item()
        assert mse > 0.0, "student and teacher activations are identical before training"
        assert tuple(h_s.shape) == (1, self.fam["tokens"], self.fam["dim"]), tuple(h_s.shape)
        self.say(f"pre-LoRA residual at blocks[{self.block}]: MSE={mse!r} rel-L2={rel!r} "
                 f"rms teacher={h_t.pow(2).mean().sqrt().item():.4g} student={h_s.pow(2).mean().sqrt().item():.4g}")
        return dict(mse=mse, rel_l2=rel)

    def attach_lora(self):
        from peft import LoraConfig
        targets = C.lora_targets(self.block)
        mods = dict(self.model.named_modules())
        for name in targets:
            assert isinstance(mods.get(name), torch.nn.Linear), f"LoRA target {name} is not an nn.Linear"
        self.model.requires_grad_(False)
        self.model.add_adapter(LoraConfig(r=data.LORA_RANK, lora_alpha=data.LORA_ALPHA, target_modules=targets))
        for n, p in self.model.named_parameters():
            if "lora_" in n:
                p.data = p.data.float()
        self.model.enable_adapters()
        for n, p in self.model.named_parameters():      # enable_adapters resets requires_grad
            p.requires_grad_("lora_" in n)
        self.lora_params = [p for n, p in self.model.named_parameters() if "lora_" in n]
        self.say(f"LoRA r={data.LORA_RANK} alpha={data.LORA_ALPHA} on blocks 0..{self.block}: {len(targets)} modules, "
                 f"{sum(p.numel() for p in self.lora_params) / 1e6:.1f}M params, {self.lora_params[0].dtype}")
        return targets

    def lora_state_dict(self):
        return {n: p.detach().float().cpu() for n, p in self.model.named_parameters() if "lora_" in n}

    def loss(self, emb, eps, target):
        h_s = self.activation(eps, emb)
        if not self._graph_checked:
            assert h_s.requires_grad and h_s.grad_fn is not None, "the block-l capture is detached"
            self._graph_checked = True
        h_t = target.to(self.device, non_blocking=True)
        loss = F.mse_loss(h_s.float(), h_t.float())
        spread = None
        if h_s.shape[0] > 1:
            with torch.no_grad():
                ss = (h_s.float() - h_s.float().mean(0, keepdim=True)).pow(2).mean().sqrt()
                tt = (h_t.float() - h_t.float().mean(0, keepdim=True)).pow(2).mean().sqrt()
                spread = (ss / tt).item()
        return data.REG_LOSS_WEIGHT * loss, loss.item(), spread


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--student", required=True, choices=sorted(C.L_CHOSEN))
    ap.add_argument("--steps", type=int, default=data.STEPS)
    ap.add_argument("--chunk", type=int, default=C.CHUNK)
    ap.add_argument("--ram-gib", type=float, default=None, help="per-rank bank cache (default 600 / world)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    st = C.student(a.student)
    fam = C.family(st["family"])
    out = C.train_dir(a.student)
    adapters = os.path.join(out, "adapters")
    rank, world = data.dist_init()
    if world > 1:
        torch.cuda.set_device(0)
    assert data.SAMPLES_PER_STEP % world == 0, f"world size {world} must divide {data.SAMPLES_PER_STEP}"
    is_main = rank == 0
    resume = os.path.join(out, "resume.pt")
    if os.path.isdir(adapters) and os.listdir(adapters) and not a.overwrite and not os.path.exists(resume):
        sys.exit(f"{adapters} already holds {sorted(os.listdir(adapters))} and there is no resume.pt; pass --overwrite")
    os.makedirs(adapters, exist_ok=True)
    torch.manual_seed(C.TRAIN_SEED)
    random.seed(C.TRAIN_SEED)

    cache = B.Cache(C.bank_dir(a.student), st, a.ram_gib if a.ram_gib is not None else 600.0 / world)
    man = cache.man
    tau = M.tau(st)
    assert man["k"] == tau["k"] and man["block"] == C.L_CHOSEN[a.student], (man["k"], tau, man["block"])
    n_caps, n_noises = C.bank_size(a.student)
    assert (man["n_captions"], man["noises_per_caption"]) == (n_caps, n_noises), (man["n_captions"], man["noises_per_caption"])
    plan = list(data.StepSampler(C.TRAIN_SEED, n_caps=n_caps, n_noises=n_noises).steps(a.steps))
    need = sorted({(ci, ni) for s_ in plan for ci, ni in data.flatten(s_)})
    absent = cache.missing(need)
    assert not absent, f"the bank lacks {len(absent)} of the {len(need)} pairs, e.g. {absent[:3]}"
    if is_main:
        print(f"bank {cache.bdir}: forward k={man['k']} (sigma {man['sigma_in']:.5f} -> {man['sigma_out']:.5f}), "
              f"block {man['block']}, CFG {man['guidance']}; {a.steps} steps x {data.SAMPLES_PER_STEP} pairs over "
              f"{len(need)} pairs, world {world}, chunk {a.chunk}", flush=True)

    student = Student(st, "cuda:0", verbose=is_main)
    caps = data.captions()
    ctxs = {}

    def ctx(ci):
        if ci not in ctxs:
            ctxs[ci] = M.load_ctx(C.train_ctx_path(fam["name"], ci), caps[ci]).to("cuda:0", M.DTYPE)
        return ctxs[ci]

    student.verify_truncation(ctx(0))
    lat0, tgt0 = cache.batch(0, [0])
    assert torch.equal(lat0[0], seeds.train_noise(0, 0, (1, *fam["latent_shape"]))[0]), "bank latent != seed rule"
    residual = student.residual(ctx(0), lat0, tgt0)
    targets = student.attach_lora()
    if world > 1:
        import torch.distributed as dist
        for p_ in student.lora_params:
            dist.broadcast(p_.data, src=0)
    opt = data.make_optimizer(student.lora_params)
    # resume (scav_high jobs can be preempted): LoRA, AdamW state and step from resume.pt (identical on every rank);
    # the sampler plan is deterministic, so skipping the first `start` steps of `plan` restores its position
    start = 0
    if os.path.exists(resume):
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        own = dict(student.model.named_parameters())
        assert set(ck["lora"]) == {n for n in own if "lora_" in n}, "resume.pt LoRA keys differ from the model's"
        with torch.no_grad():
            for n, v in ck["lora"].items():
                own[n].data.copy_(v.to(own[n].device, own[n].dtype))
        opt.load_state_dict(ck["opt"])
        start = int(ck["step"])
        student.say(f"resumed at step {start} from {resume}")
    meta = data.run_meta("wan2x", dict(
        student=st["name"], student_repo=st["repo"], student_rev=st["rev"], student_file=st.get("file"),
        family=fam["name"], teacher=fam["teacher_repo"], teacher_rev=fam["teacher_rev"], gate="step1_only",
        site=f"blocks.{student.block}", bank_manifest=man, tau=tau, train_input="student first-step contract input",
        t_net=student.t_net, lora_rank=data.LORA_RANK, lora_alpha=data.LORA_ALPHA, lora_blocks=f"0..{student.block}",
        lora_module_list=targets, world_size=world, chunk=a.chunk, steps=a.steps, seed=C.TRAIN_SEED,
        residual_pre_lora=residual, code_hash=M.code_hash(), resumed_from_step=start))
    if is_main:
        data.write_run_meta(os.path.join(out, "config.json"), meta)

    def save(step):
        if is_main:
            # adapter first, then resume.pt: a preemption between the two re-runs this step instead of skipping it
            p = os.path.join(adapters, f"rediverse_ft_{step:07d}.pth")
            torch.save(dict(lora=student.lora_state_dict(), step=step, meta=data.portable(meta)), p + ".tmp")
            os.replace(p + ".tmp", p)
            torch.save(dict(step=step, lora=student.lora_state_dict(), opt=opt.state_dict()), resume + ".tmp")
            os.replace(resume + ".tmp", resume)
            print(f"[save] {p} + resume.pt", flush=True)

    t_start = time.time()
    for step, step_batches in enumerate(plan, 1):
        if step <= start:
            continue
        opt.zero_grad(set_to_none=True)
        acc, n_mine, spreads, t0 = 0.0, 0, [], time.time()
        for ci, nis in data.group_by_caption(data.shard_for_rank(step_batches, rank, world)):
            for j in range(0, len(nis), a.chunk):
                idxs = nis[j:j + a.chunk]
                lats, tgts = cache.batch(ci, idxs)
                loss, reg, spread = student.loss(ctx(ci), lats, tgts)
                (loss * (len(idxs) * world / data.SAMPLES_PER_STEP)).backward()
                acc += reg * len(idxs)
                n_mine += len(idxs)
                if spread is not None:
                    spreads.append(spread)
        assert n_mine == data.SAMPLES_PER_STEP // world, (n_mine, world)
        data.dist_allreduce_grads(student.lora_params, world)
        gnorm, n_bad = data.clip_and_step(student.lora_params, opt)
        if step == 1 or step % C.LOG_EVERY == 0 or step == a.steps:
            reg = data.dist_allreduce_scalar(acc / n_mine, world)
            sp = data.dist_allreduce_scalar(sum(spreads) / max(len(spreads), 1), world)
            if is_main:
                dt = time.time() - t0
                print(f"iter {step:4d}/{a.steps}  reg_loss {reg:.6g}  |g| {gnorm:.4g}{'  NONFINITE ' + str(n_bad) if n_bad else ''}"
                      f"  spread s/t {sp:.3f}  {dt:.1f}s/step  peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB"
                      f"  eta {(a.steps - step) * dt / 60:.0f}m  bank {cache.hits}h/{cache.misses}m", flush=True)
        if step % C.SAVE_EVERY == 0 or step == a.steps:
            save(step)
    data.dist_barrier(world)
    if world > 1:
        import torch.distributed as dist
        dist.destroy_process_group()
    if is_main:
        print(f"done in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
