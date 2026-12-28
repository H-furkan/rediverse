"""The 8-step PDD student: the released MiniMax-H3 transformer + Alibaba PAI's PDD Acc-LoRA, applied by PAI's own loader
(minimax_h3_pdd.py of the weights repository, imported from the pinned download, not copied).

The loader replaces 362 Linear layers by LoRALinear (rank 64) and both output layers by 32 per-interval heads, and a
forward hook re-arms the heads after every call: forward k uses the step-size weighted mean of heads 4k..4k+3. With 9
scheduler sigmas (8 forwards) the plain h3.model.sample loop is therefore PAI's sampler; `arm_check` asserts before each
forward that the armed block is the one the loop is at.
"""
from __future__ import annotations

import functools
import importlib.util
import os
import sys

import torch

from h3 import config as C
from h3 import model as H
from h3pdd import config as P

FP32 = {"proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out"}     # kept in float32 by the model class


def pdd_file(name: str) -> str:
    """A file of alibaba-pai/MiniMax-H3-Acc-LoRAs at the pinned revision (Hugging Face cache)."""
    from huggingface_hub import hf_hub_download
    return hf_hub_download(P.ACC_REPO, name, revision=P.ACC_REVISION)


@functools.lru_cache(maxsize=None)
def official():
    """PAI's loader module."""
    spec = importlib.util.spec_from_file_location("pai_minimax_h3_pdd", pdd_file(P.ACC_LOADER))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def schedulers():
    from diffusers import MiniMaxH3Scheduler
    snap = H.snapshot("scheduler", "audio_scheduler")
    return (MiniMaxH3Scheduler.from_pretrained(snap, subfolder="scheduler"),
            MiniMaxH3Scheduler.from_pretrained(snap, subfolder="audio_scheduler"))


def load_base(device):
    """The released transformer = the teacher (bf16 blocks; patch projections, time embedder and heads in float32)."""
    from diffusers import MiniMaxH3Transformer3DModel
    # onto a GPU shard by shard: no 62 GiB copy in host memory
    place = {} if str(device) == "cpu" else dict(device_map={"": str(device)})
    m = MiniMaxH3Transformer3DModel.from_pretrained(H.snapshot("transformer"), subfolder="transformer",
                                                    torch_dtype=torch.bfloat16, **place)
    fp32 = {k.split(".")[0] for k, q in m.named_parameters() if q.dtype == torch.float32}
    assert fp32 == FP32, fp32
    assert sum(q.numel() * q.element_size() for q in m.parameters()) == P.BASE_BYTES
    assert m.config.num_layers == C.NUM_LAYERS and m.config.hidden_size == C.HIDDEN
    return m.to(device).eval().requires_grad_(False)


def apply_pdd(model, device, ckpt: str = None, lora_modules: int = P.LORA_MODULES, tensors: int = P.FILE_TENSORS) -> dict:
    """PAI's apply_pdd_lora, then checks that every tensor of the file is in the model and that the two sigma grids agree."""
    from safetensors import safe_open
    O, ckpt = official(), ckpt or pdd_file(P.ACC_FILE)
    sch_v, sch_a = schedulers()
    shifts = dict(video=float(sch_v.shift), audio=float(sch_a.shift))
    assert shifts == P.SHIFTS, shifts
    nfe = O.apply_pdd_lora(model, ckpt, shifts["video"], shifts["audio"])
    model.to(device)                      # the loader creates its tensors on the CPU; device only, no dtype cast
    assert nfe == P.NFE, nfe
    lora = {n: m for n, m in model.named_modules() if isinstance(m, O.LoRALinear)}
    heads = {n: model.get_submodule(n) for n in ("proj_out", "audio_proj_out")}
    assert len(lora) == lora_modules, (len(lora), lora_modules)
    assert all(m.scaling == 1.0 and m.lora_down.shape[0] == P.LORA_RANK for m in lora.values())
    assert all(isinstance(h, O.MiniMaxH3ParallelHead) and h.num_steps == P.N_INTERVALS and h.weight.dtype == torch.float32
               for h in heads.values())
    own = {f"{n}.{s}": getattr(m, s) for n, m in lora.items() for s in ("lora_down", "lora_up")}
    own |= {f"{n}.{s}": getattr(h, s) for n, h in heads.items() for s in ("weight", "bias")}
    with safe_open(ckpt, "pt") as f:
        keys, meta = set(f.keys()), dict(f.metadata() or {})
        assert keys == set(own) and len(keys) == tensors, (len(keys), len(own), sorted(keys ^ set(own))[:4])
        for k in keys:
            v = f.get_tensor(k)
            assert torch.equal(own[k].detach().cpu(), v.to(own[k].dtype)), f"{k}: not the file's values"
            assert float(v.abs().max()) > 0, f"{k}: all zero in the file"
    for k, v in (("pdd_num_steps", P.N_INTERVALS), ("pdd_block_size", P.BLOCK_SIZE), ("lora_rank", P.LORA_RANK),
                 ("lora_alpha", 64)):
        assert k not in meta or float(meta[k]) == v, (k, meta[k])
    grid_err = {}
    for name, sch in (("video", sch_v), ("audio", sch_a)):
        sch.set_timesteps(P.STEPS)
        g = 1.0 - O.pdd_time_grid(shifts[name], P.N_INTERVALS)[::P.BLOCK_SIZE]
        grid_err[name] = float((g - sch.sigmas.double().cpu()).abs().max())
        assert len(sch.timesteps) == P.NFE and grid_err[name] < 1e-6, (name, grid_err[name])
    grid = 1.0 - O.pdd_time_grid(shifts["video"], P.N_INTERVALS)[::P.BLOCK_SIZE]
    return dict(nfe=nfe, lora_modules=len(lora), tensors=len(keys), file_metadata=meta, shifts=shifts,
                sigma_grid_max_err=grid_err, video_sigmas=[round(float(s), 6) for s in grid])


def load_student(device):
    """(released base + PDD, the loader's record): the model of every student arm, the student probe and the FT trainer."""
    model = load_base(device)
    return model, apply_pdd(model, device)


def arm_check(model):
    arm = model._pdd_step_arm

    def hook(k):
        assert arm.index == k, f"PDD heads armed for forward {arm.index}, the sampler is at {k}"
    return hook


def sample(model, x0, ctx, device, step_hook=None):
    """8-forward PDD rollout of x0 [B, 24, 37, 48, 84] with h3.model.sample; returns the final video latent.
    step_hook: the gate of a ReDiverse arm (h3pdd.arms.gate, which includes arm_check)."""
    lat = H.sample(model, x0, ctx, device, P.STEPS, step_hook=step_hook or arm_check(model))
    assert model._pdd_step_arm.index == 0 and torch.isfinite(lat).all()
    return lat


def context(i: int) -> dict:
    """Text context of VBench prompt i (python -m h3.encode_prompts --set vbench)."""
    ctx = H.load_ctx(os.path.join(C.vbench_ctx_dir(), f"v{i:03d}.pt"))
    assert ctx["prompt_idx"] == i, (ctx["prompt_idx"], i)
    return ctx


def train_context(p: int) -> dict:
    """Text context of GenEval prompt p (python -m h3.encode_prompts --set train)."""
    ctx = H.load_ctx(os.path.join(C.train_ctx_dir(), f"p{p:03d}.pt"))
    assert ctx["prompt_idx"] == p, (ctx["prompt_idx"], p)
    return ctx
