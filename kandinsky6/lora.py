"""ReDiverse on the student's first step: the ReDiverse-FT adapter and the ReDiverse-TF offset.

Adapter. LoRA r = 32, alpha = 32 on the video stream of fused blocks 0..l (config.LORA_SUFFIXES), applied through forward
hooks: y + (alpha / r) * strength * B(A(x)), with A and B in float32 and autocast off; the base weights stay untouched. The
file is never merged into the bf16 weights, which would round away a large part of a small delta.

`first_step` limits both parts to the network's first call, i.e. to the first of the student's 8 steps; from step 2 on the
student runs unchanged.

Memory. At 50,220 tokens the float32 copies that autograd keeps per adapted linear do not fit on a 96 GB card, so the delta
is a small autograd function that works on row chunks and saves x in bf16 (`_LoRADelta`), and in training the checkpointed
block inputs wait in pinned host memory (`OffloadCheckpoint`). Neither changes the result.
"""
from __future__ import annotations

import contextlib
import math
import os

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from kandinsky6 import config as C
from rediverse.hub import load_lora_safetensors, save_lora_safetensors

LORA_CHUNK = 8192     # rows per chunk of the float32 LoRA arithmetic, in training and in sampling
OFFLOAD_MIN = 1 << 24 # block inputs of at least this many values wait in host memory (skips the small text blocks)


class _LoRADelta(torch.autograd.Function):
    """s * (x A^T) B^T in float32 with autocast off. Saves x itself (bf16) and u = x A^T. With more than `chunk` rows everything
    runs over row chunks and the result is stored in x's dtype, so that no full-size float32 tensor exists in the forward or
    the backward pass."""

    @staticmethod
    def forward(ctx, x, A, B, s, chunk=None):
        n = x.numel() // x.shape[-1]
        ctx.chunk = chunk if chunk and n > chunk else None
        with torch.autocast(device_type=x.device.type, enabled=False):
            if ctx.chunk is None:
                u = F.linear(x.float(), A)
                d = F.linear(u, B) * s
            else:
                xf = x.reshape(n, x.shape[-1])
                uf = torch.empty(n, A.shape[0], dtype=torch.float32, device=x.device)
                df = torch.empty(n, B.shape[0], dtype=x.dtype, device=x.device)
                for i in range(0, n, ctx.chunk):
                    uf[i:i + ctx.chunk] = F.linear(xf[i:i + ctx.chunk].float(), A)
                    df[i:i + ctx.chunk] = F.linear(uf[i:i + ctx.chunk], B).mul_(s)
                u, d = uf.view(*x.shape[:-1], -1), df.view(*x.shape[:-1], -1)
        ctx.save_for_backward(x, A, B, u)
        ctx.s = s
        return d

    @staticmethod
    def backward(ctx, g):
        x, A, B, u = ctx.saved_tensors
        gx = gA = gB = None
        with torch.autocast(device_type=g.device.type, enabled=False):
            if ctx.chunk is None:
                g = g.float() * ctx.s
                if ctx.needs_input_grad[2]:
                    gB = g.reshape(-1, g.shape[-1]).t() @ u.reshape(-1, u.shape[-1])
                gu = F.linear(g, B.t())
                if ctx.needs_input_grad[1]:
                    gA = gu.reshape(-1, gu.shape[-1]).t() @ x.float().reshape(-1, x.shape[-1])
                if ctx.needs_input_grad[0]:
                    gx = F.linear(gu, A.t()).to(x.dtype)
            else:
                n, c = x.numel() // x.shape[-1], ctx.chunk
                xf, uf, gf = x.reshape(n, -1), u.reshape(n, -1), g.reshape(n, -1)
                gB = torch.zeros_like(B) if ctx.needs_input_grad[2] else None
                gA = torch.zeros_like(A) if ctx.needs_input_grad[1] else None
                gxf = torch.empty_like(xf) if ctx.needs_input_grad[0] else None
                for i in range(0, n, c):
                    gi = gf[i:i + c].float() * ctx.s
                    if gB is not None:
                        gB += gi.t() @ uf[i:i + c]
                    gui = F.linear(gi, B.t())
                    del gi
                    if gA is not None:
                        gA += gui.t() @ xf[i:i + c].float()
                    if gxf is not None:
                        gxf[i:i + c] = F.linear(gui, A.t())
                gx = gxf.view(x.shape) if gxf is not None else None
        return gx, gA, gB, None, None


class OffloadCheckpoint:
    """torch.utils.checkpoint (non-reentrant) per block, with the one large tensor that it stores per block, the block's video
    input [1, 50220, 4096], kept in pinned host memory until the recompute (0.38 GiB of GPU memory less per block)."""

    def __init__(self):
        self.min_numel, self.cur, self.packed, self.unpacked = OFFLOAD_MIN, None, 0, 0

    def _pack(self, t):
        if self.cur is None or t.numel() < self.min_numel or (t.data_ptr(), t.shape) != self.cur:
            return t                    # rope, text and time tensors are shared by all blocks and stay on the GPU
        h = torch.empty(t.shape, dtype=t.dtype, pin_memory=t.is_cuda)
        h.copy_(t)
        self.packed += 1
        return t.device, h

    def _unpack(self, p):
        if torch.is_tensor(p):
            return p
        self.unpacked += 1
        return p[1].to(p[0], copy=True)

    def __call__(self, module, *args):
        self.cur = (args[0].data_ptr(), args[0].shape)
        with torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack):
            return torch.utils.checkpoint.checkpoint(module.__call__, *args, use_reentrant=False)


def enable_checkpointing(net) -> OffloadCheckpoint:
    """Per-block checkpointing of the training forward (the network must be loaded with gradient_checkpointing=True)."""
    fn = OffloadCheckpoint()
    net.transformer.enable_gradient_checkpointing(fn)
    assert net.transformer.gradient_checkpointing
    return fn


def lora_targets(block: int) -> list[str]:
    return [f"visual_transformer_blocks.{b}.{s}" for b in range(block + 1) for s in C.LORA_SUFFIXES]


class LoRA(torch.nn.Module):
    """The adapter on `transformer`, on as long as `enabled` is True; `strength` scales lora_B."""

    def __init__(self, transformer, block: int, rank: int = C.LORA_RANK, alpha: int = C.LORA_ALPHA, seed: int | None = None):
        super().__init__()
        self.block, self.rank, self.alpha, self.names = block, rank, alpha, lora_targets(block)
        mods = dict(transformer.named_modules())
        missing = [n for n in self.names if not isinstance(mods.get(n), torch.nn.Linear)]
        assert not missing, f"LoRA targets not found or not linear: {missing[:4]}"
        dev = next(transformer.parameters()).device
        g = torch.Generator("cpu").manual_seed(seed) if seed is not None else None
        A, B = [], []
        for n in self.names:
            a = torch.empty(rank, mods[n].in_features)
            torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
            A.append(torch.nn.Parameter(a.to(dev)))
            B.append(torch.nn.Parameter(torch.zeros(mods[n].out_features, rank, device=dev)))
        self.A, self.B = torch.nn.ParameterList(A), torch.nn.ParameterList(B)
        self.scale, self.strength, self.enabled, self.chunk = alpha / rank, 1.0, True, LORA_CHUNK
        self.handles = [mods[n].register_forward_hook(self._hook(i)) for i, n in enumerate(self.names)]

    def _hook(self, i):
        def hook(mod, args, out):
            if not self.enabled:
                return None
            d = _LoRADelta.apply(args[0], self.A[i], self.B[i], self.scale * self.strength, self.chunk)
            return out + d.to(out.dtype)
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def params(self) -> list:
        return list(self.A) + list(self.B)

    def state(self) -> dict:
        """The adapter file's tensors, on the CPU: <module>.lora_A.weight [r, in] and .lora_B.weight [out, r]."""
        return {f"{n}.lora_{x}.weight": p.detach().float().cpu().contiguous()
                for n, a, b in zip(self.names, self.A, self.B) for x, p in (("A", a), ("B", b))}

    def load_state(self, sd: dict):
        want = {f"{n}.lora_{x}.weight" for n in self.names for x in "AB"}
        assert set(sd) == want, f"adapter keys differ: {sorted(set(sd) ^ want)[:4]}"
        with torch.no_grad():
            for n, a, b in zip(self.names, self.A, self.B):
                a.copy_(sd[f"{n}.lora_A.weight"])
                b.copy_(sd[f"{n}.lora_B.weight"])

    def save(self, path: str, meta: dict):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        save_lora_safetensors(tmp, self.state(), dict(meta, rank=self.rank, alpha=self.alpha, block=self.block,
                                                      backbone=C.BACKBONE, n_modules=len(self.names), adapter_dtype="float32"))
        os.replace(tmp, path)


def load_adapter(transformer, path: str, block: int = C.ANCHOR_BLOCK, tau: int = C.TAU, strength: float = 1.0) -> LoRA:
    """The adapter file `path` on `transformer`, switched off (first_step switches it on for the first call)."""
    sd, meta = load_lora_safetensors(path)
    want = dict(backbone=C.BACKBONE, block=str(block), tau=str(tau), rank=str(C.LORA_RANK), alpha=str(C.LORA_ALPHA))
    bad = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
    assert not bad, f"{path}: {bad}"
    assert any(float(v.abs().sum()) > 0 for k, v in sd.items() if "lora_B" in k), f"{path}: every lora_B is zero"
    lo = LoRA(transformer, block)
    lo.load_state(sd)
    for p in lo.params():
        p.requires_grad_(False)
    lo.strength, lo.enabled = float(strength), False
    return lo


def tf_offset(U, s, alphas):
    """sum_k alpha_k s_k u_k in U's bf16, flattened: what ReDiverse-TF adds to the rows of block l."""
    from rediverse.directions import tf_offset as offset
    k = U.shape[0]
    return offset(alphas[:k].to(U.device), s[:k].to(U.device), U)


@contextlib.contextmanager
def first_step(transformer, lora: LoRA | None = None, offset=None, block: int = C.ANCHOR_BLOCK):
    """ReDiverse for one sampler run: in the first call of `transformer` the adapter `lora` is on and `offset` is added to the
    video rows of `block`; the later calls are the plain student. Yields the counters {calls, adapter_on, edits}."""
    n = dict(calls=0, adapter_on=0, edits=0)

    def pre(module, args):
        n["calls"] += 1
        if lora is not None:
            lora.enabled = n["calls"] == 1
            n["adapter_on"] += lora.enabled

    def edit(module, args, out):
        if n["calls"] != 1:
            return None
        n["edits"] += 1
        return (out[0] + offset.view(out[0].shape[1:]).to(out[0].device, out[0].dtype),) + tuple(out[1:])

    handles = [transformer.register_forward_pre_hook(pre)]
    if offset is not None:
        handles.append(transformer.visual_transformer_blocks[block].register_forward_hook(edit))
    try:
        yield n
    finally:
        for h in handles:
            h.remove()
        if lora is not None:
            lora.enabled = False
