"""ReDiverse on the PDD student: what the probe, the target bank, the FT trainer and the renders share.

FirstForward  the student's first sampler forward (sigma 1 for video and audio) up to block l as a differentiable
              function. That forward has the same distinct timesteps for every prompt and noise, so each block's AdaLN
              output is a constant table: strip() computes it once with the real modules (PDD LoRA included), then drops
              the AdaLN projections (about 24 GiB of the 64), the blocks after l and the output layers. The rest is the
              model's own block loop.
LoRA          ReDiverse-FT: y + scale * B(A x) on the attention and feed-forward projections of blocks 0..l, float32,
              through forward hooks on PAI's LoRALinear modules; nothing is merged or replaced.
TF            ReDiverse-TF: an offset on block l's video rows.
gate          step_hook of h3.model.sample: FT and TF act in forward 0 only.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from h3 import config as C
from h3 import model as H
from h3pdd import config as P
from h3pdd import model as M
from rediverse import seeds
from rediverse.directions import tf_offset
from rediverse.hub import load_lora_safetensors, save_lora_safetensors

CHUNK = 8192            # rows per chunk of the float32 LoRA arithmetic, in training and in sampling


class _Stop(Exception):
    pass


def check_tau(ctx, device="cpu") -> dict:
    """TAU is the teacher forward whose landing sigma is nearest the student's first landing (from the real schedulers)."""
    t, s = H.Schedule(C.STEPS["teacher"], ctx, device), H.Schedule(P.STEPS, ctx, device)
    assert t.n_fwd == 49 and s.n_fwd == P.NFE and s.sigmas[0] == t.sigmas[0] == 1.0, (t.n_fwd, s.n_fwd, s.sigmas[0], t.sigmas[0])
    err = sorted((abs(t.sigmas[k] - s.sigmas[1]), k) for k in range(1, t.n_fwd + 1))
    assert err[0][1] == P.TAU and err[0][0] < 0.5 * err[1][0], (err[:2], s.sigmas[1])
    return dict(k=P.TAU, sigma_in=t.sigmas[P.TAU - 1], sigma_out=t.sigmas[P.TAU], student_sigma1=s.sigmas[1])


# ------------------------------------------------------------- first forward --
class ConstAdaLN(torch.nn.Module):
    """A block's adaln_proj at one fixed set of timesteps."""

    def __init__(self, tables):
        super().__init__()
        self.tables = tuple(t.detach().clone() for t in tables)

    def forward(self, _temb):
        return self.tables


@torch.no_grad()
def sampler_rows(model, x0, ctx, block, device):
    """Block-l video rows [B, 37296, 5376] of the unmodified student's first sampler forward (stopped after block l)."""
    d, sched, cap = H.dev_ctx(ctx, device), H.Schedule(P.STEPS, ctx, device), {}

    def hook(_m, _i, out):
        cap["h"] = out[:, -H.NUM_VIDEO_ROWS:].clone()
        raise _Stop
    h = model.transformer_blocks[block].register_forward_hook(hook)
    try:
        H.forward_at(model, H.pack(x0.to(device, H.DTYPE)), d["audio_rows"].unsqueeze(0).clone(), d, sched, 0)
    except _Stop:
        pass
    finally:
        h.remove()
    return cap["h"]


class FirstForward:
    def __init__(self, model, block: int, device):
        self.m, self.block, self.dev, self.uniq, self._ctx = model, block, device, None, {}

    def _inputs(self, ctx):
        """The context on the device and the row plan of forward 0 (video and audio both at sigma 1)."""
        key = ctx["prompt_idx"], ctx["prompt"]
        if key not in self._ctx:
            sched = H.Schedule(P.STEPS, ctx, self.dev)
            assert float(sched.timesteps[0]) == float(sched.audio_timesteps[0]) == 0.0
            self._ctx[key] = (H.dev_ctx(ctx, self.dev), *sched.plan[0])
        return self._ctx[key]

    @torch.no_grad()
    def strip(self, ctx) -> dict:
        """Constant AdaLN tables, no blocks after l, no output layers. The model can only run first forwards afterwards."""
        m, before = self.m, sum(p.numel() * p.element_size() for p in self.m.parameters())
        self.uniq = self._inputs(ctx)[1]
        temb = self._temb(self.uniq)
        blocks = list(m.transformer_blocks)[:self.block + 1]
        for b in blocks:
            b.adaln_proj = ConstAdaLN(b.adaln_proj(temb))
        m.transformer_blocks = torch.nn.ModuleList(blocks)
        m.time_embedder = m.norm_out = m.proj_out = m.audio_proj_out = None
        if str(self.dev).startswith("cuda"):
            H.free()
        return dict(timesteps=[round(float(t), 6) for t in self.uniq], kept_blocks=len(blocks), gib_before=round(before / 2**30, 1),
                    gib_after=round(sum(p.numel() * p.element_size() for p in m.parameters()) / 2**30, 1))

    def _temb(self, uniq):
        from diffusers.models.modeling_utils import get_parameter_dtype
        return self.m.time_embedder(self.m.time_proj(uniq).to(get_parameter_dtype(self.m.time_embedder)))

    def __call__(self, x0, ctx, grad: bool = False):
        """Block-l video rows of x0 [B, 24, 37, 48, 84]; with grad=True every block is checkpointed. The body is sections
        1-3 of MiniMaxH3Transformer3DModel.forward (diffusers 0.40.0, Apache-2.0); h3pdd.train compares it with
        sampler_rows at every start."""
        from diffusers.models.modeling_utils import get_parameter_dtype as dt
        from diffusers.models.transformers.transformer_minimax_h3 import MINIMAX_H3_MODALITY_NUM
        m, (d, uniq, idx) = self.m, self._inputs(ctx)
        B = x0.shape[0]
        with torch.set_grad_enabled(grad):
            if self.uniq is None:
                temb = self._temb(uniq)
            else:                       # stripped: the tables are only valid at these timesteps
                assert torch.equal(uniq, self.uniq), (uniq, self.uniq)
                temb = None
            rot = m.rope(d["position_ids"])
            v = m.proj_in(H.pack(x0.to(self.dev, H.DTYPE)).to(dt(m.proj_in)))
            a = m.audio_proj_in(d["audio_rows"].unsqueeze(0).expand(B, -1, -1).to(dt(m.audio_proj_in)))
            t = m.token_refiner(m.context_embedder(d["prompt_embeds"].expand(B, -1, -1).to(dt(m.context_embedder))))
            h = t.new_zeros((B, d["position_ids"].shape[0], t.shape[-1]))
            h = h.index_copy(1, d["text_indices"], t)
            h = h.index_copy(1, d["video_indices"], v.to(t.dtype)).index_copy(1, d["audio_indices"], a.to(t.dtype))
            adaln = idx * MINIMAX_H3_MODALITY_NUM + d["token_tags"]
            for b in m.transformer_blocks[:self.block + 1]:
                h = checkpoint(b, h, temb, adaln, rot, use_reentrant=False) if grad else b(h, temb, adaln, rot)
            return h[:, -H.NUM_VIDEO_ROWS:]


# -------------------------------------------------------------- ReDiverse-FT --
class _LoRADelta(torch.autograd.Function):
    """d = (x A^T) B^T * s in float32 over row chunks, returned in x's dtype. Saves the caller's x (no copy) and
    u = x A^T, where plain autograd would keep a float32 copy of x per adapted layer."""

    @staticmethod
    def forward(ctx, x, A, B, s):
        xf = x.reshape(-1, x.shape[-1])
        n = xf.shape[0]
        u = torch.empty(n, A.shape[0], dtype=torch.float32, device=x.device)
        d = torch.empty(n, B.shape[0], dtype=x.dtype, device=x.device)
        for i in range(0, n, CHUNK):
            u[i:i + CHUNK] = F.linear(xf[i:i + CHUNK].float(), A)
            d[i:i + CHUNK] = F.linear(u[i:i + CHUNK], B).mul_(s)
        ctx.save_for_backward(x, A, B, u)
        ctx.s = s
        return d.view(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx, g):
        x, A, B, u = ctx.saved_tensors
        xf, gf = x.reshape(-1, x.shape[-1]), g.reshape(-1, g.shape[-1])
        gA, gB = torch.zeros_like(A), torch.zeros_like(B)
        gx = torch.empty_like(xf) if ctx.needs_input_grad[0] else None
        for i in range(0, xf.shape[0], CHUNK):
            gi = gf[i:i + CHUNK].float() * ctx.s
            gB += gi.t() @ u[i:i + CHUNK]
            gu = F.linear(gi, B.t())
            gA += gu.t() @ xf[i:i + CHUNK].float()
            if gx is not None:
                gx[i:i + CHUNK] = F.linear(gu, A.t())
        return None if gx is None else gx.view(x.shape), gA, gB, None


class LoRA:
    """The ReDiverse-FT adapter on a loaded student: rank 32, alpha 32, 6 modules per block, blocks 0..l."""

    def __init__(self, model, block: int, device, rank: int = C.LORA_RANK, alpha: int = C.LORA_ALPHA, seed: int = 0):
        self.block, self.rank, self.alpha, self.scale, self.enabled = block, rank, alpha, alpha / rank, True
        self.names = [f"transformer_blocks.{i}.{s}" for i in range(block + 1) for s in C.LORA_SUFFIXES]
        mods, g = [model.get_submodule(n) for n in self.names], torch.Generator("cpu").manual_seed(seed)
        assert all(isinstance(m, M.official().LoRALinear) for m in mods), "bind the PDD LoRA first"
        self.A, self.B = [], []
        for m in mods:
            a = torch.empty(rank, m.in_features)
            torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)             # peft's lora_A init; B = 0
            self.A.append(a.to(device).requires_grad_())
            self.B.append(torch.zeros(m.out_features, rank, device=device).requires_grad_())
        self.handles = [m.register_forward_hook(self._hook(i)) for i, m in enumerate(mods)]
        self.fired = 0

    def _hook(self, i):
        def hook(_m, args, out):
            if not self.enabled:
                return None
            self.fired += 1
            return out + _LoRADelta.apply(args[0], self.A[i], self.B[i], self.scale).to(out.dtype)
        return hook

    def params(self) -> list:
        return self.A + self.B

    def state(self) -> dict:
        return {f"{n}.lora_{x}.weight": v.detach().float().cpu().contiguous()
                for x, vs in (("A", self.A), ("B", self.B)) for n, v in zip(self.names, vs)}

    @torch.no_grad()
    def load_state(self, sd: dict):
        own = {f"{n}.lora_{x}.weight": v for x, vs in (("A", self.A), ("B", self.B)) for n, v in zip(self.names, vs)}
        assert set(sd) == set(own), sorted(set(sd) ^ set(own))[:4]
        for k, v in own.items():
            assert v.shape == sd[k].shape, k
            v.copy_(sd[k])

    def save(self, path: str, meta: dict):
        save_lora_safetensors(path + ".tmp", self.state(), dict(
            meta, backbone="minimax-h3", student=f"{P.ACC_REPO}@{P.ACC_REVISION} {P.ACC_FILE}",
            base=f"{P.BASE_REPO}@{P.BASE_REVISION}", block=self.block, tau=P.TAU, rank=self.rank, alpha=self.alpha,
            active_forward=0))
        os.replace(path + ".tmp", path)


def check_adapter(meta: dict, block: int):
    """The header of an adapter file must name this student, block, teacher forward, rank and alpha."""
    got = tuple(int(meta.get(k, -1)) for k in ("block", "tau", "rank", "alpha"))
    want = (block, P.TAU, C.LORA_RANK, C.LORA_ALPHA)
    if got != want:
        raise ValueError(f"adapter (block, tau, rank, alpha) = {got}, expected {want}")
    if P.ACC_REVISION not in meta.get("student", "") or P.ACC_FILE not in meta["student"]:
        raise ValueError(f"adapter trained on another student: {meta.get('student')!r}")


def load_ft(model, path: str, block: int, device, ft_scale: float = 1.0) -> LoRA:
    """An adapter for sampling: frozen, off until the gate turns it on, at strength ft_scale."""
    sd, meta = load_lora_safetensors(path)
    check_adapter(meta, block)
    assert all(float(v.abs().max()) > 0 for v in sd.values()), "an adapter tensor is all zero"
    lora = LoRA(model, block, device)
    lora.load_state(sd)
    for p in lora.params():
        p.requires_grad_(False)
    lora.scale *= ft_scale
    lora.enabled = False
    return lora


# -------------------------------------------------------------- ReDiverse-TF --
class TF:
    """h + sum_k alpha_k s_k u_k on block l's video rows, alpha_k ~ U[-band, band] per clip (rediverse.seeds.tf_alphas)."""

    def __init__(self, model, block: int, band: float):
        self.block, self.band, self.on, self.offset, self.fired = block, band, False, None, 0
        model.transformer_blocks[block].register_forward_hook(self._hook)

    def _hook(self, _m, _i, out):
        if not self.on:
            return None
        out = out.clone()
        out[:, -H.NUM_VIDEO_ROWS:] += self.offset.to(out.dtype)
        self.fired += 1
        return out

    def set(self, rec: dict, prompt_idx: int, k: int) -> list:
        """rec: the prompt's direction record with U and s on the model's device."""
        assert rec["block"] == self.block and rec["k"] == P.TAU and rec["prompt_idx"] == prompt_idx, \
            (rec["block"], rec["k"], rec["prompt_idx"])
        al = seeds.tf_alphas(prompt_idx, k, k=rec["U"].shape[0], a=self.band)
        self.offset = tf_offset(al.to(rec["s"].device), rec["s"], rec["U"]).reshape(1, H.NUM_VIDEO_ROWS, C.HIDDEN)
        return seeds.alpha_record(al)


def gate(model, lora: LoRA = None, tf: TF = None):
    """step_hook(k) of h3.model.sample: the PDD heads are checked before every forward; FT and TF act in forward 0 only."""
    heads = M.arm_check(model)

    def hook(k):
        heads(k)
        if lora is not None:
            lora.enabled = k == 0
        if tf is not None:
            tf.on = k == 0
    return hook
