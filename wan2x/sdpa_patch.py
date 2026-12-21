"""SDPA replacement for the Wan-codebase `flash_attention` / `attention` (official Self-Forcing, CausVid and Krea
realtime code), for GPUs without flash-attn 2. Every ReDiverse render of these students used it, so it is applied
even where flash-attn is installed (same numerics as the project page). Semantics follow the varlen flash path exactly:
  - q, k, v [B, L, N, C]; inputs cast to `dtype` when not fp16 / bf16; q, k cast to v's dtype; q *= q_scale
  - keys j >= k_lens[b] excluded (padding mask); q_lens must be full (the varlen path's unflatten(0, (b, lq))
    requires sum(q_lens) == b * lq, so partial q_lens are refused)
  - causal = flash-attn >= 2.1 bottom-right alignment (query i sees keys j <= i + k_len - lq)
  - GQA (Nq a multiple of Nk) by repeating k / v heads; softmax_scale None = 1 / sqrt(C); sliding windows refused
  - output cast back to q's input dtype
patch() swaps the functions in every loaded module that defines FLASH_ATTN_2_AVAILABLE (the Wan attention modules)
and in every module that imported them by name; selftest() checks against a naive masked softmax reference.
"""
import math
import sys

import torch
import torch.nn.functional as F


def sdpa_flash_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0.0, softmax_scale=None, q_scale=None,
                         causal=False, window_size=(-1, -1), deterministic=False, dtype=torch.bfloat16, version=None,
                         fa_version=None):
    half_dtypes = (torch.float16, torch.bfloat16)
    assert dtype in half_dtypes, dtype
    assert tuple(window_size) == (-1, -1), f"sliding window {window_size} not supported by the SDPA fallback"
    b, lq, lk, out_dtype = q.size(0), q.size(1), k.size(1), q.dtype
    if q_lens is not None:
        assert all(int(x) == lq for x in q_lens), "partial q_lens (the original varlen path requires full queries)"

    def half(x):
        return x if x.dtype in half_dtypes else x.to(dtype)
    q, k, v = half(q), half(k), half(v)
    q, k = q.to(v.dtype), k.to(v.dtype)
    if q_scale is not None:
        q = q * q_scale
    nq, nk = q.size(2), k.size(2)
    if nq != nk:
        assert nq % nk == 0, (nq, nk)
        k, v = k.repeat_interleave(nq // nk, dim=2), v.repeat_interleave(nq // nk, dim=2)
    mask, lens = None, None
    if k_lens is not None:
        lens = torch.as_tensor(k_lens, device=q.device).long().view(-1)
        mask = (torch.arange(lk, device=q.device)[None, :] < lens[:, None])[:, None, None, :].expand(b, 1, lq, lk)
    if causal:
        lens = lens if lens is not None else torch.full((b,), lk, device=q.device, dtype=torch.long)
        i = torch.arange(lq, device=q.device)[None, :, None]
        j = torch.arange(lk, device=q.device)[None, None, :]
        cm = (j <= i + (lens[:, None, None] - lq))[:, None]
        mask = cm if mask is None else (mask & cm)
    x = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask,
                                       dropout_p=dropout_p, scale=softmax_scale)
    return x.transpose(1, 2).contiguous().type(out_dtype)


def torch_apply_rotary_emb(x, cos, sin, interleaved=False, inplace=False, seqlen_offsets=0, cu_seqlens=None,
                           max_seqlen=None, conjugate=False):
    """Pure-torch flash_attn.layers.rotary.apply_rotary_emb (fixed-length path), computed in float32.

    x [B, S, H, D]; cos / sin [S_ro, rotary_dim / 2]; the first rotary_dim channels are rotated, the rest pass
    through. interleaved=True rotates pairs (x[2j], x[2j+1]) (GPT-J / Wan complex layout), else halves (GPT-NeoX).
    Output in x.dtype, like the kernel. Variable-length (cu_seqlens) and tensor offsets are not needed by any
    driver and raise."""
    assert cu_seqlens is None and max_seqlen is None, "varlen rotary is not implemented in the fallback"
    assert isinstance(seqlen_offsets, int), "tensor seqlen_offsets are not implemented in the fallback"
    S, ro = x.shape[1], cos.shape[-1] * 2
    assert ro <= x.shape[-1] and S + seqlen_offsets <= cos.shape[0], (x.shape, cos.shape, seqlen_offsets)
    c = cos[seqlen_offsets:seqlen_offsets + S].float()[None, :, None, :]
    sn = sin[seqlen_offsets:seqlen_offsets + S].float()[None, :, None, :]
    if conjugate:
        sn = -sn
    xr, rest = x[..., :ro].float(), x[..., ro:]
    if interleaved:
        x0, x1 = xr[..., 0::2], xr[..., 1::2]
        out = torch.stack((x0 * c - x1 * sn, x0 * sn + x1 * c), dim=-1).flatten(-2)
    else:
        x0, x1 = xr[..., : ro // 2], xr[..., ro // 2:]
        out = torch.cat((x0 * c - x1 * sn, x0 * sn + x1 * c), dim=-1)
    out = torch.cat((out.to(x.dtype), rest), dim=-1) if rest.shape[-1] else out.to(x.dtype)
    if inplace:
        x.copy_(out)
        return x
    return out


def patch_rotary():
    """Set every loaded module's flash_apply_rotary_emb / apply_rotary_emb that is None (flash-attn missing)."""
    swapped = []
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        for attr in ("flash_apply_rotary_emb", "apply_rotary_emb"):
            if attr in getattr(mod, "__dict__", {}) and mod.__dict__[attr] is None:
                setattr(mod, attr, torch_apply_rotary_emb)
                swapped.append(f"{name}.{attr}")
    return swapped


def rotary_selftest(device="cpu"):
    """Max abs error of the fallback vs the complex-multiplication reference (Wan's original rope_apply:
    view_as_complex(x.reshape(..., D/2, 2)) * exp(i * freqs)) for interleaved, and vs the explicit half-split
    formula for non-interleaved, in float32 and with a bf16 input."""
    g = torch.Generator(device="cpu").manual_seed(0)
    B, S, H, D = 2, 11, 3, 16
    x = torch.randn(B, S, H, D, generator=g).to(device)
    freqs = (torch.rand(S, D // 2, generator=g) * 6.0).to(device)
    cos, sin = torch.cos(freqs), torch.sin(freqs)
    ref = torch.view_as_real(torch.view_as_complex(x.reshape(B, S, H, D // 2, 2)) *
                             torch.polar(torch.ones_like(freqs), freqs)[None, :, None, :]).flatten(-2)
    out = {"interleaved_fp32": float((torch_apply_rotary_emb(x, cos, sin, interleaved=True) - ref).abs().max())}
    xb = x.to(torch.bfloat16)
    refb = torch.view_as_real(torch.view_as_complex(xb.float().reshape(B, S, H, D // 2, 2)) *
                              torch.polar(torch.ones_like(freqs), freqs)[None, :, None, :]).flatten(-2)
    outb = torch_apply_rotary_emb(xb, cos, sin, interleaved=True)
    out["interleaved_bf16_rel"] = float((outb.float() - refb).abs().max() / refb.abs().max())
    x0, x1 = x[..., : D // 2], x[..., D // 2:]
    c, s_ = cos[None, :, None, :], sin[None, :, None, :]
    refh = torch.cat((x0 * c - x1 * s_, x0 * s_ + x1 * c), -1)
    out["halves_fp32"] = float((torch_apply_rotary_emb(x, cos, sin, interleaved=False) - refh).abs().max())
    xp = torch.randn(B, S, H, D + 8, generator=g).to(device)        # partial rotary: tail passes through
    op = torch_apply_rotary_emb(xp, cos, sin, interleaved=True)
    out["passthrough"] = float((op[..., D:] - xp[..., D:]).abs().max())
    assert out["interleaved_fp32"] < 1e-5 and out["halves_fp32"] < 1e-5 and out["passthrough"] == 0.0, out
    assert out["interleaved_bf16_rel"] < 1e-2, out
    return out


def patch():
    """Replace flash_attention / attention in the Wan-style attention modules and in their by-name importers."""
    originals, swapped = {}, []
    for name, mod in list(sys.modules.items()):
        if mod is None or not hasattr(mod, "FLASH_ATTN_2_AVAILABLE"):
            continue
        for fn in ("flash_attention", "attention"):
            f = getattr(mod, fn, None)
            if callable(f) and getattr(f, "__code__", None) is not None and f.__code__.co_filename.endswith("attention.py"):
                originals[id(f)] = f
                setattr(mod, fn, sdpa_flash_attention)
                swapped.append(f"{name}.{fn}")
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        for attr in ("flash_attention", "attention"):
            f = getattr(mod, attr, None)
            if f is not None and id(f) in originals:
                setattr(mod, attr, sdpa_flash_attention)
                swapped.append(f"{name}.{attr}")
    return swapped


def _reference(q, k, v, k_lens=None, causal=False, scale=None):
    """Naive masked softmax attention in float32 on [B, L, N, C]."""
    b, lq, n, c = q.shape
    lk = k.shape[1]
    s = torch.einsum("bqnc,bknc->bnqk", q.float(), k.float()) * (scale if scale is not None else 1 / math.sqrt(c))
    allow = torch.ones(b, 1, lq, lk, dtype=torch.bool, device=q.device)
    lens = torch.full((b,), lk, device=q.device) if k_lens is None else torch.as_tensor(k_lens, device=q.device)
    if k_lens is not None:
        allow &= (torch.arange(lk, device=q.device)[None, :] < lens[:, None])[:, None, None, :]
    if causal:
        allow &= (torch.arange(lk, device=q.device)[None, None, :] <= torch.arange(lq, device=q.device)[None, :, None]
                  + (lens[:, None, None] - lq))[:, None]
    s = s.masked_fill(~allow, float("-inf"))
    return torch.einsum("bnqk,bknc->bqnc", s.softmax(-1), v.float())


def selftest(device="cpu"):
    """Max relative error vs the reference, inputs already in bf16 (so only the output rounding differs)."""
    g = torch.Generator(device="cpu").manual_seed(0)
    out = {}
    for case, (lq, lk, kl, causal) in dict(padmask=(7, 12, [12, 5], False), nomask=(9, 9, None, False),
                                          causal=(6, 10, [10, 8], True)).items():
        q = torch.randn(2, lq, 3, 16, generator=g).to(torch.bfloat16).to(device)
        k = torch.randn(2, lk, 3, 16, generator=g).to(torch.bfloat16).to(device)
        v = torch.randn(2, lk, 3, 16, generator=g).to(torch.bfloat16).to(device)
        ours = sdpa_flash_attention(q, k, v, k_lens=None if kl is None else torch.tensor(kl), causal=causal).float()
        ref = _reference(q, k, v, k_lens=kl, causal=causal)
        out[case] = float((ours - ref).abs().max() / ref.abs().max())
        assert out[case] < 2e-2, (case, out[case])
    return out


if __name__ == "__main__":
    print("[sdpa] selftest", selftest("cpu"), flush=True)
    print("[sdpa] rotary selftest", rotary_selftest("cpu"), flush=True)
