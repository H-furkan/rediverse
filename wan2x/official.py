"""Official references for parity: the rcm `WanModel` (NVlabs/rcm, identical to DMAD train/wan's copy) with the
upstream DMAD loader, and the upstream distilled re-noise loop. Imports the official code from a checkout of
https://github.com/NVlabs/rcm at config.RCM_CODE_COMMIT given by $RCM_CODE (it needs einops, loguru and
nvidia-ml-py). Used only by wan2x.check / wan2x.parity; generation never imports it."""
from __future__ import annotations

import os
import sys

import torch

from wan2x import config as C
from wan2x import model as M

RCM_ARCH = {
    "1.3B": dict(dim=1536, eps=1e-06, ffn_dim=8960, freq_dim=256, in_dim=16, model_type="t2v", num_heads=12,
                 num_layers=30, out_dim=16, text_len=512),
    "14B": dict(dim=5120, eps=1e-06, ffn_dim=13824, freq_dim=256, in_dim=16, model_type="t2v", num_heads=40,
                num_layers=40, out_dim=16, text_len=512),
}


def load_net(st: dict, device, dtype):
    """rcm WanModel with the upstream loader (DMAD sample_videos.load_dit_weights), strict=True. Returns
    (net, report of what rcm's own strict=False loader would have missed / ignored)."""
    if not C.RCM_CODE or not os.path.isdir(os.path.join(C.RCM_CODE, "rcm")):
        raise SystemExit("set RCM_CODE to a checkout of https://github.com/NVlabs/rcm at commit "
                         f"{C.RCM_CODE_COMMIT} (the official network of the parity checks); got {C.RCM_CODE!r}")
    if C.RCM_CODE not in sys.path:
        sys.path.insert(0, C.RCM_CODE)
    from rcm.networks.wan2pt1 import WanModel
    if str(device) == "cpu":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from rcm.utils import attention as A
        # CPU-only shim: upstream's fp32 SDPA backend list is [EFFICIENT_ATTENTION], which has no CPU kernel
        A._SDPA_CONFIG_CACHE[("cpu", None, False)] = (0, [SDPBackend.MATH], sdpa_kernel)
    size = "1.3B" if C.family(st["family"])["dim"] == 1536 else "14B"
    # built for real: upstream's init_weights_on_device sits in rcm.utils.model_utils, which imports imageio;
    # every parameter is then replaced by load_state_dict(assign=True) as upstream does
    net = WanModel(**RCM_ARCH[size]).eval()
    sd, _ = M.rcm_native_state_dict(M.student_path(st))
    sd = dict(sd)
    for k, v in sd.items():
        if k.endswith("patch_embedding.weight"):
            sd[k] = v.reshape(net.patch_embedding.weight.shape)
        if k.endswith("patch_embedding.bias"):
            sd[k] = v.reshape(net.patch_embedding.bias.shape)
    want, got = set(net.state_dict().keys()), set(sd.keys())
    lax = dict(n_missing=len(want - got), n_unexpected=len(got - want), missing=sorted(want - got)[:8],
               unexpected=sorted(got - want)[:8])
    net.load_state_dict(sd, strict=True, assign=True)
    return net.to(device=device, dtype=dtype).eval().requires_grad_(False), lax


def net_call(net, x, emb, t_bf16: torch.Tensor, dtype):
    """One official forward: x and context in `dtype` (bf16 upstream), timesteps [B, 1] as given (bf16 upstream)."""
    b = x.shape[0]
    with torch.no_grad():
        return net(x_B_C_T_H_W=x.to(dtype), timesteps_B_T=t_bf16.view(1, 1).expand(b, 1),
                   crossattn_emb=emb.to(x.device, dtype).expand(b, -1, -1))


@torch.no_grad()
def official_loop(st: dict, net, init, noises, emb, dtype, record: list = None):
    """Upstream distilled re-noise loop (DMAD sample_bidirectional, `ode=False`; rcm infer is the same update) with
    the step noises injected instead of drawn from upstream's CUDA generator. t_steps built as upstream:
    DMAD build_distilled_t_steps, rCM TrigFlow -> RF in torch float64."""
    import math
    dev = init.device
    if st["name"].startswith("rcm"):
        t = torch.tensor([math.atan(80.0), 1.5, 1.4, 1.0, 0], dtype=torch.float64, device=dev)
        t_steps = torch.sin(t) / (torch.cos(t) + torch.sin(t))
    else:                                   # DMAD build_distilled_t_steps(4, sigma_max=320, mid_t from sample.sh)
        sm = 320.0
        mid = {"dmad-1.3b": [0.93378, 0.76, 0.11], "dmad-14b": [0.84, 0.11, 0.065]}[st["name"]]
        t_steps = torch.tensor([sm / (sm + 1), *mid, 0], dtype=torch.float64, device=dev)
    B = init.shape[0]
    x = init.to(torch.float64) * t_steps[0]
    ones = torch.ones(B, 1, device=dev, dtype=x.dtype)
    for i, (tc, tn) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        if st["timestep_mul"] == "float64":
            ts = (tc * ones * 1000.0).to(torch.bfloat16)               # DMAD
        else:
            ts = (tc.float() * ones * 1000).to(torch.bfloat16)          # rCM
        v = net(x_B_C_T_H_W=x.to(dtype), timesteps_B_T=ts, crossattn_emb=emb.to(dev, dtype).expand(B, -1, -1)).to(torch.float64)
        if record is not None and i == 0:
            record.append(v.float().cpu())
        n = noises[i].to(dev, torch.float32) if i < len(noises) else torch.zeros_like(init, dtype=torch.float32)
        x = (1 - tn) * (x - tc * v) + tn * n
        if record is not None:
            record.append(x.float().cpu())
    return x.float(), [float(v) for v in t_steps]
