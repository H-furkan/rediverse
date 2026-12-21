#!/usr/bin/env python
"""Qwen-Image-2512-Lightning ReDiverse: diverse samples from Qwen-Image-2512 with the lightx2v 8-step Lightning LoRA
(diffusers, peft).

  python generate_qwen_image_2512_lightning.py --prompt "a photo of a dog" --seeds 0-7 --out out --compare

Writes out/rediverse/<seed>.png and, with --compare, seed-matched out/student/<seed>.png from the Lightning student
alone, plus out/rediverse/settings.json.

The student: Qwen/Qwen-Image-2512 with lightx2v/Qwen-Image-2512-Lightning Qwen-Image-2512-Lightning-8steps-V1.0-bf16
.safetensors (loaded with diffusers' Qwen-Image LoRA loader, unmerged), 8 steps, shift 3 (mu = log 3), no guidance,
1024x1024.

What it does (ReDiverse-FT, arXiv:2611.18550): a rank-32 LoRA on transformer_blocks 0..57, trained to match
Qwen-Image-2512's (without the Lightning LoRA) block-57 image activations at its 4th of 50 steps; active in the first
of the 8 sampling steps only, on top of the Lightning LoRA. The released file is at the released strength (0.5 x the
trained LoRA), so --ft-scale 1 is the released setting. The other seven steps run the student unchanged. The loop below
is QwenImagePipeline's (the same sigmas, timestep casts and scheduler Euler update), written out so that the first step
can be changed.

Seeds: sample <seed> starts from torch.randn((4096, 64)) on a CPU generator seeded prompt_index * 1000 + seed
(--prompt-index defaults to 0). In bf16 the result depends on which seeds share a batch (--batch, default 4: seeds are
taken in the given order, four at a time).
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch

BASE = ("Qwen/Qwen-Image-2512", "25468b98e3276ca6700de15c6628e51b7de54a26")
STUDENT_LORA = ("lightx2v/Qwen-Image-2512-Lightning", "4609161e308ce82018a42c2a0c9b107e865bb751",
                "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors")
ADAPTER_REPO, ADAPTER_FILE = "ReDiverse/Qwen-Image-2512-Lightning-ReDiverse", "qwen-image-2512-lightning-rediverse.safetensors"
ADAPTER_REVISION = "eb67d7be8bbf7d08d949b82d6cc0619385f274c9"  # the ADAPTER_REPO commit that holds ADAPTER_FILE (set on publication)
STEPS, MU = 8, math.log(3)                    # sigmas linspace(1, 1/8, 8), exponential shift mu = log 3, no terminal
RES, GRID, N_IMG, IN_CH = 1024, 64, 4096, 64
DT = torch.bfloat16


def parse_seeds(s: str) -> list[int]:
    out = []
    for tok in s.split(","):
        if "-" in tok:
            a, b = tok.split("-")
            out += list(range(int(a), int(b) + 1))
        elif tok:
            out.append(int(tok))
    return out


def snapshot(repo: str, rev: str, patterns=None) -> str:
    """Local folder of a pinned revision (downloaded if needed; also works offline from the local cache)."""
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(repo, revision=rev, allow_patterns=patterns)
    except Exception:
        from huggingface_hub import constants
        d = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"), "snapshots", rev)
        if os.path.isdir(d):
            return d
        raise


def noise(index: int, seed: int) -> torch.Tensor:
    """[4096, 64] standard normal on a CPU generator (the packed latent layout the transformer reads)."""
    return torch.randn((N_IMG, IN_CH), generator=torch.Generator("cpu").manual_seed(index * 1000 + seed))


def schedule(snap: str):
    """(timesteps, sigmas) tensors of the student's run, as QwenImagePipeline sets them with this scheduler config."""
    from diffusers import FlowMatchEulerDiscreteScheduler
    base = FlowMatchEulerDiscreteScheduler.from_pretrained(snap, subfolder="scheduler")
    sch = FlowMatchEulerDiscreteScheduler.from_config(base.config, base_shift=MU, max_shift=MU, shift_terminal=None)
    c = sch.config
    m = (c.get("max_shift", 1.15) - c.get("base_shift", 0.5)) / (c.get("max_image_seq_len", 4096) -
                                                                c.get("base_image_seq_len", 256))
    mu = N_IMG * m + (c.get("base_shift", 0.5) - m * c.get("base_image_seq_len", 256))
    sch.set_timesteps(sigmas=np.array(list(np.linspace(1.0, 1 / STEPS, STEPS)), dtype=np.float64), mu=mu)
    return sch.timesteps.clone(), sch.sigmas.clone()


@torch.no_grad()
def encode_prompt(snap: str, prompt: str, device) -> torch.Tensor:
    """[1, L, d] bf16 prompt context, as QwenImagePipeline.encode_prompt computes it for one prompt."""
    from diffusers import QwenImagePipeline
    pipe = QwenImagePipeline.from_pretrained(snap, transformer=None, vae=None, torch_dtype=DT).to(device)
    pe, mask = pipe.encode_prompt(prompt=prompt, device=device)
    assert pe.shape[0] == 1 and (mask is None or bool(mask.bool().all()))
    pe = pe.to(DT).contiguous()
    del pipe
    torch.cuda.empty_cache()
    return pe


def lora_modules(model, name: str) -> list:
    return [m for _, m in model.named_modules() if hasattr(m, "lora_A") and name in getattr(m, "lora_A", {})]


def load_student_lora(model, path: str) -> int:
    """The student LoRA through diffusers' Qwen-Image LoRA conversion, as adapter 'student' (unmerged)."""
    from diffusers import QwenImagePipeline as P
    sd, md = P.lora_state_dict(path, return_lora_metadata=True)
    n_keys = len(sd)
    P.load_lora_into_transformer(sd, transformer=model, adapter_name="student", metadata=md)
    mods = lora_modules(model, "student")
    assert mods and 2 * len(mods) == n_keys, f"{path}: {n_keys} tensors but {len(mods)} LoRA modules"
    return len(mods)


def load_adapter(model, path: str) -> dict:
    """The ReDiverse-FT LoRA as a second peft adapter 'rediverse', fp32, on the student LoRA's layers (as trained)."""
    from peft import LoraConfig
    from safetensors import safe_open
    from safetensors.torch import load_file
    with safe_open(path, "pt") as fh:
        md = fh.metadata() or {}
    sd = load_file(path)
    rank = int(md.get("rank", 32))
    mods = sorted(k[len("transformer."):-len(".lora_A.weight")] for k in sd if k.endswith(".lora_A.weight"))
    assert mods and 2 * len(mods) == len(sd), f"{path}: unexpected keys"
    model.add_adapter(LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, target_modules=mods,
                                 init_lora_weights=True), adapter_name="rediverse")
    model.enable_adapters()
    model.set_adapters(["student", "rediverse"], weights=[1.0, 1.0])
    for n, p in model.named_parameters():
        if "lora_" in n and ".rediverse." in n and p.dtype != torch.float32:
            p.data = p.data.float()
    state = {f"{m}.{ab}.rediverse.weight": sd[f"transformer.{m}.{ab}.weight"] for m in mods for ab in ("lora_A", "lora_B")}
    res = model.load_state_dict(state, strict=False)
    own = {n: p for n, p in model.named_parameters() if "lora_" in n and ".rediverse." in n}
    assert not res.unexpected_keys and set(own) == set(state), "adapter keys do not match the transformer"
    assert all(torch.equal(own[k].detach().cpu(), v) for k, v in state.items()), "adapter weights did not load"
    assert sum(float(v.abs().sum()) for k, v in state.items() if ".lora_B." in k) > 0, "all-zero lora_B"
    model.requires_grad_(False)
    model.set_adapters(["student"], weights=[1.0])
    return dict(modules=len(mods), rank=rank, metadata=md)


class Decoder:
    def __init__(self, snap: str, device):
        from diffusers import AutoencoderKLQwenImage
        self.vae = AutoencoderKLQwenImage.from_pretrained(snap, subfolder="vae", torch_dtype=DT).to(device).eval()
        zc = self.vae.config.z_dim
        self.mean = torch.tensor(self.vae.config.latents_mean).view(1, zc, 1, 1, 1).to(device, DT)
        self.std = torch.tensor(self.vae.config.latents_std).view(1, zc, 1, 1, 1).to(device, DT)

    @torch.no_grad()
    def __call__(self, x) -> list:
        from diffusers import QwenImagePipeline as P
        from PIL import Image
        lat = P._unpack_latents(x.to(DT), RES, RES, 8)
        lat = lat.to(self.vae.dtype) * self.std + self.mean
        out = []
        for k in range(lat.shape[0]):
            img = self.vae.decode(lat[k:k + 1], return_dict=False)[0][:, :, 0]
            arr = (img[0].float() / 2 + 0.5).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            out.append(Image.fromarray((arr * 255).round().astype("uint8")))
        return out


def adapter_file(arg):
    """(path, source) of the ReDiverse-FT adapter: --adapter if given; else ADAPTER_FILE next to this script (as after
    `hf download ... --local-dir`); else ADAPTER_FILE downloaded from ADAPTER_REPO at the pinned ADAPTER_REVISION."""
    if arg:
        return arg, "--adapter"
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), ADAPTER_FILE)
    if os.path.isfile(here):
        return here, "next to the script"
    if ADAPTER_REVISION is None:
        raise SystemExit(f"{ADAPTER_FILE} is not next to this script and no revision of {ADAPTER_REPO} is pinned: "
                         f"run `hf download {ADAPTER_REPO} --local-dir <dir>` and the script there, or pass --adapter")
    from huggingface_hub import hf_hub_download
    return (hf_hub_download(ADAPTER_REPO, ADAPTER_FILE, revision=ADAPTER_REVISION),
            f"{ADAPTER_REPO}@{ADAPTER_REVISION}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--out", default="out")
    ap.add_argument("--ft-scale", type=float, default=1.0,
                    help="adapter strength relative to the released file (released: 1 = 0.5 x the trained LoRA)")
    ap.add_argument("--adapter", default=None, help=f"a local {ADAPTER_FILE} (default: the one next to this script, "
                                                    f"else {ADAPTER_REPO} at ADAPTER_REVISION)")
    ap.add_argument("--compare", action="store_true", help="also render the student alone from the same noises")
    ap.add_argument("--batch", type=int, default=4, help="seeds per forward (bf16 results depend on the batching)")
    ap.add_argument("--prompt-index", type=int, default=0, help="seed offset index (index * 1000 + seed)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    adapter, adapter_src = adapter_file(a.adapter)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = a.device
    seeds = parse_seeds(a.seeds)
    snap = snapshot(*BASE, patterns=["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*",
                                     "transformer/*", "vae/*"])
    pe = encode_prompt(snap, a.prompt, dev)

    from diffusers import QwenImageTransformer2DModel
    model = QwenImageTransformer2DModel.from_pretrained(snap, subfolder="transformer", torch_dtype=DT)
    model.requires_grad_(False).eval()
    model = model.to(dev)
    repo, rev, fname = STUDENT_LORA
    n_lora = load_student_lora(model, os.path.join(snapshot(repo, rev, patterns=[fname]), fname))
    model.enable_adapters()
    model.set_adapters(["student"], weights=[1.0])
    model.requires_grad_(False)
    dec = Decoder(snap, dev)
    ts, sg = schedule(snap)
    img_shapes = lambda b: [[(1, GRID, GRID)]] * b
    batches = [seeds[i:i + a.batch] for i in range(0, len(seeds), a.batch)]

    @torch.no_grad()
    def sample(ss, ft: bool):
        x = torch.stack([noise(a.prompt_index, s) for s in ss]).to(dev, DT)
        b = x.shape[0]
        ctx = pe.to(x.device, x.dtype)
        ctx = ctx.expand(b, -1, -1) if ctx.shape[0] == 1 and b > 1 else ctx
        for j in range(STEPS):
            if ft:
                model.set_adapters(["student", "rediverse"] if j == 0 else ["student"],
                                   weights=[1.0, a.ft_scale] if j == 0 else [1.0])
            t = ts[j].to(dev).expand(b).to(DT) / 1000
            v = model(hidden_states=x, encoder_hidden_states=ctx, encoder_hidden_states_mask=None, timestep=t,
                      img_shapes=img_shapes(b), return_dict=False)[0]
            x = (x.to(torch.float32) + (sg[j + 1] - sg[j]).to(dev) * v).to(v.dtype)
        if ft:
            model.set_adapters(["student"], weights=[1.0])
        return dec(x)

    if a.compare:                                  # the student alone, before the adapter exists
        os.makedirs(os.path.join(a.out, "student"), exist_ok=True)
        for ss in batches:
            for s, im in zip(ss, sample(ss, False)):
                im.save(os.path.join(a.out, "student", f"{s}.png"))
    info = load_adapter(model, adapter)
    os.makedirs(os.path.join(a.out, "rediverse"), exist_ok=True)
    for ss in batches:
        for s, im in zip(ss, sample(ss, True)):
            im.save(os.path.join(a.out, "rediverse", f"{s}.png"))
    with open(os.path.join(a.out, "rediverse", "settings.json"), "w") as fh:
        json.dump(dict(prompt=a.prompt, seeds=seeds, batch=a.batch, prompt_index=a.prompt_index, ft_scale=a.ft_scale,
                       base=list(BASE), student_lora=list(STUDENT_LORA), student_lora_modules=n_lora,
                       adapter_source=adapter_src, adapter_modules=info["modules"], steps=STEPS,
                       sigmas=[float(s) for s in sg]), fh, indent=1)
    print(f"[rediverse] wrote {len(seeds)} images to {a.out}/rediverse" + (f" and {a.out}/student" if a.compare else ""))


if __name__ == "__main__":
    main()
