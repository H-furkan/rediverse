#!/usr/bin/env python
"""MOSS-Image DMD ReDiverse: diverse samples from MOSS-Image-SFT with the lodestones 8-step DMD LoRA (diffusers, peft,
transformers; MOSS-Image's own pipeline code, loaded from its repository as trust_remote_code would).

  python generate_moss_image_dmd.py --prompt "a photo of a dog" --seeds 0-7 --out out --compare

Writes out/rediverse/<seed>.png and, with --compare, seed-matched out/student/<seed>.png from the 8-step student alone,
plus out/rediverse/settings.json.

The student: OpenMOSS-Team/MOSS-Image-SFT with lodestones/MOSS-Image-SFT-8-steps-dmd lora_latest.safetensors at
strength 0.7 (the strength its README recommends for this file), 8 steps of MOSS-Image's scheduler, no
guidance, 1024x1024.
The LoRA is applied unmerged in fp32: y = W x + 0.7 (alpha / rank) up(down(x)).

What it does (ReDiverse-FT, arXiv:2611.18550): a rank-32 LoRA on layers 0..40 of the student, trained to match
MOSS-Image-SFT's (without the DMD LoRA) layer-40 image activations at its 7th of 50 steps; active in the first of the
8 sampling steps only. The other seven steps run the student unchanged.

Seeds: sample <seed> starts from torch.randn((128, 64, 64)) on a CPU generator seeded prompt_index * 1000 + seed
(--prompt-index defaults to 0). The transformer runs one sample at a time (each at its own text length), as MOSS-Image's
pipeline does.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys

import torch

BASE = ("OpenMOSS-Team/MOSS-Image-SFT", "f972bd4b4b9e3852133cc5da954d87bc32cd8fb9")
STUDENT_LORA = ("lodestones/MOSS-Image-SFT-8-steps-dmd", "f95df83b5e90ae91ea412434b3f9b7f1c8c6314f",
                "lora_latest.safetensors", 0.7)
ADAPTER_REPO, ADAPTER_FILE = "ReDiverse/MOSS-Image-DMD-ReDiverse", "moss-image-dmd-rediverse.safetensors"
ADAPTER_REVISION = "7444b331af771d16e6fb233876a06f7f3cc8d6f1"  # the ADAPTER_REPO commit that holds ADAPTER_FILE (set on publication)
STEPS, RES, LATENT = 8, 1024, (128, 64, 64)
LORA_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
DT = torch.bfloat16                           # the transformer; latents, Euler updates and the VAE are fp32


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
    return torch.randn(LATENT, generator=torch.Generator("cpu").manual_seed(index * 1000 + seed))


def moss_module(snap: str):
    """MOSS-Image's pipeline_moss_image.py from the pinned snapshot, imported as a module (no __pycache__ is
    written into the snapshot)."""
    path = os.path.join(snap, "pipeline_moss_image.py")
    name = "moss_release_" + hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        dont_write, sys.dont_write_bytecode = sys.dont_write_bytecode, True
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.dont_write_bytecode = dont_write
    return sys.modules[name]


@torch.no_grad()
def encode_prompt(snap: str, prompt: str, device) -> torch.Tensor:
    """[L, d] bf16 prompt context: the chat template (enable_thinking=True) through Qwen3.5-9B, last hidden state of
    the valid tokens, as MOSSImagePipeline.encode_prompt computes it."""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(snap, "tokenizer"))
    te = AutoModel.from_pretrained(os.path.join(snap, "text_encoder"), dtype=torch.bfloat16).eval().to(device)
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=True)
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=4096).to(te.device)
    hs = te(**inputs, use_cache=False, return_dict=True).last_hidden_state[0]
    del te
    torch.cuda.empty_cache()
    return hs


@torch.no_grad()
def attach_student_lora(model, path: str, strength: float, device) -> int:
    """The student LoRA kept unmerged in fp32, as forward hooks on the 42 x 6 target Linears:
    out + (up(down(x.float())) * (alpha / rank * strength)).to(out.dtype)."""
    from safetensors.torch import load_file
    sd = load_file(path)
    used, n = set(), 0
    for i, layer in enumerate(model.layers):
        for name in LORA_TARGETS:
            key = f"diffusion_model.layers.{i}.proj.{name}"
            down = sd[f"{key}.lora_down.weight"].to(device, torch.float32)
            up = sd[f"{key}.lora_up.weight"].to(device, torch.float32)
            alpha = float(sd[f"{key}.alpha"])
            used |= {f"{key}.lora_down.weight", f"{key}.lora_up.weight", f"{key}.alpha"}
            lin = layer.proj[name]
            assert tuple(lin.weight.shape) == (up.shape[0], down.shape[1]), key
            scale = alpha / down.shape[0] * strength

            def hook(_m, inp, out, _d=down, _u=up, _s=scale):
                delta = torch.nn.functional.linear(torch.nn.functional.linear(inp[0].to(torch.float32), _d), _u)
                return out + (delta * _s).to(out.dtype)
            lin.register_forward_hook(hook)
            n += 1
    assert used == set(sd), f"unused student LoRA tensors: {sorted(set(sd) - used)[:4]}"
    return n


def load_adapter(model, path: str, scale: float) -> dict:
    """The ReDiverse-FT LoRA as a peft adapter named 'rediverse', in fp32 on the bf16 transformer (as trained). It wraps
    the same Linears as the student LoRA hooks, which stay on the wrapped base layers."""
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
    if scale != 1.0:
        model.set_adapters(["rediverse"], weights=[scale])
    return dict(modules=len(mods), rank=rank, scale=scale, metadata=md)


@torch.no_grad()
def decode(vae, x) -> list:
    """MOSSImagePipeline's decode (BatchNorm de-normalisation, 2x2 unpatchify, VAE, clamp), per sample."""
    from PIL import Image
    out = []
    for k in range(x.shape[0]):
        z = x[k:k + 1].to(device=vae.device, dtype=vae.dtype)
        bn, eps = vae.bn, vae.config.batch_norm_eps
        z = z * (bn.running_var + eps).sqrt().to(z).view(1, -1, 1, 1) + bn.running_mean.to(z).view(1, -1, 1, 1)
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
        img = vae.decode(z, return_dict=False)[0].clamp(-1, 1)
        img = (img / 2 + 0.5).clamp(0, 1)
        arr = img[0].permute(1, 2, 0).float().cpu().numpy()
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
    ap.add_argument("--ft-scale", type=float, default=1.0, help="adapter strength (released: 1)")
    ap.add_argument("--adapter", default=None, help=f"a local {ADAPTER_FILE} (default: the one next to this script, "
                                                    f"else {ADAPTER_REPO} at ADAPTER_REVISION)")
    ap.add_argument("--compare", action="store_true", help="also render the 8-step student alone from the same noises")
    ap.add_argument("--prompt-index", type=int, default=0, help="seed offset index (index * 1000 + seed)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    adapter, adapter_src = adapter_file(a.adapter)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = a.device
    seeds = parse_seeds(a.seeds)
    snap = snapshot(*BASE, patterns=["model_index.json", "pipeline_moss_image.py", "scheduler/*", "text_encoder/*",
                                     "tokenizer/*", "transformer/*", "vae/*"])
    M = moss_module(snap)
    ctx = encode_prompt(snap, a.prompt, dev)

    from diffusers import AutoencoderKLFlux2
    from diffusers.loaders import PeftAdapterMixin
    model = M.MOSSImageTransformer.from_pretrained(os.path.join(snap, "transformer"), torch_dtype=DT)
    # the release class plus diffusers' peft adapter API (add_adapter / enable_adapters / disable_adapters)
    model.__class__ = type("MOSSImageTransformerPeft", (M.MOSSImageTransformer, PeftAdapterMixin), {})
    model.requires_grad_(False).eval()
    model = model.to(dev)
    repo, rev, fname, strength = STUDENT_LORA
    n_lora = attach_student_lora(model, os.path.join(snapshot(repo, rev, patterns=[fname]), fname), strength, dev)
    vae = AutoencoderKLFlux2.from_pretrained(snap, subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
    sch = M.MOSSImageScheduler.from_pretrained(snap, subfolder="scheduler")
    sch.set_timesteps(STEPS)
    ts = [float(t) for t in sch.timesteps]
    sg = torch.tensor([float(s) for s in sch.sigmas], dtype=torch.float32)
    assert len(ts) == STEPS, ts

    @torch.no_grad()
    def sample(seed: int, ft: bool):
        x = noise(a.prompt_index, seed)[None].to(dev, torch.float32)
        e = ctx.to(dev).unsqueeze(0)
        mask = torch.ones((1, e.shape[1]), dtype=torch.bool, device=dev)
        for j in range(STEPS):
            if ft:
                (model.enable_adapters if j == 0 else model.disable_adapters)()
            t = torch.tensor(ts[j], dtype=torch.float32, device=dev)
            v = model(x.to(torch.float32), t, e, mask, skip_layers=None).sample.float()
            x = (x.to(torch.float32) + (sg[j + 1] - sg[j]) * v.to(torch.float32)).to(torch.float32)
        return decode(vae, x)[0]

    if a.compare:                                  # the student alone, before the adapter exists
        os.makedirs(os.path.join(a.out, "student"), exist_ok=True)
        for s in seeds:
            sample(s, False).save(os.path.join(a.out, "student", f"{s}.png"))
    info = load_adapter(model, adapter, a.ft_scale)
    os.makedirs(os.path.join(a.out, "rediverse"), exist_ok=True)
    for s in seeds:
        sample(s, True).save(os.path.join(a.out, "rediverse", f"{s}.png"))
    with open(os.path.join(a.out, "rediverse", "settings.json"), "w") as fh:
        json.dump(dict(prompt=a.prompt, seeds=seeds, prompt_index=a.prompt_index, ft_scale=a.ft_scale,
                       base=list(BASE), student_lora=list(STUDENT_LORA), student_lora_modules=n_lora,
                       adapter_source=adapter_src, adapter_modules=info["modules"], steps=STEPS,
                       timesteps=ts), fh, indent=1)
    print(f"[rediverse] wrote {len(seeds)} images to {a.out}/rediverse" + (f" and {a.out}/student" if a.compare else ""))


if __name__ == "__main__":
    main()
