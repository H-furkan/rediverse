"""Shared helpers of the imgport stages: paths, cached text contexts, LoRA and the sampling loop.

A family object F (imgport.pairs.get) provides
  name, text_key, n_blocks, latent_shape, n_img, d_model, dtype (latents), act_dtype (activations), res
  steps[role], guidance[role], anchor_block, tau                       (role in {"teacher", "student"})
  load_text(device) / encode(handle, prompts) -> [ctx]                 contexts are dicts of CPU tensors
  load_transformer(role, device), block_modules(model)                 blocks in execution order
  extract(out) -> image rows [B, N, D]; inject(out, delta) -> out'     (output of one block module)
  forward(model, x, ctx, j, role) -> model output of forward j (conditional)
  cfg(v_c, v_u, g) -> guided output; euler(x, v, j, role) -> x after step j
  forward_to_blocks(model, x, ctx, j, role, blocks, checkpoint) -> {b: image rows}
  load_vae(device), decode(vae, x) -> [PIL.Image]; lora_targets(model, last_block) -> [module names]
"""
from __future__ import annotations

import os

import torch

from rediverse.data import data_root, output_root


# Local Hugging Face caches searched for pinned snapshots: HF_HUB_CACHE (huggingface_hub's default when unset), then any
# further read-only caches in REDIVERSE_HF_CACHES (os.pathsep-separated).
HF_CACHES = tuple(p for p in [os.environ.get("HF_HUB_CACHE") or os.path.join(
    os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface")), "hub")]
    + os.environ.get("REDIVERSE_HF_CACHES", "").split(os.pathsep) if p)


def code_hash() -> str:
    """sha256 (16 hex) over imgport/*.py as read when the process started this stage: recorded in every output's
    metadata, so stages of one job that ran on different code versions can be told apart."""
    import glob
    import hashlib
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.py"))):
        h.update(os.path.basename(f).encode())
        h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


def snapshot_dir(repo: str, rev: str) -> str:
    """Local snapshot folder of a pinned revision. Partial snapshots (allow_patterns downloads) are fine, so this does
    not go through snapshot_download(local_files_only=True), which rejects incomplete snapshots."""
    for cache in HF_CACHES:
        d = os.path.join(cache, "models--" + repo.replace("/", "--"), "snapshots", rev)
        if os.path.isdir(d):
            return d
    raise FileNotFoundError(f"{repo}@{rev} is not in {HF_CACHES}")


class Stop(Exception):
    """Raised by the hook of the deepest requested block: the rest of the forward is not needed."""


# ------------------------------------------------------------------ paths --
def data_dir(F, *parts) -> str:
    return os.path.join(data_root(), F.name, *parts)


def output_dir(F, *parts) -> str:
    return os.path.join(output_root(), F.name, *parts)


def ctx_dir(F, prompt_file: str) -> str:
    """Cached conditional contexts of one prompt file: <REDIVERSE_DATA>/<text_key>/ctx/<file stem>/p{i:03d}.pt."""
    stem = os.path.splitext(os.path.basename(prompt_file))[0]
    return os.path.join(data_root(), F.text_key, "ctx", stem)


def atomic_save(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def ensure_contexts(F, texts: dict, cdir: str, device, prefix: str = "p") -> None:
    """Write <cdir>/{prefix}{idx:03d}.pt for every prompt of {idx: text} not cached yet."""
    missing = [i for i in sorted(texts) if not os.path.exists(os.path.join(cdir, f"{prefix}{i:03d}.pt"))]
    if not missing:
        return
    h = F.load_text(device)
    for i in missing:
        c = F.encode(h, [texts[i]])[0]
        atomic_save(dict(ctx=c, prompt=texts[i], index=i), os.path.join(cdir, f"{prefix}{i:03d}.pt"))
    del h
    torch.cuda.empty_cache()
    print(f"[{F.name}] encoded {len(missing)} prompts -> {cdir}", flush=True)


def load_context(cdir: str, i: int, text: str, prefix: str = "p") -> dict:
    c = torch.load(os.path.join(cdir, f"{prefix}{i:03d}.pt"), map_location="cpu")
    assert c["prompt"] == text, f"ctx {prefix}{i:03d} in {cdir} holds {c['prompt']!r}, expected {text!r}"
    return c["ctx"]


def uncond_context(F, device) -> dict:
    f = os.path.join(data_root(), F.text_key, "uncond.pt")
    if not os.path.exists(f):
        h = F.load_text(device)
        atomic_save(dict(ctx=F.encode(h, [""])[0], prompt=""), f)
        del h
        torch.cuda.empty_cache()
    return torch.load(f, map_location="cpu")["ctx"]


def to_dev(ctx: dict, device, dtype=None) -> dict:
    out = {}
    for k, v in ctx.items():
        if torch.is_tensor(v):
            v = v.to(device)
            if dtype is not None and v.is_floating_point():
                v = v.to(dtype)
        out[k] = v
    return out


# ------------------------------------------------------------------ hooks --
@torch.no_grad()
def hooked_blocks(F, model, run, blocks) -> dict:
    """{b: image rows} of the requested blocks during run(), stopping after the deepest one."""
    mods = F.block_modules(model)
    grab, last = {}, max(blocks)
    hs = []
    for b in blocks:
        def hook(_m, _i, out, _b=b):
            grab[_b] = F.extract(out).detach().clone()
            if _b == last:
                raise Stop
        hs.append(mods[b].register_forward_hook(hook))
    try:
        run()
    except Stop:
        pass
    finally:
        for h in hs:
            h.remove()
    assert set(grab) == set(blocks), (sorted(grab), blocks)
    return grab


@torch.no_grad()
def check_truncation(F, model, ctx, device, role="student", blocks=None) -> float:
    """Max relative difference between F.forward_to_blocks and hooks on the full forward (expect 0)."""
    blocks = blocks or [0, F.n_blocks // 2, F.n_blocks - 1]
    x = torch.randn(2, *F.latent_shape, generator=torch.Generator("cpu").manual_seed(0)).to(device, F.dtype)
    ref = hooked_blocks(F, model, lambda: F.forward(model, x, ctx, 0, role), blocks)
    mine = F.forward_to_blocks(model, x, ctx, 0, role, blocks)
    return max(float((mine[b].float() - ref[b].float()).norm() / ref[b].float().norm()) for b in blocks)


# ------------------------------------------------------------------ LoRA --
FT_ADAPTER = "rediverse"


def linear_targets(model, prefixes: list[str]) -> list[str]:
    """Every nn.Linear under the given module-name prefixes (e.g. 'transformer_blocks.3.')."""
    names = [n for n, m in model.named_modules()
             if isinstance(m, torch.nn.Linear) and any(n.startswith(p) for p in prefixes)]
    return sorted(names)


def attach_lora(model, targets: list[str], rank: int = 32, alpha: int = 32) -> dict:
    """Trainable ReDiverse-FT LoRA (B = 0) on `targets`, fp32 on the bf16 base; everything else frozen."""
    from peft import LoraConfig
    # full module names: peft matches a list entry by equality or by a '.<entry>' suffix, so these are exact
    model.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=list(targets),
                                 init_lora_weights=True), adapter_name=FT_ADAPTER)
    for n, p in model.named_parameters():
        is_ft = "lora_" in n and f".{FT_ADAPTER}." in n
        if is_ft and p.dtype != torch.float32:
            p.data = p.data.float()
        p.requires_grad_(is_ft)
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    return dict(n_modules=len(targets), n_tensors=len(params), n_params=sum(p.numel() for p in params),
                rank=rank, alpha=alpha)


def lora_state_dict(model) -> dict:
    return {n: p.detach().float().cpu().clone() for n, p in model.named_parameters()
            if "lora_" in n and f".{FT_ADAPTER}." in n}


def load_lora(F, model, path: str) -> dict:
    """Attach the adapter recorded in a .safetensors written by imgport.train and load its weights."""
    from safetensors import safe_open
    from safetensors.torch import load_file
    with safe_open(path, "pt") as fh:
        md = fh.metadata() or {}
    rank = int(md.get("rank", 32))
    last = int(md["lora_last"])
    attach_lora(model, F.lora_targets(model, last), rank, rank)
    sd = load_file(path)
    res = model.load_state_dict(sd, strict=False)
    own = {n for n, _ in model.named_parameters() if "lora_" in n and f".{FT_ADAPTER}." in n}
    assert not res.unexpected_keys and own == set(sd), (res.unexpected_keys[:3], len(own), len(sd))
    nzB = sum(float(v.abs().sum()) for k, v in sd.items() if "lora_B" in k)
    assert nzB > 0, "adapter has all-zero lora_B"
    model.requires_grad_(False)
    return dict(path=path, n_tensors=len(sd), sum_abs_B=nzB, lora_last=last, rank=rank)


# ------------------------------------------------------------------ parity --
@torch.no_grad()
def trace_pipeline(pipe, denoiser, k: int, v_of, state_of, **call):
    """Run a diffusers pipeline for its first k steps only and return (v0, states): v0 = the conditional output of the
    first denoiser call, mapped by v_of(output) to the family's forward() convention; states[i] = the latents after
    step i + 1 (callback_on_step_end), mapped by state_of(latents, i) to the family's state convention."""
    outs, states = [], []
    h = denoiser.register_forward_hook(lambda _m, _i, o: outs.append(o) if not outs else None)

    def cb(p, i, t, kw):
        if i < k:
            states.append(state_of(kw["latents"].detach().float().clone(), i))
        if i == k - 1:
            p._interrupt = True                       # the remaining steps are skipped (each loop checks interrupt)
        return {}
    try:
        pipe(callback_on_step_end=cb, callback_on_step_end_tensor_inputs=["latents"], output_type="latent", **call)
    finally:
        h.remove()
    return v_of(outs[0]), states


# ------------------------------------------------------------------ sampling --
@torch.no_grad()
def rollout(F, model, x, ctx, uctx, role: str, g: float, n_forwards: int):
    """n_forwards guided steps of `role`'s schedule from x (forwards 1..n_forwards), Euler updates as F.euler."""
    for j in range(n_forwards):
        v = F.forward(model, x, ctx, j, role)
        if g and uctx is not None:
            v = F.cfg(v, F.forward(model, x, uctx, j, role), g)
        x = F.euler(x, v, j, role)
    return x
