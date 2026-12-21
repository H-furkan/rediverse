"""ReDiverse-FT LoRA and the ReDiverse-TF injection hook on the HunyuanVideo-1.5 student.

LoRA: peft through diffusers' PeftAdapterMixin, rank 32 / alpha 32, an explicit list of full module names
(target_modules) on blocks 0..l (config.LORA_SUFFIXES; at block l the text-output-only modules are left out). The
adapter weights are float32 in training AND at inference (peft casts the bf16 input to the adapter dtype and the sum
back), so the sampled function is the trained one; the adapter is never merged into the bf16 weights. Released
format: safetensors with keys "<module>.lora_A.weight" / "<module>.lora_B.weight" (module paths of diffusers'
HunyuanVideo15Transformer3DModel, e.g. transformer_blocks.0.attn.to_q) and string metadata; load_adapter asserts
block, tau, variant and the module list against the caller's expectation.
"""
from __future__ import annotations

import re

import torch

from hunyuan import config as C

ADAPTER = "default"


def target_modules(block: int) -> list[str]:
    out = []
    for b in range(block + 1):
        for suf in C.LORA_SUFFIXES:
            if b == block and suf in C.TEXT_ONLY_AT_ANCHOR:
                continue
            out.append(f"transformer_blocks.{b}.{suf}")
    return out


def add_lora(model, block: int, seed: int = None) -> list[torch.nn.Parameter]:
    """Inject the LoRA (float32) on blocks 0..block; returns the trainable parameters in a fixed order.
    With `seed`, torch's CPU and CUDA generators are seeded first (lora_A init)."""
    from peft import LoraConfig
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    tm = target_modules(block)
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=C.LORA_RANK, lora_alpha=C.LORA_ALPHA, lora_dropout=0.0, target_modules=tm,
                                 init_lora_weights=True), adapter_name=ADAPTER)
    names = sorted({re.sub(r"\.lora_[AB]\..*", "", n) for n, _ in model.named_parameters() if ".lora_" in n})
    assert names == sorted(tm), f"LoRA landed on {len(names)} modules, want {len(tm)}: {sorted(set(names) ^ set(tm))[:4]}"
    params = []
    for n, p in sorted(model.named_parameters()):
        if ".lora_" in n:
            p.data = p.data.float()
            p.requires_grad_(True)
            params.append(p)
    assert len(params) == 2 * len(tm), len(params)
    return params


def lora_state(model) -> dict:
    """{"<module>.lora_A.weight": fp32 CPU tensor, ...} (adapter name stripped)."""
    return {n.replace(f".{ADAPTER}.", "."): p.detach().float().cpu().contiguous()
            for n, p in model.named_parameters() if ".lora_" in n}


def load_lora_state(model, sd: dict):
    """Copy a lora_state dict into the injected adapter (every tensor must land)."""
    own = {n.replace(f".{ADAPTER}.", "."): p for n, p in model.named_parameters() if ".lora_" in n}
    assert set(own) == set(sd), f"adapter key mismatch: {sorted(set(own) ^ set(sd))[:4]}"
    with torch.no_grad():
        for k, v in sd.items():
            own[k].copy_(v.to(own[k].dtype))


def save_adapter(path: str, model, meta: dict):
    import os
    from rediverse.hub import save_lora_safetensors
    sd = lora_state(model)
    save_lora_safetensors(path + ".tmp", sd, dict(meta, rank=C.LORA_RANK, alpha=C.LORA_ALPHA, variant=C.VARIANT,
                                                  n_modules=len(sd) // 2, adapter_dtype="float32"))
    os.replace(path + ".tmp", path)


def load_adapter(model, path: str, block: int, tau: int, b_scale: float = 1.0) -> dict:
    """Attach the adapter at `path` to the student (float32 LoRA), asserting its metadata; returns the metadata.
    b_scale != 1 multiplies every lora_B by b_scale (float32) before loading, exactly as hunyuan.scale_adapter
    writes a scaled copy; b_scale == 1 loads the stored tensors untouched.
    The adapter is left DISABLED: the sampler enables it per clip."""
    from rediverse.hub import load_lora_safetensors
    sd, meta = load_lora_safetensors(path)
    assert int(meta["block"]) == block, f"adapter block {meta['block']} != {block}"
    assert int(meta["tau"]) == tau, f"adapter tau {meta['tau']} != {tau}"
    assert meta["variant"] == C.VARIANT, f"adapter variant {meta['variant']} != {C.VARIANT}"
    assert int(meta["rank"]) == C.LORA_RANK and int(meta["alpha"]) == C.LORA_ALPHA, meta
    if b_scale != 1.0:
        sd = {k: (v * b_scale if k.endswith("lora_B.weight") else v) for k, v in sd.items()}
    add_lora(model, block)
    load_lora_state(model, sd)
    nz = sum(1 for k, v in sd.items() if "lora_B" in k and float(v.abs().sum()) > 0)
    assert nz > 0, "every lora_B is zero: untrained adapter"
    model.requires_grad_(False)
    model.disable_adapters()
    print(f"[lora] {path}: block {block} tau {tau}, {len(sd) // 2} modules, {nz} non-zero lora_B, step "
          f"{meta.get('step')}", flush=True)
    return meta


def tf_hook(model, block: int, state: dict):
    """Forward hook on transformer_blocks[block]: at student step 0 (state["step"] == 0) with state["off"] set, the
    video stream becomes h + off; the block's (video, text) tuple is returned. state["off"]: [1, TOKENS, DIM]."""
    def hook(_m, _i, out):
        if state.get("step") != 0 or state.get("off") is None:
            return None
        h, e = out
        return (h + state["off"].to(h.dtype), e)
    return model.transformer_blocks[block].register_forward_hook(hook)
