"""A copy of a ReDiverse-FT adapter with lora_B scaled (adapter strength x s), metadata kept + lora_B_scale.

  python -m hunyuan.scale_adapter --src <adapters/rediverse_ft_0000200.safetensors> --scale 0.5 --out <file>
The released file is the step-200 adapter of the CFG-3 run scaled by 0.5 (FT x 0.5): its lora_B tensors are
lora_B x 0.5 in float32 and its metadata says lora_B_scale = 0.5 (rediverse_baked_lora_B_scale in the Hub file), so
it is used at scale 1.0 (the hub script's default --ft-scale).
"""
from __future__ import annotations

import argparse
import os

from rediverse.hub import load_lora_safetensors, save_lora_safetensors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None, help="unused (accepted so every stage takes --device)")
    a = ap.parse_args()
    sd, meta = load_lora_safetensors(a.src)
    assert "lora_B_scale" not in meta, f"{a.src} is already scaled"
    nb = sum(1 for k in sd if k.endswith("lora_B.weight"))
    assert nb == len(sd) // 2 and nb > 0, (nb, len(sd))
    out = {k: (v * a.scale if k.endswith("lora_B.weight") else v) for k, v in sd.items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_lora_safetensors(a.out + ".tmp", out, dict(meta, lora_B_scale=str(a.scale), scaled_from=os.path.basename(a.src)))
    os.replace(a.out + ".tmp", a.out)
    print(f"[scale] {a.src} -> {a.out}: {nb} lora_B x {a.scale}, metadata kept (block {meta.get('block')}, tau "
          f"{meta.get('tau')}, step {meta.get('step')})", flush=True)


if __name__ == "__main__":
    main()
