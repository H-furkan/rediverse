# imgw: ReDiverse on MOSS-Image

The [imgport](../imgport) recipe (step-1 probe → collapsed block ℓ and teacher step τ → teacher target bank →
ReDiverse-FT LoRA, 200 steps → evaluation) for MOSS-Image. imgw binds its own pair registry and family module into the
shared stage code of `imgx/` and `imgport/` (imported read-only).

| pair (`--pair`) | student | teacher | ℓ | τ | released setting |
|---|---|---|---|---|---|
| `mosssft8` | [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) + [lodestones/MOSS-Image-SFT-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd) `lora_latest` at 0.7 (unmerged, fp32), 8 steps, CFG 1 | MOSS-Image-SFT, 50 steps, CFG 3 | 40 | 7 | FT |

The family module `moss.py` loads the MOSS-Image pipeline code (`pipeline_moss_image.py`) from the pinned model
snapshot, as `trust_remote_code` would, and reproduces its sampling loop. MOSS runs one sample per forward (`--batch 1`).

```bash
IMGPORT_FP32=1 python -m imgw.generate --pair mosssft8 --check          # parity with the release pipeline
python -m imgw.probe --pair mosssft8 --arm teacher --n 200 --batch-size 1
python -m imgw.probe --pair mosssft8 --arm student --n 200 --batch-size 1
python -m imgw.build_targets --pair mosssft8 --blocks 40 --k 7
torchrun --nproc_per_node 2 -m imgw.train --pair mosssft8 --block 40 --k 7 --run b40_mse
python -m imgw.generate --pair mosssft8 --arm rediverse_ft --adapter <run>/adapters/rediverse_ft_0000200.safetensors \
    --prompt-ids 0,11,17,27,28,34 --num-samples 8 --batch 1
```

Released model and its stand-alone inference script: [`hub/moss_image_dmd`](hub/moss_image_dmd) and
[ReDiverse/MOSS-Image-DMD-ReDiverse](https://huggingface.co/ReDiverse/MOSS-Image-DMD-ReDiverse).
