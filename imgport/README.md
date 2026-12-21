# imgport: ReDiverse on further distilled image students

One set of stage scripts for every teacher / student pair, with the model-specific code in one module per family.
The recipe is the Krea 2 port's (`krea2/`), unchanged: gap gate → step-1 probe → collapsed block ℓ and teacher step τ →
teacher target bank → ReDiverse-FT LoRA (200 steps) → ReDiverse-TF directions → evaluation.

| pair (`--pair`) | family module | student | teacher | ℓ | τ | released setting |
|---|---|---|---|---|---|---|
| `flux2klein4b` | `flux2klein.py` | FLUX.2-klein-4B (4 steps, no CFG) | FLUX.2-klein-base-4B (50 steps, CFG 4) | 23 | 10 | TF, α ~ U[−2, 2] |
| `flux2klein9b` | `flux2klein.py` | FLUX.2-klein-9B (4 steps, no CFG) | FLUX.2-klein-base-9B (50 steps, CFG 4) | 28 | 10 | FT + TF ±2 |
| `zimageturbo` | `zimage.py` | Z-Image-Turbo (9 forwards, no CFG) | Z-Image (50 steps, CFG 4) | 26 | 10 | FT ×0.5 + TF ±2 |

The MOSS-Image port (`mosssft8`: MOSS-Image-SFT + the lodestones 8-step DMD LoRA) lives in [`imgw/`](../imgw), which
reuses these stages. Released models and their stand-alone inference scripts: [`hub/`](hub) and
[huggingface.co/ReDiverse](https://huggingface.co/ReDiverse) (`FLUX.2-klein-4B-ReDiverse`, `FLUX.2-klein-9B-ReDiverse`,
`Z-Image-Turbo-ReDiverse`). FLUX.2-klein-9B and its base are under the FLUX Non-Commercial License (gated on Hugging
Face).

## Stages

All commands from the repository root, with `REDIVERSE_DATA` / `REDIVERSE_OUT` set (default `./data`, `./outputs`) and
the pinned model revisions in the local Hugging Face cache (`core.HF_CACHES`: `HF_HUB_CACHE`, plus any read-only caches
listed in `REDIVERSE_HF_CACHES`).

```bash
# parity with the diffusers pipeline (fp32; first output and states after steps 1..5 must agree to ~1e-5)
IMGPORT_FP32=1 python -m imgport.generate --pair flux2klein4b --check
# gap gate: 6 GenEval prompts x 8 seeds, student and teacher
python -m imgport.generate --pair flux2klein4b --arm student --prompt-ids 0,11,17,27,28,34 --num-samples 8 --out-dir <out>/preview_student
# step-1 probe (N = 200, 20 prompts), then rediverse.probe_report
python -m imgport.probe --pair flux2klein4b --arm teacher --n 200 --ram-gb 100
# teacher target bank at (l, tau), ReDiverse-FT training, ReDiverse-TF directions
python -m imgport.build_targets --pair flux2klein4b --blocks 23 --k 10
torchrun --nproc_per_node 2 -m imgport.train --pair flux2klein4b --block 23 --k 10 --run b23_mse
python -m imgport.estimate_directions --pair flux2klein4b --blocks 23 --k 10 --prompt-ids 0-99
# the five arms: teacher, student, rediverse_ft, rediverse_tf, rediverse
python -m imgport.generate --pair flux2klein4b --arm rediverse --block 23 --adapter <run>/adapters/rediverse_ft_0000200.safetensors
```

Evaluation: `evaluation/image/` (DINO, Vendi, DreamSim, CLIPScore; HPSv2.1 and ImageReward).

## A family module provides

`name, text_key, n_blocks, latent_shape, n_img, d_model, dtype (latents), act_dtype (activations), res, steps, guidance,
anchor_block, tau, repos`, and `load_text / encode`, `load_transformer / block_modules / extract / inject`,
`schedule / forward / cfg / euler`, `forward_to_blocks` (truncated forward, checked against hooks on the full forward
before every bank, training and direction run), `load_vae / decode`, `lora_targets`, and for the parity check
`pipeline_trace / pipeline_reference / to_pipeline_latents / from_pipeline_latents`. Every family reproduces its
diffusers pipeline's sampling loop (schedule, timestep casts, CFG form, Euler arithmetic).

Every output records `code` = `core.code_hash()` (sha256 over `imgport/*.py` when the stage started).
