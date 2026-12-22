---
license: other
license_name: flux-non-commercial-license
license_link: https://huggingface.co/ReDiverse/FLUX.2-klein-9B-ReDiverse/blob/main/LICENSE.md
base_model: black-forest-labs/FLUX.2-klein-9B
base_model_relation: adapter
pipeline_tag: text-to-image
library_name: diffusers
tags:
- lora
- diversity
- distillation
- rediverse
extra_gated_prompt: "FLUX.2 [klein] 9B ReDiverse is a Derivative of FLUX.2 [klein] 9B and is governed by the FLUX Non-Commercial License v2.1 (LICENSE.md). By requesting access you agree to be bound by it, including its non-commercial-use restriction and the content-filtering requirement of Section 2(e)."
extra_gated_button_content: "I agree to the FLUX Non-Commercial License"
---

<p align="center"><img src="https://huggingface.co/spaces/ReDiverse/README/resolve/main/assets/banner.jpg" width="100%" alt="ReDiverse: Restoring Diversity in Distilled Image and Video Generators by Probing Activations"></p>

<p align="center">
  Furkan Horoz<sup>1</sup>, Ozgur Kara<sup>1</sup>, Kaan Oktay<sup>2</sup>, Adil Kaan Akan<sup>2</sup>, Atakan Kara<sup>2</sup>,
  Anand Bhattad<sup>3,†</sup>, James Matthew Rehg<sup>1,†</sup><br>
  <sup>1</sup>University of Illinois at Urbana-Champaign &nbsp;&nbsp; <sup>2</sup>fal &nbsp;&nbsp; <sup>3</sup>Johns Hopkins University<br>
  <sub><sup>†</sup>Equal advising.</sub>
</p>

<p align="center">
  <a href="https://rediverse-distillation.github.io/rediverse-distillation/"><img src="https://img.shields.io/badge/Project-Page-2ea44f.svg" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2611.18550"><img src="https://img.shields.io/badge/arXiv-2611.18550-b31b1b.svg?logo=arxiv" alt="arXiv 2611.18550"></a>
  <a href="https://github.com/H-furkan/rediverse"><img src="https://img.shields.io/badge/GitHub-Code-181717.svg?logo=github" alt="Code on GitHub"></a>
  <a href="https://huggingface.co/ReDiverse"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20ReDiverse-all%20models-ffd21e.svg" alt="All ReDiverse models"></a>
</p>

# FLUX.2 [klein] 9B ReDiverse

ReDiverse for [black-forest-labs/FLUX.2-klein-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B). The distilled student generates 1024² images in 4 steps, but different seeds of
the same prompt give nearly the same picture. Probing its activations against
[FLUX.2 [klein] Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) shows the collapse at `single_transformer_blocks.20` in the first sampling step.
ReDiverse puts the missing variation back at that block:

- **ReDiverse-FT**: `flux2-klein-9b-rediverse.safetensors` (325 MB), a rank-32 LoRA (81.1M parameters, fp32) on blocks 0–28 (transformer_blocks 0–7, single_transformer_blocks 0–20), trained to match FLUX.2 [klein] Base 9B's block-28 activations. It is active in the first of the 4 sampling steps only.
- **ReDiverse-TF**: for each prompt, the top-8 principal directions of FLUX.2 [klein] Base 9B at block 28 over 25 noises; every sample adds a random combination of them (α ~ U[−2, 2]) in the first step. No weights change.

The remaining steps run the student unchanged, so its look is kept.

| | Teacher | 4-step student | This release |
|---|---|---|---|
| | [FLUX.2 [klein] Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B), 50 steps, CFG 4 | [black-forest-labs/FLUX.2-klein-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B), no guidance (distilled) | ReDiverse-FT adapter + ReDiverse-TF steering (α ~ U[−2, 2]) at `single_transformer_blocks.20`, step 1 |

## Results

1024², the same initial noises in every row. Diversity is the mean pairwise distance between the 8 samples of a prompt
(DINO and DreamSim ×100; Vendi raw), higher is more diverse; "gap closed" is the share of the student → teacher DINO gap
recovered (above 100%: more diverse than the teacher on DINO). CLIPScore (×100), HPSv2.1 (×100) and ImageReward measure prompt alignment and quality.

**Held-out**: 12 held-out prompts (a giraffe in the savanna, a chef cooking in a restaurant kitchen, a ballerina on stage, ...) × 8 seeds = 96 images. None of these prompts was used to train the adapter or to pick the released setting.

| | DINO | Vendi | DreamSim | CLIPScore | HPSv2.1 | ImageReward | DINO gap closed |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 [klein] 9B (4 steps) | 46.3 | 1.66 | 15.2 | 31.9 | 32.2 | 1.499 | 0% |
| **+ ReDiverse** (FT + TF ±2) | 55.0 | 2.06 | 21.4 | 31.8 | 31.5 | 1.442 | 130% |
| *FLUX.2 [klein] Base 9B (teacher, 50 steps)* | *53.0* | *2.17* | *25.4* | *32.1* | *30.4* | *1.274* | *100%* |

On these prompts the teacher is only 53.0 − 46.3 = 6.7 DINO points above the student (11.0 on the development prompts below), so the held-out gap-closed percentage is the ratio to a small difference and is noisy; compare the DINO values themselves.

**Development**: 6 GenEval prompts × 8 seeds = 48 images. These prompts were also used to choose the released setting, so these numbers are optimistic.

| | DINO | Vendi | DreamSim | CLIPScore | HPSv2.1 | ImageReward | DINO gap closed |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 [klein] 9B (4 steps) | 50.5 | 2.58 | 21.8 | 28.5 | 28.8 | 0.689 | 0% |
| **+ ReDiverse** (FT + TF ±2) | 61.5 | 3.58 | 31.2 | 28.1 | 27.8 | 0.488 | 100% |
| *FLUX.2 [klein] Base 9B (teacher, 50 steps)* | *61.5* | *3.73* | *35.8* | *28.2* | *27.6* | *0.444* | *100%* |

## Examples

Held-out prompts, seeds 0–3. Rows: FLUX.2 [klein] 9B, **+ ReDiverse**, FLUX.2 [klein] Base 9B (teacher). Each column
starts from the same initial noise. These are the first three of the 12 held-out prompts, not a selection.

| |
|---|
| ![a giraffe in the savanna](https://huggingface.co/spaces/ReDiverse/README/resolve/main/assets/klein9b/s002.jpg) |
| ![a chef cooking in a restaurant kitchen](https://huggingface.co/spaces/ReDiverse/README/resolve/main/assets/klein9b/s008.jpg) |
| ![a ballerina on stage](https://huggingface.co/spaces/ReDiverse/README/resolve/main/assets/klein9b/s010.jpg) |

## Usage

You need [black-forest-labs/FLUX.2-klein-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) and, for the steering, [black-forest-labs/FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) (both gated: accept the FLUX Non-Commercial License on their pages and log in with `hf auth login`), plus `torch`, `diffusers`, `transformers`, `peft` and
`huggingface_hub`. Tested with torch 2.9.1+cu128, diffusers 0.39.0, transformers 5.2.0, peft 0.19.1.

```bash
hf download ReDiverse/FLUX.2-klein-9B-ReDiverse --local-dir FLUX.2-klein-9B-ReDiverse
# adapter + steering (estimates the prompt's teacher directions once, then caches them)
python FLUX.2-klein-9B-ReDiverse/generate_flux2_klein_9b.py --prompt "a photo of a dog" --seeds 0-7 --out out --compare
# adapter only (no teacher download)
python FLUX.2-klein-9B-ReDiverse/generate_flux2_klein_9b.py --prompt "a photo of a dog" --seeds 0-7 --out out --no-tf --compare
```

The script loads the `flux2-klein-9b-rediverse.safetensors` next to it (as after the `hf download` above). `--adapter` takes another copy; a script run on its own downloads the file from this repository at the commit pinned in its `ADAPTER_REVISION`.

This writes `out/rediverse/<seed>.png` and, with `--compare`, seed-matched `out/student/<seed>.png` rendered by the
student alone from the same noise. The steering estimates the prompt's FLUX.2 [klein] Base 9B directions once
(25 rollouts of 10 teacher steps; about 80 s and 21 GiB of GPU memory on one RTX PRO 6000 Blackwell) and caches them per prompt (`--cache`), so later seeds of the same prompt
start at once; `--band` sets the steering strength (released: 2).
`--ft-scale` scales the adapter (1 = the released strength).
Results in bf16 depend on how seeds are batched. On the tested setup above (one RTX PRO 6000 Blackwell) and the default `--batch 4`, the script reproduces our renders pixel for pixel (checked on "a photo of a bench", seeds 0–3); other GPUs or library versions give equivalent but not bit-identical images. Sample `s` starts from the noise of seed
`1000 × index + s`, where `--prompt-index` sets the index (default 0).

## Training details

| | |
|---|---|
| Student | [black-forest-labs/FLUX.2-klein-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B), 4 steps, no guidance (distilled) |
| Teacher | [black-forest-labs/FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B), 50 steps, CFG 4 |
| Collapsed block | `single_transformer_blocks.20` (32 blocks: 8 double-stream + 24 single-stream), found by the step-1 activation probe |
| Teacher forward τ | 10: the forward pass of the 50-step teacher whose output noise level σ is nearest the student's σ after its first step |
| Adapter | LoRA r = 32, α = 32 on the attention and feed-forward projections of blocks 0–28 (transformer_blocks 0–7, single_transformer_blocks 0–20) (138 modules, 81.1M parameters, fp32) |
| Data and optimisation | 100 DiffusionDB captions × 16 noises, 32 pairs per step, 200 steps, AdamW 1e-4, plain MSE, as in the paper |
| Steering | 25 conditional FLUX.2 [klein] Base 9B rollouts per prompt, top-8 directions at block 28, teacher forward 10; α ~ U[−2, 2] per sample and direction |

Code for probing, training, steering and evaluation: [`imgport/`](https://github.com/H-furkan/rediverse/tree/main/imgport) in the ReDiverse repository.

## License

FLUX.2 [klein] 9B ReDiverse is a Derivative of FLUX.2 [klein] 9B and is released under the [FLUX Non-Commercial License v2.1](https://huggingface.co/ReDiverse/FLUX.2-klein-9B-ReDiverse/blob/main/LICENSE.md), the license of [black-forest-labs/FLUX.2-klein-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B): non-commercial use only (Section 2). Any rights to use FLUX.2 [klein] 9B and this Derivative are granted directly to you by Black Forest Labs Inc. under that license (Section 3(a)); we impose no additional terms. Anyone generating images with it must meet Section 2(e) of the license (content filters or output review, and AI disclosure where required by law). The steering also downloads [black-forest-labs/FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B), which is under the same license and gated. [NOTICE](NOTICE) holds the required attribution notice. This is not an official Black Forest Labs product and is not endorsed by Black Forest Labs.

## Citation

```bibtex
@inproceedings{horoz2026rediverse,
  title     = {Restoring Diversity in Distilled Image and Video Generators by Probing Activations},
  author    = {Horoz, Furkan and Kara, Ozgur and Oktay, Kaan and Akan, Adil Kaan and Kara, Atakan
               and Bhattad, Anand and Rehg, James Matthew},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://rediverse-distillation.github.io/rediverse-distillation/}
}
```
