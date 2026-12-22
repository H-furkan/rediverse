---
license: apache-2.0
base_model: black-forest-labs/FLUX.2-klein-4B
pipeline_tag: text-to-image
library_name: diffusers
tags:
- diversity
- distillation
- rediverse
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

# FLUX.2 [klein] 4B ReDiverse

ReDiverse for [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B). The distilled student generates 1024² images in 4 steps, but different seeds of
the same prompt give nearly the same picture. Probing its activations against
[FLUX.2 [klein] Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) shows the collapse at `single_transformer_blocks.18` in the first sampling step.
ReDiverse puts the missing variation back at that block:

- **ReDiverse-TF**: for each prompt, the top-8 principal directions of FLUX.2 [klein] Base 4B at block 23 over 25 noises; every sample adds a random combination of them (α ~ U[−2, 2]) in the first step. No weights change.

The remaining steps run the student unchanged, so its look is kept.

| | Teacher | 4-step student | This release |
|---|---|---|---|
| | [FLUX.2 [klein] Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B), 50 steps, CFG 4 | [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), no guidance (distilled) | ReDiverse-TF steering only (α ~ U[−2, 2]); no weights at `single_transformer_blocks.18`, step 1 |

## Results

1024², the same initial noises in every row. Diversity is the mean pairwise distance between the 8 samples of a prompt
(DINO and DreamSim ×100; Vendi raw), higher is more diverse; "gap closed" is the share of the student → teacher DINO gap
recovered (above 100%: more diverse than the teacher on DINO). CLIPScore (×100), HPSv2.1 (×100) and ImageReward measure prompt alignment and quality.

**Held-out**: 12 held-out prompts (a giraffe in the savanna, a chef cooking in a restaurant kitchen, a ballerina on stage, ...) × 8 seeds = 96 images. None of these prompts was used to train the adapter or to pick the released setting.

| | DINO | Vendi | DreamSim | CLIPScore | HPSv2.1 | ImageReward | DINO gap closed |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 [klein] 4B (4 steps) | 46.9 | 1.80 | 16.6 | 31.8 | 31.8 | 1.457 | 0% |
| **+ ReDiverse** (TF ±2) | 52.4 | 2.13 | 21.9 | 31.6 | 31.2 | 1.393 | 105% |
| *FLUX.2 [klein] Base 4B (teacher, 50 steps)* | *52.2* | *2.29* | *25.6* | *31.7* | *30.1* | *1.260* | *100%* |

**Development**: 6 GenEval prompts × 8 seeds = 48 images. These prompts were also used to choose the released setting, so these numbers are optimistic.

| | DINO | Vendi | DreamSim | CLIPScore | HPSv2.1 | ImageReward | DINO gap closed |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 [klein] 4B (4 steps) | 50.4 | 2.80 | 21.6 | 29.0 | 28.3 | 0.583 | 0% |
| **+ ReDiverse** (TF ±2) | 57.5 | 3.36 | 30.6 | 28.9 | 27.7 | 0.491 | 104% |
| *FLUX.2 [klein] Base 4B (teacher, 50 steps)* | *57.2* | *3.28* | *32.7* | *29.0* | *28.3* | *0.536* | *100%* |

## Examples

Held-out prompts, seeds 0–3. Rows: FLUX.2 [klein] 4B, **+ ReDiverse**, FLUX.2 [klein] Base 4B (teacher). Each column
starts from the same initial noise. These are the first three of the 12 held-out prompts, not a selection.

| |
|---|
| ![a giraffe in the savanna](https://huggingface.co/spaces/ReDiverse/README/resolve/main/assets/klein/s002.jpg) |
| ![a chef cooking in a restaurant kitchen](https://huggingface.co/spaces/ReDiverse/README/resolve/main/assets/klein/s008.jpg) |
| ![a ballerina on stage](https://huggingface.co/spaces/ReDiverse/README/resolve/main/assets/klein/s010.jpg) |

## Usage

You need [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) and, for the steering, [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B), plus `torch`, `diffusers`, `transformers` and
`huggingface_hub`. Tested with torch 2.9.1+cu128, diffusers 0.39.0, transformers 5.2.0.

```bash
hf download ReDiverse/FLUX.2-klein-4B-ReDiverse --local-dir FLUX.2-klein-4B-ReDiverse
# steering (estimates the prompt's teacher directions once, then caches them)
python FLUX.2-klein-4B-ReDiverse/generate_flux2_klein_4b.py --prompt "a photo of a dog" --seeds 0-7 --out out --compare
```

This writes `out/rediverse/<seed>.png` and, with `--compare`, seed-matched `out/student/<seed>.png` rendered by the
student alone from the same noise. The steering estimates the prompt's FLUX.2 [klein] Base 4B directions once
(25 rollouts of 10 teacher steps; about 47 s and 10 GiB of GPU memory on one RTX PRO 6000 Blackwell) and caches them per prompt (`--cache`), so later seeds of the same prompt
start at once; `--band` sets the steering strength (released: 2).
Results in bf16 depend on how seeds are batched. On the tested setup above (one RTX PRO 6000 Blackwell) and the default `--batch 4`, the script reproduces our renders pixel for pixel (checked on "a photo of a bench", seeds 0–3); other GPUs or library versions give equivalent but not bit-identical images. Sample `s` starts from the noise of seed
`1000 × index + s`, where `--prompt-index` sets the index (default 0).

## Training details

| | |
|---|---|
| Student | [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), 4 steps, no guidance (distilled) |
| Teacher | [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B), 50 steps, CFG 4 |
| Collapsed block | `single_transformer_blocks.18` (25 blocks: 5 double-stream + 20 single-stream), found by the step-1 activation probe |
| Teacher forward τ | 10: the forward pass of the 50-step teacher whose output noise level σ is nearest the student's σ after its first step |
| Steering | 25 conditional FLUX.2 [klein] Base 4B rollouts per prompt, top-8 directions at block 23, teacher forward 10; α ~ U[−2, 2] per sample and direction |

Code for probing, training, steering and evaluation: [`imgport/`](https://github.com/H-furkan/rediverse/tree/main/imgport) in the ReDiverse repository.

## License

Released under the [Apache License 2.0](https://huggingface.co/ReDiverse/FLUX.2-klein-4B-ReDiverse/blob/main/LICENSE), the license of [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B). The teacher [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) is also Apache-2.0 and is downloaded at inference for the steering. [NOTICE](NOTICE) lists the upstream works.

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
