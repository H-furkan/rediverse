---
license: apache-2.0
base_model: Tongyi-MAI/Z-Image-Turbo
base_model_relation: adapter
pipeline_tag: text-to-image
library_name: diffusers
tags:
- lora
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

# Z-Image-Turbo ReDiverse

ReDiverse for [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo). The distilled student generates 1024² images in 9 steps, but different seeds of
the same prompt give nearly the same picture. Probing its activations against
[Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) shows the collapse at `layers.26` in the first sampling step.
The teacher, Z-Image, is the SFT sibling of Z-Image-Turbo, not the model Z-Image-Turbo was distilled from.
ReDiverse puts the missing variation back at that block:

- **ReDiverse-FT**: `z-image-turbo-rediverse.safetensors` (306 MB), a rank-32 LoRA (76.5M parameters, fp32) on blocks 0–26 (layers), trained to match Z-Image's block-26 activations. It is active in the first of the 9 sampling steps only. The file is stored at the released strength, the one behind the results below (lora_B already ×0.5); load it at scale 1.
- **ReDiverse-TF**: for each prompt, the top-8 principal directions of Z-Image at block 26 over 25 noises; every sample adds a random combination of them (α ~ U[−2, 2]) in the first step. No weights change.

The remaining steps run the student unchanged, so its look is kept.

| | Teacher | 9-step student | This release |
|---|---|---|---|
| | [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) (SFT sibling, not the distillation teacher), 50 steps, CFG 4 | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), no guidance (distilled) | ReDiverse-FT adapter at half strength + ReDiverse-TF steering (α ~ U[−2, 2]) at `layers.26`, step 1 |

## Results

1024², the same initial noises in every row. Diversity is the mean pairwise distance between the 8 samples of a prompt
(DINO and DreamSim ×100; Vendi raw), higher is more diverse; "gap closed" is the share of the student → teacher DINO gap
recovered (above 100%: more diverse than the teacher on DINO). CLIPScore (×100), HPSv2.1 (×100) and ImageReward measure prompt alignment and quality.

**Held-out**: 12 held-out prompts (a giraffe in the savanna, a chef cooking in a restaurant kitchen, a ballerina on stage, ...) × 8 seeds = 96 images. None of these prompts was used to train the adapter or to pick the released setting.

| | DINO | Vendi | DreamSim | CLIPScore | HPSv2.1 | ImageReward | DINO gap closed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Z-Image-Turbo (9 steps) | 42.3 | 1.61 | 13.0 | 31.7 | 30.3 | 1.220 | 0% |
| **+ ReDiverse** (FT ×0.5 + TF ±2) | 50.9 | 1.73 | 16.9 | 32.0 | 30.2 | 1.067 | 60% |
| *Z-Image (teacher, 50 steps)* | *56.8* | *2.37* | *26.2* | *31.5* | *30.0* | *1.074* | *100%* |

**Development**: 6 GenEval prompts × 8 seeds = 48 images. These prompts were also used to choose the released setting, so these numbers are optimistic.

| | DINO | Vendi | DreamSim | CLIPScore | HPSv2.1 | ImageReward | DINO gap closed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Z-Image-Turbo (9 steps) | 48.0 | 2.71 | 18.1 | 28.1 | 28.2 | 0.488 | 0% |
| **+ ReDiverse** (FT ×0.5 + TF ±2) | 60.6 | 3.40 | 32.3 | 29.0 | 27.4 | 0.340 | 71% |
| *Z-Image (teacher, 50 steps)* | *65.6* | *3.77* | *36.4* | *28.3* | *27.2* | *0.389* | *100%* |

## Examples

Held-out prompts, seeds 0–3. Rows: Z-Image-Turbo, **+ ReDiverse**, Z-Image (teacher). Each column
starts from the same initial noise. These are the first three of the 12 held-out prompts, not a selection.

| |
|---|
| ![a giraffe in the savanna](https://huggingface.co/spaces/ReDiverse/README/resolve/main/assets/zimage/s002.jpg) |
| ![a chef cooking in a restaurant kitchen](https://huggingface.co/spaces/ReDiverse/README/resolve/main/assets/zimage/s008.jpg) |
| ![a ballerina on stage](https://huggingface.co/spaces/ReDiverse/README/resolve/main/assets/zimage/s010.jpg) |

## Usage

You need [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) and, for the steering, [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image), plus `torch`, `diffusers`, `transformers`, `peft` and
`huggingface_hub`. Tested with torch 2.9.1+cu128, diffusers 0.39.0, transformers 5.2.0, peft 0.19.1.

```bash
hf download ReDiverse/Z-Image-Turbo-ReDiverse --local-dir Z-Image-Turbo-ReDiverse
# adapter + steering (estimates the prompt's teacher directions once, then caches them)
python Z-Image-Turbo-ReDiverse/generate_z_image_turbo.py --prompt "a photo of a dog" --seeds 0-7 --out out --compare
# adapter only (no teacher download)
python Z-Image-Turbo-ReDiverse/generate_z_image_turbo.py --prompt "a photo of a dog" --seeds 0-7 --out out --no-tf --compare
```

The script loads the `z-image-turbo-rediverse.safetensors` next to it (as after the `hf download` above). `--adapter` takes another copy; a script run on its own downloads the file from this repository at the commit pinned in its `ADAPTER_REVISION`.

This writes `out/rediverse/<seed>.png` and, with `--compare`, seed-matched `out/student/<seed>.png` rendered by the
student alone from the same noise. The steering estimates the prompt's Z-Image directions once
(25 rollouts of 10 teacher steps; about 77 s and 14 GiB of GPU memory on one RTX PRO 6000 Blackwell) and caches them per prompt (`--cache`), so later seeds of the same prompt
start at once; `--band` sets the steering strength (released: 2).
`--ft-scale` scales the adapter (1 = the released strength).
Results in bf16 depend on how seeds are batched. On the tested setup above (one RTX PRO 6000 Blackwell) and the default `--batch 4`, the script reproduces our renders pixel for pixel (checked on "a photo of a bench", seeds 0–3); other GPUs or library versions give equivalent but not bit-identical images. Sample `s` starts from the noise of seed
`1000 × index + s`, where `--prompt-index` sets the index (default 0).

## Training details

| | |
|---|---|
| Student | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), 9 steps, no guidance (distilled) |
| Teacher | [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) (the SFT sibling of Z-Image-Turbo, not the model Z-Image-Turbo was distilled from), 50 steps, CFG 4 |
| Collapsed block | `layers.26` (30 transformer layers), found by the step-1 activation probe |
| Teacher forward τ | 10: the forward pass of the 50-step teacher whose output noise level σ is nearest the student's σ after its first step |
| Adapter | LoRA r = 32, α = 32 on the attention, feed-forward and adaLN projections of blocks 0–26 (layers) (216 modules, 76.5M parameters, fp32) |
| Data and optimisation | 100 DiffusionDB captions × 16 noises, 32 pairs per step, 200 steps, AdamW 1e-4, plain MSE, as in the paper |
| Steering | 25 conditional Z-Image rollouts per prompt, top-8 directions at block 26, teacher forward 10; α ~ U[−2, 2] per sample and direction |

Code for probing, training, steering and evaluation: [`imgport/`](https://github.com/H-furkan/rediverse/tree/main/imgport) in the ReDiverse repository.

## License

Released under the [Apache License 2.0](https://huggingface.co/ReDiverse/Z-Image-Turbo-ReDiverse/blob/main/LICENSE), the license of [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo). The teacher [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) is also Apache-2.0 and is downloaded at inference for the steering. [NOTICE](NOTICE) lists the upstream works.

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
