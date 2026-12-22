---
license: apache-2.0
base_model: OpenMOSS-Team/MOSS-Image-SFT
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

# MOSS-Image DMD ReDiverse

ReDiverse for [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) with the [lodestones/MOSS-Image-SFT-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd) LoRA (`lora_latest.safetensors`, strength 0.7). The distilled student generates 1024² images in 8 steps, but different seeds of
the same prompt give nearly the same picture. Probing its activations against
[MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) shows the collapse at `layers.40` in the first sampling step.
ReDiverse puts the missing variation back at that block:

- **ReDiverse-FT**: `moss-image-dmd-rediverse.safetensors` (290 MB), a rank-32 LoRA (72.5M parameters, fp32) on blocks 0–40 (layers), trained to match MOSS-Image-SFT's block-40 activations. It is active in the first of the 8 sampling steps only.

The remaining steps run the student unchanged, so its look is kept.

| | Teacher | 8-step student | This release |
|---|---|---|---|
| | [MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT), 50 steps, CFG 3 | [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) with the [lodestones/MOSS-Image-SFT-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd) LoRA (`lora_latest.safetensors`, strength 0.7), CFG 1 (no guidance) | ReDiverse-FT adapter at `layers.40`, step 1 |

## Results

1024², the same initial noises in every row. Diversity is the mean pairwise distance between the 8 samples of a prompt
(DINO and DreamSim ×100; Vendi raw), higher is more diverse; "gap closed" is the share of the student → teacher DINO gap
recovered (above 100%: more diverse than the teacher on DINO). CLIPScore (×100), HPSv2.1 (×100) and ImageReward measure prompt alignment and quality.

**Held-out**: 12 held-out prompts (a giraffe in the savanna, a chef cooking in a restaurant kitchen, a ballerina on stage, ...) × 8 seeds = 96 images. None of these prompts was used to train the adapter or to pick the released setting.

| | DINO | Vendi | DreamSim | CLIPScore | HPSv2.1 | ImageReward | DINO gap closed |
|---|---:|---:|---:|---:|---:|---:|---:|
| MOSS-Image-SFT + the 8-step DMD LoRA (8 steps) | 48.2 | 2.13 | 19.6 | 31.5 | 32.8 | 1.297 | 0% |
| **+ ReDiverse** (FT) | 61.6 | 2.72 | 29.2 | 31.3 | 31.9 | 1.213 | 146% |
| *MOSS-Image-SFT (teacher, 50 steps)* | *57.4* | *2.47* | *27.2* | *32.0* | *31.1* | *1.270* | *100%* |

On these prompts the teacher is only 57.4 − 48.2 = 9.2 DINO points above the student (23.6 on the development prompts below), so the held-out gap-closed percentage is the ratio to a small difference and is noisy; compare the DINO values themselves.

**Development**: 6 GenEval prompts × 8 seeds = 48 images. These prompts were also used to choose the released setting, so these numbers are optimistic.

| | DINO | Vendi | DreamSim | CLIPScore | HPSv2.1 | ImageReward | DINO gap closed |
|---|---:|---:|---:|---:|---:|---:|---:|
| MOSS-Image-SFT + the 8-step DMD LoRA (8 steps) | 48.4 | 2.58 | 23.2 | 28.5 | 29.0 | 0.498 | 0% |
| **+ ReDiverse** (FT) | 68.5 | 4.43 | 46.5 | 28.1 | 27.6 | 0.255 | 85% |
| *MOSS-Image-SFT (teacher, 50 steps)* | *72.0* | *5.08* | *48.9* | *27.8* | *26.1* | *0.119* | *100%* |

## Examples

Held-out prompts, seeds 0–3. Rows: MOSS-Image-SFT + the 8-step DMD LoRA, **+ ReDiverse**, MOSS-Image-SFT (teacher). Each column
starts from the same initial noise. These are the first three of the 12 held-out prompts, not a selection.

| |
|---|
| ![a giraffe in the savanna](https://huggingface.co/spaces/ReDiverse/README/resolve/main/assets/moss8/s002.jpg) |
| ![a chef cooking in a restaurant kitchen](https://huggingface.co/spaces/ReDiverse/README/resolve/main/assets/moss8/s008.jpg) |
| ![a ballerina on stage](https://huggingface.co/spaces/ReDiverse/README/resolve/main/assets/moss8/s010.jpg) |

## Usage

You need [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) and [lodestones/MOSS-Image-SFT-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd), plus `torch`, `diffusers`, `transformers`, `peft` and
`huggingface_hub`. Tested with torch 2.9.1+cu128, diffusers 0.42.1, transformers 5.22.2, peft 0.19.1.

```bash
hf download ReDiverse/MOSS-Image-DMD-ReDiverse --local-dir MOSS-Image-DMD-ReDiverse
python MOSS-Image-DMD-ReDiverse/generate_moss_image_dmd.py --prompt "a photo of a dog" --seeds 0-7 --out out --compare
```

The script imports and runs `pipeline_moss_image.py`, MOSS-Image's own pipeline code, from the pinned [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) snapshot (the file `trust_remote_code` would run), so that code executes on your machine. It applies the student LoRA unmerged in fp32 (y = W x + 0.7 (α / r) up(down(x)) on the bf16 transformer): merging it into the bf16 weights would round part of it away. Strength 0.7 is the strength the [lodestones/MOSS-Image-SFT-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd) README recommends for `lora_latest.safetensors`.

The script loads the `moss-image-dmd-rediverse.safetensors` next to it (as after the `hf download` above). `--adapter` takes another copy; a script run on its own downloads the file from this repository at the commit pinned in its `ADAPTER_REVISION`.

This writes `out/rediverse/<seed>.png` and, with `--compare`, seed-matched `out/student/<seed>.png` rendered by the
student alone from the same noise.
`--ft-scale` scales the adapter (1 = the released strength).
Seeds are rendered one at a time. On the tested setup above (one RTX PRO 6000 Blackwell) the script reproduces our renders pixel for pixel (checked on "a photo of a bench", seeds 0–3); other GPUs or library versions give equivalent but not bit-identical images. Sample `s` starts from the noise of seed
`1000 × index + s`, where `--prompt-index` sets the index (default 0).

## Training details

| | |
|---|---|
| Student | [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) with the [lodestones/MOSS-Image-SFT-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd) LoRA (`lora_latest.safetensors`, strength 0.7), 8 steps, CFG 1 (no guidance) |
| Teacher | [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT), 50 steps, CFG 3 |
| Collapsed block | `layers.40` (42 transformer layers), found by the step-1 activation probe |
| Teacher forward τ | 7: the forward pass of the 50-step teacher whose output noise level σ is nearest the student's σ after its first step |
| Adapter | LoRA r = 32, α = 32 on the proj.q/k/v/o, proj.ffn_up_gate, proj.ffn_down of blocks 0–40 (layers) (246 modules, 72.5M parameters, fp32) |
| Data and optimisation | 100 DiffusionDB captions × 16 noises, 32 pairs per step, 200 steps, AdamW 1e-4, plain MSE, as in the paper |

Code for probing, training, steering and evaluation: [`imgw/`](https://github.com/H-furkan/rediverse/tree/main/imgw) in the ReDiverse repository.

## License

Released under the [Apache License 2.0](https://huggingface.co/ReDiverse/MOSS-Image-DMD-ReDiverse/blob/main/LICENSE), the license of [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) and of the student LoRA [lodestones/MOSS-Image-SFT-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd). The teacher is the base model itself (training only). [NOTICE](NOTICE) lists the upstream works.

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
