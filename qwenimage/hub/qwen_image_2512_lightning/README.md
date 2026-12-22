---
license: apache-2.0
base_model: Qwen/Qwen-Image-2512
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

# Qwen-Image-2512 Lightning ReDiverse

ReDiverse for [Qwen/Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) with the [lightx2v/Qwen-Image-2512-Lightning](https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning) LoRA (`Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors`, strength 1). The distilled student generates 1024² images in 8 steps, but different seeds of
the same prompt give nearly the same picture. Probing its activations against
[Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) shows the collapse at `transformer_blocks.57` in the first sampling step.
ReDiverse puts the missing variation back at that block:

- **ReDiverse-FT**: `qwen-image-2512-lightning-rediverse.safetensors` (821 MB), a rank-32 LoRA (205.3M parameters, fp32) on blocks 0–57 (transformer_blocks), trained to match Qwen-Image-2512's block-57 activations. It is active in the first of the 8 sampling steps only. The file is stored at the released strength, the one behind the results below (lora_B already ×0.5); load it at scale 1.

The remaining steps run the student unchanged, so its look is kept.

| | Teacher | 8-step student | This release |
|---|---|---|---|
| | [Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512), 50 steps, true CFG 4 with the model card's negative prompt | [Qwen/Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) with the [lightx2v/Qwen-Image-2512-Lightning](https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning) LoRA (`Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors`, strength 1), CFG 1 (no guidance) | ReDiverse-FT adapter at half strength at `transformer_blocks.57`, step 1 |

## Results

1024², the same initial noises in every row. Diversity is the mean pairwise distance between the 8 samples of a prompt
(DINO and DreamSim ×100; Vendi raw), higher is more diverse; "gap closed" is the share of the student → teacher DINO gap
recovered (above 100%: more diverse than the teacher on DINO). CLIPScore (×100), HPSv2.1 (×100) and ImageReward measure prompt alignment and quality.

**Held-out**: 12 held-out prompts (a giraffe in the savanna, a chef cooking in a restaurant kitchen, a ballerina on stage, ...) × 8 seeds = 96 images. None of these prompts was used to train the adapter or to pick the released setting.

| | DINO | Vendi | DreamSim | CLIPScore | HPSv2.1 | ImageReward | DINO gap closed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen-Image-2512 + the Lightning 8-step LoRA (8 steps) | 42.1 | 1.58 | 12.9 | 31.5 | 33.2 | 1.404 | 0% |
| **+ ReDiverse** (FT ×0.5) | 47.3 | 1.75 | 15.8 | 31.5 | 33.1 | 1.367 | 71% |
| *Qwen-Image-2512 (teacher, 50 steps)* | *49.5* | *1.99* | *20.1* | *31.4* | *32.4* | *1.350* | *100%* |

**Development**: 6 GenEval prompts × 8 seeds = 48 images. These prompts were also used to choose the released setting, so these numbers are optimistic.

| | DINO | Vendi | DreamSim | CLIPScore | HPSv2.1 | ImageReward | DINO gap closed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen-Image-2512 + the Lightning 8-step LoRA (8 steps) | 43.3 | 2.51 | 19.4 | 27.9 | 29.5 | 0.500 | 0% |
| **+ ReDiverse** (FT ×0.5) | 52.2 | 3.30 | 27.9 | 28.0 | 29.2 | 0.566 | 82% |
| *Qwen-Image-2512 (teacher, 50 steps)* | *54.2* | *3.10* | *30.5* | *27.6* | *27.9* | *0.384* | *100%* |

## Examples

Held-out prompts, seeds 0–3. Rows: Qwen-Image-2512 + the Lightning 8-step LoRA, **+ ReDiverse**, Qwen-Image-2512 (teacher). Each column
starts from the same initial noise. These are the first three of the 12 held-out prompts, not a selection.

| |
|---|
| ![a giraffe in the savanna](https://huggingface.co/spaces/ReDiverse/README/resolve/main/assets/qwen2512/s002.jpg) |
| ![a chef cooking in a restaurant kitchen](https://huggingface.co/spaces/ReDiverse/README/resolve/main/assets/qwen2512/s008.jpg) |
| ![a ballerina on stage](https://huggingface.co/spaces/ReDiverse/README/resolve/main/assets/qwen2512/s010.jpg) |

## Usage

You need [Qwen/Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) and [lightx2v/Qwen-Image-2512-Lightning](https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning), plus `torch`, `diffusers`, `transformers`, `peft` and
`huggingface_hub`. Tested with torch 2.9.1+cu128, diffusers 0.43.0, transformers 5.24.0, peft 0.22.0.

```bash
hf download ReDiverse/Qwen-Image-2512-Lightning-ReDiverse --local-dir Qwen-Image-2512-Lightning-ReDiverse
python Qwen-Image-2512-Lightning-ReDiverse/generate_qwen_image_2512_lightning.py --prompt "a photo of a dog" --seeds 0-7 --out out --compare
```

The script loads the `qwen-image-2512-lightning-rediverse.safetensors` next to it (as after the `hf download` above). `--adapter` takes another copy; a script run on its own downloads the file from this repository at the commit pinned in its `ADAPTER_REVISION`.

This writes `out/rediverse/<seed>.png` and, with `--compare`, seed-matched `out/student/<seed>.png` rendered by the
student alone from the same noise.
`--ft-scale` scales the adapter (1 = the released strength).
Results in bf16 depend on how seeds are batched. On the tested setup above (one RTX PRO 6000 Blackwell) and the default `--batch 4`, the script reproduces our renders pixel for pixel (checked on "a photo of a bench", seeds 0–3); other GPUs or library versions give equivalent but not bit-identical images. Sample `s` starts from the noise of seed
`1000 × index + s`, where `--prompt-index` sets the index (default 0).

## Training details

| | |
|---|---|
| Student | [Qwen/Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) with the [lightx2v/Qwen-Image-2512-Lightning](https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning) LoRA (`Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors`, strength 1), 8 steps, CFG 1 (no guidance) |
| Teacher | [Qwen/Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512), 50 steps, true CFG 4 with the model card's negative prompt |
| Collapsed block | `transformer_blocks.57` (60 transformer blocks), found by the step-1 activation probe |
| Teacher forward τ | 4: the forward pass of the 50-step teacher whose output noise level σ is nearest the student's σ after its first step |
| Adapter | LoRA r = 32, α = 32 on the attention (image and text streams) and both MLPs of blocks 0–57 (transformer_blocks) (696 modules, 205.3M parameters, fp32) |
| Data and optimisation | 100 DiffusionDB captions × 16 noises, 32 pairs per step, 200 steps, AdamW 1e-4, plain MSE, as in the paper |

Code for probing, training, steering and evaluation: [`qwenimage/`](https://github.com/H-furkan/rediverse/tree/main/qwenimage) in the ReDiverse repository.

## License

Released under the [Apache License 2.0](https://huggingface.co/ReDiverse/Qwen-Image-2512-Lightning-ReDiverse/blob/main/LICENSE), the license of [Qwen/Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) and of the student LoRA [lightx2v/Qwen-Image-2512-Lightning](https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning). The teacher is the base model itself (training only). [NOTICE](NOTICE) lists the upstream works.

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
