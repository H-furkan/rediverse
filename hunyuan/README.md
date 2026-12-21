# ReDiverse on HunyuanVideo-1.5 (lightx2v 4-step)

Student: [lightx2v/Hy1.5-Distill-Models](https://huggingface.co/lightx2v/Hy1.5-Distill-Models) `hy1.5_t2v_480p_lightx2v_4step.safetensors`
@ `7b9085bb` (full bf16 weights in the native Tencent layout, 8.33 B, converted to diffusers keys by `hunyuan/convert.py`;
4 steps at timesteps 1000/750/500/250 of the shift-5 grid, i.e. sigmas 1, 0.9375, 0.8333, 0.625, guidance 1).
Teacher: [hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v](https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v)
@ `286be7ce` (54 MMDiT blocks, flow Euler 50 steps, shift 5, CFG 6 against ""). Both share the text encoder
(Qwen2.5-VL-7B + ByT5 glyph encoder), the VAE and the transformer config, which come from the teacher repository.
Clips are 81 frames at 848×480, 16 fps (latent [1, 32, 21, 30, 53], 33,390 video tokens). Revisions are pinned in
`hunyuan/config.py`; the model files are fetched into the Hugging Face cache at those revisions.

**Licence.** HunyuanVideo-1.5 and the lightx2v student are under the Tencent Hunyuan Community License. Its territory
excludes the European Union, the United Kingdom and South Korea, and its Sec. 5(b) forbids using outputs of the model
to improve any other AI model. Everything this package produces (clips, latents, target banks, directions, adapters)
is a Model Derivative or an output under that licence; keep it away from the training data of other model families.
The lightx2v card says Apache-2.0, but its weights are a fine-tune of HunyuanVideo-1.5.

| | value |
|---|---|
| collapsed block l | `transformer_blocks.43` of 54, video stream (the 33,390 video rows of the joint block output) |
| probe at l (student / teacher, step 1, N = 200, 20 prompts) | participation ratio 0.84, total variance 1.63, concentration 1.96 (step from 1.66 at block 42, the largest of the model) |
| teacher forward tau | 12 of 50 (reads σ 0.94660, lands at 0.94059; the student's first step lands at 0.9375; forward 13 is the runner-up by 7e-5) |
| ReDiverse-FT target | teacher rolled 11 steps with **CFG 3** (against "") from the student's initial noise, then the conditional forward 12 to block 43 |
| ReDiverse-FT adapter | LoRA r = 32, α = 32, float32, on both MMDiT streams of blocks 0..43 (`attn.to_q/k/v/to_out.0`, `attn.add_q/k/v_proj`, `attn.to_add_out`, `ff.net.0.proj`, `ff.net.2`, `ff_context.net.0.proj`, `ff_context.net.2`; at block 43 the four text-output-only modules are left out): 524 modules, 102.9 M parameters; active in sampling step 1 only, applied unmerged |
| ReDiverse-TF | K = 8 directions from N = 25 conditional-only teacher rollouts per prompt (block 43 video stream at forward 12); α_k ~ U[−band, band] added to block 43's output in step 1 |
| released setting | FT at strength 0.5 (the step-200 adapter with lora_B × 0.5) + TF band 4 (arm `rd4ft05_b43_s200_g3`) |

Everything runs in one environment: Python 3.12, torch 2.9.1 (CUDA 12.8), diffusers 0.40.0 (`HunyuanVideo15*`),
transformers 5.15.1, peft 0.20.0, accelerate 1.14.0, safetensors 0.8.0, huggingface_hub 1.29.0, and the system
ffmpeg with libx264 (`rediverse.video_io`). These are the versions that rendered the released clips. Data go to
`<REDIVERSE_DATA>/hunyuan15/` and outputs to `<REDIVERSE_OUT>/hunyuan15/` (defaults `./data`, `./outputs`). GPU
figures below are for one 96 GB RTX PRO 6000 Blackwell.

| File | Role |
|---|---|
| `config.py` | model ids and pinned revisions, geometry, schedules, the released recipe (`ANCHOR_BLOCK = 43`, `TAU = 12`, `GUIDANCE_BANK = 3`, `PAGE_FT_SCALE = 0.5`, `PAGE_TF_BAND = 4`), paths |
| `model.py` | loading (student conversion), text contexts, the compacted forward (`denoise`, `forward_to_block`), teacher and student samplers, VAE decode, the seed rule, the tau assertion |
| `convert.py` | native Tencent → diffusers keys (the diffusers v0.40.0 conversion script, which the library does not ship) |
| `lora.py` | the ReDiverse-FT LoRA (peft, float32, unmerged) and the ReDiverse-TF block hook |
| `encode_prompts.py` | Qwen2.5-VL + ByT5 contexts with the pipeline's own `encode_prompt` |
| `check.py` | parity of the forward and both samplers with `HunyuanVideo15Pipeline` (fp32, TF32 off), bf16 timing |
| `probe.py`, `pick_block.py` | per-block variance probe of teacher and student at the student's first step (backbone for `rediverse.probe`), ratio table |
| `build_targets.py` | ReDiverse-FT target bank |
| `train.py` | ReDiverse-FT training (torchrun data parallel) |
| `scale_adapter.py` | lora_B-scaled copy of an adapter (the released strength 0.5) |
| `estimate_directions.py` | ReDiverse-TF directions per prompt |
| `generate.py` | clips of every arm on VBench prompts (teacher, student, `ft`, `tf2/tf4`, `rd2/rd3/rd4`) |
| `hub/generate_hunyuanvideo15.py` | the released model on any prompt: downloads the adapter from `ReDiverse/HunyuanVideo-1.5-lightx2v-ReDiverse` (gated; at the commit pinned in its `ADAPTER_REVISION`, or `--adapter PATH`), estimates (and caches) the prompt's directions with the teacher, renders |

## Two implementation notes

- **Timestep and context.** The forward follows the official Tencent / LightX2V code rather than the diffusers
  pipeline in two places. The timestep stays float32 (its sinusoid is cast to bf16 before the MLP; the pipeline casts t
  to the latent dtype, which rounds it to multiples of 4 near 1000 in bf16). The padded Qwen / ByT5 / SigLIP slots are
  dropped and the blocks run unmasked SDPA instead of diffusers' dense 35k × 35k mask; video tokens never attend to
  masked slots, so this is the same function, 2.9× faster. `python -m hunyuan.check` gates both against the pipeline in
  fp32: first forward 9.2e-7 / 6.0e-7 (teacher cond / uncond) against the pipeline's own batch-1 vs batch-2 floor
  8.9e-7 / 5.9e-7, student 1.26e-5 against 6.0e-6.
- **Unmerged float32 LoRA.** The adapter is never merged into the bf16 weights (a bf16 merge loses a large part of a
  small LoRA delta); peft computes B(A(x)) in float32 and adds it to the bf16 base output, in training and at inference.

## Recipe

The commands below are the ones that produced the released adapter, directions and clips (defaults of `config.py`
equal the released setting, so `--block 43 --guidance 3` may be omitted).

```bash
python prompts/download_train_captions.py                              # prompts/train_captions.txt (100 captions)
python -m hunyuan.encode_prompts --set dev,neg,probe,train,vbench        # contexts (all 300 VBench prompts with vbench)
python -m hunyuan.check                                                   # parity, ~0.5 h, 62 GB peak
python -m hunyuan.generate --arm teacher --shard 0 --num-shards 4         # ... shards 1-3; ~5 min per clip
python -m hunyuan.generate --arm student                                  # ~25 s per clip
```

**Gap.** On VBench prompts 10, 30, 60, 120, 160, 180 × 8 clips (same initial noise per clip for both), pairwise DINOv2
diversity is 44.7 for the teacher and 29.0 for the student (Vendi 3.08 vs 2.38, V-JEPA 2 16.3 vs 7.6, CLIPScore 30.20 vs
29.13).

```bash
P1=0,13,27,34,63,97,131,165,199,205; P2=239,273,313,347,381,415,450,484,518,552   # prompts/probe_video20.txt (GenEval ids)
python -m hunyuan.probe --arm teacher --prompt-ids $P1    # and $P2; the same two for --arm student
# N = 200 noises per prompt, ~25 min per prompt and arm (3.9 h per job of 10 prompts), 150 GB host RAM
python -m hunyuan.pick_block                                              # ratios.tsv / ratios.png; l = 43
python -m hunyuan.build_targets --block 43 --guidance 3 --shard 0 --num-shards 4   # ... shards 1-3; 3.5 h each, 113 GB
torchrun --standalone --nproc_per_node 4 -m hunyuan.train --block 43 --guidance 3  # 4 GPUs, 87.5 s/step, 4.9 h
python -m hunyuan.scale_adapter --src outputs/hunyuan15/train/b43_s12_g3/adapters/rediverse_ft_0000200.safetensors \
    --scale 0.5 --out outputs/hunyuan15/train/b43_s12_g3/adapters_scaled/rediverse_ft_0000200_x0.5.safetensors
python -m hunyuan.estimate_directions --block 43                          # dev prompts; 13.3 min per prompt
python -m hunyuan.estimate_directions --block 43 --prompt-ids 0,20,80,150,170,240
A=outputs/hunyuan15/train/b43_s12_g3/adapters_scaled/rediverse_ft_0000200_x0.5.safetensors
python -m hunyuan.generate --arm rd4 --block 43 --adapter $A --name rd4ft05_b43_s200_g3
python -m hunyuan.generate --arm rd4 --block 43 --adapter $A --name rd4ft05_b43_s200_g3 \
    --prompt-ids 0,20,80,150,170,240 --split more6
```

Training: step-1 gradient norm 0.023, loss 0.0169 → 0.0051, block-43 residual (caption 0, noise 0) relative L2
0.474 → 0.263, student/teacher spread on caption 0 1.20 → 0.71. The FT target bank uses CFG 3 rather than the teacher's
sampling CFG 6: the CFG-6 teacher is 2.4× more saturated than the student and FT learns its block-43 statistics; CFG 3
keeps the teacher's diversity (DINO 39.4 vs 39.5 on 2 clips per prompt) with far fewer saturated pixels (5.8 % vs
15.2 % above saturation 0.8). Adapter strength 0.5 trades a little diversity for colour.

| arm (dev set, 6 × 8 clips) | DINO | share of the gap | Vendi | V-JEPA 2 | CLIPScore | temporal consistency | saturation |
|---|---:|---:|---:|---:|---:|---:|---:|
| teacher | 44.7 | 100 % | 3.08 | 16.3 | 30.20 | 0.931 | 0.389 |
| student | 29.0 | 0 % | 2.38 | 7.6 | 29.13 | 0.954 | 0.165 |
| FT (×1) | 37.3 | 53 % | 2.93 | 12.9 | 28.88 | 0.944 | 0.269 |
| FT ×0.5 + TF band 4 (released) | 44.5 | 98 % | 3.40 | 12.7 | 29.04 | 0.932 | 0.345 |

## Released model

```bash
python -m hunyuan.hub.generate_hunyuanvideo15 --vbench-id 30 --clips 0-3 --compare --out out_hy
python -m hunyuan.hub.generate_hunyuanvideo15 --prompt "a red fox running through fresh snow" --clips 0-3
```

`--vbench-id i` uses VBench prompt i with prompt index i, which seeds the initial noise of clip k, the TF
coefficients and the teacher's direction latents, so the clips equal the project-page clips of that prompt;
`--prompt TEXT --prompt-index I` does the same for any text. The adapter file
`hunyuanvideo-1.5-lightx2v-rediverse.safetensors` holds the 1,048 tensors `transformer_blocks.{i}.<module>.lora_{A,B}.weight`
(float32) with lora_B × 0.5 baked in (metadata `rediverse_baked_lora_B_scale = 0.5`), so the default `--ft-scale` is
0.5 / 0.5 = 1. TF directions are estimated with the teacher on first use (25 rollouts, about 13 min plus the teacher
load, 1.1 GB per prompt in `~/.cache/rediverse/directions/hunyuanvideo15/`, or `--directions FILE`); `--no-tf` skips
the teacher entirely. Outputs: `<out>/rediverse/i<I>_k<k>.{mp4,pt}`, with `--compare` also `<out>/student/`.
