# ReDiverse on MiniMax-H3 PDD

> **Licence: MiniMax H3 Community License.** [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), Alibaba PAI's
> [acceleration LoRA](https://huggingface.co/alibaba-pai/MiniMax-H3-Acc-LoRAs) for it and the ReDiverse adapter
> ([ReDiverse/MiniMax-H3-PDD-ReDiverse](https://huggingface.co/ReDiverse/MiniMax-H3-PDD-ReDiverse), released for research
> purposes) are governed by the
> [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE). Its Applicable
> Territory excludes the European Union, the United Kingdom, the Republic of Korea and the United States of America. It
> does not authorise use outside that territory and has no exception for research. Check that it allows your use before
> you download or run any of these weights. The repository's Apache-2.0 licence applies to the code in this directory
> only.

Student: MiniMax-H3 with Alibaba PAI's 8-step LoRA `MiniMax-H3-FL2VA-Acc-8Step.safetensors`, made with Parallel Decoding
Distillation (PDD, [arXiv:2607.26004](https://arxiv.org/abs/2607.26004)): a rank-64 LoRA on 362 modules and 32 output heads
each for video and audio, 4 of which are fused in every step. Teacher: the same MiniMax-H3 weights without the LoRA, 50
scheduler steps (49 forwards). Neither uses CFG. Clips have 124 frames at 1344x768, 24 fps; the audio stream starts from
one fixed noise per prompt, as in [`h3/`](../h3/README.md), and is not decoded.

| | value |
|---|---|
| Weights | `MiniMaxAI/MiniMax-H3` (revision `42ed227e`) and `alibaba-pai/MiniMax-H3-Acc-LoRAs` (revision `335001fb`), pinned in `h3/config.py` and `h3pdd/config.py` |
| Student sampling | 8 forwards on the 9-point `MiniMaxH3Scheduler` grid (shift 12 for video, 3 for audio); the LoRA is applied by PAI's own `minimax_h3_pdd.py`, imported from that repository |
| Probe | first forward (sigma 1), 4 GenEval prompts x N = 64, video rows: the student / teacher concentration ratio is 1.0 up to block 42, 1.53 at block 43 and 2.01 at block 45 |
| Collapsed block l | `transformer_blocks[45]` of 50, the block of the other MiniMax-H3 students |
| tau | teacher forward 6 (it lands at sigma 0.98851; the student's first step lands at 0.98824) |
| ReDiverse-FT | LoRA r = 32, alpha = 32 on `attn.to_q/k/v/out.0`, `ff.net.0.proj`, `ff.net.2` of blocks 0..45 (276 modules, 153.0 M parameters, float32, applied unmerged); active in the student's first forward only |
| Released setting | ReDiverse-FT at full strength, no ReDiverse-TF |

## Setup

The `video` environment (`envs/requirements-video.txt`) with the system `ffmpeg` (libx264). Our clips were made with torch
2.9.1+cu128, diffusers 0.40.0, transformers 5.15.1 and peft 0.20.0. The first command below also ran in a fresh install of
that file (torch 2.13.0+cu126) on an 80 GB H100: its clips show the same scenes as ours, not the same pixels. All commands
run from the repository root; the weights (about 145 GB) are downloaded into the Hugging Face cache on first use.

## Generate (released setting)

```bash
# the test clips of VBench prompt 87 ("A person is sailing"), with the student alone from the same noise
python -m h3pdd.hub.generate_h3pdd --vbench-id 87 --clips 0-3 --out out_h3pdd --compare
# any prompt; --prompt-index I seeds the noise
python -m h3pdd.hub.generate_h3pdd --prompt "a red fox running through deep snow" --prompt-index 0 --clips 0-3
```

The adapter is downloaded from `ReDiverse/MiniMax-H3-PDD-ReDiverse` (gated) at the commit pinned in the script's
`ADAPTER_REVISION`, or read from `--adapter PATH`. The text encoder, the student and the VAE run one after the other on
one GPU. The student with the adapter peaks at 75.3 GiB and takes about 73 s per clip on an H200 (74.7 GiB and 72 s without
the adapter); nothing else can share an 80 GB card with it. The text encoder (67 GB) passes through host memory on its way
to the GPU.

`h3pdd.generate` writes whole sets of VBench prompts, with several workers if you start several:

```bash
python -m h3.encode_prompts --set vbench --prompt-ids 0,50,100,150,200,250      # text contexts, shared with h3/
python -m h3pdd.generate                                                         # the student alone
python -m h3pdd.generate --name ft --ft minimax-h3-pdd-rediverse.safetensors     # with ReDiverse-FT
```

Clip k of VBench prompt i starts from the seed `1_000_000 + (10000 + i) * 100003 + k` in both, the noise of `h3.generate`,
so `python -m h3.generate --arm teacher` makes the teacher's clips for the same noise.

## Recipe

Data go to `<REDIVERSE_DATA>/minimax-h3-pdd/` (default `data/`), clips and adapters to `<REDIVERSE_OUT>/minimax-h3-pdd/`
(default `outputs/`). Every default is the released recipe.

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m h3pdd.check --what tiny                       # CPU: our sampler against diffusers' and against PDD's definition
python -m h3.encode_prompts --set train                 # text contexts of the 20 training prompts
python -m h3pdd.probe; python -m h3pdd.probe --report   # variance of every block, teacher against student
python -m h3pdd.build_targets                           # 400 teacher targets of 415 MB (166 GB); one worker per GPU
python -m h3pdd.train                                   # 200 steps -> outputs/minimax-h3-pdd/train/b45_k6/adapters/
torchrun --standalone --nproc_per_node 4 -m h3pdd.train # the same on 1, 2, 4 or 8 GPUs of one machine
```

Training: 20 GenEval prompts x 20 latents (those of [`h3/`](../h3/README.md)), 8 pairs per step (4 prompts x 2 latents), 200
steps, AdamW 1e-4, weight decay 0.01, gradient clipping at 10, loss 0.5 * MSE / Var(teacher). The loss falls from 0.59 at
step 1 to 0.36 over steps 161-180.

| measured on one GPU | time | peak GPU memory | host memory |
|---|---:|---:|---:|
| probe, one prompt, both models | 23 min (H200), 28 min (RTX PRO 6000) | | 25 GB |
| one target | 66 s (7.4 GPU-hours for all) | 68.5 GiB | |
| one training pair | 48 s (21.4 GPU-hours for all) | 72.4 GiB | |
| one clip with the adapter | 73 s (H200) | 75.3 GiB | |

The released adapter was trained on several cards at once with a version of this trainer that shares the gradients of
one-GPU jobs through files. On a small random model on CPU the two give the same adapter bit for bit. There, 4 processes
also give the adapter of one process up to rounding. A whole training with `torchrun` on several GPUs has not been run.

**Optional steering (ReDiverse-TF).** `python -m h3pdd.estimate_directions` writes the teacher's top 8 directions of a
prompt (about 28 min and 55 GB of host memory each) and `h3pdd.generate --tf-band B` adds them to block 45 in the first
forward. It is not part of the release: on the 6 development prompts, steering alone did not raise diversity, and steering
on top of the adapter could not be told apart from the adapter alone. With both, the peak is 78.6 GiB.

## Files

| file | role |
|---|---|
| `hub/generate_h3pdd.py` | the released setting for one prompt; a copy is in the Hugging Face repository |
| `config.py` | model ids, pinned revisions, recipe constants, paths |
| `model.py` | loads the student (base, PDD LoRA and heads, with checks) and samples it |
| `arms.py` | ReDiverse-FT and ReDiverse-TF at the first forward; the training forward |
| `generate.py` | clips of the student or an arm on VBench prompts |
| `probe.py` | layer probe and its report |
| `build_targets.py`, `train.py` | target bank and training of ReDiverse-FT |
| `estimate_directions.py` | directions of ReDiverse-TF |
| `check.py` | checks of the student path (CPU: tiny model; GPU: real weights, 96 GB) |
