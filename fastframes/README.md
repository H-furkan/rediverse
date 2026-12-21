# ReDiverse on FastFrames-L

> **Licence: research only.** FastFrames-L and its causal teacher (`apple/FastFrames-L`) are released by Apple under the
> [Apple Machine Learning Research Model licence](https://huggingface.co/apple/FastFrames-L/blob/main/LICENSE)
> (`apple-amlr`): use, modification and distribution of the model and of **Model Derivatives** are allowed **for
> non-commercial scientific research only**. The ReDiverse adapter for FastFrames-L
> ([ReDiverse/FastFrames-L-ReDiverse](https://huggingface.co/ReDiverse/FastFrames-L-ReDiverse)), the teacher directions
> and every video made with them are Model Derivatives and fall under the same research-only terms. Apple's code
> ([ml-fastframes](https://github.com/apple-aiml-research/ml-fastframes), Apple Sample Code License; its LingBot parts
> are CC BY-NC-SA 4.0 and are not used here) is **not included** in this repository: this package imports it from your
> own checkout. The repository's Apache-2.0 licence applies to the code in this directory only; it does not change
> the terms of FastFrames-L, of its Model Derivatives or of Apple's code.

Student: [apple/FastFrames-L](https://huggingface.co/apple/FastFrames-L) `fastframes-l/` (revision `d18ec5f0`), a
frame-wise autoregressive Wan2.1-14B with 2 steps per latent frame (t = 1000 -> 833; 4 steps 1000, 937, 833, 625 on
frame 0), a KV refinement network that writes the clean context of each finished frame, and a pixel decoder on the
final-step DiT features. Teacher: the same repository's `fastframes-l-intermediate/causal_teacher/` (stage 1 of the
FF-L recipe, update 1700): the same frame-causal architecture, trained by teacher-forcing flow matching on Wan2.1-14B
ODE latents with 10% empty-prompt dropout. Clips are 81 frames at 832x480, 16 fps (21 latent frames of 1,560 tokens).
Text encoder and VAE: `Wan-AI/Wan2.1-T2V-14B` (revision `a064a6c7`; umT5-XXL, tokenizer, VAE only).

| | value |
|---|---|
| Teacher sampling | frame by frame: 48 Euler steps on `shift(linspace(1, 0, 49)[:-1])`, shift 5 (the consistency-stage grid), BF16-rounded timesteps, CFG 5 against Wan2.1's negative prompt (both branches batched, each with its own KV cache), then a t = 0 pass that writes the clean frame into both caches; Wan2.1 VAE decode |
| Student sampling | Apple's `FastFrames.rollout` (refiner context), noise convention "pregenerated" fed from our seed rule, pixel decoder |
| Probe | first forward (t = 1000) of latent frame 0, conditional only, block outputs (1,560 x 5,120); frames 4 and 12 with a shared clean history (the student's clip) as a check of per-frame collapse |
| Collapsed block l | 32 of 40 (frame-0 probe, 20 GenEval prompts x N = 200: concentration ratio 2.05 -> 2.57 and PR ratio 0.77 -> 0.66 from block 31 to 32) |
| tau | 12 for frame 0 (the student lands at sigma 0.937; the teacher's forward 12 lands at 0.9375); 24 for later frames (0.833) |
| ReDiverse-FT | LoRA r 32 / alpha 32 on self- and cross-attention q/k/v/o and both FFN linears of blocks 0..32 (330 modules, 126.5 M parameters, float32, applied unmerged); active at the student's first forward of latent frame 0 only; MSE to the teacher's conditional block-32 output at forward 12 (CFG 5) from the same frame-0 noise; 100 DiffusionDB captions x 16 noises, 200 steps of 32 pairs |
| ReDiverse-TF | 25 conditional-only teacher rollouts per prompt (no CFG), block 32 at forward 12 of frame 0, top K = 8; alpha ~ U[-band, band] at the student's first forward of frame 0 |
| Released setting | FT at full strength + TF band 4 (the project-page clips) |

That first forward of frame 0 runs the reference (non-fused) path of Apple's code in every student arm (including the
plain student of `--compare` and of the `student` dev arm), so the arms differ only by the intervention. Plain
`FastFrames.rollout`, which uses the fused path there too, gives a numerically different sample of the same model
from the same noise.

## Setup

```bash
git clone https://github.com/apple-aiml-research/ml-fastframes
git -C ml-fastframes checkout a65c59240e01cf1de86197fa771ca09b38cf592a
export FASTFRAMES_CODE=$PWD/ml-fastframes        # imported as `apple_fastframes`; the commit is checked
```

Environment: Apple's pins (Python 3.12, `torch==2.9.1+cu128`, `transformers` 5.x, `tokenizers`, `safetensors`,
`einops`, `ftfy`, `regex`, `numpy`) plus `huggingface_hub`. MP4s are written with Apple's OpenH264 writer
(`fastframes.video`); it downloads Cisco's OpenH264 2.7 on first use, or set `OPENH264_LIBRARY`. Weights are read
from the Hugging Face cache at the pinned revisions (`fastframes-l/*` 31 GB, the causal teacher 57 GB in FP32, the Wan
umT5 encoder, tokenizer and VAE 12 GB); accept Apple's licence on the model page first.

## Generate (released setting)

```bash
# the project-page clips of VBench prompt 30 (FT + TF band 4), and the seed-matched student
python -m fastframes.hub.generate_fastframes --vbench-id 30 --clips 0-3 --out out_fastframes --compare
# any prompt; --prompt-index I seeds the noise, the TF coefficients and the teacher's direction latents
python -m fastframes.hub.generate_fastframes --prompt "a red fox in the snow" --prompt-index 0 --clips 0-3
# adapter only (no teacher download or rollouts)
python -m fastframes.hub.generate_fastframes --prompt "a red fox in the snow" --no-tf
```

The adapter is downloaded from `ReDiverse/FastFrames-L-ReDiverse` (gated) at the commit pinned in the script's
`ADAPTER_REVISION` (or `--adapter PATH`). The TF directions of a prompt
are estimated once with the causal teacher (about 10 min to load the 57 GB FP32 teacher, then about 1 min of rollouts
on one RTX PRO 6000) and cached (`--directions FILE`). One GPU with 80 GB or more: the student rollout peaks at about
65 GB; the direction estimate holds the teacher in bf16 (28.5 GB) and frame-0 activations of 5 latents at a time (the
two are never loaded together); about 16 s per clip after loading.

## Recipe

All commands run from the repository root, on one GPU each. Contexts, banks and directions go to
`<REDIVERSE_DATA>/fastframes-l/` (default `data/`), renders and adapters to `<REDIVERSE_OUT>/fastframes-l/` (default
`outputs/`). `FF_ANCHOR_BLOCK=32` (or `--block 32`) selects l once it is chosen.

```bash
python -m fastframes.encode_prompts                       # umT5 contexts: training captions, dev prompts, probe prompts, negative
python -m fastframes.check                                # parity with FastFrames.rollout, block-path parity, timing
python -m fastframes.check --what ids,noise,fp32          # path identities, noise floor, bf16 vs fp32-master targets
python -m fastframes.probe --arm student; python -m fastframes.probe --arm teacher            # frame 0
python -m fastframes.pick_block                           # ratio table + ratios.png; choose l by eye
python -m fastframes.pick_block --block 32 --write        # <REDIVERSE_DATA>/fastframes-l/anchor_block.txt
python -m fastframes.build_targets                        # 1,600 frame-0 targets (16 MB each), CFG 5
python -m fastframes.train                                # adapters + resume.pt every 50 steps
python -m fastframes.estimate_directions                  # dev prompts, conditional-only rollouts
python -m fastframes.generate --arm teacher; python -m fastframes.generate --arm student
python -m fastframes.generate --arm rediverse --band 4 --name rediverse_b4   # the released setting on the dev set
```

`generate.py` renders the arms `teacher`, `student`, `rediverse_ft`, `rediverse_tf` and `rediverse` (FT + TF) on the
dev prompts (VBench 10, 30, 60, 120, 160, 180 x 8 clips); `--lora-scale` scales the FT strength, `--band` the TF band,
`--intervene-frames` the latent frames whose first forward is changed (default 0). It checks that the adapter's
metadata and the direction files name the run's site (block l, forward 12, frame 0).

Seeds: clip k of VBench prompt i starts from `clip_noise(wan_eval_seed(i, k))` (the Wan 2.1 rule's initial latent,
followed by the student's 3 x 21 re-noising draws from the same CPU generator); training noise (ci, ni) is latent
frame 0 of the Wan-layout draw of `train_noise_seed(ci, ni)`; TF latents use `wan_direction_seed(i, j)`, j = 100..124,
frame 0; TF coefficients `tf_alphas(i, k, 8, band)` (`rediverse/seeds.py`).

GPU figures (RTX PRO 6000 Blackwell 96 GB): student load 85 s, 16 s per clip, peak 65 GB; teacher load 607 s from a
network file system, 536 s per full clip (21 frames x 48 steps x CFG), peak 80 GB; target bank 78 s per caption
(2 h 20 min); training 27 s per step (1 h 35 min); directions about 62 s per prompt after the teacher load.
