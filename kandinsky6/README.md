# ReDiverse on Kandinsky 6.0 Pro (FastGen-PDD, 8 steps)

Student: [kandinskylab/Kandinsky-6.0-FastGen-PDD](https://huggingface.co/kandinskylab/Kandinsky-6.0-FastGen-PDD) @ `71d07c9a`
(parallel-decoding distillation in NVIDIA FastGen: 8 steps, no CFG; every step predicts the velocities of 8 intervals of the
native 64-interval shift-5 grid with one output head each and applies them together). The repository holds the transformer only.
Teacher: [kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers) @
`7be18aed` (60 fused video and audio blocks, 30.2 B parameters, flow Euler 50 steps, shift 5, CFG 5 against the pipeline's
default negative prompt). Its text encoders (Qwen2.5-VL, CLIP), video VAE, audio VAE and vocoder serve both. Clips are 121 frames
at 864×480, 24 fps, with a 44.1 kHz soundtrack (video latent [1, 16, 31, 60, 108], 50,220 video tokens; audio latent
[1, 40, 218]). Both model cards state the MIT license. Revisions are pinned in `kandinsky6/config.py`; the files are fetched into
the Hugging Face cache at those revisions.

| | value |
|---|---|
| collapsed block l | `visual_transformer_blocks.55` of 60, video stream (its 50,220 rows) |
| probe at l (student / teacher, step 1, N = 100, 10 prompts) | concentration 1.59 (1.46 at block 54; no other block adds as much), total variance 1.47, participation ratio 0.93 |
| teacher forward tau | 6 of 50 (lands at σ 0.97345; the student's first step lands at 0.97222) |
| ReDiverse-FT target | teacher rolled 5 steps with CFG 5 from the student's initial noise, then the conditional forward 6 to block 55 |
| ReDiverse-FT adapter | LoRA r = 32, α = 32, float32, on the video stream of blocks 0..55 (self- and cross-attention `to_query/to_key/to_value/out_layer`, `feed_forward.net.0.proj`, `feed_forward.net.2`): 560 modules, 190.8 M parameters; active in sampling step 1 only, applied unmerged |
| ReDiverse-TF (optional) | K = 8 directions from N = 25 conditional-only teacher rollouts per prompt (block 55 at forward 6); α_k ~ U[−band, band] added to block 55's video rows in step 1 |
| released setting | FT at strength 1, no TF |

**The block.** With N = 100 noises the participation ratio cannot exceed 99. In blocks 40 to 56, where the student departs
from the teacher, the teacher is already close to that cap (above 94), so the ratio can hardly show the drop seen in the
other models. Block 55 comes from the concentration ratio alone (`pick_block.py`), which is weaker evidence. A test before
training supports it: replacing the student's block-55 rows in step 1 with the teacher's closed 113 ± 26 % of the DINO gap on
the two prompts with the largest gap (8 clips each).

## Setup

The student and the teacher repository on the Hub are gated with automatic approval: open both pages
([student](https://huggingface.co/kandinskylab/Kandinsky-6.0-FastGen-PDD),
[teacher](https://huggingface.co/kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers)) once while logged in, agree to the conditions
there, and run `hf auth login` (installed with the requirements below) before the first download.

```bash
bash kandinsky6/setup_fastgen.sh       # FastGen 21ac80c7 in third_party/FastGen-k6, plus one configuration file
python3.12 -m venv venvs/kandinsky6 && source venvs/kandinsky6/bin/activate
pip install -r envs/requirements-kandinsky6.txt
python -m kandinsky6.check             # optional: the whole package on a tiny random model; 2 min on 16 CPU cores, no download
```

Both networks and both samplers are FastGen's, unmodified. The student's card imports
`fastgen.configs.experiments.Kandinsky6.config_pdd_t2va`, which FastGen does not contain at this commit; the overlay in
`fastgen_overlay/` adds that one file, built from the values on the card, and changes nothing else. Versions: Python 3.12,
torch 2.10.0 (CUDA 12.8), diffusers 0.42.1, transformers 5.15.0, peft 0.20.0, and the system ffmpeg with libx264.

Downloads: 70 GB for the student and 90 GB for the teacher repository. FastGen builds the student from the teacher's
transformer, so that transformer (70 of the 90 GB) is downloaded even if you only generate. Data go to
`<REDIVERSE_DATA>/kandinsky6-pdd/` and outputs to `<REDIVERSE_OUT>/kandinsky6-pdd/` (defaults `./data`, `./outputs`).

| File | Role |
|---|---|
| `config.py` | model ids and pinned revisions, geometry, the released recipe (`ANCHOR_BLOCK = 55`, `TAU = 6`), paths |
| `model.py` | loading, text contexts, noises, the samplers, the student's first step and the teacher's forward τ up to block l, decoding |
| `lora.py` | the ReDiverse-FT LoRA with its first-step gate, the ReDiverse-TF offset, checkpointing with block inputs in host memory |
| `check.py` | CPU check of every stage against written-out computations on a tiny random model |
| `encode_prompts.py` | Qwen2.5-VL + CLIP contexts |
| `probe.py`, `pick_block.py` | per-block variance probe of teacher and student at the student's first step, ratio table |
| `build_targets.py` | ReDiverse-FT target bank |
| `train.py` | ReDiverse-FT training (torchrun data parallel) |
| `estimate_directions.py` | ReDiverse-TF directions per prompt |
| `generate.py` | clips of every arm on VBench prompts (teacher, student, `ft`, `ft05`, `tf2/tf4`, `rd2/rd4`) |
| `hub/generate_kandinsky6_pdd.py` | the released model on any prompt |

## Released model

```bash
python -m kandinsky6.hub.generate_kandinsky6_pdd --prompt "a red fox running through fresh snow" --clips 0-3 --compare --out out_k6
# prompt and seeds of the second example on the model card
python -m kandinsky6.hub.generate_kandinsky6_pdd --prompt "A robot riding a bicycle on the beach" --prompt-index 610 --clips 0,1,2,3 --compare --out out_k6
```

The first call downloads the adapter from `ReDiverse/Kandinsky-6.0-FastGen-PDD-ReDiverse`; `--adapter PATH` takes a local
file. `--vbench-id i` uses VBench prompt i with prompt index i, `--prompt TEXT --prompt-index I` does the same for any text.
Clip k starts from the seed 1,000,000 + 100,003 i + k; the audio noise is one per prompt index, so the clips of a prompt
share it. `--compare` also writes the student alone from the same noises. Peak GPU memory is 67 GiB and host memory about 80
GB; a clip takes 103 s on an H100 or 128 s on an RTX PRO 6000 plus 15 to 20 s of decoding, after 2 to 7 min of loading.
Outputs: `<out>/rediverse/i<I>_k<k>.{pt,mp4}` and `<out>/student/`. From the same text context, an H100 and an H200 gave
bit-identical latents in the clips we compared; an RTX PRO 6000 gave another clip from the same seed. The script encodes the
prompt on your GPU, and small differences there can change the clip too.

The adapter was trained on the video stream. The audio stream carries no adapter, but it is coupled to the video, so the soundtrack
changes too. We did not evaluate the sound.

## Recipe

The commands follow the recipe of the released adapter; the defaults of `config.py` are its values. Times are for one 96 GB
RTX PRO 6000 Blackwell.

```bash
python prompts/download_train_captions.py                                 # prompts/train_captions.txt (the first 50 are used)
python -m kandinsky6.encode_prompts --set neg,dev,probe,train,vbench      # text contexts; 17 GiB of GPU memory
python -m kandinsky6.generate --arm teacher --shard 0 --num-shards 8      # ... shards 1-7; 26 min per clip
python -m kandinsky6.generate --arm student                               # 126 s per clip
python -m kandinsky6.probe --arm teacher                                  # 10 prompts x 100 noises, 60 min per prompt
python -m kandinsky6.probe --arm student                                  # 35 min per prompt
python -m kandinsky6.pick_block                                           # ratio table; l = 55
python -m kandinsky6.build_targets --shard 0 --num-shards 8               # ... shards 1-7; 19 GPU-hours, 170 GB of files
torchrun --standalone --nproc_per_node 8 -m kandinsky6.train              # 200 steps, 118 GPU-hours, 77 GiB per GPU
python -m kandinsky6.generate --arm ft --adapter outputs/kandinsky6-pdd/train/b55_k6/adapters/rediverse_ft_0000200.safetensors
python -m kandinsky6.estimate_directions                                  # only for the TF arms: 39 min and 3.3 GB per prompt
python -m kandinsky6.generate --arm tf4
```

**What has been run.** The numbers on this page come from our research code; this package is its public version. On a small
random model both give bit-identical targets, directions, adapters and clips. On the real weights we ran the released script
in a fresh environment on an H100, for one prompt and one seed, with and without the adapter: from our stored text encoding
it gives the final latents of our clips bit for bit, from its own text encoding the same scenes with small differences in
detail. The probe, the target bank and the training have not been run from this package on the real weights.

**How the released adapter was trained.** The step function, data order and optimizer are those of `train.py`, but the 32
pairs of a step were shared among up to 8 single-GPU jobs through a job queue instead of `torchrun`. The research version of
`train.py` ran step 1 on one GPU and gave the same loss as that run to the last digit, and the gradient norm within 1.5e-4.
On the tiny model, two ranks of `train.py` equal one within 3e-8, and stopping and resuming changes no bit. No `torchrun` run
has done all 200 steps. The mean loss of 25 steps fell from 535 (steps 1 to 25) to 271 (steps 176 to 200).

**Memory.** Without the measures in `lora.py`, training runs out of memory on a 96 GB card. The checkpointed block inputs are kept in
pinned host memory, and the LoRA gradients are computed in chunks; outputs and gradients stay the same. Training peaks at 77 GiB
allocated and 79 GiB reserved, so an 80 GB card is too tight for it. Generation peaks at 67 GiB and the target bank at 64 GiB.

## Held-out test

48 VBench prompts (3, 9, 15, …, 285) × 4 clips per row, none of them used for training or for the choice of the setting;
prompts 9 and 279 are variants of a development prompt, and 129 and 171 share a word with a training caption. Same initial
noise per clip in both rows. The teacher was not rendered on these prompts.

| arm | DINO | Vendi | V-JEPA | CLIPScore | temporal consistency | saturation |
|---|---:|---:|---:|---:|---:|---:|
| student | 36.2 | 2.16 | 15.4 | 28.29 | 0.973 | 0.426 |
| **FT (released)** | 41.9 | 2.32 | 16.5 | 28.25 | 0.959 | 0.405 |

DINO rises by 5.7 ± 1.9 points (one standard error over the prompts); it is higher on 35 of the 48 prompts. We had fixed the
test before rendering: a gain of at least two standard errors, with text alignment, temporal consistency and colour within
limits. ReDiverse passes it. Temporal consistency only just holds: TCons is 0.9588, the limit is at least 0.9584 (the
student's value minus 0.015). Much of the gain comes from a few prompts: without the 5 with the largest gains it is 3.0 ±
1.6. The V-JEPA change of +1.1 ± 0.7 is less than two standard errors.

In one count by eye on the first, middle and last frame of every clip, with the two sets swapped at random for each prompt,
19 of 192 ReDiverse clips and 13 of 192 student clips miss something that the prompt names. Without the 11 prompts on which
ReDiverse misses more, the DINO gain is 3.8 ± 1.9. This count was made after the result was known and is not part of the
test.

## Development results

VBench prompts 10, 30, 60, 120, 160, 180 × 8 clips, the same initial noise per clip in the student and ReDiverse rows. The released
setting was chosen on these clips, so its numbers are optimistic. DINO: 1 − mean pairwise cosine similarity of DINOv2-B features over 16
frames (×100); V-JEPA: the same for V-JEPA 2 clip embeddings; saturation: mean HSV saturation.

| arm | DINO | share of the gap | Vendi | V-JEPA | CLIPScore | temporal consistency | saturation |
|---|---:|---:|---:|---:|---:|---:|---:|
| teacher | 36.2 | 100 % | 2.72 | 18.3 | 29.52 | 0.952 | 0.400 |
| student | 24.5 | 0 % | 2.26 | 14.6 | 29.69 | 0.982 | 0.414 |
| **FT (released)** | 31.6 | 61 % | 2.69 | 15.0 | 29.20 | 0.972 | 0.370 |
| FT × 0.5 | 26.7 | 19 % | 2.38 | 14.3 | 29.25 | 0.976 | 0.382 |
| TF band 2 | 26.7 | 19 % | 2.39 | 14.4 | 29.47 | 0.977 | 0.431 |
| TF band 4 | 37.3 | 110 % | 3.08 | 17.7 | 28.93 | 0.964 | 0.452 |
| FT + TF band 2 | 38.2 | 117 % | 3.03 | 16.3 | 29.03 | 0.961 | 0.431 |
| FT + TF band 4 | 44.2 | 168 % | 3.36 | 17.3 | 28.78 | 0.947 | 0.466 |

- **The 61 % overstates the effect.** On prompts 120 and 180 the student is already as diverse as the teacher, yet FT adds 5 and 16 DINO
  points there. On the other four prompts FT closes 29 % of the gap (student 20.3, FT 25.8, teacher 39.0).
- FT was chosen by a rule fixed before the sweep: the largest share of the gap among the arms that keep CLIPScore within 0.5 of the
  student and keep temporal consistency and colour within limits. FT + TF band 2, TF band 4 and FT + TF band 4 lose too much CLIPScore,
  TF band 2 is slightly too saturated. Some clips of the TF arms show split screens, dark bars or floating people.
- V-JEPA hardly changes with FT (+0.4 of a gap of 3.7).
