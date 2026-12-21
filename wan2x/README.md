# wan2x: ReDiverse for distilled Wan video students

ReDiverse ([arXiv:2611.18550](https://arxiv.org/abs/2611.18550)) for five few-step Wan video students beyond
the paper's Wan2.1-14B port (`wan/`). Each student gets a ReDiverse-FT adapter (a rank-32 LoRA trained to match
one block of its teacher) and/or ReDiverse-TF directions (the teacher's top-8 principal directions at that
block). Both act at one site of the student's sampler only, and the rest of the rollout is unchanged.

| Hub script | Student (sampler) | Teacher | Site | Project-page setting | Adapter repo |
|---|---|---|---|---|---|
| `generate_dmad` | DMAD-Wan2.1-1.3B (4-step rCM re-noise loop) | Wan2.1-T2V-1.3B | step 1 of 4, block 27, teacher forward 9 | FT x 0.5 + TF band 2 | `ReDiverse/DMAD-Wan2.1-1.3B-ReDiverse` |
| `generate_sforce` | Self-Forcing-1.3B (autoregressive, official pipeline) | Wan2.1-T2V-1.3B | chunk 1, step 1, block 27, forward 8 | FT + TF band 2 | `ReDiverse/Self-Forcing-1.3B-ReDiverse` |
| `generate_krea` | Krea Realtime 14B (autoregressive, Modular Diffusers) | Wan2.1-T2V-14B | block 1, step 1, block 37, forward 7 | FT x 0.5 + TF band 4 | `ReDiverse/Krea-Realtime-14B-ReDiverse` |
| `generate_causvid14` | CausVid-14B (autoregressive, CausVid sampler) | Wan2.1-T2V-14B | chunk 1, step 1, block 35, forward 9 | FT + TF band 4 | `ReDiverse/CausVid-14B-ReDiverse` |

The fifth student, FastWan2.2-TI2V-5B (`fastwan_s2.py`, below), is a research port: its adapter is not part of
the release and it has no hub script.

The teacher forward ("tau") is the teacher's UniPC-50 forward whose output noise level is nearest the student's
noise level after the site step. The hub scripts pin the student and teacher revisions. Each script's docstring
(`--help`) gives the details of its model.

## Setup

- Use the `video` environment from [`envs/README.md`](../envs/README.md): diffusers 0.40, transformers 5.x,
  peft 0.20 and `ffmpeg` with libx264. `envs/requirements-video.txt` pins torch 2.13.0 (CUDA 12.6); the bit-exact
  reproduction checks of the hub scripts ran with torch 2.9.1 (CUDA 12.8), diffusers 0.40.0, transformers 5.15.1,
  peft 0.20.0 and huggingface_hub 1.29.0, the versions each model card lists. Use those to reproduce our videos bit
  for bit.
- Run everything from the repository root (`python -m wan2x...`).
- Models download into the Hugging Face cache on first use.

The autoregressive students also need their official inference code. The repositories import it from your own
checkouts at the pinned commits, which you point to with environment variables:

| Variable | Checkout | Used by |
|---|---|---|
| `SELF_FORCING_CODE` | [guandeh17/Self-Forcing](https://github.com/guandeh17/Self-Forcing) @ `33593df3` (Apache-2.0) | `generate_sforce`, `ar_rd`, `ar_render` |
| `CAUSVID_CODE` | [tianweiy/CausVid](https://github.com/tianweiy/CausVid) @ `adb6a5ec` | `generate_causvid14`, `ar_rd_cv14`, `ar_render` |
| `RCM_CODE` | [NVlabs/rcm](https://github.com/NVlabs/rcm) @ `ed3cb14d` | only `wan2x.check` / `wan2x.parity` (official rCM network) |

**The CausVid code is licensed CC BY-NC-SA 4.0.** This repository does not copy it. It is imported at run time
from your checkout (`$CAUSVID_CODE`), and its license terms apply to your use of it. The Self-Forcing and CausVid
code also needs the packages it imports (e.g. `omegaconf`, `einops`, `easydict`). Krea Realtime loads its pipeline
blocks from its Hub repository (`trust_remote_code`). That code is downloaded from there and is not part of this
repository; the Hub repository is tagged Apache-2.0, but its causal transformer shares code with CausVid
(CC BY-NC-SA 4.0).

The scripts use the following other environment variables:
- `REDIVERSE_CACHE` (default `~/.cache/rediverse`): where the hub scripts cache the estimated teacher directions.
- `REDIVERSE_DATA` (default `data`) and `REDIVERSE_OUT` (default `outputs`): the training pipelines' contexts,
  banks and directions, and their adapters and renders.

## Hub scripts: one prompt, released adapter

```bash
# the project-page clips of VBench prompt 30 (seeds, TF coefficients and directions follow the prompt index)
python -m wan2x.hub.generate_dmad --vbench-id 30 --clips 0-3 --out out_dmad --compare
# any prompt (prompt index 0 unless --prompt-index)
python -m wan2x.hub.generate_dmad --prompt "a red fox running through fresh snow" --clips 0-3
# FT only (no teacher needed), or TF only
python -m wan2x.hub.generate_dmad --prompt "..." --no-tf
python -m wan2x.hub.generate_dmad --prompt "..." --no-ft
```

All four scripts share these options:

| Option | Meaning |
|---|---|
| `--prompt TEXT` / `--prompt-index I` | The prompt text, and the index that seeds everything (default 0). |
| `--vbench-id i` | Use VBench prompt `i` with index `i`. This reproduces the project-page clips of that prompt. |
| `--clips 0-3` | Clip indices `k`. Clip `k`'s noise is `prompt_seed(I, k) = 1000000 + I*100003 + k`. |
| `--adapter PATH` | A local adapter file. By default the file is downloaded from the adapter repo, at the commit pinned in the script's `ADAPTER_REVISION`. |
| `--ft-scale` | Multiplier on `lora_B`. The default gives the page strength. |
| `--no-ft` | Do not use the adapter. |
| `--tf-band B` / `--no-tf` | TF strength (`alpha_k ~ U[-B, B]`, default the page band), or TF off. |
| `--directions FILE` | The prompt's TF directions. If the file is missing, they are estimated with the teacher and cached. |
| `--compare` | Also render the student alone from the same noise. |
| `--out DIR` | Output directory. |

Outputs are `<out>/rediverse/i<I>_k<k>.mp4`, with the float32 latents next to each video as `i<I>_k<k>.pt`, and
`<out>/student/` when `--compare` is given. `<out>/run.json` records the settings, file hashes and the gate log.

Estimating TF directions runs 25 conditional teacher rollouts to forward tau, once per prompt (cached). It takes
about the following on one GPU:
- DMAD: about 4.5 min with the 1.3B teacher;
- Self-Forcing: about 4 min;
- Krea: about 17 min with the 14B teacher;
- CausVid-14B: about 21 min.

Each run records its peak GPU memory in `run.json`.

## DMAD-Wan2.1-1.3B (`config.py`, `model.py`, `bank.py`, `train.py`, `directions.py`, `generate.py`)

**Student.** `ZhengmingYu/DMAD` `wan2.1/dmad_wan2pt1_1pt3B.pth` is converted to the diffusers
`WanTransformer3DModel` layout (`wan2x.model.load_student`). It is sampled with the official DMAD contract:
- RF t = 320/321, 0.93378, 0.76, 0.11;
- re-noise `x <- (1 - t') (x - t v) + t' n`;
- float64 latents, bf16 network, no CFG.

The UMT5 context is the teacher's, and decoding uses the float32 diffusers VAE.

**Site.** Student step 1 (t = 996), block 27, chosen from the probe (`wan2x.probe`, `wan2x.pick`). tau = 9, the
teacher forward 0.94037 -> 0.93190, closest to the student's 0.93378 after step 1.

**ReDiverse-FT.**
- Bank: block-27 targets of the teacher at forward 9 after 8 CFG-5 UniPC steps, from `train_noise(ci, ni)`.
- Training: LoRA r32 / alpha 32 in float32 on blocks 0..27 (attn1 / attn2 q, k, v, out; ffn), MSE on the student's
  step-1 block-27 output, 200 steps x 32 samples.
- The page uses lora_B x 0.5. The released file has that factor baked in (`rediverse_baked_lora_B_scale = 0.5`),
  so the hub default `--ft-scale` is 1.

**ReDiverse-TF.** Band 2, at step 1, block 27. Directions come from 25 conditional rollouts from
`wan_direction_seed(i, j)`, j = 100..124.

```bash
python -m wan2x.probe --arm teacher --family wan2.1-1.3b --n 200 && python -m wan2x.probe --arm student --student dmad-1.3b --n 200
python -m wan2x.bank --student dmad-1.3b --shard 0 --num-shards 4            # one worker per GPU
torchrun --standalone --nproc_per_node 2 -m wan2x.train --student dmad-1.3b
python -m wan2x.directions --student dmad-1.3b                               # dev prompts 10,30,60,120,160,180
python -m wan2x.release scale --src <REDIVERSE_OUT>/wan2.1-1.3b/train/dmad-1.3b_b27/adapters/rediverse_ft_0000200.pth \
    --out <...>/rediverse_ft_0000200_Bx0.5.pth --scale 0.5
python -m wan2x.generate --arm dmad-1.3b --adapter <...>/rediverse_ft_0000200_Bx0.5.pth --tf-band 2 \
    --set-name dmad-1.3b_rd2_b27_s200_Bx0.5                                 # the project-page set (6 prompts x 8 clips)
python -m wan2x.generate --arm dmad-1.3b --set-name dmad-1.3b                # the student alone, same noises
python -m wan2x.release export --src <...>_Bx0.5.pth --out dmad-wan2.1-1.3b-rediverse.safetensors --name DMAD-Wan2.1-1.3B-ReDiverse
```

## FastWan2.2-TI2V-5B (`fastwan_s2.py`)

**Student.** `FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers`, sampled with FastVideo's `DmdDenoisingStage`:
- t = 1000 / 757 / 522 on the shift-8 table;
- x0 = x - sigma v;
- re-noise in bf16, no CFG.

The output is 121 frames at 1280x704, 24 fps.

**Site.** FastWan's first forward is not collapsed. Its diversity loss opens at step 2, so ReDiverse acts at
**student step 2** (t = 757), block 22. tau = 41, the teacher forward 0.55679 -> 0.52464, closest to the
student's 0.52174 after step 2.

**ReDiverse-FT.**
- Bank: 50 captions x 8 noises. The teacher's block-22 output at forward 41 is the target. FastWan's own step-2
  input, from the same noise, is the input.
- Training: the step-1 recipe at step 2 (LoRA r32 / alpha 32 in float32 on blocks 0..22, 200 steps x 32 samples).
- The page uses full strength, FT only. Directions (`dirs`, only for TF) take about 32 min per prompt with the 5B
  teacher.
- GPU memory: rendering needs an 80 GB-class GPU, because the float32 VAE decode of 121 frames at 1280x704 peaks at
  about 50 GB.

```bash
python -m wan2x.fastwan_s2 smoke
python -m wan2x.fastwan_s2 bank --shard 0 --num-shards 4
python -m wan2x.fastwan_s2 train
python -m wan2x.fastwan_s2 render --set-name fastwan-5b_s2_ft_b22_s200 \
    --adapter <REDIVERSE_OUT>/wan2.2-5b/train/fastwan-5b_s2_b22/adapters/rediverse_ft_0000200.pth
python -m wan2x.generate --arm fastwan-5b --set-name fastwan-5b                   # the student alone, same noises
python -m wan2x.fastwan_s2 dirs --prompt-ids 10,30,60                             # only for --tf-band
```

## Autoregressive students (`ar_rd.py`, `ar_rd_krea.py`, `ar_rd_cv14.py`, `ar_render.py`, `krea_render.py`, `ar_hub.py`)

The site is chunk 1 (latent frames 0..2, 4,680 tokens), denoising step 1, with fresh KV caches. FT and TF act in
that one generator call. Every later step and chunk runs the unchanged student. The students run through their
official pipelines with the teacher's UMT5 context. Attention uses `wan2x.sdpa_patch` (exact masked SDPA, so
flash-attn is not needed).

- **Self-Forcing-1.3B**: `guandeh17/Self-Forcing` `CausalInferencePipeline`, 4 steps per chunk. Block 27,
  tau 8, FT + TF band 2.
  ```bash
  python -m wan2x.ar_rd bank --student self-forcing --shard 0 --num-shards 2
  python -m wan2x.ar_rd dirs --student self-forcing
  python -m wan2x.ar_rd train --student self-forcing
  python -m wan2x.ar_render --student self-forcing --set-name self-forcing_rd2_b27_s200 --adapter <adapter> --tf-band 2
  ```
- **Krea Realtime 14B**: the Modular Diffusers pipeline of `krea/krea-realtime-video`, 6 steps. Block 37, tau 7,
  FT at gate 0.5 + TF band 4. The commands are `python -m wan2x.ar_rd_krea smoke-fwd | smoke-train | bank | dirs | train`,
  then `python -m wan2x.krea_render --set-name krea-realtime-14b_rd4_b37_s200_Bx0.5 --adapter <adapter> --ft-scale 0.5 --tf-band 4`.
- **CausVid-14B**: `lightx2v/Wan2.1-T2V-14B-CausVid` in the CausVid repository's AR sampler with a 14B
  `CausalWanModel`. It uses LightX2V's 9-step list (a reconstruction of LightX2V's CausVid inference). Block 35,
  tau 9, FT + TF band 4.
  - Training: `python -m wan2x.ar_rd_cv14 smoke-fwd | smoke-train | bank | dirs | train | best`.
  - Rendering: `python -m wan2x.ar_render --student causvid14 ...`.
  - The CausVid code comes from `$CAUSVID_CODE` (CC BY-NC-SA 4.0, never copied).

## Modules

| Module | Contents |
|---|---|
| `config` | Families (teacher, geometry), students (repo, revision, sampling contract), chosen blocks, paths. |
| `model` | Loaders, UMT5 contexts, schedules and tau, the student samplers (rCM, FastVideo DMD, Euler), teacher activations, VAE decode. |
| `release` | Release adapter layout (`.safetensors` <-> peft names), float32 unmerged LoRA attach, the one-step site gate (`Site`), `scale` / `export` tools. |
| `bidir_hub` | Driver of `hub/generate_dmad.py` (its FastWan spec serves the research port only). |
| `probe`, `pick` | Variance probe and block proposal. |
| `bank`, `train` | ReDiverse-FT target bank and training at step 1. |
| `directions` | ReDiverse-TF directions (also the estimator of `fastwan_s2` and the hub). |
| `generate` | Dev-set renders: teacher, student, ReDiverse arms at step 1. |
| `fastwan_s2` | FastWan's step-2 recipe: bank, directions, training, render, smoke. |
| `check`, `parity`, `official` | CPU smoke test; GPU parity of our samplers against the official networks. |
| `ar_*`, `krea_render`, `sdpa_patch`, `ar_hub` | The autoregressive students. |
