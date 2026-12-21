"""HunyuanVideo-1.5 480p T2V teacher / lightx2v 4-step student: ids, pinned revisions, geometry, the ReDiverse recipe.

Teacher   HunyuanVideo-1.5 480p_t2v (diffusers port of tencent/HunyuanVideo-1.5 transformer/480p_t2v):
          flow Euler 50 steps on shift5(linspace(1, 0, 51)[:-1]), CFG 6 against "" (the README's table and the
          pipeline default), fp32 timesteps (official / LightX2V semantics), bf16 latents (pipeline semantics).
Student   lightx2v/Hy1.5-Distill-Models hy1.5_t2v_480p_lightx2v_4step.safetensors: full bf16 weights in the
          native Tencent layout (converted with hunyuan.convert), 4 steps at timesteps [1000, 750, 500, 250] of the
          shift-5 1000-step grid (LightX2V HunyuanVideo15StepDistillScheduler; configs/hunyuan_video_15/
          hunyuan_video_t2v_480p_distill.json, unchanged since the release commit 753a494c), guidance 1.
          The HF card's example says sample_shift 9.0: rendered only as the side arm `student_s9`.
Geometry  81 frames (the student's contract; the teacher card defaults to 121), 16 fps, 480 x 848 (480p 16:9
          bucket of the diffusers image processor, target size 640), latent [1, 32, 21, 30, 53] = 33,390 tokens.

Every CLI default of the hunyuan package reads its value from here; the defaults are the released setting
(collapsed block 43, teacher forward tau 12, CFG-3 target bank, FT x 0.5, TF band 4).
"""
from __future__ import annotations

import os

from rediverse import data as _data

BACKBONE = "hunyuan15"            # data/ and outputs/ directory name

# ------------------------------------------------------------------- models --
TEACHER_REPO = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v"
TEACHER_REVISION = "286be7ce72277246578a3e3cc2487e95ddae5bcf"       # fp32 DiT, Qwen2.5-VL-7B, ByT5 glyph, VAE
STUDENT_REPO = "lightx2v/Hy1.5-Distill-Models"
STUDENT_REVISION = "7b9085bb910387ab5edd834b95bfc9f830f8e4c9"
STUDENT_FILE = "hy1.5_t2v_480p_lightx2v_4step.safetensors"          # native keys, 1793 bf16 tensors, 8.327 B
STUDENT_N_TENSORS = 1793
OFFICIAL_REPO = "tencent/HunyuanVideo-1.5"                            # licence + native configs (provenance only)
OFFICIAL_REVISION = "9b49404b3f5df2a8f0b31df27a0c7ab872e7b038"
LIGHTX2V_COMMIT = "e574493231fc019abe70f6e7727902ea45e59474"          # LightX2V code of the student's sampler

N_BLOCKS = 54                     # double-stream (MMDiT) blocks, no single-stream blocks
DIM = 2048
TEXT_LEN, TEXT_DIM = 1000, 3584   # Qwen2.5-VL hidden_states[-3] after crop_start 108
TEXT2_LEN, TEXT2_DIM = 256, 1472  # ByT5 glyph encoder (zeros + zero mask when the prompt has no quoted text)
CROP_START = 108
VISION_TOKENS, VISION_DIM = 729, 1152   # SigLIP slots; zeros (and masked) for T2V

# ----------------------------------------------------------------- geometry --
FRAMES = 81
FPS = 16
HEIGHT, WIDTH = 480, 848
LATENT_CHANNELS = 32
LATENT_SHAPE = (LATENT_CHANNELS, (FRAMES - 1) // 4 + 1, HEIGHT // 16, WIDTH // 16)   # (32, 21, 30, 53)
TOKENS = LATENT_SHAPE[1] * LATENT_SHAPE[2] * LATENT_SHAPE[3]                          # 33,390

# ----------------------------------------------------------------- sampling --
TEACHER_STEPS = 50
TEACHER_SHIFT = 5.0
TEACHER_GUIDANCE = 6.0
NEG_PROMPT = ""                   # README default negative prompt; the pipeline encodes it as " "
STUDENT_STEP_LIST = (1000, 750, 500, 250)
STUDENT_SHIFT = 5.0
STUDENT_SHIFT_CARD = 9.0          # the HF card's example value (side arm student_s9)
ARMS = {                          # base arms: (model, sampler, shift)
    "teacher": ("teacher", "teacher", TEACHER_SHIFT),
    "student": ("student", "student", STUDENT_SHIFT),
    "student_s9": ("student", "student", STUDENT_SHIFT_CARD),
}

# -------------------------------------------------------------- prompt sets --
DEV_PROMPTS = (10, 30, 60, 120, 160, 180)        # VBench-300 indices of the development set (no quoted text)
PAGE_EXTRA_PROMPTS = (0, 20, 80, 150, 170, 240)  # the six further VBench prompts of the project page (split "more6")
DEV_CLIPS = 8

# --------------------------------------------------------------- ReDiverse --
VARIANT = "hy15-480p_t2v/lightx2v-4step/shift5"   # recorded in banks, adapters and direction files
# Collapsed block l (paper App. A): the probe's largest concentration-ratio step (1.66 -> 1.96, +0.29) with the
# participation-ratio ratio falling 0.91 -> 0.84; from block 43 on the student stays >= 1.69x more concentrated.
ANCHOR_BLOCK = 43
# tau: the teacher forward whose sigma_out is nearest the student's sigma after step 1 (0.9375): forward 12
# (0.94660 -> 0.94059, err +0.00309); forward 13 (0.94059 -> 0.93434, err -0.00316) is the runner-up 7e-5 behind.
# Asserted against the real schedules by hunyuan.model.check_tau (bank, train, directions, generate).
TAU = 12
TF_DIRECTION_FORWARD = TAU        # TF directions at the FT target forward
# Teacher CFG of the tau - 1 guided bank steps. The released adapter was trained on a CFG-3 bank: the CFG-6
# teacher is about 2.4x more saturated than the student, and FT learns its block-l statistics; CFG 3 keeps the
# teacher's diversity at the CFG-6 level with far less saturation. Bank / run directories carry a _g<cfg> suffix
# whenever the bank CFG differs from the teacher's sampling CFG (6).
GUIDANCE_BANK = 3.0

# ReDiverse-FT: bank of 100 captions x 8 noises (ni 0..7 of the standard seed rule; 141 MB per entry, 113 GB).
# The recipe of rediverse.data is otherwise unchanged: 200 steps of 4 captions x 8 noises, so every pair is used
# 8 times (4 with the standard 16 noises).
NOISES_PER_CAPTION = 8
LORA_RANK = _data.LORA_RANK       # 32
LORA_ALPHA = _data.LORA_ALPHA     # 32
# Both MMDiT streams on blocks 0..l; at block l itself the four modules that only write the text stream (which
# the video-row loss never reads) are left out: 12 modules per block, 8 at l (524 modules at l = 43).
LORA_SUFFIXES = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
                 "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_add_out",
                 "ff.net.0.proj", "ff.net.2", "ff_context.net.0.proj", "ff_context.net.2")
TEXT_ONLY_AT_ANCHOR = ("attn.add_q_proj", "attn.to_add_out", "ff_context.net.0.proj", "ff_context.net.2")
TRAIN_STEPS = _data.STEPS         # 200
SAVE_EVERY = 50
LOG_EVERY = 5
TRAIN_SEED = 0

# ReDiverse-TF
N_DIRECTION_SAMPLES = 25
N_DIR = 8

# Inference arms on the shift-5 student: (FT adapter on, TF band). The released setting is "rd4" with the step-200
# adapter of the CFG-3 run at strength 0.5 (lora_B x 0.5, hunyuan.scale_adapter): PAGE_FT_SCALE, PAGE_TF_BAND.
SWEEP_ARMS = {"ft": (True, 0.0), "tf2": (False, 2.0), "tf4": (False, 4.0), "rd2": (True, 2.0), "rd4": (True, 4.0),
              "rd3": (True, 3.0)}
PAGE_ARM = "rd4"
PAGE_FT_SCALE = 0.5
PAGE_TF_BAND = 4.0


# -------------------------------------------------------------------- paths --

def data_dir(*parts: str) -> str:
    """$REDIVERSE_DATA/hunyuan15/<parts> (default ./data)."""
    return os.path.join(_data.data_root(), BACKBONE, *parts)


def output_dir(*parts: str) -> str:
    """$REDIVERSE_OUT/hunyuan15/<parts> (default ./outputs)."""
    return os.path.join(_data.output_root(), BACKBONE, *parts)


def ctx_path(kind: str, idx: int | None = None) -> str:
    """Text context file: 'vbench' v{idx:03d}, 'train' p{10000+idx:05d}, 'probe' g{idx:03d}, 'neg'."""
    if kind == "neg":
        return data_dir("ctx", "neg.pt")
    tag = {"vbench": "v", "train": "p", "probe": "g"}[kind]
    name = f"{tag}{10000 + idx:05d}.pt" if kind == "train" else f"{tag}{idx:03d}.pt"
    return data_dir("ctx", kind, name)


def set_dir(arm: str, split: str = "dev") -> str:
    """Output set of an arm: <out>/hunyuan15/<split>/<arm>/{videos,latents,meta.json}."""
    return output_dir(split, arm)


def _gtag(guidance: float) -> str:
    return "" if guidance == TEACHER_GUIDANCE else f"_g{guidance:g}"


def target_dir(block: int, tau: int = TAU, guidance: float = GUIDANCE_BANK) -> str:
    """ReDiverse-FT target bank: <data>/hunyuan15/targets/f81_b{l}_s{tau}_n{noises}[_g{cfg}]/p{10000+ci}_i{ni:03d}.safetensors
    (the suffix when the bank's teacher CFG differs from the sampling CFG 6; the released bank is ..._g3)."""
    return data_dir("targets", f"f{FRAMES}_b{block}_s{tau}_n{NOISES_PER_CAPTION}{_gtag(guidance)}")


def direction_dir(block: int, k: int = TF_DIRECTION_FORWARD) -> str:
    """ReDiverse-TF direction files v{idx:03d}.pt."""
    return data_dir("directions", f"b{block}_k{k}_f{FRAMES}")


def train_dir(block: int, tau: int = TAU, guidance: float = GUIDANCE_BANK) -> str:
    """ReDiverse-FT run: config.json, adapters/rediverse_ft_{step:07d}.safetensors, resume.pt."""
    return output_dir("train", f"b{block}_s{tau}{_gtag(guidance)}")
