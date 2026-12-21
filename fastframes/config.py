"""FastFrames-L / its frame-causal teacher: model ids, pinned revisions, geometry and the ReDiverse recipe.

Student   apple/FastFrames-L `fastframes-l/` (dit + KV refiner + pixel decoder): frame-wise autoregressive
          Wan2.1-14B, 2 steps per latent frame (t 1000 -> 833), 4 on frame 0 (1000, 937, 833, 625),
          conditional only, pixel decoder on the final-step DiT features.
Teacher   apple/FastFrames-L `fastframes-l-intermediate/causal_teacher/` (stage 1 of the FF-L recipe, update
          1700): the same frame-causal architecture, trained by teacher-forcing flow matching on Wan2.1-14B
          ODE latents with 10% empty-prompt dropout. Sampled frame by frame with the consistency-stage grid
          (48 Euler steps on shift(linspace(1, 0, 49)[:-1]), shift 5), CFG 5 against Wan2.1's negative prompt,
          clean context written by a t = 0 pass after each frame; decoded with the Wan2.1 VAE.
Site      transformer block l output, the 1,560 tokens of one latent frame (D = 1560 x 5120 = 7.99 M).
FT / TF   act on the student's first forward (t = 1000) of latent frame 0 only.

Apple's code (github.com/apple-aiml-research/ml-fastframes) is not part of this package: it is imported from the
user's checkout at CODE_COMMIT, given by $FASTFRAMES_CODE (or the hub script's --code), as `apple_fastframes`
because this package owns the name `fastframes`.

Every CLI default of the fastframes package reads its value from here.
"""
from __future__ import annotations

import os

from rediverse import data as _data

BACKBONE = "fastframes-l"          # data/ and outputs/ directory name

# ------------------------------------------------------------------- code --
CODE_ENV = "FASTFRAMES_CODE"
CODE_URL = "https://github.com/apple-aiml-research/ml-fastframes"
CODE_COMMIT = "a65c59240e01cf1de86197fa771ca09b38cf592a"

# ----------------------------------------------------------------- models --
REPO = "apple/FastFrames-L"
REVISION = "d18ec5f054bb03f6b8e561a63d52af3142b5b81d"
STUDENT_DIT = "fastframes-l/dit.safetensors"
STUDENT_REFINER = "fastframes-l/kv_refiner.safetensors"
STUDENT_DECODER = "fastframes-l/pixel_decoder.safetensors"
TEACHER_INDEX = "fastframes-l-intermediate/causal_teacher/model.safetensors.index.json"   # FP32, 57.2 GB
WAN_REPO = "Wan-AI/Wan2.1-T2V-14B"          # umT5-XXL encoder + tokenizer + VAE (no DiT weights needed)
WAN_REVISION = "a064a6c71f5be440641209c07bf2a5ce7a2ff5e4"
WAN_FILES = ("config.json", "models_t5_umt5-xxl-enc-bf16.pth", "Wan2.1_VAE.pth", "google/umt5-xxl/*")
WAN_MODEL = "Wan2.1-T2V-14B"
DIM = 5120                          # hidden width of the 40 Wan2.1-14B blocks

# --------------------------------------------------------------- geometry --
FRAMES = 81                         # pixel frames, 16 fps, 832 x 480
FPS = 16
LATENT_FRAMES = 21
LATENT_HW = (60, 104)
FRAME_TOKENS = LATENT_HW[0] * LATENT_HW[1] // 4      # 1,560 tokens per latent frame

# --------------------------------------------------------------- sampling --
STUDENT_FIRST_FRAME_T = (1000.0, 937.0, 833.0, 625.0)
STUDENT_T = (1000.0, 833.0)
TEACHER_LEVELS = 48                 # Euler steps per latent frame (consistency-stage grid)
SHIFT = 5.0
TEACHER_GUIDANCE = 5.0
NEG_PROMPT = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
              "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
              "三条腿，背景人很多，倒着走")
T_FIRST = 1000.0                    # the student's first timestep (both schedules)


# -------------------------------------------------------------- ReDiverse --
def _anchor_default() -> int:
    """FF_ANCHOR_BLOCK, else <REDIVERSE_DATA>/fastframes-l/anchor_block.txt (written after the probe), else -1."""
    if os.environ.get("FF_ANCHOR_BLOCK"):
        return int(os.environ["FF_ANCHOR_BLOCK"])
    p = os.path.join(_data.data_root(), BACKBONE, "anchor_block.txt")
    return int(open(p).read().split()[0]) if os.path.exists(p) else -1


ANCHOR_BLOCK = _anchor_default()   # collapsed block l of the probe (-1: unset)
RELEASE_BLOCK = 32                  # l of the released adapter and of the project-page renders
# tau: the teacher forward whose landing sigma matches the student's first landing. Frame 0: the student
# goes 1000 -> 937 (sigma 0.937); the 48-level grid reaches sigma_12 = 0.9375 after forward 12. Frames >= 1:
# 1000 -> 833, sigma_24 = 0.8333 after forward 24.
TAU_FRAME0 = 12
TAU_LATER = 24


def _sigma(j: int) -> float:
    """sigma_j of the teacher's 48-level grid shift(linspace(1, 0, 49)[:-1]) (sigma_48 = 0)."""
    u = 1.0 - j / TEACHER_LEVELS
    return SHIFT * u / (1.0 + (SHIFT - 1.0) * u)


# the teacher's forward tau lands at sigma_tau, the student's first landing (t / 1000)
assert abs(_sigma(TAU_FRAME0) - STUDENT_FIRST_FRAME_T[1] / 1000.0) < 1e-3, _sigma(TAU_FRAME0)
assert abs(_sigma(TAU_LATER) - STUDENT_T[1] / 1000.0) < 1e-3, _sigma(TAU_LATER)
INTERVENE_FRAMES = (0,)             # latent frames whose first student forward gets FT / TF
LORA_RANK = _data.LORA_RANK         # 32
LORA_ALPHA = _data.LORA_ALPHA       # 32
LORA_TARGETS = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
                "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o", "ffn.0", "ffn.2")
NOISES_PER_CAPTION = _data.NOISES_PER_CAPTION    # 16
TRAIN_STEPS = _data.STEPS                        # 200
SAVE_EVERY = 50
LOG_EVERY = 5
TRAIN_SEED = 0
CHUNK = 4                           # latents of one caption per training forward
N_DIRECTION_SAMPLES = 25
N_DIR = 8
TF_BAND = 2.0                       # the paper's band; the released setting uses 4 (hub/generate_fastframes.py)
DIRECTION_BATCH = 5                 # teacher latents per forward when estimating the TF directions

# -------------------------------------------------------------- dev set --
DEV_PROMPTS = (10, 30, 60, 120, 160, 180)        # VBench-300 indices (prompts/vbench_300.txt)
DEV_CLIPS = 8
ARMS = ("teacher", "student", "rediverse_ft", "rediverse_tf", "rediverse")
FT_ARMS = ("rediverse_ft", "rediverse")
TF_ARMS = ("rediverse_tf", "rediverse")
PROBE_N = 200


# ------------------------------------------------------------------ paths --
_CODE_DIR = None


def set_code_dir(path: str):
    """Use `path` as the ml-fastframes checkout (before the first model.ff() call)."""
    global _CODE_DIR
    _CODE_DIR = path


def code_dir() -> str:
    """The user's ml-fastframes checkout: set_code_dir(), else $FASTFRAMES_CODE."""
    d = _CODE_DIR or os.environ.get(CODE_ENV)
    if not d:
        raise SystemExit(f"set ${CODE_ENV} to a clone of {CODE_URL} at commit {CODE_COMMIT}:\n"
                         f"  git clone {CODE_URL} && git -C ml-fastframes checkout {CODE_COMMIT}\n"
                         f"  export {CODE_ENV}=$PWD/ml-fastframes")
    return os.path.abspath(os.path.expanduser(d))


def data_dir(*parts: str) -> str:
    """$REDIVERSE_DATA/fastframes-l/<parts>."""
    return os.path.join(_data.data_root(), BACKBONE, *parts)


def output_dir(*parts: str) -> str:
    """$REDIVERSE_OUT/fastframes-l/<parts>."""
    return os.path.join(_data.output_root(), BACKBONE, *parts)


def ctx_path(kind: str, idx: int) -> str:
    """Text context file: kind 'train' (p{10000+ci}), 'vbench' (v{idx}), 'geneval' (g{idx})."""
    tag = {"train": "p", "vbench": "v", "geneval": "g"}[kind]
    return data_dir("ctx", kind, f"{tag}{idx:05d}.pt" if kind == "train" else f"{tag}{idx:03d}.pt")


def neg_ctx_path() -> str:
    return data_dir("ctx", "neg.pt")


def anchor_block() -> int:
    if ANCHOR_BLOCK < 0:
        raise RuntimeError("collapsed block l is unset: export FF_ANCHOR_BLOCK=<l> (from the probe; the release uses "
                           f"{RELEASE_BLOCK})")
    return ANCHOR_BLOCK


def target_dir(block: int = None, tau: int = TAU_FRAME0) -> str:
    return data_dir("targets", f"f0_b{block if block is not None else anchor_block()}_s{tau}")


def direction_dir(block: int = None, k: int = TAU_FRAME0) -> str:
    return data_dir("directions", f"f0_b{block if block is not None else anchor_block()}_k{k}")
