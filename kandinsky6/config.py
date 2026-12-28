"""Kandinsky 6.0 Pro teacher / FastGen-PDD 8-step student: ids, pinned revisions, geometry, the ReDiverse recipe.

Student   kandinskylab/Kandinsky-6.0-FastGen-PDD: Kandinsky 6.0 Pro (60 fused video + audio blocks, 30.2 B parameters) with
          its video and audio output projections widened to 64 PDD heads, one per interval of the native 64-step shift-5 base
          grid. 8 steps (each covers 8 base intervals and fuses their heads), no CFG. The repository holds the transformer
          only.
Teacher   kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers: 50 Euler steps, shift 5, CFG 5 against the pipeline's default negative
          prompt. Its text encoders (Qwen2.5-VL, CLIP), video VAE (HunyuanVideo), audio VAE and vocoder (MMAudio) serve both.
Code      NVlabs/FastGen at FASTGEN_COMMIT, prepared by kandinsky6/setup_fastgen.sh: both networks and both samplers run
          unmodified.
Geometry  864 x 480, 121 frames, 24 fps: video latent [1, 16, 31, 60, 108], 50,220 video tokens, audio latent [1, 40, 218].

Every CLI default of the kandinsky6 package reads its value from here; the defaults are the released setting (collapsed block
55, teacher forward tau 6, CFG-5 target bank, ReDiverse-FT at strength 1 in the first of the 8 steps, no ReDiverse-TF).
"""
from __future__ import annotations

import functools
import hashlib
import os
import sys

from rediverse import data as _data

BACKBONE = "kandinsky6-pdd"       # data/ and outputs/ directory name

# ------------------------------------------------------------------- models --
STUDENT_REPO = "kandinskylab/Kandinsky-6.0-FastGen-PDD"
STUDENT_REVISION = "71d07c9a959b81de97adddcd9fb3005fcaf452c3"
TEACHER_REPO = "kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers"
TEACHER_REVISION = "7be18aed6fbd64653c0c4872fddfe4a3e3e109f5"
FASTGEN_COMMIT = "21ac80c78c6cf9b84025ce1443f4c71544a6aaff"
FASTGEN_CONFIG = "fastgen/configs/experiments/Kandinsky6/config_pdd_t2va.py"       # the overlay file

N_BLOCKS = 60                     # fused blocks: a video and an audio stream coupled by cross-attention
MODEL_DIM = 4096                  # video stream

# ----------------------------------------------------------------- geometry --
HEIGHT, WIDTH, FRAMES, FPS = 480, 864, 121, 24
LATENT_SHAPE = (1, 16, 31, 60, 108)
TOKENS = 31 * 30 * 54             # 50,220 video tokens (patch 1 x 2 x 2)
AUDIO_CHANNELS, AUDIO_LENGTH, AUDIO_RATE = 40, 218, 44100
MAX_TEXT_TOKENS = 1024

# ----------------------------------------------------------------- sampling --
PDD_HEADS, STUDENT_STEPS, SHIFT = 64, 8, 5.0
TEACHER_STEPS, TEACHER_GUIDANCE = 50, 5.0

# -------------------------------------------------------------- prompt sets --
DEV_PROMPTS = (10, 30, 60, 120, 160, 180)        # VBench-300 indices of the development set
DEV_CLIPS = 8

# --------------------------------------------------------------- ReDiverse --
# Collapsed block l: the largest step of the concentration ratio among the blocks from which on the student stays more
# concentrated than the teacher (the participation ratio is close to its N - 1 cap there, see kandinsky6/pick_block.py).
ANCHOR_BLOCK = 55
# tau: the teacher forward whose sigma_out (0.97345) is nearest the student's sigma after its first step (0.97222).
# Asserted against the real schedules by kandinsky6.model.check_tau.
TAU = 6

# ReDiverse-FT: bank of 50 captions x 8 noises (424 MB per entry, 170 GB). The recipe of rediverse.data is otherwise
# unchanged (200 steps of 4 captions x 8 noises), so every pair is used 16 times.
BANK_CAPTIONS, BANK_NOISES = 50, 8
TRAIN_AUDIO_SEED0 = 444_243       # audio noise of training caption ci: seed 444243 + ci
LORA_RANK, LORA_ALPHA = _data.LORA_RANK, _data.LORA_ALPHA       # 32, 32
# The video stream of fused blocks 0..l: self- and text cross-attention q / k / v / o and both FFN linears (560 modules). The
# audio stream, the audio <-> video cross-attention, the modulations and the PDD heads carry no adapter.
LORA_SUFFIXES = tuple(f"video_dec_block.{a}.{p}" for a in ("self_attention", "cross_attention")
                      for p in ("to_query", "to_key", "to_value", "out_layer")) + \
    ("video_dec_block.feed_forward.net.0.proj", "video_dec_block.feed_forward.net.2")
TRAIN_STEPS = _data.STEPS         # 200
SAVE_EVERY, RESUME_EVERY = 25, 2
TRAIN_SEED = 0

# ReDiverse-TF (not part of the released setting)
N_DIRECTION_SAMPLES, N_DIR = 25, 8

# Inference arms: (adapter strength or None, TF band). The released setting is "ft".
ARMS = {"ft": (1.0, 0.0), "ft05": (0.5, 0.0), "tf2": (None, 2.0), "tf4": (None, 4.0), "rd2": (1.0, 2.0), "rd4": (1.0, 4.0)}


# ------------------------------------------------------------------ FastGen --

def fastgen_dir() -> str:
    """The checkout prepared by kandinsky6/setup_fastgen.sh: $FASTGEN_K6_DIR, else third_party/FastGen-k6."""
    d = os.environ.get("FASTGEN_K6_DIR") or os.path.join(_data.REPO_ROOT, "third_party", "FastGen-k6")
    if not os.path.isfile(os.path.join(d, FASTGEN_CONFIG)):
        raise SystemExit(f"no prepared FastGen checkout at {d}: run `bash kandinsky6/setup_fastgen.sh` (or set FASTGEN_K6_DIR)")
    return os.path.abspath(d)


def use_fastgen() -> str:
    """Put the pinned checkout first on sys.path, so that `import fastgen` finds it and not an installed copy."""
    d = fastgen_dir()
    if sys.path[0] != d:
        sys.path.insert(0, d)
    import fastgen
    found = os.path.dirname(os.path.dirname(os.path.realpath(fastgen.__file__)))
    if found != os.path.realpath(d):
        raise SystemExit(f"fastgen was imported from {found}, not from the pinned checkout {d}")
    return d


# ---------------------------------------------------------------- snapshots --

@functools.lru_cache(maxsize=None)
def _snapshot(repo: str, revision: str) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.txt", "*.model", "*.jinja", "*.safetensors"])


def student_dir() -> str:
    """The student repository (70 GB) at its pinned revision, from the Hugging Face cache or the Hub."""
    return _snapshot(STUDENT_REPO, STUDENT_REVISION)


def teacher_dir() -> str:
    """The teacher repository (90 GB; its transformer is also what the student network is built from)."""
    return _snapshot(TEACHER_REPO, TEACHER_REVISION)


# -------------------------------------------------------------------- paths --

def data_dir(*parts: str) -> str:
    """$REDIVERSE_DATA/kandinsky6-pdd/<parts> (default ./data)."""
    return os.path.join(_data.data_root(), BACKBONE, *parts)


def output_dir(*parts: str) -> str:
    """$REDIVERSE_OUT/kandinsky6-pdd/<parts> (default ./outputs)."""
    return os.path.join(_data.output_root(), BACKBONE, *parts)


def ctx_path(kind: str, idx: int | None = None) -> str:
    """Text context file: kind 'vbench', 'train' (training caption) or 'probe' (GenEval prompt) with an index, or 'neg'."""
    return data_dir("ctx", "neg.pt") if kind == "neg" else data_dir("ctx", kind, f"v{idx:03d}.pt")


def state_dir(kind: str, tau: int = TAU) -> str:
    """Teacher states x_{tau-1}, independent of the block: kind 'bank' (CFG 5) or 'directions' (conditional only)."""
    return data_dir("states", f"{kind}_k{tau}")


def target_dir(block: int, tau: int = TAU) -> str:
    """ReDiverse-FT target bank c{ci:03d}_i{ni:02d}.safetensors + manifest.json."""
    return data_dir("targets", f"b{block}_k{tau}")


def direction_dir(block: int, tau: int = TAU) -> str:
    """ReDiverse-TF direction files v{idx:03d}.pt."""
    return data_dir("directions", f"b{block}_k{tau}")


def train_dir(block: int, tau: int = TAU, tag: str = "") -> str:
    """ReDiverse-FT run: config.json, train_log.jsonl, adapters/rediverse_ft_{step:07d}.safetensors, resume.pt."""
    return output_dir("train", f"b{block}_k{tau}{tag}")


@functools.lru_cache(maxsize=1)
def code_hash() -> str:
    """sha1 over this package's Python files (recorded with every output)."""
    d, h = os.path.dirname(os.path.abspath(__file__)), hashlib.sha1()
    for f in sorted(f for f in os.listdir(d) if f.endswith(".py")) + [f"fastgen_overlay/{FASTGEN_CONFIG}"]:
        h.update(f.encode())
        h.update(open(os.path.join(d, f), "rb").read())
    return h.hexdigest()[:16]
