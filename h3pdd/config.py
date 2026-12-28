"""MiniMax-H3 PDD: model ids, pinned revisions, the released recipe and paths.

Geometry, the teacher's schedule, LoRA rank and targets, the training recipe and the text contexts are those of h3.config.
Data go to <REDIVERSE_DATA>/minimax-h3-pdd/, outputs to <REDIVERSE_OUT>/minimax-h3-pdd/ (defaults ./data, ./outputs);
text contexts are read from <REDIVERSE_DATA>/minimax-h3/ctx/ and shared with h3/.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os

from h3 import config as C
from rediverse import data

BACKBONE = "minimax-h3-pdd"           # data/ and outputs/ directory name

# ------------------------------------------------------------------ models --
BASE_REPO, BASE_REVISION = C.TEACHER_REPO, C.TEACHER_REVISION        # MiniMaxAI/MiniMax-H3 @ 42ed227e
ACC_REPO, ACC_REVISION = "alibaba-pai/MiniMax-H3-Acc-LoRAs", "335001fb9e5455d68a0caa18ec2e319072150328"
ACC_FILE = "MiniMax-H3-FL2VA-Acc-8Step.safetensors"                  # rank-64 LoRA + 32 output heads per stream
ACC_LOADER = "minimax_h3_pdd.py"                                     # the repository's own loader
BASE_BYTES = 66_280_430_080           # total_size in the transformer's safetensors index

# ----------------------------------------------------------------- student --
N_INTERVALS, BLOCK_SIZE, NFE = 32, 4, 8
STEPS = NFE + 1                       # MiniMaxH3Scheduler counts the terminal sigma
SHIFTS = dict(video=12.0, audio=3.0)
LORA_MODULES, LORA_RANK, FILE_TENSORS = 362, 64, 728

# --------------------------------------------------------------- ReDiverse --
ANCHOR_BLOCK = 45                     # collapsed block l: transformer_blocks[45], video rows
TAU = 6                               # teacher forward: lands at sigma 0.98851, the student's first step at 0.98824
RELEASE_FT_SCALE = 1.0                # strength of the released adapter
PROBE_IDS = (0, 13, 27, 34)           # GenEval ids of the layer probe
DEV_IDS, DEV_CLIPS = (0, 50, 100, 150, 200, 250), 8                  # development set (VBench ids), clips per prompt


# ------------------------------------------------------------------- paths --
def data_dir(*parts: str) -> str:
    return os.path.join(data.data_root(), BACKBONE, *parts)


def output_dir(*parts: str) -> str:
    return os.path.join(data.output_root(), BACKBONE, *parts)


def target_dir(block: int = ANCHOR_BLOCK) -> str:
    return data_dir("targets", f"b{block}_k{TAU}")


def direction_dir(block: int = ANCHOR_BLOCK) -> str:
    return data_dir("directions", f"b{block}_k{TAU}")


def train_dir(block: int = ANCHOR_BLOCK, tag: str = "") -> str:
    return output_dir("train", f"b{block}_k{TAU}{tag}")


def probe_dir(*parts: str) -> str:
    return output_dir("probe", *parts)


def latent_file(set_dir: str, i: int, k: int) -> str:
    """Final latent of clip k of VBench prompt i in an output set of h3pdd.generate."""
    return os.path.join(set_dir, "latents", f"v{i:03d}_s{k}.pt")


# ----------------------------------------------------------------- records --
def agree(path: str, want: dict) -> dict:
    """Settings record of a shared output directory: the first process writes it, every later one must want the same."""
    want = json.loads(json.dumps(want))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not os.path.exists(path):
        tmp = f"{path}.{os.uname().nodename}.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(want, f, indent=1)
        try:
            os.link(tmp, path)                       # atomic; fails when another process was first
        except FileExistsError:
            pass
        os.remove(tmp)
    with open(path) as f:
        have = json.load(f)
    diff = {k: (have.get(k), want.get(k)) for k in sorted(set(have) | set(want)) if have.get(k) != want.get(k)}
    assert not diff, f"{path} was written with other settings (there, here): {diff}"
    return have


def code_hash() -> str:
    """sha256 (16 digits) over the sources a target bank, a training run or an output set depends on."""
    root, h = data.REPO_ROOT, hashlib.sha256()
    for f in sorted(f for d in ("h3pdd", "h3", "rediverse") for f in glob.glob(os.path.join(root, d, "*.py"))):
        h.update(os.path.relpath(f, root).encode() + b"\0")
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
