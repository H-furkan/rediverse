"""imgx shared helpers: imgport.core (imported read-only) plus this track's code hash and the sigma rule for tau.

The family interface is imgport's (see imgport/core.py and imgport/README.md)."""
from __future__ import annotations

import glob
import hashlib
import os

from imgport.core import (FT_ADAPTER, HF_CACHES, Stop, atomic_save, attach_lora, check_truncation, ctx_dir,  # noqa: F401
                          data_dir, ensure_contexts, hooked_blocks, linear_targets, load_context, load_lora,
                          lora_state_dict, output_dir, rollout, snapshot_dir, to_dev, trace_pipeline, uncond_context)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # .../ReDiverse/rediverse
# everything an imgx stage executes from this repository: its own files, the imgport files it imports, the shared core
HASHED = ("imgx/*.py", "imgport/core.py", "imgport/generate.py", "imgport/probe.py", "imgport/zimage.py",
          "rediverse/*.py")


def code_hash() -> str:
    """sha256 (16 hex) over HASHED as read when the stage started; recorded in every output's metadata."""
    files = sorted({f for p in HASHED for f in glob.glob(os.path.join(ROOT, p))})
    h = hashlib.sha256()
    for f in files:
        h.update(os.path.relpath(f, ROOT).encode())
        h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


def tau_sigma_rule(F) -> tuple[int, float, float]:
    """(tau, student sigma after step 1, teacher sigma_out of forward tau): tau = the teacher forward (1-indexed: forward
    k maps sigmas[k-1] -> sigmas[k]) whose sigma_out is nearest the student's sigma after its first step."""
    s1 = F.schedule("student")["sigmas"][1]
    ts = F.schedule("teacher")["sigmas"]
    tau = min(range(1, len(ts)), key=lambda k: abs(ts[k] - s1))
    return tau, s1, ts[tau]


def assert_tau(F) -> None:
    tau, s1, st = tau_sigma_rule(F)
    assert F.tau == tau, f"{F.name}: tau {F.tau} but the sigma rule gives {tau} (student sigma1 {s1:.5f}, teacher {st:.5f})"
