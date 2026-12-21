"""imgw shared helpers: imgx.core / imgport.core (read-only) plus this package's code hash, a batch-aware truncation
check and a tau check that allows 'not decided yet' (-1) for gate and parity stages."""
from __future__ import annotations

import glob
import hashlib
import os

from imgport import core as _ipc
from imgx.core import (FT_ADAPTER, HF_CACHES, Stop, atomic_save, attach_lora, ctx_dir, data_dir,  # noqa: F401
                       ensure_contexts, hooked_blocks, linear_targets, load_context, load_lora, lora_state_dict,
                       output_dir, rollout, snapshot_dir, tau_sigma_rule, to_dev, trace_pipeline, uncond_context)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HASHED = ("imgw/*.py", "imgx/core.py", "imgx/generate.py", "imgx/probe.py", "imgport/core.py", "imgport/generate.py",
          "imgport/probe.py", "rediverse/*.py")


def code_hash() -> str:
    """sha256 (16 hex) over HASHED (imgw itself, the imgx / imgport stage files it runs, the shared core)."""
    files = sorted({f for p in HASHED for f in glob.glob(os.path.join(ROOT, p))})
    h = hashlib.sha256()
    for f in files:
        h.update(os.path.relpath(f, ROOT).encode())
        h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


def check_truncation(F, model, ctx, device, role="student", blocks=None) -> float:
    """The family's own check when it has one (per-sample DiTs), else imgport's."""
    if hasattr(F, "check_truncation"):
        return F.check_truncation(model, ctx, device, role, blocks)
    return _ipc.check_truncation(F, model, ctx, device, role, blocks)


def assert_tau(F) -> None:
    """tau = -1 means 'not decided' (allowed for parity / gate / probe); otherwise it must equal the sigma rule."""
    if F.tau < 0:
        print(f"[{F.name}] tau not set yet (sigma rule: {tau_sigma_rule(F)})", flush=True)
        return
    tau, s1, st = tau_sigma_rule(F)
    assert F.tau == tau, f"{F.name}: tau {F.tau} but the sigma rule gives {tau} (student {s1:.5f}, teacher {st:.5f})"
