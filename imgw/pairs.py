"""Registry of the imgw pairs."""
from __future__ import annotations

PAIRS = {
    "mosssft8": ("imgw.moss", "Moss"),        # lodestones 8-step DMD lora_latest (0.7, its README), 8 vs MOSS-Image-SFT
}


def names() -> list[str]:
    return sorted(PAIRS)


def get(name: str):
    import importlib
    assert name in PAIRS, f"unknown pair {name!r}; known: {names()}"
    mod, cls = PAIRS[name]
    return getattr(importlib.import_module(mod), cls)(name)
