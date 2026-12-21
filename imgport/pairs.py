"""Registry of teacher / student pairs: --pair <name> selects the family object every imgport stage uses."""
from __future__ import annotations

PAIRS = {
    "flux2klein4b": ("imgport.flux2klein", "Flux2Klein"),       # FLUX.2-klein-4B   vs FLUX.2-klein-base-4B
    "flux2klein9b": ("imgport.flux2klein", "Flux2Klein"),       # FLUX.2-klein-9B   vs FLUX.2-klein-base-9B
    "zimageturbo": ("imgport.zimage", "ZImage"),                # Z-Image-Turbo     vs Z-Image
}


def names() -> list[str]:
    return sorted(PAIRS)


def get(name: str):
    import importlib
    assert name in PAIRS, f"unknown pair {name!r}; known: {names()}"
    mod, cls = PAIRS[name]
    return getattr(importlib.import_module(mod), cls)(name)
