"""Registry of imgx teacher / student pairs (empty in this release: imgw binds its own registry into imgx's stages)."""
from __future__ import annotations

PAIRS: dict = {}


def names() -> list[str]:
    return sorted(PAIRS)


def get(name: str):
    import importlib
    assert name in PAIRS, f"unknown pair {name!r}; known: {names()}"
    mod, cls = PAIRS[name]
    return getattr(importlib.import_module(mod), cls)(name)
