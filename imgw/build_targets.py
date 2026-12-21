#!/usr/bin/env python
"""imgport.build_targets (imported read-only) bound to the imgw registry, core and code hash (same recipe and file layout
under <REDIVERSE_DATA|OUT>/<pair>/)."""
import imgport.build_targets as _B
import imgport.build_targets as _S
from imgw import core as _core
from imgw import pairs as _pairs

for _m in {_B, _S}:
    _m.core = _core          # paths, code_hash, check_truncation (per-sample DiTs), LoRA helpers, rollout: imgw's
    _m.pairs = _pairs        # the imgw registry

if __name__ == "__main__":
    _S.main()
