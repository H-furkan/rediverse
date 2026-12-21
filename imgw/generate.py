#!/usr/bin/env python
"""imgx.generate (arms + parity check, imported read-only) bound to the imgw registry, core and code hash.

  python -m imgw.generate --pair mosssft8 --arm student --prompt-ids 0,11,17,27,28,34 --num-samples 8 --batch 1
  IMGPORT_FP32=1 python -m imgw.generate --pair mosssft8 --check
"""
import imgx.generate as _G
from imgw import core as _core
from imgw import pairs as _pairs

_G.core = _core              # code_hash, assert_tau, check_truncation, paths: imgw's
_G.get_pair = _pairs.get     # the imgw registry

if __name__ == "__main__":
    _G.main()
