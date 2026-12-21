#!/usr/bin/env python
"""imgx.probe (imported read-only) bound to the imgw registry, core and code hash."""
import imgx.probe as _P
from imgw import core as _core
from imgw import pairs as _pairs

_P.core = _core
_P.pairs = _pairs

if __name__ == "__main__":
    _P.main()
