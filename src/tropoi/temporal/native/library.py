"""The native library of the substrate step (owned by tropoi.temporal).

CPU: the extension ``tropoi.temporal._substrate_native``; GPU: the CUDA
driver compiled at run time (``tropoi.temporal.substrate_native``). Its
identity is the include closure of each driver (``tropoi.numerics.native.
build``). Read by ``setup.py`` before ``tropoi`` is installed: standard
library only.
"""
from __future__ import annotations

from tropoi.numerics.native.build import TROPOI, Library

__all__ = ["LIBRARY"]

_DRIVERS = TROPOI / "temporal" / "native" / "drivers"
LIBRARY = Library(module="tropoi.temporal._substrate_native",
                  host=_DRIVERS / "host_driver.cpp", device=_DRIVERS / "cuda_driver.cu",
                  prefix="pt_substrate", abi=4)
