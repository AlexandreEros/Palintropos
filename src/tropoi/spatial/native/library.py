"""The native library of the sigma-coordinate column operators (owned by
tropoi.spatial).

CPU: the extension ``tropoi.spatial._sigma_native``; GPU: the CUDA driver
compiled at run time (``tropoi.spatial.sigma_native``). Its identity is the
include closure of each driver (``tropoi.numerics.native.build``). Read by
``setup.py`` before ``tropoi`` is installed: standard library only.
"""
from __future__ import annotations

from tropoi.numerics.native.build import TROPOI, Library

__all__ = ["LIBRARY"]

_DRIVERS = TROPOI / "spatial" / "native" / "drivers"
LIBRARY = Library(module="tropoi.spatial._sigma_native",
                  host=_DRIVERS / "sigma_column_host.cpp", device=_DRIVERS / "sigma_column_cuda.cu",
                  prefix="pt_spatial", abi=1)
