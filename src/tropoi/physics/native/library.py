"""The native library of the radiative transfer (owned by tropoi.physics).

CPU: the extension ``tropoi.physics._radiation_native``; GPU: the CUDA
driver compiled at run time (``tropoi.physics.radiation.native``). Its
identity is the include closure of each driver (``tropoi.numerics.native.
build``), so a radiation change leaves the substrate's identity alone and
the reverse. Read by ``setup.py`` before ``tropoi`` is installed: standard
library only.
"""
from __future__ import annotations

from tropoi.numerics.native.build import TROPOI, Library

__all__ = ["LIBRARY"]

_DRIVERS = TROPOI / "physics" / "native" / "drivers"
LIBRARY = Library(module="tropoi.physics._radiation_native",
                  host=_DRIVERS / "radiation_host.cpp", device=_DRIVERS / "radiation_cuda.cu",
                  prefix="pt_radiation", abi=1)
