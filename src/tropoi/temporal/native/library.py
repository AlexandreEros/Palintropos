"""The native libraries owned by tropoi.temporal.

* :data:`LIBRARY`, the substrate step. CPU: the extension
  ``tropoi.temporal._substrate_native``; GPU: the CUDA driver compiled at run
  time (``tropoi.temporal.substrate_native``).
* :data:`LEAPFROG`, the semi-implicit leapfrog step of the primitive
  equations (``tropoi.temporal.leapfrog_native``). GPU only, like the model it
  steps, so ``setup.py`` builds nothing for it.

Each identity is the include closure of its drivers (``tropoi.numerics.
native.build``). Read by ``setup.py`` before ``tropoi`` is installed:
standard library only.
"""
from __future__ import annotations

from tropoi.numerics.native.build import TROPOI, Library

__all__ = ["LEAPFROG", "LIBRARIES", "LIBRARY"]

_DRIVERS = TROPOI / "temporal" / "native" / "drivers"
LIBRARY = Library(module="tropoi.temporal._substrate_native",
                  host=_DRIVERS / "host_driver.cpp", device=_DRIVERS / "cuda_driver.cu",
                  prefix="pt_substrate", abi=4)
LEAPFROG = Library(module="tropoi.temporal.leapfrog_native", host=None,
                   device=_DRIVERS / "leapfrog_cuda.cu", prefix="pt_leapfrog", abi=1)
LIBRARIES = (LIBRARY, LEAPFROG)
