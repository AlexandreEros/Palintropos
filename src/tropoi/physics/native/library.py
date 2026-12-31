"""The native libraries owned by tropoi.physics.

* :data:`LIBRARY`, the radiative transfer. CPU: the extension
  ``tropoi.physics._radiation_native``; GPU: the CUDA driver compiled at run
  time (``tropoi.physics.radiation.native``).
* :data:`DIFFUSION`, the implicit column diffusion of the boundary layer.
  CPU: ``tropoi.physics._column_diffusion_native``; GPU: its CUDA driver
  (``tropoi.physics.column_diffusion``).
* :data:`CONVECTION`, the dry convective adjustment on the GPU
  (``tropoi.physics.convection``). On the CPU its closed form is NumPy, so
  ``setup.py`` builds nothing for it.

Each identity is the include closure of its own drivers
(``tropoi.numerics.native.build``), so a change to one leaves the other's
identity alone, and both are independent of the substrate's. Read by
``setup.py`` before ``tropoi`` is installed: standard library only.
"""
from __future__ import annotations

from tropoi.numerics.native.build import TROPOI, Library

__all__ = ["CONVECTION", "DIFFUSION", "LIBRARIES", "LIBRARY"]

_DRIVERS = TROPOI / "physics" / "native" / "drivers"
LIBRARY = Library(module="tropoi.physics._radiation_native",
                  host=_DRIVERS / "radiation_host.cpp", device=_DRIVERS / "radiation_cuda.cu",
                  prefix="pt_radiation", abi=1)
DIFFUSION = Library(module="tropoi.physics._column_diffusion_native",
                    host=_DRIVERS / "column_diffusion_host.cpp",
                    device=_DRIVERS / "column_diffusion_cuda.cu",
                    prefix="pt_diffusion", abi=1)
CONVECTION = Library(module="tropoi.physics.convection", host=None,
                     device=_DRIVERS / "convection_cuda.cu", prefix="pt_convection", abi=1)
#: every library this layer owns, for setup.py
LIBRARIES = (LIBRARY, DIFFUSION, CONVECTION)
