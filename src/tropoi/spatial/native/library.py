"""The native libraries owned by tropoi.spatial.

* :data:`LIBRARY`, the sigma-coordinate column operators. CPU: the extension
  ``tropoi.spatial._sigma_native``; GPU: the CUDA driver compiled at run
  time (``tropoi.spatial.sigma_native``).
* :data:`CURL_DIV`, the weak-form curl and divergence in spectral space.
  CPU: ``tropoi.spatial._curl_div_native``; GPU: its CUDA driver
  (``tropoi.spatial.curl_div_native``).

Each identity is the include closure of its own drivers
(``tropoi.numerics.native.build``). Read by ``setup.py`` before ``tropoi``
is installed: standard library only.
"""
from __future__ import annotations

from tropoi.numerics.native.build import TROPOI, Library

__all__ = ["CURL_DIV", "LIBRARIES", "LIBRARY"]

_DRIVERS = TROPOI / "spatial" / "native" / "drivers"
LIBRARY = Library(module="tropoi.spatial._sigma_native",
                  host=_DRIVERS / "sigma_column_host.cpp", device=_DRIVERS / "sigma_column_cuda.cu",
                  prefix="pt_spatial", abi=1)
CURL_DIV = Library(module="tropoi.spatial._curl_div_native",
                   host=_DRIVERS / "curl_div_host.cpp", device=_DRIVERS / "curl_div_cuda.cu",
                   prefix="pt_curl_div", abi=1)
#: every library this layer owns, for setup.py
LIBRARIES = (LIBRARY, CURL_DIV)
