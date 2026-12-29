"""Native (portable C++) coupling step of the weak-form curl and divergence.

:func:`curl_div` turns the one-degree-extended analyses of
``F_east / cos(lat)`` and ``F_north / cos(lat)`` into the spectral curl and
divergence of all levels in one pass (``pt/spatial/curl_div.h``, which
states the equations and the rounding bound). Its caller is
``tropoi.spatial.operators.spectral_operators.SpectralOperators``, which owns
the transforms and the coefficient tables.

CuPy inputs run on the GPU (a CUDA driver compiled at run time by NVRTC: no
CPU library is needed); NumPy inputs run in the CPU library
``tropoi.spatial._curl_div_native``. Both compile the same header.

Inputs must be C-contiguous and of the stated type and shape; anything else
is refused, not copied.
"""
from __future__ import annotations

import ctypes

import numpy as np

from tropoi.spatial.native.library import CURL_DIV

__all__ = ["curl_div", "host_library"]

_BLOCK = 256
_HOST = None
_KERNEL = None


def host_library():
    """The verified CPU library (loaded once); NativeLibraryUnavailable otherwise."""
    global _HOST
    if _HOST is None:
        _HOST = CURL_DIV.load((("pt_curl_div_levels", None),))
    return _HOST


def _kernel():
    """The CUDA kernel. CuPy caches the compiled module on disk; the digest
    of the driver's include closure is part of the source, hence of the key."""
    global _KERNEL
    if _KERNEL is None:
        import cupy as cp
        code = f"// pt curl_div sources {CURL_DIV.digest(device=True)}\n" + CURL_DIV.device.read_text()
        _KERNEL = cp.RawModule(code=code, options=CURL_DIV.device_options()).get_function("pt_curl_div")
    return _KERNEL


def _is_cupy(a) -> bool:
    return type(a).__module__.split(".")[0] == "cupy"


def _check(name, a, shape, dtype, gpu):
    if _is_cupy(a) != gpu:
        raise TypeError(f"{name}: all arrays must be on the same backend")
    if a.dtype != dtype:
        raise TypeError(f"{name} must be {np.dtype(dtype)}, got {a.dtype}")
    if tuple(a.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(a.shape)}")
    if not a.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")


def curl_div(east, north, *, zonal, c_plus, c_minus, inv_radius: float, cut: int | None = None):
    """``(curl, div)``, each (K, n, n) complex128, of K levels.

    ``east``, ``north``: (K, n + 1, n + 1) complex128 analyses of the two
    components over cos(lat). ``zonal``: (n,) values of m / R; ``c_plus``,
    ``c_minus``: (n, n) coupling coefficients, ``c_plus`` with its true value
    in the last row; ``inv_radius``: 1 / R. Degrees and orders above ``cut``
    are zero (None keeps all).
    """
    gpu = _is_cupy(east)
    n = int(zonal.shape[0])
    if east.ndim != 3:
        raise ValueError(f"east must have shape (K, {n + 1}, {n + 1}), got {tuple(east.shape)}")
    K = int(east.shape[0])
    for name, a in (("east", east), ("north", north)):
        _check(name, a, (K, n + 1, n + 1), np.complex128, gpu)
    _check("zonal", zonal, (n,), np.float64, gpu)
    for name, a in (("c_plus", c_plus), ("c_minus", c_minus)):
        _check(name, a, (n, n), np.float64, gpu)
    cut = n - 1 if cut is None else int(cut)
    if gpu:
        import cupy as xp
    else:
        xp = np
    curl, div = (xp.empty((K, n, n), dtype=np.complex128) for _ in range(2))
    if K == 0:
        return curl, div
    if gpu:
        _kernel()(((K * n * n + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
                  (np.int32(K), np.int32(n), np.int32(cut), zonal, c_plus, c_minus,
                   np.float64(inv_radius), east, north, curl, div))
    else:
        p = lambda a: a.ctypes.data_as(ctypes.c_void_p)                    # noqa: E731
        host_library().pt_curl_div_levels(
            ctypes.c_int(K), ctypes.c_int(n), ctypes.c_int(cut), p(zonal), p(c_plus), p(c_minus),
            ctypes.c_double(inv_radius), p(east), p(north), p(curl), p(div))
    return curl, div
