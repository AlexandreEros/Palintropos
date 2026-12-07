"""Native evaluation of the boundary layer's implicit column diffusion.

The canonical implementation is ``pt/physics/column_diffusion.h``: it
assembles the backward-Euler system of
:func:`tropoi.physics.boundary_layer.implicit_column_diffusion` once per
column and eliminates it with the canonical ``pt::thomas``
(``tropoi.numerics``), for any number of right-hand sides sharing the
matrix. CuPy inputs run on the GPU (a CUDA driver compiled at run time by
NVRTC); NumPy inputs run in the CPU library
``tropoi.physics._column_diffusion_native``. Both builds perform the same
single, correctly rounded IEEE operations in the same order (no FMA), so
they agree bitwise.

This replaced a CuPy elimination with its own operation order (Stage H of
the PE migration). The two agree to round-off: largest difference about
1.3e-16 of the column's scale, with equal accuracy against an
extended-precision solution and equal conservation
(``docs/validation/atmosphere-baseline/README.md``, study D3).
"""
from __future__ import annotations

import ctypes

import numpy as np

from tropoi.physics.native.library import DIFFUSION

__all__ = ["host_library", "solve"]

_BLOCK = 64
_HOST = None
_P = ctypes.c_void_p
_MODULES: dict = {}
_DIGEST: list = []


def host_library():
    """The verified CPU library (loaded once); NativeLibraryUnavailable otherwise."""
    global _HOST
    if _HOST is None:
        lib = DIFFUSION.load((("pt_diffusion_level_capacity", ctypes.c_int),
                              ("pt_diffusion_columns", ctypes.c_int)))
        lib.level_capacity = lib.pt_diffusion_level_capacity()
        _HOST = lib
    return _HOST


def _capacity(K: int) -> int:
    cap = 8
    while cap < K:
        cap *= 2
    return cap


def _kernel(K: int):
    import cupy as cp
    if not _DIGEST:
        _DIGEST.append(DIFFUSION.digest(device=True))
    cap = _capacity(K)
    key = (cap, _DIGEST[0])
    if key not in _MODULES:
        entry = (f'extern "C" __global__ void pt_column_diffusion_{cap}(PT_DIFFUSION_PARAMS) '
                 f"{{ column_diffusion<{cap}>(PT_DIFFUSION_ARGS); }}\n")
        code = (f"// pt column diffusion sources {key[1]}\n"
                + DIFFUSION.device.read_text() + "\n" + entry)
        _MODULES[key] = cp.RawModule(code=code, options=DIFFUSION.device_options())
    return _MODULES[key].get_function(f"pt_column_diffusion_{cap}")


def _is_cupy(a) -> bool:
    return type(a).__module__.split(".")[0] == "cupy"


def solve(q, layer_mass, conductance, window: float, bottom_conductance=None):
    """Backward-Euler diffusion of ``q`` over ``window`` seconds.

    ``layer_mass`` is (K, ...) and ``conductance`` (K - 1, ...);
    ``bottom_conductance`` (...) or None. ``q`` is (K, ...) for one
    right-hand side or (R, K, ...) for R right-hand sides sharing the matrix.
    All arrays on one backend; they are converted to C-contiguous float64.
    Returns the new values, shaped like ``q``.
    """
    gpu = _is_cupy(q)
    if gpu:
        import cupy as xp
    else:
        xp = np
    mass = xp.ascontiguousarray(layer_mass, dtype=xp.float64)
    K = mass.shape[0]
    trailing = tuple(mass.shape[1:])
    if q.ndim == mass.ndim:
        qq, nrhs = q, 1
    elif q.ndim == mass.ndim + 1:
        qq, nrhs = q, q.shape[0]
    else:
        raise ValueError(f"q must have shape {(K, *trailing)} or (R, {K}, ...), got {q.shape}")
    if tuple(qq.shape[-mass.ndim:]) != tuple(mass.shape):
        raise ValueError(f"q {tuple(q.shape)} does not match layer_mass {tuple(mass.shape)}")
    if tuple(conductance.shape) != (K - 1, *trailing):
        raise ValueError(f"conductance must have shape {(K - 1, *trailing)}, "
                         f"got {tuple(conductance.shape)}")
    if bottom_conductance is not None and tuple(bottom_conductance.shape) != trailing:
        raise ValueError(f"bottom_conductance must have shape {trailing}, "
                         f"got {tuple(bottom_conductance.shape)}")
    if nrhs < 1:
        raise ValueError("q has no right-hand side")
    for name, a in (("layer_mass", layer_mass), ("conductance", conductance),
                    ("bottom_conductance", bottom_conductance)):
        if a is not None and _is_cupy(a) != gpu:
            raise TypeError(f"{name}: all arrays must be on the same backend")
    qq = xp.ascontiguousarray(qq, dtype=xp.float64)
    cond = xp.ascontiguousarray(conductance, dtype=xp.float64)
    bottom = (None if bottom_conductance is None
              else xp.ascontiguousarray(bottom_conductance, dtype=xp.float64))
    N = int(np.prod(trailing, dtype=np.int64))
    out = xp.empty_like(qq)
    if N == 0:                              # no columns: nothing to solve (and no
        return out                          # zero-sized launch, which CUDA refuses)
    if gpu:
        _kernel(K)(((N + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
                   (np.int32(K), np.int64(N), np.int32(nrhs), qq, mass, cond,
                    np.int32(bottom is not None), mass if bottom is None else bottom,
                    np.float64(window), out))
    else:
        lib = host_library()
        if K > lib.level_capacity:
            raise ValueError(f"the CPU library handles 1 to {lib.level_capacity} levels, "
                             f"not {K}")
        if lib.pt_diffusion_columns(ctypes.c_int(K), ctypes.c_longlong(N), ctypes.c_int(nrhs),
                                    qq.ctypes.data_as(_P), mass.ctypes.data_as(_P),
                                    cond.ctypes.data_as(_P),
                                    None if bottom is None else bottom.ctypes.data_as(_P),
                                    ctypes.c_double(window), out.ctypes.data_as(_P)):
            raise ValueError(f"the CPU library handles 1 to {lib.level_capacity} levels, "
                             f"not {K}")
    return out
