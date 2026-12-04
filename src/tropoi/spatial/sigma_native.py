"""Native (portable C++) evaluation of the sigma-coordinate column operators.

The operators are those of :mod:`tropoi.spatial.sigma_coordinate`, which stay
the public API and the numerical reference. This module evaluates them in one
pass per column (``pt/spatial/sigma_column.h``):

* :func:`grid_operators`: ``column_mass_tendency``, ``interface_sigma_dot``,
  ``omega_over_p`` and ``vertical_advection`` of u, v and T, as the batched
  primitive-equation tendency calls them;
* :func:`hydrostatic_geopotential`: the Simmons–Burridge recursion on complex
  spectral temperature columns.

CuPy inputs run on the GPU (a CUDA driver compiled at run time by NVRTC: no
CPU library is needed); NumPy inputs run in the CPU library
``tropoi.spatial._sigma_native``. On the GPU the results are bitwise those
of the Python operators on CuPy arrays: the level sums follow CuPy's measured
orders (``pt/numerics/level_sums.h``), every product is one rounded
multiplication, and the coefficients are the values :class:`SigmaGrid`
holds, combined with the same Python-float expressions as the operators
(never recomputed natively). The CPU library is bitwise the CUDA build; it
differs from the Python operators on NumPy arrays wherever NumPy sums levels
in another order (characterized, not gated: owner decision 5).

Inputs must be C-contiguous float64 (complex128 for the hydrostatic
recursion) arrays with the level axis first; anything else is refused, not
copied.
"""
from __future__ import annotations

import ctypes
import math

import numpy as np

from tropoi.spatial.native.library import LIBRARY
from tropoi.spatial.sigma_coordinate import SigmaGrid

__all__ = ["coefficients", "grid_operators", "host_library", "hydrostatic_geopotential"]

_BLOCK = 128


def coefficients(grid: SigmaGrid, r_dry: float = 1.0) -> np.ndarray:
    """The 7K + 1 doubles of ``SigmaCoefficients`` (pt/spatial/sigma_column.h).

    Each is the value the Python operators use: SigmaGrid's own tuples, and
    the Python-float products and quotients the operators form from them
    (``beta_k / Dsigma_k`` in ``omega_over_p``, ``2.0 * Dsigma_k`` in
    ``vertical_advection``, ``r * beta_k`` and ``r * alpha_k`` in
    ``hydrostatic_geopotential``). The k = 0 beta entries are never read and
    are NaN, so a read would show.
    """
    K = grid.nlev
    r = float(r_dry)
    if not (math.isfinite(r) and r > 0):
        raise ValueError(f"r_dry must be finite and > 0, got {r_dry}")
    th, beta = grid.thickness, grid.interface_log_ratios
    nan = math.nan
    values = (list(th) + list(grid.interfaces) + list(grid.alpha)
              + [nan] + [beta[k] / th[k] for k in range(1, K)]
              + [2.0 * th[k] for k in range(K)]
              + [nan] + [r * beta[k] for k in range(1, K)]
              + [r * grid.alpha[k] for k in range(K)])
    out = np.array(values, dtype=np.float64)
    assert out.size == 7 * K + 1
    return out


def _is_cupy(a) -> bool:
    return type(a).__module__.split(".")[0] == "cupy"


def _check(name, a, shape, dtype, gpu):
    if _is_cupy(a) != gpu:
        raise TypeError(f"{name}: all arrays must be on the same backend")
    if a.dtype != dtype:
        raise TypeError(f"{name} must be {dtype}, got {a.dtype}")
    if tuple(a.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(a.shape)}")
    if not a.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")


# -- the CPU library ---------------------------------------------------------------------------

_HOST = None
_P = ctypes.c_void_p


def host_library():
    """The verified CPU library (loaded once); NativeLibraryUnavailable otherwise."""
    global _HOST
    if _HOST is None:
        lib = LIBRARY.load((("pt_spatial_level_capacity", ctypes.c_int),
                            ("pt_spatial_grid_columns", ctypes.c_int),
                            ("pt_spatial_hydrostatic", ctypes.c_int)))
        lib.level_capacity = lib.pt_spatial_level_capacity()
        _HOST = lib
    return _HOST


def _p(a):
    return a.ctypes.data_as(_P)


# -- the GPU module ----------------------------------------------------------------------------

_MODULES: dict = {}
_DEVICE_COEFFICIENTS: dict = {}
_DIGEST: list = []


def _module(K: int):
    """The CUDA module for K levels. Plain extern "C" entries, so CuPy caches
    it on disk; the key is the source (with the digest of the driver's
    include closure) and the options."""
    import cupy as cp
    if not _DIGEST:
        _DIGEST.append(LIBRARY.digest(device=True))
    key = (K, _DIGEST[0])
    if key not in _MODULES:
        entries = (f'extern "C" __global__ void pt_sigma_grid_{K}(PT_SIGMA_GRID_PARAMS) '
                   f"{{ sigma_grid<{K}>(PT_SIGMA_GRID_ARGS); }}\n"
                   f'extern "C" __global__ void pt_sigma_hydrostatic_{K}(PT_SIGMA_HYDROSTATIC_PARAMS) '
                   f"{{ sigma_hydrostatic<{K}>(PT_SIGMA_HYDROSTATIC_ARGS); }}\n")
        code = f"// pt sigma column sources {key[1]}\n" + LIBRARY.device.read_text() + "\n" + entries
        _MODULES[key] = cp.RawModule(code=code, options=LIBRARY.device_options())
    return _MODULES[key]


def _device_coefficients(grid: SigmaGrid, r_dry: float):
    import cupy as cp
    key = (grid.interfaces, float(r_dry), cp.cuda.Device().id)
    if key not in _DEVICE_COEFFICIENTS:
        _DEVICE_COEFFICIENTS[key] = cp.asarray(coefficients(grid, r_dry))
    return _DEVICE_COEFFICIENTS[key]


def _launch(n: int):
    return ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,)


# -- public entry points -------------------------------------------------------------------------

def grid_operators(grid: SigmaGrid, g_full, v_grad_lnps, u, v, temperature):
    """The grid-point column operators of the batched tendency, in one pass.

    Returns ``(dlnps_dt, sigma_dot, omega_over_p, adv_u, adv_v, adv_t)``,
    bitwise on the GPU::

        dlnps_dt     = column_mass_tendency(grid, g_full)
        sigma_dot    = interface_sigma_dot(grid, g_full)
        omega_over_p = omega_over_p(grid, g_full, v_grad_lnps)
        adv_x        = vertical_advection(grid, sigma_dot, x)   for x in u, v, temperature

    Every input is (nlev, ...) float64, C-contiguous, of one shape and on one
    backend.
    """
    gpu = _is_cupy(g_full)
    K = grid.nlev
    shape = tuple(g_full.shape)
    if len(shape) < 1 or shape[0] != K:
        raise ValueError(f"g_full must have shape (nlev={K}, ...), got {shape}")
    for name, a in (("g_full", g_full), ("v_grad_lnps", v_grad_lnps), ("u", u), ("v", v),
                    ("temperature", temperature)):
        _check(name, a, shape, np.float64, gpu)
    trailing = shape[1:]
    N = int(np.prod(trailing, dtype=np.int64))
    if gpu:
        import cupy as cp
        xp, coef = cp, _device_coefficients(grid, 1.0)
    else:
        xp, coef = np, coefficients(grid)
    dlnps = xp.empty(trailing)
    sigma_dot = xp.empty((K + 1, *trailing))
    wp, adv_u, adv_v, adv_t = (xp.empty(shape) for _ in range(4))
    if gpu:
        _module(K).get_function(f"pt_sigma_grid_{K}")(
            *_launch(N), (np.int64(N), coef, g_full, v_grad_lnps, u, v, temperature,
                          dlnps, sigma_dot, wp, adv_u, adv_v, adv_t))
    else:
        lib = host_library()
        if lib.pt_spatial_grid_columns(ctypes.c_int(K), ctypes.c_longlong(N), _p(coef),
                                       _p(g_full), _p(v_grad_lnps), _p(u), _p(v),
                                       _p(temperature), _p(dlnps), _p(sigma_dot), _p(wp),
                                       _p(adv_u), _p(adv_v), _p(adv_t)):
            raise ValueError(f"the CPU library handles 1 to {lib.level_capacity} levels, "
                             f"not {K}")
    return dlnps, sigma_dot, wp, adv_u, adv_v, adv_t


def hydrostatic_geopotential(grid: SigmaGrid, temperature, phi_surface, r_dry: float):
    """Simmons–Burridge geopotential of complex spectral columns.

    ``temperature`` is (nlev, ...) complex128 and ``phi_surface`` complex128
    of the trailing shape, both C-contiguous and on one backend. Returns
    ``(phi_full, phi_below)``, bitwise on the GPU those of
    :func:`tropoi.spatial.sigma_coordinate.hydrostatic_geopotential`.
    """
    gpu = _is_cupy(temperature)
    K = grid.nlev
    shape = tuple(temperature.shape)
    if len(shape) < 1 or shape[0] != K:
        raise ValueError(f"temperature must have shape (nlev={K}, ...), got {shape}")
    _check("temperature", temperature, shape, np.complex128, gpu)
    _check("phi_surface", phi_surface, shape[1:], np.complex128, gpu)
    M = int(np.prod(shape[1:], dtype=np.int64))
    if gpu:
        import cupy as cp
        xp, coef = cp, _device_coefficients(grid, r_dry)
    else:
        xp, coef = np, coefficients(grid, r_dry)
    phi_full = xp.empty(shape, dtype=np.complex128)
    phi_below = xp.empty(shape, dtype=np.complex128)
    if gpu:
        _module(K).get_function(f"pt_sigma_hydrostatic_{K}")(
            *_launch(M), (np.int64(M), coef, temperature, phi_surface, phi_full, phi_below))
    else:
        lib = host_library()
        if lib.pt_spatial_hydrostatic(ctypes.c_int(K), ctypes.c_longlong(M), _p(coef),
                                      _p(temperature), _p(phi_surface), _p(phi_full),
                                      _p(phi_below)):
            raise ValueError(f"the CPU library handles 1 to {lib.level_capacity} levels, "
                             f"not {K}")
    return phi_full, phi_below
