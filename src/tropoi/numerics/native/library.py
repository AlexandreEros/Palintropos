"""The native CPU library of tropoi.numerics (``tropoi.numerics._native``).

It exports the canonical numerical algorithms on their own (``pt::thomas``,
``pt::blocked_pairwise_sum``, ``pt::level_sum``, ``pt::level_inclusive_scan``, the lookup primitives and the portable
functions of ``pt/portable.h``), so that tests can verify them against
independent implementations. No model step calls it.

The declaration (:data:`LIBRARY`) is read by ``setup.py`` before ``tropoi``
is installed, so this module imports only the standard library at import
time (NumPy is imported by the functions that need it).
"""
from __future__ import annotations

import ctypes

from tropoi.numerics.native.build import TROPOI, Library

# The wrappers below are verification helpers for tests, not entry points.
__all__ = ["LIBRARY", "host_library"]

LIBRARY = Library(module="tropoi.numerics._native",
                  host=TROPOI / "numerics" / "native" / "drivers" / "host_driver.cpp",
                  prefix="pt_numerics", abi=1)

_HOST = None
_P = ctypes.c_void_p


def host_library():
    """The verified CPU library (loaded once); NativeLibraryError otherwise."""
    global _HOST
    if _HOST is None:
        lib = LIBRARY.load((("pt_numerics_thomas_rows", ctypes.c_int),
                            ("pt_numerics_thomas", ctypes.c_int),
                            ("pt_numerics_portable_unary", ctypes.c_int),
                            ("pt_numerics_blocked_pairwise_sum", None),
                            ("pt_numerics_searchsorted_left", None),
                            ("pt_numerics_clip_truncate", None),
                            ("pt_numerics_level_sum", None),
                            ("pt_numerics_level_scan", ctypes.c_int)))
        lib.thomas_rows = lib.pt_numerics_thomas_rows()
        _HOST = lib
    return _HOST


def _f64(a):
    import numpy as np
    return np.ascontiguousarray(a, dtype=np.float64)


def _p(a):
    return a.ctypes.data_as(_P)


def thomas_host(lower, diag, upper, rhs):
    """Solve one tridiagonal system (diag (n,), lower and upper (n - 1,))
    with pt::thomas."""
    import numpy as np
    lib = host_library()
    lower, diag, upper, rhs = _f64(lower), _f64(diag), _f64(upper), _f64(rhs)
    n = diag.size
    x = np.empty(n)
    if lib.pt_numerics_thomas(ctypes.c_int(n), _p(lower), _p(diag), _p(upper), _p(rhs), _p(x)):
        raise ValueError(f"the CPU library solves systems of 1 to {lib.thomas_rows} rows, "
                         f"not {n}")
    return x


_UNARY = {"exp": 0, "expm1": 1, "sqrt": 2, "log": 3}


def portable_unary(name: str, x):
    """``pt::<name>`` (exp, expm1, sqrt, log of pt/portable.h) elementwise."""
    import numpy as np
    x = _f64(x)
    out = np.empty_like(x)
    if host_library().pt_numerics_portable_unary(ctypes.c_int(_UNARY[name]),
                                                 ctypes.c_longlong(x.size), _p(x), _p(out)):
        raise ValueError(name)
    return out


def blocked_pairwise_sum(x):
    """pt::blocked_pairwise_sum over the last axis of ``x``."""
    import numpy as np
    x = _f64(x)
    n = x.shape[-1]
    out = np.empty(x.shape[:-1])
    host_library().pt_numerics_blocked_pairwise_sum(ctypes.c_longlong(out.size),
                                                    ctypes.c_int(n), _p(x), _p(out))
    return out


def searchsorted_left(a, v):
    """pt::searchsorted_left of each value of ``v`` in the increasing ``a``."""
    import numpy as np
    a, v = _f64(a), _f64(v)
    out = np.empty(v.shape, dtype=np.int64)
    host_library().pt_numerics_searchsorted_left(ctypes.c_int(a.size), _p(a),
                                                 ctypes.c_longlong(v.size), _p(v), _p(out))
    return out


def clip_truncate(x, lo: float, hi: float):
    """(pt::clip(x, lo, hi), pt::truncate of it) elementwise."""
    import numpy as np
    x = _f64(x)
    clipped, truncated = np.empty_like(x), np.empty(x.shape, dtype=np.int64)
    host_library().pt_numerics_clip_truncate(ctypes.c_longlong(x.size), _p(x),
                                             ctypes.c_double(lo), ctypes.c_double(hi),
                                             _p(clipped), _p(truncated))
    return clipped, truncated


def level_sum(x):
    """pt::level_sum over the first (level) axis of ``x`` (n, ...)."""
    import numpy as np
    x = _f64(x)
    out = np.empty(x.shape[1:])
    host_library().pt_numerics_level_sum(ctypes.c_int(x.shape[0]), ctypes.c_longlong(out.size),
                                         _p(x), _p(out))
    return out


def level_inclusive_scan(x):
    """pt::level_inclusive_scan along the first (level) axis of ``x`` (n, ...)."""
    import numpy as np
    x = _f64(x)
    out = np.empty_like(x)
    m = x.size // x.shape[0]
    if host_library().pt_numerics_level_scan(ctypes.c_int(x.shape[0]), ctypes.c_longlong(m),
                                             _p(x), _p(out)):
        raise ValueError(f"the CPU library scans 1 to 512 levels, not {x.shape[0]}")
    return out
