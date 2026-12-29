"""The production Held-Suarez step in FP32, with no change of formulation.

This is the control of the study: what a change of type alone does. The code
that runs is production's (tendency, spectral operators, transforms, native
sigma and curl/div kernels, semi-implicit solver, dampers, filter). Its tables
are built in FP64 and cast, its double-precision names are replaced by single
ones while a step runs, and its kernels are compiled with ``double`` read as
``float``. It is a measuring device, not a way to write a solver.
"""
from __future__ import annotations

import contextlib

import cupy as cp
import numpy as np


class _Single:
    """A module (NumPy or CuPy) whose double-precision types are single."""

    def __init__(self, module):
        self._module = module

    float64 = np.float32
    complex128 = np.complex64

    def __getattr__(self, name):
        return getattr(self._module, name)


def _single(a):
    return a.astype(np.result_type(np.complex64 if a.dtype.kind == "c" else np.float32), order="C")


def _cast_attributes(obj, names):
    for name in names:
        a = getattr(obj, name)
        if a.dtype.kind in "fc":
            setattr(obj, name, _single(a))


def _legendre(sh):
    from tropoi.spatial.transforms.cuda.cuda_utils import load_cuda_source
    _cast_attributes(sh, ("_P_syn", "_P_ana", "_m_sign"))
    module = cp.RawModule(code=load_cuda_source("legendre_stages").replace("double", "float"))
    sh._k_analysis = module.get_function("legendre_analysis")
    sh._k_synthesis = module.get_function("legendre_synthesis")


def _native_module(library, entries=""):
    head = "#define double float\n#define __dmul_rn __fmul_rn\n"
    return cp.RawModule(code=head + library.device.read_text() + entries,
                        options=library.device_options())


class _SigmaNative:
    """``tropoi.spatial.sigma_native`` on float32 arrays."""

    def __init__(self, K):
        from tropoi.spatial.native.library import LIBRARY
        self._module = _native_module(LIBRARY, (
            '\nextern "C" __global__ void grid32(PT_SIGMA_GRID_PARAMS) '
            f"{{ sigma_grid<{K}>(PT_SIGMA_GRID_ARGS); }}\n"
            'extern "C" __global__ void hydro32(PT_SIGMA_HYDROSTATIC_PARAMS) '
            f"{{ sigma_hydrostatic<{K}>(PT_SIGMA_HYDROSTATIC_ARGS); }}\n"))
        self._coefficients = {}

    def _coef(self, grid, r):
        from tropoi.spatial.sigma_native import coefficients
        if r not in self._coefficients:
            self._coefficients[r] = cp.asarray(coefficients(grid, r), dtype=np.float32)
        return self._coefficients[r]

    def grid_operators(self, grid, g_full, v_grad_lnps, u, v, temperature):
        K, N = g_full.shape
        dlnps, sigma_dot = cp.empty(N, np.float32), cp.empty((K + 1, N), np.float32)
        wp, au, av, at = (cp.empty((K, N), np.float32) for _ in range(4))
        self._module.get_function("grid32")(((N + 127) // 128,), (128,), (
            np.int64(N), self._coef(grid, 1.0), g_full, v_grad_lnps, u, v, temperature,
            dlnps, sigma_dot, wp, au, av, at))
        return dlnps, sigma_dot, wp, au, av, at

    def hydrostatic_geopotential(self, grid, temperature, phi_surface, r_dry):
        M = phi_surface.size
        full, below = (cp.empty(temperature.shape, np.complex64) for _ in range(2))
        self._module.get_function("hydro32")(((M + 127) // 128,), (128,), (
            np.int64(M), self._coef(grid, r_dry), cp.ascontiguousarray(temperature), phi_surface,
            full, below))
        return full, below


class _CurlDivNative:
    """``tropoi.spatial.curl_div_native`` on complex64 arrays."""

    def __init__(self):
        from tropoi.spatial.native.library import CURL_DIV
        self._kernel = _native_module(CURL_DIV).get_function("pt_curl_div")

    def curl_div(self, east, north, *, zonal, c_plus, c_minus, inv_radius, cut=None):
        n, K = zonal.shape[0], east.shape[0]
        curl, div = (cp.empty((K, n, n), np.complex64) for _ in range(2))
        self._kernel(((K * n * n + 255) // 256,), (256,), (
            np.int32(K), np.int32(n), np.int32(n - 1 if cut is None else cut), zonal, c_plus,
            c_minus, np.float32(inv_radius), east, north, curl, div))
        return curl, div


class CastStepper:
    """The production stepper of a second, cast copy of ``run``'s model.

    ``run`` itself stays in FP64 for the diagnostics; ``state`` and ``x_prev``
    are returned in complex128."""

    label = {"state": "float32", "grid": "float32", "reference": "production form"}

    def __init__(self, run):
        import tropoi.spatial.operators.spectral_operators as spectral
        import tropoi.spatial.transforms.separable_gauss_sh as separable
        import tropoi.temporal.tendencies.held_suarez as forcing
        import tropoi.temporal.tendencies.primitive_equations as tendencies
        from tropoi.run.held_suarez.model import build_model, build_stepper
        if run.stepper.x_prev is None:
            raise ValueError("take the FP64 starting step first")
        model = build_model(run.cfg)
        st = self._inner = build_stepper(run.cfg, model)
        ext, zonal, c_plus, c_minus = model.so._vector_analysis_pieces()
        model.so._vector_analysis_cache = (ext, _single(zonal), _single(c_plus), _single(c_minus))
        for sh in (model._ps.sh.sh, getattr(ext, "sh", ext)):
            _legendre(sh)
        _cast_attributes(model, ("lap_eigs", "f_lm", "phi_surface_lm"))
        _cast_attributes(model.so, ("lap_eigs", "_im_m_over_R", "_C_plus", "_C_minus"))
        # ProductSpace is a frozen description: replace the array it holds
        object.__setattr__(model._ps, "coslat", _single(model._ps.coslat))
        term = st.explicit_terms[0]
        _cast_attributes(term, ("_lat", "_rate"))
        op, solver = st.operator, st.solver
        op._device["cupy"] = {k: _single(v) for k, v in op._dev(cp).items()}
        solver._device["cupy"] = _single(solver._minv(cp))
        tables = solver._centred_tables(cp)
        tables.update({k: _single(v) for k, v in tables.items()})
        single_cp, single_np = _Single(cp), _Single(np)
        self._swap = [(spectral, "cp", single_cp), (separable, "cp", single_cp),
                      (tendencies, "cp", single_cp), (forcing, "np", single_np),
                      (tendencies, "sigma_native", _SigmaNative(run.cfg.nlev)),
                      (spectral, "curl_div_native", _CurlDivNative())]
        src = run.stepper
        st._x_prev, st._x_curr = _single(src.x_prev), _single(src.state)
        st._t, st._n = src.t, src.step_count
        self.dt = st.dt

    @contextlib.contextmanager
    def _as_single(self):
        saved = [(m, name, getattr(m, name)) for m, name, _ in self._swap]
        for m, name, new in self._swap:
            setattr(m, name, new)
        try:
            yield
        finally:
            for m, name, old in saved:
                setattr(m, name, old)

    def step(self):
        with self._as_single():
            t = self._inner.step()
        if self._inner.state.dtype != np.complex64:
            raise TypeError(f"the cast step promoted its state to {self._inner.state.dtype}")
        return t

    def set_levels(self, x_prev, x_curr):
        self._inner._x_prev, self._inner._x_curr = _single(x_prev), _single(x_curr)

    state = property(lambda self: self._inner.state.astype(np.complex128))
    x_prev = property(lambda self: self._inner.x_prev.astype(np.complex128))
    t = property(lambda self: self._inner.t)
    step_count = property(lambda self: self._inner.step_count)

    def state_dict(self):
        return {**self._inner.state_dict(), "scheme": "experimental precision study", **self.label,
                "x_prev": self.x_prev, "x_curr": self.state}
