"""The native (portable C++) semi-implicit leapfrog step of the primitive equations.

:class:`NativeLeapfrog` takes one step of :class:`~tropoi.temporal.
semi_implicit.SemiImplicitLeapfrogStepper` in three kernel launches and the
model's two batched transforms. The scheme is the stepper's own; the
evaluation differs: the explicit part ``N = tendency - L X`` is written
directly (``pt/temporal/leapfrog.h``) instead of evaluating the full tendency
and subtracting ``L X``, which also takes 7K + 3 syntheses and 4K + 1
analyses instead of 12K + 4 and 6K + 1. The results agree to rounding, not
bit for bit.

It covers flat and mountainous surfaces, both damping schemes and any
explicit or lagged term. GPU only, like the primitive-equation model.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from tropoi.temporal.native.library import LEAPFROG

__all__ = ["NativeLeapfrog"]

_BLOCK = 128
_ABSENT = np.uintp(0)                 # a null pointer argument


class NativeLeapfrog:
    """The step for one model, semi-implicit solver and set of dampers.

    ``dampers``: the damping applied after the solve (the lagged scheme);
    centred damping is already part of ``solver``. ``relaxation``: a
    Held-Suarez :class:`~tropoi.temporal.tendencies.held_suarez.
    NewtonianRelaxation` to evaluate with the column terms, or None.
    """

    def __init__(self, model, solver, *, raw_nu: float, raw_alpha: float,
                 dampers: Sequence = (), relaxation=None):
        import cupy as cp
        op, sigma = solver.operator, model.sigma
        K, n = model.nlev, model.l_max + 1
        cut = model.retained_truncation
        if op.K != K or op.n != n or op.fast_cut != cut or op.r_dry != model.r_dry:
            raise ValueError("the semi-implicit operator was built for another model")
        if cut > model.l_max - 1:
            raise ValueError(f"the retained truncation {cut} must be below l_max = {model.l_max}")
        if np.tril(op.G, -1).any() or np.triu(op.tau, 1).any():
            raise ValueError("the hydrostatic or the conversion matrix is not triangular")
        self.model = model
        self._cut = np.int32(cut)
        self._synthesis = self._analysis = model._ps.sh
        table = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=cp.float64))       # noqa: E731

        # horizontal operators
        so, r = model.so, float(model.R)
        lap = cp.asnumpy(model.lap_eigs)
        inv_lap = np.zeros(n)
        inv_lap[1:] = 1.0 / lap[1:]
        self._inv_lap = table(inv_lap)
        self._zonal = table(np.arange(n) / r)
        self._c_plus, self._c_minus = table(so._C_plus.real), table(so._C_minus.real)
        self._inv_radius = np.float64(1.0 / r)

        # columns
        ps = model._ps
        geometry = ps.geometry if ps.geometry is not None else model.grid
        latitude = cp.asarray(geometry.point_latitudes, dtype=cp.float64).ravel()
        self._points = int(latitude.size)
        self._inv_coslat = table(1.0 / ps.coslat.ravel())
        self._coriolis = table(2.0 * model.Omega * cp.sin(latitude))
        thickness = np.asarray(sigma.thickness, dtype=np.float64)
        full = np.asarray(sigma.full_levels_array(), dtype=np.float64)
        ratio = np.array([0.0] + [sigma.interface_log_ratios[k] / thickness[k]
                                  for k in range(1, K)])
        levels = [thickness, np.asarray(sigma.interfaces[:K]), np.asarray(sigma.alpha), ratio]
        self._gas = tuple(np.float64(v) for v in (model.r_dry, model.kappa, op.t_ref))
        if relaxation is None:
            levels.append(np.zeros(K))
            self._relaxation = (_ABSENT,) * 4 + (np.float64(0.0),) * 2
        else:
            p = relaxation.params
            s, c = cp.sin(latitude), cp.cos(latitude)
            levels.append(np.log(full / p.p0))
            self._relaxation = (
                table(relaxation._rate.reshape(K, -1)), table(p.t_max - p.delta_t_y * s * s),
                table(p.delta_theta_z * c * c), table((full / p.p0) ** p.kappa),
                np.float64(p.kappa), np.float64(p.t_min))
        self._levels = table(np.concatenate(levels))

        # the implicit solve and the damping
        rates = solver.rates if solver.rates is not None else np.zeros((3 * K + 1, n))
        lagged = np.ones((3 * K + 1, n))
        for d in dampers:
            lagged = lagged * d.factor(2.0 * solver.dt)
        self._implicit = (
            self._cut, table(op.c_l), table(op.G), table(op.tau), table(op.nu),
            table(solver._Minv), table(rates), table(1.0 / (1.0 + solver.dt * rates)),
            table(lagged), cp.ascontiguousarray(model.phi_surface_lm),
            *(np.float64(v) for v in (op.r_dry * op.t_ref, solver.dt, raw_nu, raw_alpha)))

        code = (f"// pt leapfrog sources {LEAPFROG.digest(device=True)}\n"
                + LEAPFROG.device.read_text())
        module = cp.RawModule(code=code, options=LEAPFROG.device_options()
                              + (f"-DPT_K={K}", f"-DPT_N={n}"))
        self._kernels = {name: module.get_function(f"pt_{name}") for name in (
            "spectral_fields", "column_terms", "advance")}
        self._shape = (3 * K + 1, n, n)
        self._coefficients = cp.empty((7 * K + 3, n, n), cp.complex128)
        self._terms = cp.empty((4 * K + 1, self._points), cp.float64)

    def _launch(self, name, threads, *args):
        self._kernels[name](((threads + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)

    def step(self, x_prev, x_curr, extra=None):
        """``(filtered X^n, X^{n+1})`` from ``X^{n-1}`` and ``X^n``, as new
        arrays. ``extra``: explicit tendencies to add, in the state's layout."""
        import cupy as cp
        stacks = [x_prev, x_curr] + ([] if extra is None else [extra])
        for i, x in enumerate(stacks):
            if x.shape != self._shape or x.dtype != cp.complex128:
                raise ValueError(f"expected complex128 stacks of shape {self._shape}, "
                                 f"got {x.dtype} {x.shape}")
            stacks[i] = cp.ascontiguousarray(x)
        x_prev, x_curr = stacks[:2]
        K, nn = self.model.nlev, self._shape[1] * self._shape[2]
        self._launch("spectral_fields", (K + 1) * nn, x_curr, self._inv_lap, self._zonal,
                     self._c_plus, self._c_minus, self._inv_radius, self._coefficients)
        fields = self._synthesis.inv_transform_batch(self._coefficients)
        self._launch("column_terms", self._points, np.int64(self._points),
                     cp.ascontiguousarray(fields), self._inv_coslat, self._coriolis, self._levels,
                     *self._gas, *self._relaxation, self._terms)
        a = cp.ascontiguousarray(self._analysis.transform_batch(self._terms))
        new_prev, new_curr = cp.empty_like(x_prev), cp.empty_like(x_curr)
        self._launch("advance", nn, x_prev, x_curr, a,
                     _ABSENT if extra is None else stacks[2], self._zonal, self._c_plus,
                     self._c_minus, self._inv_radius, *self._implicit, new_prev, new_curr)
        return new_prev, new_curr
