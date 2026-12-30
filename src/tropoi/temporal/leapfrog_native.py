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

Two experimental precisions (SEMI_IMPLICIT.md, section 11) run the same
equations in FP32 around FP64 references, T' = T - Tb(sigma), q' = ln p_s - qb:

* ``"mixed"``: the state and its update stay in FP64; the transforms and the
  column terms are FP32;
* ``"single"``: the two time levels are FP32 too, held as :class:`Anomalies`.

Both hold the atmosphere's mass: after each step the global mean of ln p_s is
shifted so that the area mean of p_s is the one recorded with the reference
(:class:`_MassFixer`).

The explicit and lagged terms always read the full state in FP64 and return
FP64 tendencies.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from tropoi.temporal.native.library import LEAPFROG

__all__ = ["Anomalies", "NativeLeapfrog", "PRECISIONS"]

#: precision -> (type of the spectral state, type of the grid fields).
#: "control" evaluates the anomaly form of "mixed" in FP64: its difference from
#: "double" is formulation, that of "mixed" from it rounding. For tests and
#: studies; the run configurations do not offer it.
PRECISIONS = {"double": (np.float64, np.float64), "mixed": (np.float64, np.float32),
              "single": (np.float32, np.float32), "control": (np.float64, np.float64)}
_NUMBER = {np.float64: "pt::real", np.float32: "pt::single"}
_FIXES_MASS = ("mixed", "single")     # "control" stays comparable with "double"
_Y00 = math.sqrt(4.0 * math.pi)       # a uniform field f has the (0, 0) coefficient f * _Y00

_BLOCK = 128
_ABSENT = np.uintp(0)                 # a null pointer argument


class Anomalies:
    """One FP32 time level: the state's coefficients less those of a reference
    that is uniform on each level. ``mean``: the reference's (0, 0)
    coefficients of the T and ln p_s rows (FP64, K + 1). Not modified once made."""

    def __init__(self, data, mean):
        self.data, self.mean = data, mean
        self._full = None

    @classmethod
    def of(cls, full, mean, exact=None) -> "Anomalies":
        """The FP64 state ``full`` rounded. ``exact`` (K + 1): the anomalies'
        own (0, 0) coefficients, when known: the subtraction does not always
        give back the bits that :attr:`full` was made from."""
        x = full.copy()
        first = x.shape[0] - mean.size
        x[first:, 0, 0] -= mean
        data = x.astype(np.complex64)
        if exact is not None:
            import cupy as cp
            data[first:, 0, 0] = cp.asarray(np.asarray(exact, dtype=np.float32))
        return cls(data, mean)

    @property
    def exact(self) -> list:
        """The (0, 0) anomalies of the T and ln p_s rows, for :meth:`of`."""
        return [float(v) for v in self.data[-self.mean.size:, 0, 0].real.get()]

    @property
    def full(self):
        """The full state in FP64."""
        if self._full is None:
            x = self.data.astype(np.complex128)
            x[-self.mean.size:, 0, 0] += self.mean
            self._full = x
        return self._full


class _MassFixer:
    """Scales p_s by ``M0 / M``, uniformly: ``ln(M0 / M)`` added to the global
    mean of ln p_s, no other coefficient. ``M``: the area mean of p_s on the
    model's grid in FP64, as the runs report it."""

    def __init__(self, model):
        import cupy as cp
        self._sh = model.sh
        w = cp.asarray(model.grid.cell_areas, dtype=cp.float64).ravel()
        self._weights = w / w.sum()
        self._log_mean = cp.ReductionKernel(
            "float64 q, float64 w", "float64 y", "exp(q) * w", "a + b", "y = log(a)", "0",
            "pt_log_mean_exp")
        # one launch; the sum is formed in FP64 and rounded once
        self._shift = cp.ElementwiseKernel(
            "T x, float64 log_mean, float64 target, float64 y00", "T y",
            "y = T(x.real() + (target - log_mean) * y00, x.imag())", "pt_shift_mean")

    def log_mean(self, ln_ps):
        """``ln <exp(field)>`` of the (n, n) coefficients ``ln_ps``, on the device."""
        return self._log_mean(self._sh.inv_transform(ln_ps.astype(np.complex128)).ravel(),
                              self._weights)

    def apply(self, ln_ps, log_target: float) -> None:
        """Give ``ln_ps`` (modified) the mean ``exp(log_target)``."""
        mean = ln_ps[0, 0]
        self._shift(mean, self.log_mean(ln_ps), log_target, _Y00, mean)


class NativeLeapfrog:
    """The step for one model, semi-implicit solver and set of dampers.

    ``dampers``: the damping applied after the solve (the lagged scheme);
    centred damping is already part of ``solver``. ``relaxation``: a
    Held-Suarez :class:`~tropoi.temporal.tendencies.held_suarez.
    NewtonianRelaxation` to evaluate with the column terms, or None.
    ``precision``: a key of :data:`PRECISIONS`.
    """

    def __init__(self, model, solver, *, raw_nu: float, raw_alpha: float,
                 dampers: Sequence = (), relaxation=None, precision: str = "double"):
        import cupy as cp
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {sorted(PRECISIONS)}, got {precision!r}")
        self.precision = precision
        self._state, self._grid = PRECISIONS[precision]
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
        S, G = self._state, self._grid
        state = lambda a: cp.asarray(cp.asarray(a), dtype=S, order="C")               # noqa: E731
        table = lambda a: cp.asarray(cp.asarray(a), dtype=G, order="C")               # noqa: E731

        # horizontal operators
        so, r = model.so, float(model.R)
        lap = cp.asnumpy(model.lap_eigs)
        inv_lap = np.zeros(n)
        inv_lap[1:] = 1.0 / lap[1:]
        self._inv_lap = state(inv_lap)
        self._zonal = state(np.arange(n) / r)
        self._c_plus, self._c_minus = state(so._C_plus.real), state(so._C_minus.real)
        self._inv_radius = S(1.0 / r)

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
        self._column_levels = [thickness, np.asarray(sigma.interfaces[:K]),
                               np.asarray(sigma.alpha), ratio]
        self._full_levels, self._t_ref = full, op.t_ref
        self._gas = tuple(G(v) for v in (model.r_dry, model.kappa, op.t_ref))
        self._forcing = relaxation
        self._reference: Optional[dict] = None
        self._mean = _ABSENT
        self._mass = _MassFixer(model) if precision in _FIXES_MASS else None
        if precision != "double":
            self._relaxation = None        # needs the reference (set_reference)
        else:
            levels = [*self._column_levels, np.zeros(K), np.zeros(K)]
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
            self._cut, state(op.c_l), state(op.G), state(op.tau), state(op.nu),
            state(solver._Minv), state(rates), state(1.0 / (1.0 + solver.dt * rates)),
            state(lagged),
            cp.asarray(model.phi_surface_lm, dtype=np.result_type(S, np.complex64), order="C"),
            *(S(v) for v in (op.r_dry * op.t_ref, solver.dt, raw_nu, raw_alpha)))
        if precision == "single" and (rates[2 * K:, 0].any() or (lagged[2 * K:, 0] != 1.0).any()):
            raise ValueError("a damping of the global mean of T or ln p_s acts on the full "
                             "fields; precision = 'single' holds anomalies")

        code = (f"// pt leapfrog sources {LEAPFROG.digest(device=True)}\n"
                + LEAPFROG.device.read_text())
        module = cp.RawModule(code=code, options=LEAPFROG.device_options()
                              + (f"-DPT_K={K}", f"-DPT_N={n}", f"-DPT_STATE={_NUMBER[S]}",
                                 f"-DPT_GRID={_NUMBER[G]}"))
        self._kernels = {name: module.get_function(f"pt_{name}") for name in (
            "spectral_fields", "column_terms", "anomaly_column_terms", "advance")}
        self._shape = (3 * K + 1, n, n)
        self._coefficients = cp.empty((7 * K + 3, n, n), np.result_type(G, np.complex64))
        self._terms = cp.empty((4 * K + 1, self._points), G)
        if G is np.float64:
            self._synthesize = self._synthesis.inv_transform_batch
            self._analyze = self._analysis.transform_batch
        else:
            from tropoi.spatial.transforms.single_gauss_sh import SingleGaussTransform
            transform = SingleGaussTransform(getattr(ps.sh, "sh", ps.sh), 7 * K + 3, 4 * K + 1)
            self._synthesize, self._analyze = transform.synthesize, transform.analyze
        if precision != "double":
            self._nlon = int(geometry.nlon)
            self._latitudes = cp.asnumpy(latitude).reshape(-1, self._nlon)[:, 0]

    def _launch(self, name, threads, *args):
        self._kernels[name](((threads + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)

    # -- the reference of the anomalies ------------------------------------------
    @property
    def reference(self) -> Optional[dict]:
        """``{"temperature": [K values], "ln_ps": value}`` in FP64, and
        ``"log_mean_ps"``, the logarithm of the area mean of p_s that the step
        holds; None before the first step and in double precision."""
        return self._reference

    def set_reference(self, reference: Optional[dict]) -> None:
        """The reference to hold the anomalies about, from :attr:`reference` of
        the run being continued; None: choose it at the next step."""
        import cupy as cp
        if self.precision == "double":
            if reference is not None:
                raise ValueError("double precision holds full fields, without a reference")
            return
        self._reference, self._mean = None, _ABSENT
        if reference is None:
            return
        K = self.model.nlev
        tb, qb = np.array(reference["temperature"], dtype=np.float64), float(reference["ln_ps"])
        if tb.shape != (K,) or not (np.isfinite(tb).all() and math.isfinite(qb)):
            raise ValueError(f"the reference needs {K} finite temperatures and a finite ln p_s")
        if self._mass is not None and not math.isfinite(reference.get("log_mean_ps", math.nan)):
            raise ValueError("the reference has no mass (log_mean_ps) for the step to hold")
        table = lambda a: cp.asarray(np.ascontiguousarray(a), dtype=self._grid)       # noqa: E731
        self._levels = table(np.concatenate([
            *self._column_levels, tb - self._t_ref, np.diff(tb, prepend=tb[0]), np.zeros(K)]))
        nlat = self._latitudes.size
        if self._forcing is None:
            tables, kappa = _ABSENT, 0.0
        else:
            p, kappa = self._forcing.params, self._forcing.params.kappa
            s2, c2 = np.sin(self._latitudes) ** 2, np.cos(self._latitudes) ** 2
            r = self._full_levels[:, None] * math.exp(qb) / p.p0
            b = p.delta_theta_z * c2 * r ** kappa
            a = (p.t_max - p.delta_t_y * s2 - p.delta_theta_z * np.log(r) * c2) * r ** kappa
            rate = cp.asnumpy(self._forcing._rate).reshape(K, nlat, self._nlon)[:, :, 0]
            tables = table(np.concatenate([v.ravel() for v in (
                rate, a - tb[:, None], a, b, p.t_min - tb)]))
        self._relaxation = (tables, self._grid(kappa), np.int32(nlat), np.int32(self._nlon))
        self._mean = cp.asarray(np.append(tb, qb) * _Y00)
        self._reference = {"temperature": [float(t) for t in tb], "ln_ps": qb}
        if self._mass is not None:
            self._reference["log_mean_ps"] = log_mass = float(reference["log_mean_ps"])
            self._log_target = log_mass - (qb if self.precision == "single" else 0.0)

    def _choose_reference(self, x) -> None:
        """T: with a Newtonian relaxation, the area mean of its equilibrium
        temperature at the mean ln p_s; otherwise the mean of ``x`` on each
        level. ln p_s: the mean of ``x``. The mass: that of ``x``."""
        K = self.model.nlev
        mean = (x[2 * K:, 0, 0].real / _Y00).get()
        tb, qb = mean[:K], float(mean[K])
        if self._forcing is not None:
            from tropoi.temporal.tendencies.held_suarez import equilibrium_temperature
            y, w = np.polynomial.legendre.leggauss(64)
            t_eq = equilibrium_temperature(np.arcsin(y)[None, :], self._full_levels[:, None]
                                           * math.exp(qb), self._forcing.params)
            tb = (t_eq * w).sum(axis=1) / 2.0
        reference = {"temperature": tb, "ln_ps": qb}
        if self._mass is not None:
            reference["log_mean_ps"] = float(self._mass.log_mean(x[3 * K]))
        self.set_reference(reference)

    def anomalies(self, full, exact) -> Anomalies:
        """The FP32 level that ``full`` and ``exact`` (:attr:`Anomalies.exact`)
        were saved from."""
        return Anomalies.of(full, self._mean, exact)

    # -- the step ----------------------------------------------------------------
    def step(self, x_prev, x_curr, extra=None) -> tuple[Any, Any]:
        """``(filtered X^n, X^{n+1})`` from ``X^{n-1}`` and ``X^n``, as new
        arrays (``"single"``: :class:`Anomalies`, which it also takes).
        ``extra``: explicit tendencies to add, in the state's layout."""
        import cupy as cp
        if self.precision != "double" and self._reference is None:
            self._choose_reference(x_curr)
        levels = [self._level(x) for x in (x_prev, x_curr)]
        if extra is not None:
            extra = self._checked(extra, cp.complex128)
        x_prev, x_curr = levels
        K, nn = self.model.nlev, self._shape[1] * self._shape[2]
        # a state of anomalies has the reference taken out already
        mean = _ABSENT if self.precision == "single" else self._mean
        self._launch("spectral_fields", (K + 1) * nn, x_curr, self._inv_lap, self._zonal,
                     self._c_plus, self._c_minus, self._inv_radius, mean, self._coefficients)
        fields = self._synthesize(self._coefficients)
        self._launch("column_terms" if self.precision == "double" else "anomaly_column_terms",
                     self._points, np.int64(self._points),
                     cp.ascontiguousarray(fields), self._inv_coslat, self._coriolis, self._levels,
                     *self._gas, *self._relaxation, self._terms)
        a = cp.ascontiguousarray(self._analyze(self._terms))
        new_prev, new_curr = cp.empty_like(x_prev), cp.empty_like(x_curr)
        self._launch("advance", nn, x_prev, x_curr, a,
                     _ABSENT if extra is None else extra, self._zonal, self._c_plus,
                     self._c_minus, self._inv_radius, *self._implicit, new_prev, new_curr)
        if self._mass is not None:
            self._mass.apply(new_curr[3 * K], self._log_target)
        if self.precision == "single":
            return Anomalies(new_prev, self._mean), Anomalies(new_curr, self._mean)
        return new_prev, new_curr

    def _checked(self, x, dtype):
        import cupy as cp
        if x.shape != self._shape or x.dtype != dtype:
            raise ValueError(f"expected {np.dtype(dtype)} stacks of shape {self._shape}, "
                             f"got {x.dtype} {x.shape}")
        return cp.ascontiguousarray(x)

    def _level(self, x):
        """A time level in the state's type."""
        if isinstance(x, Anomalies):
            return x.data
        x = self._checked(x, np.complex128)
        return Anomalies.of(x, self._mean).data if self.precision == "single" else x
