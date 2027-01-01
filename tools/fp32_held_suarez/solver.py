"""An experimental Held-Suarez stepper with a chosen precision.

The equations, grid, time scheme and coefficients are those of a production
``HeldSuarezRun`` with centred damping: every table is read from its FP64
objects and converted once. What differs is the evaluation (``step.cu``):

* **Two precisions.** ``state`` is the type of the spectral prognostic fields
  and their update, ``grid`` that of the transforms and the column physics.
* **Anomalies.** The state holds ``T' = T - Tb(sigma)`` and ``q' = ln p_s - qb``.
  ``Tb`` and ``qb`` are FP64 constants. They enter only through differences
  formed in FP64: ``Tb - T_ref``, ``Tb[k] - Tb[k-1]``, ``T_eq - Tb``.
* **No cancelling linear terms.** Production evaluates the full tendency and
  subtracts the semi-implicit operator L. Here the explicit part N is written
  directly, with ``T_n = T - T_ref`` and ``A = V . grad q``::

      N_zeta  = curl F,   N_delta = div F - lap(|V|^2 / 2)
      F       = -(zeta + f) k x V - sdot dV/dsigma - R T_n grad q
      N_T     = -V . grad T' - sdot d(T' + Tb)/dsigma
                + kappa [T_n (omega/p)(G, A) + T_ref (omega/p)(A, A)] - k_T (T - T_eq)
      N_q     = -sum_k A_k Dsigma_k,      G = delta + A

  ``-(zeta + f) k x V`` goes through the same weak-form curl and divergence as
  the other terms (production expands it pointwise; both are exact for
  quadratic terms on this grid).
* ``T_eq``, with ``r_k = sigma_k e^qb / p0``, is ``max(T_min, a (1 + e) - b q' (1 + e))``
  where ``e = expm1(kappa q')``, ``b = dtheta cos^2(lat) r_k^kappa`` and
  ``a = (T_max - dT sin^2(lat) - dtheta cos^2(lat) ln r_k) r_k^kappa``.

The first step (an RK4 start) is the production one, in FP64.
"""
from __future__ import annotations

import math
import pathlib

import cupy as cp
import numpy as np
from cupy.cuda import cufft

SOURCE = pathlib.Path(__file__).with_name("step.cu")
REFERENCES = ("none", "constant", "profile")
_BLOCK = 128


def reference(run, kind: str):
    """(Tb (K,), qb) in FP64. ``none``: zero, so the state holds the full
    fields. ``constant``: T_ref and ln p0. ``profile``: the area mean of the
    equilibrium temperature at p_s = p0 on each level, and ln p0."""
    cfg, K = run.cfg, run.cfg.nlev
    if kind == "none":
        return np.zeros(K), 0.0
    qb = math.log(cfg.ps_init)
    if kind == "constant":
        return np.full(K, cfg.t_ref), qb
    if kind != "profile":
        raise ValueError(f"reference must be one of {REFERENCES}, got {kind!r}")
    from tropoi.temporal.tendencies.held_suarez import equilibrium_temperature
    x, w = np.polynomial.legendre.leggauss(64)
    sigma = np.asarray(run.model.sigma.full_levels_array())
    teq = equilibrium_temperature(np.arcsin(x)[None, :], sigma[:, None] * cfg.ps_init, cfg.forcing)
    return (teq * w).sum(axis=1) / 2.0, qb


class PrecisionStepper:
    """Continues ``run.stepper`` (at step >= 1) in the given precisions.

    ``state`` and ``x_prev`` are the full fields in complex128, so the FP64
    diagnostics of the production driver read them unchanged."""

    def __init__(self, run, *, state="float32", grid="float32", ref="profile"):
        st, model, cfg = run.stepper, run.model, run.cfg
        if st.x_prev is None:
            raise ValueError("take the FP64 starting step first")
        if st.damping_scheme != "centred" or st.lagged_terms:
            raise ValueError("only the centred damping scheme is implemented")
        if cp.any(model.phi_surface_lm):
            raise ValueError("only a flat surface is implemented")
        self.S, self.G = np.dtype(state), np.dtype(grid)
        self.CS, self.CG = (np.result_type(d, np.complex64) for d in (self.S, self.G))
        self.dt, self._t, self._n = st.dt, st.t, st.step_count
        self.label = {"state": self.S.name, "grid": self.G.name, "reference": ref}
        self.ref_t, self.ref_q = reference(run, ref)

        op, solver, so = st.operator, st.solver, model.so
        sh = model._ps.sh.sh                                 # the separable transform
        _, zonal, c_plus, _ = so._vector_analysis_pieces()
        K, n, nlat, nlon = cfg.nlev, model.l_max + 1, sh.nlat, sh.nlon
        self.K, self.n, self.nlat, self.nlon, self.nbin = K, n, nlat, nlon, nlon // 2 + 1
        self.f_in, self.f_out = 7 * K + 3, 4 * K + 1

        S = lambda a: cp.asarray(cp.asarray(a), dtype=self.S, order="C")       # noqa: E731
        G = lambda a: cp.asarray(cp.asarray(a), dtype=self.G, order="C")       # noqa: E731
        lap = cp.asnumpy(model.lap_eigs)
        inv_lap = np.zeros(n)
        inv_lap[1:] = 1.0 / lap[1:]
        self._zonal, self._cp, self._cm = S(zonal), S(c_plus), S(so._C_minus.real)
        self._inv_lap, self._c_l = S(inv_lap), S(op.c_l)
        self._hyd, self._tau, self._nu, self._minv = S(op.G), S(op.tau), S(op.nu), S(solver._Minv)
        if np.tril(op.G, -1).any() or np.triu(op.tau, 1).any():
            raise ValueError("the hydrostatic or conversion matrix is not triangular")
        if solver.operator.fast_cut != model._trunc_cut:
            raise ValueError("the implicit operator and the products have different cuts")
        self._rate = S(solver.rates)
        self._factor = S(1.0 / (1.0 + st.dt * solver.rates))
        self._p_syn, self._p_ana = G(sh._P_syn / nlon), G(sh._P_ana)

        lat = cp.asnumpy(sh.latitudes_1d)
        coslat = cp.asnumpy(model._ps.coslat).reshape(nlat, nlon)[:, 0]
        self._lat = G(np.stack([1.0 / coslat, 2.0 * model.Omega * np.sin(lat)]))
        sg, tb, t_ref = model.sigma, self.ref_t, op.t_ref
        th = np.asarray(sg.thickness)
        bod = np.array([0.0] + [sg.interface_log_ratios[k] / th[k] for k in range(1, K)])
        self._lev = G(np.stack([th, np.asarray(sg.interfaces[:K]), np.asarray(sg.alpha), bod,
                                0.5 / th, tb - t_ref, np.diff(tb, prepend=tb[0])]))
        p = cfg.forcing
        term = st.explicit_terms[0]
        s2, c2 = np.sin(lat) ** 2, np.cos(lat) ** 2
        r = np.asarray(sg.full_levels_array())[:, None] * math.exp(self.ref_q) / p.p0
        a = (p.t_max - p.delta_t_y * s2 - p.delta_theta_z * np.log(r) * c2) * r ** p.kappa
        b = p.delta_theta_z * c2 * r ** p.kappa
        rate = cp.asnumpy(term._rate).reshape(K, nlat, nlon)[:, :, 0]
        self._force = G(np.concatenate([rate.ravel(), (a - tb[:, None]).ravel(), a.ravel(),
                                        b.ravel(), p.t_min - tb]))
        self._scalars = {"inv_r": 1.0 / model.R, "r_dry": model.r_dry, "kappa": model.kappa,
                         "t_ref": t_ref, "rt_ref": op.r_dry * t_ref, "raw_nu": st.raw_nu,
                         "raw_alpha": st.raw_alpha}
        if p.kappa != model.kappa and abs(p.kappa - model.kappa) > 1e-15:
            raise ValueError("the forcing and the gas have different kappa")

        ctype = {4: "float", 8: "double"}
        options = [f"-DS={ctype[self.S.itemsize]}", f"-DG={ctype[self.G.itemsize]}"] + [
            f"-D{k}={v}" for k, v in dict(K=K, N1=n, CUT=model._trunc_cut, NLAT=nlat, NLON=nlon,
                                          NBIN=self.nbin).items()]
        module = cp.RawModule(code=SOURCE.read_text(), options=tuple(options))
        self._kernel = {k: module.get_function(k) for k in (
            "spectral_fields", "legendre_synthesis", "column_terms", "legendre_analysis", "advance")}
        single = self.G == np.float32
        self._c2r = cufft.Plan1d(nlon, cufft.CUFFT_C2R if single else cufft.CUFFT_Z2D,
                                 self.f_in * nlat)
        self._r2c = cufft.Plan1d(nlon, cufft.CUFFT_R2C if single else cufft.CUFFT_D2Z,
                                 self.f_out * nlat)
        self._a = cp.empty((self.f_in, n, n), self.CG)
        self._h = cp.empty((self.f_in, nlat, self.nbin), self.CG)
        self._g = cp.empty((self.f_in, nlat, nlon), self.G)
        self._o = cp.empty((self.f_out, nlat, nlon), self.G)
        self._ho = cp.empty((self.f_out, nlat, self.nbin), self.CG)
        self._ao = cp.empty((self.f_out, n, n), self.CG)
        self.set_levels(st.x_prev, st.state)

    # -- the state ---------------------------------------------------------------
    def _baseline(self):
        out = np.zeros(3 * self.K + 1)
        out[2 * self.K:3 * self.K] = self.ref_t
        out[3 * self.K] = self.ref_q
        return cp.asarray(out * math.sqrt(4.0 * math.pi))

    def _store(self, full):
        x = full.astype(np.complex128)
        x[:, 0, 0] -= self._baseline()
        return cp.ascontiguousarray(x.astype(self.CS))

    def _full(self, x):
        out = x.astype(np.complex128)
        out[:, 0, 0] += self._baseline()
        return out

    def set_levels(self, x_prev, x_curr):
        """Set both time levels from full complex128 fields."""
        self._prev, self._curr = self._store(x_prev), self._store(x_curr)

    state = property(lambda self: self._full(self._curr))
    x_prev = property(lambda self: self._full(self._prev))
    t = property(lambda self: self._t)
    step_count = property(lambda self: self._n)

    def state_dict(self):
        return {"scheme": "experimental precision study", "dt": self.dt, "t": self._t,
                "step": self._n, **self.label, "x_prev": self.x_prev, "x_curr": self.state}

    # -- the step ----------------------------------------------------------------
    def _launch(self, name, n, *args):
        self._kernel[name](((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)

    def explicit(self):
        """Coefficients of the explicit terms at the middle level (in ``_ao``)."""
        s, S, G = self._scalars, self.S.type, self.G.type
        nn, K = self.n * self.n, self.K
        self._launch("spectral_fields", (K + 1) * nn, self._curr, self._inv_lap, self._zonal,
                     self._cp, self._cm, S(s["inv_r"]), self._a)
        self._launch("legendre_synthesis", self._h.size, self._p_syn, self._a, self._h,
                     np.int32(self.f_in))
        self._c2r.fft(self._h, self._g, cufft.CUFFT_INVERSE)
        self._launch("column_terms", self.nlat * self.nlon, self._g, self._lat, self._lev,
                     self._force, G(s["r_dry"]), G(s["kappa"]), G(s["t_ref"]), self._o)
        self._r2c.fft(self._o, self._ho, cufft.CUFFT_FORWARD)
        self._launch("legendre_analysis", self._ao.size, self._p_ana, self._ho, self._ao,
                     np.int32(self.f_out))

    def step(self):
        s, S = self._scalars, self.S.type
        self.explicit()
        self._launch("advance", self.n * self.n, self._prev, self._curr, self._ao, self._zonal,
                     self._cp, self._cm, self._c_l, self._hyd, self._tau, self._nu, self._minv,
                     self._rate, self._factor, S(s["inv_r"]), S(s["rt_ref"]), S(self.dt),
                     S(s["raw_nu"]), S(s["raw_alpha"]))
        self._t += self.dt
        self._n += 1
        return self._t
