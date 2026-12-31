"""Boundary-layer stress and diffusion as a lagged stepper term.

:class:`BoundaryLayerDiffusion` applies the dry boundary layer of
:mod:`tropoi.physics.boundary_layer` to the
primitive-equation state: one implicit column solve per step for u, v
and the dry static energy, with the bulk surface stress as the implicit
bottom condition of the momentum solve and a zero-flux bottom for the
dry static energy (the surface sensible flux stays in the column
physics). Like every other nonlinear momentum term it is evaluated on
the backend product grid: winds and temperature are synthesized there,
the momentum change returns through the weak-form vector analysis, the
temperature change through a scalar analysis, and both are truncated at
the model's product cut.

A *lagged* term of the semi-implicit stepper, evaluated at the old time
level with the leapfrog window: the solve runs over the window, so the
tendency it returns applies exactly the implicit solution - monotone,
no overshoot, whatever the stiffness (over a thin lowest layer the stress
and the first interior interface are far beyond an explicit step).

Energy: the dry-static-energy solve conserves the mass-weighted column
enthalpy to round-off (zero-flux boundaries, geopotential frozen). The
momentum solve removes kinetic energy (stress plus diffusion). With
``heating=True`` the term adds

    Q = -[(u + u') du + (v + v') dv] / (2 c_p w)

whose mass-weighted column integral equals that removal identically
(the trapezoid identity u'^2 - u^2 = (u' + u)(u' - u)); with
``heating=False`` the removal is left to the measured residual, like
every other sink. Either way the term accumulates its area-mean
kinetic-energy tendency (W m^-2, negative = removal, via the analyzed
monopole) so a run records it.

The slab temperature it reads is the column coupling's state-grid
field, carried to the product grid through the spectral basis (one
analysis and one synthesis per step).

GPU (CuPy), like the model it acts on.
"""
from __future__ import annotations

import math

import numpy as np

from tropoi.physics.boundary_layer import (boundary_layer_depth, diffusivity_profile,
                                           exchange_coefficient, implicit_column_diffusion,
                                           monin_obukhov_diffusivity_profile)
from tropoi.physics.monin_obukhov import SMALL, MoninObukhovOptions
from tropoi.physics.surface import SENSIBLE_SCHEMES

__all__ = ["BoundaryLayerDiffusion"]


class BoundaryLayerDiffusion:
    """FHZ06 bulk stress + implicit K-profile diffusion."""

    def __init__(self, model, coupling, *, gravity: float, cp: float,
                 gas_constant: float, dt: float, roughness_length: float,
                 critical_richardson: float = 1.0, rich_crit_pbl: float = 1.0,
                 frac_inner: float = 0.1, gustiness: float = 0.0,
                 heating: bool = True, scheme: str = "fhz06",
                 roughness_heat: float = None, monin_obukhov: dict = None,
                 fused_kernel: bool = False):
        # argument validation before anything that touches the model or the
        # coupling, so a mis-specified term fails on its own terms
        if scheme not in SENSIBLE_SCHEMES:
            raise ValueError(f"scheme must be one of {SENSIBLE_SCHEMES}, not {scheme!r}")
        if fused_kernel and scheme != "monin_obukhov":
            raise ValueError("fused_kernel applies only to the monin_obukhov scheme")
        import cupy as cp_mod
        if coupling.surface_temperature is None:
            raise ValueError("the boundary layer needs a surface temperature")
        self.model = model
        self.coupling = coupling
        self.gravity = float(gravity)
        self.cp = float(cp)
        self.gas_constant = float(gas_constant)
        self.dt = float(dt)
        self.roughness_length = float(roughness_length)
        self.critical_richardson = float(critical_richardson)
        self.rich_crit_pbl = float(rich_crit_pbl)
        self.frac_inner = float(frac_inner)
        self.gustiness = float(gustiness)
        self.heating = bool(heating)
        self.scheme = str(scheme)
        self.roughness_heat = (self.roughness_length if roughness_heat is None
                               else float(roughness_heat))
        self.monin_obukhov = None
        self.fused_kernel = bool(fused_kernel)
        if self.scheme == "monin_obukhov":
            self.monin_obukhov = MoninObukhovOptions(**dict(monin_obukhov or {}))
        self._drag = None
        if self.fused_kernel:
            from tropoi.physics.monin_obukhov_cuda import surface_drag_fused
            self._drag = surface_drag_fused
        else:
            from tropoi.physics.monin_obukhov import surface_drag
            self._drag = surface_drag
        self.last_richardson = None
        ps = model._ps
        self._shape = ps.coslat.shape
        self._sigma_int = cp_mod.asarray(model.sigma.interfaces_array())[:, None]
        self._phi_s = ps.sh.inv_transform(model.phi_surface_lm).real.ravel()
        # budget: accumulated kinetic-energy removal (J m^-2) and time (s)
        self.budget_time = 0.0
        self.kinetic_sink = 0.0
        self.last_max_depth = 0.0

    def signature(self) -> dict:
        out = {"kind": "boundary_layer_diffusion", "roughness_length": self.roughness_length,
               "critical_richardson": self.critical_richardson,
               "rich_crit_pbl": self.rich_crit_pbl, "frac_inner": self.frac_inner,
               "gustiness": self.gustiness, "heating": self.heating}
        # the signature of an FHZ06 term is left exactly as it was, so every
        # configuration that predates this scheme keeps its canonical hash
        if self.scheme != "fhz06":
            # the FHZ06 critical Richardson number has no counterpart under
            # Monin-Obukhov (its role is taken by monin_obukhov.rich_crit),
            # so recording it would name a parameter that does nothing
            del out["critical_richardson"]
            out["scheme"] = self.scheme
            out["roughness_heat"] = self.roughness_heat
            out["monin_obukhov"] = self.monin_obukhov.signature()
            if self.fused_kernel:
                # the fused kernel agrees with the vectorized path to about
                # 1e-13 relative, not bit for bit, so a run says which it used
                out["fused_kernel"] = True
        return out

    # -- budget -----------------------------------------------------------
    def budget_means(self, *, reset: bool = False) -> dict:
        t = self.budget_time
        out = {"kinetic_sink": self.kinetic_sink / t if t > 0 else 0.0, "seconds": t,
               "max_depth": self.last_max_depth}
        if reset:
            self.budget_time = 0.0
            self.kinetic_sink = 0.0
        return out

    def state_dict(self) -> dict:
        return {"budget_time": self.budget_time, "kinetic_sink": self.kinetic_sink}

    def load_state_dict(self, d: dict) -> None:
        self.budget_time = float(d.get("budget_time", 0.0))
        self.kinetic_sink = float(d.get("kinetic_sink", 0.0))

    # -- the term ---------------------------------------------------------
    def _synthesize(self, sh, coeffs):
        import cupy as cp_mod
        batch = getattr(sh, "inv_transform_batch", None)
        if batch is not None:
            return batch(coeffs)
        return cp_mod.stack([sh.inv_transform(c).real for c in coeffs])

    def _analyze(self, sh, fields):
        import cupy as cp_mod
        batch = getattr(sh, "transform_batch", None)
        if batch is not None:
            return batch(fields)
        return cp_mod.stack([sh.transform(f) for f in fields])

    def _winds(self, coeffs):
        """(u, v) of every level on the product grid, each (K, n_points).

        The dynamics' level-batched machinery (``_inv_laplacian`` and
        ``_stack_derivs`` over the whole stack, as in
        ``PrimitiveEquations._tendency_batched`` and the momentum-sink
        heating): the 4K wind derivatives are synthesized together, then
        combined with exactly the elementwise operations of
        ``PrimitiveEquations._wind_from``. The inverse Laplacian and the
        derivative operators are elementwise, so the coefficients
        synthesized are bitwise the per-level ones; only the synthesis is
        batched. :meth:`_winds_reference` is the per-level evaluation this
        replaces and stays the numerical reference
        (``tests/test_boundary_layer_winds.py`` bounds the difference).
        """
        import cupy as xp
        m = self.model
        K = m.nlev
        ps = m._ps
        psi_lam, psi_snt = m._stack_derivs(m._inv_laplacian(coeffs[0:K]))
        chi_lam, chi_snt = m._stack_derivs(m._inv_laplacian(coeffs[K:2 * K]))
        g = self._synthesize(ps.sh, xp.concatenate([psi_lam, psi_snt, chi_lam, chi_snt]))
        g = g.real.reshape((4 * K,) + tuple(ps.coslat.shape))
        psi_lam, psi_snt = g[0:K], g[K:2 * K] / m.R
        chi_lam, chi_snt = g[2 * K:3 * K], g[3 * K:4 * K] / m.R
        u = (psi_snt + chi_lam) / ps.coslat
        v = (psi_lam - chi_snt) / ps.coslat
        return u.reshape(K, -1), v.reshape(K, -1)

    def _winds_reference(self, coeffs):
        """The per-level evaluation of :meth:`_winds` (one synthesis per
        derivative and level): the numerical reference."""
        import cupy as xp
        m = self.model
        K = m.nlev
        ps = m._ps
        us, vs = [], []
        for k in range(K):
            u, v = m._wind_from(ps.sh, ps.coslat, m._inv_laplacian(coeffs[k]),
                                m._inv_laplacian(coeffs[K + k]))
            us.append(u.ravel())
            vs.append(v.ravel())
        return xp.stack(us), xp.stack(vs)

    def __call__(self, coeffs, t: float, window: float):
        import cupy as xp
        from tropoi.spatial.sigma_coordinate import hydrostatic_geopotential
        m = self.model
        K = m.nlev
        ps = m._ps
        sh_p = ps.sh
        g, cp, r = self.gravity, self.cp, self.gas_constant
        w = float(window)

        # Product-grid columns: T, p interfaces, winds, heights, slab T.
        temperature = self._synthesize(sh_p, coeffs[2 * K:3 * K]).real.reshape(K, -1)
        surf_p = xp.exp(sh_p.inv_transform(coeffs[3 * K]).real).ravel()
        p_int = self._sigma_int * surf_p[None, :]
        u, v = self._winds(coeffs)
        phi_full, phi_below = hydrostatic_geopotential(m.sigma, temperature, self._phi_s, r)
        z_full = (phi_full - self._phi_s) / g
        z_interface = (phi_below[:K - 1] - self._phi_s) / g      # interior interfaces
        ts_state = self.coupling.surface_temperature.reshape(
            m.grid.point_latitudes.shape)
        ts = sh_p.inv_transform(m.sh.transform(ts_state)).real.ravel()

        # Surface exchange, depth, diffusivity, conductances.
        gust2 = self.gustiness * self.gustiness
        speed1 = xp.sqrt(u[-1] * u[-1] + v[-1] * v[-1] + gust2)
        dse = cp * temperature + g * z_full
        t_interface = 0.5 * (temperature[:K - 1] + temperature[1:])
        rho_interface = p_int[1:K] / (r * t_interface)
        dz = z_full[:K - 1] - z_full[1:]
        mass = (p_int[1:] - p_int[:K]) / g
        rho1 = 0.5 * (p_int[-1] + p_int[-2]) / (r * temperature[-1])
        if self.scheme == "monin_obukhov":
            # theta of the lowest level referenced to the surface pressure,
            # formed from the same Simmons-Burridge height the Richardson
            # number uses (see surface.monin_obukhov_sensible_heat_flux)
            theta1 = temperature[-1] * xp.exp(g * z_full[-1] / (cp * temperature[-1]))
            exchange = self._drag(
                theta1, ts, z_full[-1], speed1, gravity=g,
                roughness_momentum=self.roughness_length,
                roughness_heat=self.roughness_heat,
                opts=self.monin_obukhov).require_convergence()
            u_star = exchange.u_star
            h = boundary_layer_depth(z_full, dse, u * u + v * v, g,
                                     critical_richardson=self.rich_crit_pbl,
                                     wind_floor=0.0, wind_offset=SMALL)
            k_m, k_h = monin_obukhov_diffusivity_profile(
                z_interface, u_star, exchange.b_star, h,
                frac_inner=self.frac_inner, options=self.monin_obukhov)
            conductance_m = rho_interface * k_m / dz
            conductance_h = rho_interface * k_h / dz
            stress_conductance = rho1 * exchange.drag_m * speed1
            self.last_richardson = exchange.richardson
        else:
            coefficient = exchange_coefficient(
                ts, temperature[-1], z_full[-1], speed1, cp, g,
                roughness_length=self.roughness_length,
                critical_richardson=self.critical_richardson)
            u_star = xp.sqrt(coefficient) * speed1
            h = boundary_layer_depth(z_full, dse, u * u + v * v, g,
                                     critical_richardson=self.rich_crit_pbl)
            diffusivity = diffusivity_profile(z_interface, u_star, h,
                                              frac_inner=self.frac_inner)
            conductance_m = conductance_h = rho_interface * diffusivity / dz
            stress_conductance = rho1 * coefficient * speed1

        # The implicit solves and the changes they imply.
        # u and v share the momentum matrix: one assembly, one launch.
        u_new, v_new = implicit_column_diffusion(xp.stack((u, v)), mass, conductance_m, w,
                                                 bottom_conductance=stress_conductance)
        s_new = implicit_column_diffusion(dse, mass, conductance_h, w)
        du = u_new - u
        dv = v_new - v
        d_temp = (s_new - dse) / cp
        kinetic_change = ((u_new + u) * du + (v_new + v) * dv) / (2.0 * w)  # W/kg
        if self.heating:
            d_temp = d_temp - (w / cp) * kinetic_change

        # Spectral tendencies: weak-form vector analysis for the momentum
        # rows, scalar analysis for temperature, both at the product cut.
        # Each block of K levels is analyzed and copied at once, up to the cut.
        curl, div = m.so.vector_curl_div_spectral_batch(du / w, dv / w, truncate=False)
        out = xp.zeros_like(coeffs)
        shape = self._shape
        n = m._trunc_cut + 1
        out[:K, 1:n, :n] = xp.asarray(curl)[:, 1:n, :n]       # no global mean of vorticity
        out[K:2 * K, 1:n, :n] = xp.asarray(div)[:, 1:n, :n]   # or divergence
        out[2 * K:3 * K, :n, :n] = self._analyze(
            sh_p, (d_temp / w).reshape((K,) + tuple(shape)))[:, :n, :n]

        # Area-mean kinetic-energy tendency (W m^-2, negative = removal, the
        # sign of every other sink) through the analyzed
        # monopole of the column integral; accumulated like the coupling's
        # budget (dt of real time per call).
        column_rate = (mass * kinetic_change).sum(axis=0)
        mean_sink = float(sh_p.transform(column_rate.reshape(shape))[0, 0].real
                          / math.sqrt(4.0 * math.pi))
        self.kinetic_sink += self.dt * mean_sink
        self.budget_time += self.dt
        self.last_max_depth = float(h.max())
        return out
