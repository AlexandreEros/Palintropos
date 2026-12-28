"""Couple column physics to the hydrostatic primitive-equation core.

:class:`ColumnPhysicsCoupling` is the host adapter between the spectral PE
stack and :class:`tropoi.physics.column_model.ColumnPhysics`. It is a
*lagged term* of the semi-implicit stepper (``semi_implicit.py``): called
with the old time level ``X^{n-1}`` and the leapfrog window ``2 dt``, it

1. synthesizes ``T_k`` and ``p_s`` on the model's state grid and builds the
   columns (``p_{k+1/2} = sigma_{k+1/2} p_s``, top interface at zero
   pressure);
2. evaluates the physics (radiation, lower boundary, interior heat,
   sensible exchange) and applies the heating over the window;
3. applies the dry convective adjustment to that provisional profile;
4. returns the total temperature change divided by the window as a spectral
   tendency, truncated at the model's product cut like every other analyzed
   term; and
5. advances the surface temperature by one model step and accumulates the
   area-mean fluxes for the energy budget.

**Conductive surface.** With a
:class:`~tropoi.physics.surface.ConductiveSurface` the surface is a
conductive substrate, advanced by one backward-Euler step
(:class:`~tropoi.temporal.substrate.BackwardEulerSubstrate`) between steps 2
and 3. Its forcing is the radiation scheme's net surface flux (so the ground
emits exactly what the atmosphere was given as upwelling radiation, at the
skin temperature of the last radiation call) plus the sensible flux
linearized about the old skin temperature, ``-(F_a + d (T_s' - T_s))``
(``PhysicsOutput.sensible_derivative``; zero without implicit exchange).
The flux the ground actually took is then what the air receives: the
lowest layer's heating is corrected by ``g / (c_p dp) (F' - F_a)`` before
the convective adjustment. Surface and air exchange equal and opposite
fluxes in every step, and the substrate's own energy identity
(``StepReport``) is accumulated alongside the budget.

Only the temperature rows receive a tendency: radiation and convection as
formulated here exchange no momentum and no mass.

The energy statement that can be checked (and is, by the run driver): the
change of the model's global energy :func:`global_energy` between two times
equals the time integral of ``budget["column_energy_tendency"]`` plus what
the dynamics itself gains or loses numerically (hyperdiffusion, drag, time
filter, truncation). The second part is measured with the physics off.

GPU (CuPy) when the model is; the physics itself is device-agnostic.
"""
from __future__ import annotations

from typing import Any, Optional

from dataclasses import replace

import numpy as np

__all__ = ["ColumnPhysicsCoupling", "ConductiveSurfaceExchange", "accumulate_substrate_budget",
           "global_energy"]

_BUDGET_KEYS = ("toa_net_down", "olr", "absorbed_stellar", "bottom_net_down",
                "sensible", "interior", "column_energy_tendency", "surface_net")


#: Accumulated only with a conductive surface: the area mean of the
#: substrate's stored-energy tendency, of the geothermal flux entering its
#: base (G), and of its Newton residual sum (the difference between that
#: tendency and the fluxes it absorbed, see
#: ``tropoi.temporal.substrate.StepReport``).
_SUBSTRATE_KEYS = ("substrate_energy_tendency", "substrate_geothermal", "substrate_residual")


def accumulate_substrate_budget(budget: dict, report, weights, elapsed: float) -> None:
    """Add ``elapsed`` seconds of one substrate step to ``budget``: the area
    means (``weights`` sum to one) of its stored-energy tendency, of the
    geothermal flux entering its base and of its Newton residual sum, from
    ``report`` (a :class:`tropoi.temporal.substrate.StepReport`)."""
    budget["substrate_energy_tendency"] += elapsed * float(
        (weights * report.energy_tendency).sum())
    budget["substrate_geothermal"] += elapsed * float((weights * report.bottom).sum())
    budget["substrate_residual"] += elapsed * float((weights * report.residual_sum).sum())


def _fresh_extremes() -> dict:
    inf = float("inf")
    return {"max_abs_residual": 0.0, "max_iterations": 0, "max_residual_ratio": 0.0,
            "skin_min": inf, "skin_max": -inf, "t_min": inf, "t_max": -inf}


def _conductive(physics) -> bool:
    from tropoi.physics.surface import ConductiveSurface
    return isinstance(physics.surface, ConductiveSurface)


def _xp(a):
    if type(a).__module__.split(".")[0] == "cupy":
        import cupy  # noqa: WPS433
        return cupy
    return np


def _synthesize(sh, coeffs):
    batch = getattr(sh, "inv_transform_batch", None)
    if batch is not None:
        return batch(coeffs)
    xp = _xp(coeffs)
    return xp.stack([sh.inv_transform(c).real for c in coeffs])


def _analyze(sh, fields):
    batch = getattr(sh, "transform_batch", None)
    if batch is not None:
        return batch(fields)
    xp = _xp(fields)
    return xp.stack([sh.transform(f) for f in fields])


def _area_weights(model):
    xp = _xp(model.grid.point_latitudes)
    w = xp.asarray(model.grid.cell_areas, dtype=np.float64).ravel()
    return w / w.sum()


def global_energy(model, coeffs, gravity: float) -> dict:
    """Area-mean column energy of a PE state, J m^-2.

    ``enthalpy = <p_s sum_k dsigma_k c_p T_k> / g``, ``kinetic = <p_s sum_k
    dsigma_k |V_k|^2 / 2> / g``, ``surface_potential = <p_s Phi_s> / g``;
    ``total`` is their sum (the hydrostatic total energy: internal plus
    potential energy of a column is its enthalpy plus ``p_s Phi_s / g``).
    """
    from tropoi.spatial.states.primitive_equations import PrimitiveEquationsState
    xp = _xp(coeffs)
    K = model.nlev
    state = PrimitiveEquationsState(coeffs)
    w = _area_weights(model)
    dsig = xp.asarray(model.sigma.thickness_array())[:, None]
    temperature = _synthesize(model.sh, coeffs[2 * K:3 * K]).reshape(K, -1)
    ps = xp.exp(model.sh.inv_transform(coeffs[3 * K]).real).ravel()
    u, v = model.wind_on_state_grid(state)
    u = u.reshape(K, -1)
    v = v.reshape(K, -1)
    phi_s = model.sh.inv_transform(model.phi_surface_lm).real.ravel()
    enthalpy = float((w * ps * (dsig * model.cp_dry * temperature).sum(axis=0)).sum()) / gravity
    kinetic = float((w * ps * (dsig * 0.5 * (u * u + v * v)).sum(axis=0)).sum()) / gravity
    potential = float((w * ps * phi_s).sum()) / gravity
    return {"enthalpy": enthalpy, "kinetic": kinetic, "surface_potential": potential,
            "total": enthalpy + kinetic + potential,
            "mean_surface_pressure": float((w * ps).sum())}


class ColumnPhysicsCoupling:
    """Lagged stepper term evaluating column physics on the state grid.

    ``dt`` is the model time step. The stepper calls once per model step
    (with a window of ``2 dt`` in a leapfrog step and ``dt`` in the RK4
    startup step); every call advances the surface by ``dt`` and adds ``dt``
    of fluxes to the budget, so the surface and the accumulated time cover
    exactly the steps taken. ``surface_temperature`` (npts,) is required when
    the physics has a slab surface. A conductive surface starts from its
    substrate's own initial temperature instead (``surface_temperature``
    must then be None); its state is ``substrate_state``.
    """

    def __init__(self, model, physics, dt: float, *, surface_temperature=None):
        self.model = model
        self.physics = physics
        self.dt = float(dt)
        grid = model.grid
        xp = _xp(grid.point_latitudes)
        self._xp = xp
        self.latitude = xp.asarray(grid.point_latitudes, dtype=np.float64).ravel()
        self.longitude = xp.asarray(grid.point_longitudes, dtype=np.float64).ravel()
        self.weights = _area_weights(model)
        self._sigma_int = xp.asarray(model.sigma.interfaces_array())[:, None]
        self._cut = model._trunc_cut
        self.exchange = None
        self._budget_keys = _BUDGET_KEYS
        if _conductive(physics):
            if surface_temperature is not None:
                raise ValueError("a conductive surface starts from its substrate's initial "
                                 "temperature; do not pass surface_temperature")
            self.exchange = ConductiveSurfaceExchange(physics, int(self.latitude.size), xp)
            self.surface_temperature = self.exchange.surface_temperature
            self._budget_keys = _BUDGET_KEYS + _SUBSTRATE_KEYS
        elif physics.surface is not None:
            if surface_temperature is None:
                raise ValueError("physics with a surface needs surface_temperature")
            self.surface_temperature = xp.asarray(surface_temperature,
                                                  dtype=np.float64).ravel().copy()
            if self.surface_temperature.shape != self.latitude.shape:
                raise ValueError("surface_temperature must have one value per state-grid point")
        else:
            self.surface_temperature = None
        self.budget_time = 0.0
        self.budget = {k: 0.0 for k in self._budget_keys}
        self.substrate_extremes = _fresh_extremes()
        self.last: Optional[Any] = None

    def signature(self) -> dict:
        return {"kind": "column_physics_coupling", "dt": self.dt,
                "physics": self.physics.signature()}

    # ------------------------------------------------------------------
    def columns(self, coeffs):
        """(pressure_interfaces (K+1, npts), temperature (K, npts))."""
        xp = self._xp
        K = self.model.nlev
        sh = self.model.sh
        temperature = _synthesize(sh, coeffs[2 * K:3 * K]).reshape(K, -1)
        ps = xp.exp(sh.inv_transform(coeffs[3 * K]).real).ravel()
        return self._sigma_int * ps[None, :], temperature

    def _lowest_wind_speed(self, coeffs):
        xp = self._xp
        m = self.model
        K = m.nlev
        psi = m._inv_laplacian(coeffs[K - 1])
        chi = m._inv_laplacian(coeffs[2 * K - 1])
        u, v = m._wind_from(m.sh, m._state_coslat, psi, chi)
        return xp.sqrt(u * u + v * v).ravel()

    def __call__(self, coeffs, t: float, window: float):
        xp = self._xp
        m = self.model
        K = m.nlev
        p_int, temperature = self.columns(coeffs)
        wind = self._lowest_wind_speed(coeffs) if self.physics.sensible is not None else None
        out = self.physics.compute(p_int, temperature, t, latitude=self.latitude,
                                   longitude=self.longitude,
                                   surface_temperature=self.surface_temperature,
                                   wind_speed=wind, exchange_window=window,
                                   surface_step=self.dt)
        if self.exchange is not None:
            out = self.exchange.step(out, p_int, self.dt)
            self.surface_temperature = self.exchange.surface_temperature
        provisional = temperature + window * out.heating
        adjusted = self.physics.adjust(p_int, provisional, window)
        spec = _analyze(m.sh, (adjusted - temperature) / window)
        cut = self._cut
        spec[:, cut + 1:, :] = 0.0
        spec[:, :, cut + 1:] = 0.0
        tendency = xp.zeros_like(coeffs)
        tendency[2 * K:3 * K] = spec

        elapsed = self.dt                   # one model step per call, startup included
        if self.surface_temperature is not None and self.exchange is None:
            self.surface_temperature = self.physics.surface.advance(
                self.surface_temperature, out.surface_net, elapsed)
        f = out.fluxes
        w = self.weights
        means = {"toa_net_down": f.toa_net_down, "olr": f.olr,
                 "absorbed_stellar": f.absorbed_stellar,
                 "bottom_net_down": f.bottom_net_down, "sensible": out.sensible,
                 "column_energy_tendency": out.column_energy_tendency,
                 "surface_net": out.surface_net}
        for key, field in means.items():
            self.budget[key] += elapsed * float((w * field).sum())
        self.budget["interior"] += elapsed * out.interior
        if self.exchange is not None:
            r = self.exchange.report
            accumulate_substrate_budget(self.budget, r, w, elapsed)
            ext = self.substrate_extremes
            ext["max_abs_residual"] = max(ext["max_abs_residual"],
                                          float(self._xp.abs(r.residual_sum).max()))
            ext["max_iterations"] = max(ext["max_iterations"], int(r.iterations))
            ext["max_residual_ratio"] = max(ext["max_residual_ratio"],
                                            float(r.max_residual_ratio.max()))
            lows, highs = r.extent_bounds
            ext["skin_min"] = min(ext["skin_min"], float(self.surface_temperature.min()))
            ext["skin_max"] = max(ext["skin_max"], float(self.surface_temperature.max()))
            ext["t_min"] = min(ext["t_min"], float(lows.min()))
            ext["t_max"] = max(ext["t_max"], float(highs.max()))
        self.budget_time += elapsed
        self.last = out
        return tendency

    def fluxes_of(self, coeffs, t: float):
        """The radiative fluxes of the state ``coeffs`` over the current
        surface at time ``t`` (:meth:`ColumnPhysics.radiative_fluxes`).
        Neither the held fluxes nor their schedule changes."""
        p_int, temperature = self.columns(coeffs)
        return self.physics.radiative_fluxes(p_int, temperature, t, latitude=self.latitude,
                                             longitude=self.longitude,
                                             surface_temperature=self.surface_temperature)

    @property
    def substrate_state(self):
        """The conductive substrate's state, or None without one."""
        return None if self.exchange is None else self.exchange.state

    def substrate_energy(self) -> Optional[float]:
        """Area-mean enthalpy of the substrate relative to 300 K (J m^-2), or
        None without one."""
        if self.exchange is None:
            return None
        return float((self.weights * self.exchange.energy()).sum())

    def substrate_extremes_since_reset(self, *, reset: bool = False) -> dict:
        """The substrate's Newton statistics and temperature extremes since
        the last reset (None where no step has been taken)."""
        out = {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
               for k, v in self.substrate_extremes.items()}
        if reset:
            self.substrate_extremes = _fresh_extremes()
        return out

    # ------------------------------------------------------------------
    def budget_means(self, *, reset: bool = False) -> dict:
        """Time- and area-mean fluxes (W m^-2) since the last reset, plus the
        accumulated time (s)."""
        t = self.budget_time
        out = {k: (v / t if t > 0 else 0.0) for k, v in self.budget.items()}
        out["seconds"] = t
        if reset:
            self.budget_time = 0.0
            self.budget = {k: 0.0 for k in self._budget_keys}
        return out

    def _host(self, a):
        if a is None:
            return None
        return np.array(self._xp.asnumpy(a) if self._xp is not np else a)

    def state_dict(self) -> dict:
        """Host copies of everything a resumed run needs: the surface, the
        budget accumulators and the radiation schedule (held fluxes and the
        call count that decides when they are recomputed)."""
        held = self.physics.held_state()
        fluxes = held["fluxes"]
        if fluxes is not None:
            fluxes = {k: self._host(v) for k, v in fluxes.items()}
        out = {"surface_temperature": self._host(self.surface_temperature),
               "budget_time": self.budget_time, "budget": dict(self.budget),
               "radiation": {"calls": held["calls"], "fluxes": fluxes}}
        if self.substrate_state is not None:
            out["substrate_anomaly"] = self._host(self.substrate_state.anomaly)
            out["substrate_surface_anomaly"] = self._host(self.substrate_state.surface_anomaly)
            out["substrate_extremes"] = dict(self.substrate_extremes)
        return out

    def load_state_dict(self, d: dict) -> None:
        ts = d.get("surface_temperature")
        if (ts is None) != (self.surface_temperature is None):
            raise ValueError("saved surface state does not match this physics")
        if self.substrate_state is not None:
            from tropoi.physics.substrate import SubstrateState
            theta, skin = d.get("substrate_anomaly"), d.get("substrate_surface_anomaly")
            if theta is None or skin is None:
                raise ValueError("saved state has no substrate for this conductive surface")
            theta = self._xp.asarray(theta, dtype=np.float64)
            if theta.shape != self.substrate_state.anomaly.shape:
                raise ValueError(f"saved substrate has shape {theta.shape}, this one "
                                 f"{self.substrate_state.anomaly.shape}")
            self.exchange.load(SubstrateState(theta, self._xp.asarray(skin, dtype=np.float64)))
            self.surface_temperature = self.exchange.surface_temperature
            self.substrate_extremes = {**_fresh_extremes(),
                                       **dict(d.get("substrate_extremes") or {})}
        elif ts is not None:
            self.surface_temperature = self._xp.asarray(ts, dtype=np.float64)
        self.budget_time = float(d.get("budget_time", 0.0))
        self.budget = {k: float(d.get("budget", {}).get(k, 0.0)) for k in self._budget_keys}
        held = d.get("radiation")
        if held is None:
            # a state saved before the schedule was checkpointed: those were
            # written only where the fluxes are recomputed next, so starting
            # the schedule afresh continues it exactly
            self.physics.reset()
            return
        fluxes = held.get("fluxes")
        if fluxes is not None:
            fluxes = {k: None if v is None else self._xp.asarray(v, dtype=np.float64)
                      for k, v in fluxes.items()}
        self.physics.load_held_state({"calls": held["calls"], "fluxes": fluxes})


class ConductiveSurfaceExchange:
    """The conductive substrate of a :class:`~tropoi.physics.surface.
    ConductiveSurface` and its exchange with the air above, for any host
    of :class:`~tropoi.physics.column_model.ColumnPhysics` with ``npts``
    columns.

    :meth:`step` takes one evaluation of the physics, advances the substrate
    by ``dt`` with the radiation's net surface flux plus the linearized
    sensible flux, and returns the evaluation with the realized exchange:
    ``surface_net`` is the flux the ground took, ``sensible`` = radiative net
    minus it (what the air receives), and the lowest layer's heating carries
    that realized sensible flux. The ground emits only through the
    radiation scheme, so the radiative flux it loses is the one the air was
    given.
    """

    def __init__(self, physics, npts: int, xp=np):
        from tropoi.temporal.substrate import BackwardEulerSubstrate
        if not _conductive(physics):
            raise ValueError("ConductiveSurfaceExchange needs a ConductiveSurface")
        self.physics = physics
        self.substrate = physics.surface.substrate
        self._stepper = BackwardEulerSubstrate(self.substrate)
        self.state = self.substrate.initial_state(int(npts), xp)
        self.report = None

    @property
    def surface_temperature(self):
        """The skin temperature (K), (npts,)."""
        return self.substrate.surface_temperature(self.state)

    def load(self, state) -> None:
        if state.anomaly.shape != self.state.anomaly.shape:
            raise ValueError(f"saved substrate has shape {state.anomaly.shape}, this one "
                             f"{self.state.anomaly.shape}")
        self.state = state

    def energy(self):
        """Stored enthalpy relative to 300 K per column (J m^-2)."""
        return self.substrate.energy(self.state)

    def step(self, out, pressure_interfaces, dt: float):
        derivative = out.sensible_derivative
        bottom = out.fluxes.bottom_net_down
        state, report = self._stepper.step(
            self.state, dt, flux=bottom - out.sensible,
            flux_derivative=0.0 if derivative is None else -derivative)
        realized = report.absorbed       # F_0 + a (T_s' - T_s): what the ground took
        heating = out.heating
        sensible = out.sensible
        if derivative is not None:
            sensible = bottom - realized
            dp_low = pressure_interfaces[-1] - pressure_interfaces[-2]
            heating = heating.copy()
            heating[-1] += (self.physics.gravity / (self.physics.cp * dp_low)
                            * (sensible - out.sensible))
        self.state = state
        self.report = report
        return replace(out, heating=heating, sensible=sensible, surface_net=realized)
