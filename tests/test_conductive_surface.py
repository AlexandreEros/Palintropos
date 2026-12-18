"""The conductive ground (THAI sand) under the radiative atmosphere.

Three questions, each answered on CPU:

* does ``dev-thai-ben2-ck-layer-linear-sand`` describe the THAI sand
  (C = 2e6 J m^-3 K^-1, I = 2000 J m^-2 K^-1 s^-1/2, 3 m, albedo 0.3,
  emissivity 1) and differ from its parent by the surface alone?
* does that ground, on the definition's own mesh and time step, follow the
  exact solution of the heat equation for a prescribed surface flux?
* when the physics drives it, is the ground actually stepped, and does
  every watt the air gives up arrive in the ground (radiation and sensible
  heat, explicit and implicit exchange)?

The three-dimensional runs with this ground need CUDA and live in
``test_radiative_dynamical.py``.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tropoi.physics.column_model import ColumnPhysics, RadiativeConvectiveColumn
from tropoi.physics.materials import Stratum
from tropoi.physics.radiation.gray import GrayLongwave, GrayShortwave, OpticalDepthProfile
from tropoi.physics.radiation.scheme import STEFAN_BOLTZMANN, Radiation
from tropoi.physics.surface import ConductiveSurface, SlabSurface
from tropoi.run.experiment.catalog import resolve
from tropoi.run.radiative.model import build_surface, reference_column
from tropoi.temporal.column_coupling import ConductiveSurfaceExchange
from tropoi.temporal.substrate import BackwardEulerSubstrate

SAND = "dev-thai-ben2-ck-layer-linear-sand"


# -- the document -----------------------------------------------------------------------

def test_the_sand_definition_is_the_thai_ground_and_changes_nothing_else():
    _, sand = resolve(SAND)
    _, parent = resolve("dev-thai-ben2-ck-layer-linear")
    cfg = sand.config
    assert cfg.surface["kind"] == "conductive"
    assert cfg.with_(surface=parent.config.surface,
                     experiment_id=parent.config.experiment_id) == parent.config

    surface = build_surface(cfg.surface)
    assert isinstance(surface, ConductiveSurface)
    assert (surface.albedo, surface.emissivity) == (0.3, 1.0)
    sub = surface.substrate
    # the ground does not emit or reflect by itself: the radiation scheme does
    assert (sub.albedo, sub.emissivity) == (0.0, 0.0)
    assert sub.bottom_heat_flux == 0.0
    assert sub.interfaces[0] == 0.0 and sub.interfaces[-1] == pytest.approx(3.0, abs=1e-12)
    assert sub.thickness[0] == pytest.approx(0.02)
    assert sub.layers == 19
    assert np.all(sub.thickness[1:] / sub.thickness[:-1] <= 1.2 + 1e-12)
    stratum = cfg.surface["strata"][0]
    cap = stratum["density"] * stratum["heat_capacity"]["coefficients"][0]
    assert stratum["heat_capacity"]["law"] == "polynomial"
    assert len(stratum["heat_capacity"]["coefficients"]) == 1      # constant
    assert cap == 2.0e6
    assert np.all(sub.materials.kc == 2.0)
    assert np.all(sub.materials.chi_over_tr3 == 0.0)              # no radiative term
    assert math.sqrt(2.0 * cap) == pytest.approx(2000.0, rel=1e-15)
    assert np.allclose(sub.initial_temperature, 300.0)
    assert cfg.surface["max_iterations"] == 50


def test_the_conductivity_and_the_inertia_state_the_same_ground():
    by_inertia = 'surface.strata=[{name = "THAI sand", bottom = 3.0, ' \
                 'volumetric_heat_capacity_j_m3_k = 2.0e6, thermal_inertia_si = 2000.0}]'
    by_conductivity = 'surface.strata=[{name = "THAI sand", bottom = 3.0, ' \
                      'volumetric_heat_capacity_j_m3_k = 2.0e6, conductivity_w_m_k = 2.0}]'
    _, a = resolve(SAND, [by_inertia])
    _, b = resolve(SAND, [by_conductivity])
    assert a.config_sha256() == b.config_sha256()


def _restated(value, prefix):
    """Every leaf of a document as ``--set`` overrides (lists whole)."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _restated(item, f"{prefix}.{key}" if prefix else key)
        return
    yield f"{prefix}={_toml(value)}"


def _toml(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k} = {_toml(v)}" for k, v in value.items()) + "}"
    raise TypeError(value)


def test_the_verbose_command_resolves_to_the_same_experiment():
    """Every value of the merged document restated with ``--set`` on top of
    the bare ``radiative`` model (no ``extends``) gives the same execution
    as the one-word definition."""
    document, convenient = resolve(SAND)
    content = {k: v for k, v in document.content.items()
               if k not in ("schema", "model", "description")}
    overrides = list(_restated(content, ""))
    overrides.append(f"surface.newton_max_iterations={convenient.config.surface['max_iterations']}")
    _, verbose = resolve("radiative-blank", overrides, extra=[_blank_dir()])
    assert verbose.config.with_(experiment_id=convenient.experiment_id) == convenient.config
    assert verbose.config_sha256() != convenient.config_sha256()    # only the id differs


_BLANK = None


def _blank_dir():
    """A directory holding the empty radiative document the verbose command
    starts from (``model = "radiative"`` and nothing else)."""
    global _BLANK
    if _BLANK is None:
        import tempfile, pathlib
        _BLANK = pathlib.Path(tempfile.mkdtemp())
        (_BLANK / "radiative-blank.toml").write_text(
            'schema = "palintropos.experiment/1"\nmodel = "radiative"\n')
    return _BLANK


def test_the_single_column_host_and_the_reference_column_refuse_the_ground():
    _, sand = resolve(SAND)
    surface = build_surface(sand.config.surface)
    physics = _gray_physics(surface)
    p = np.linspace(0.0, 1.0e5, 6)[:, None]
    with pytest.raises(ValueError, match="conductive"):
        RadiativeConvectiveColumn(physics, p, np.full((5, 1), 250.0))
    with pytest.raises(ValueError, match="conductive"):
        reference_column(sand.config)


# -- the ground against the exact solution ------------------------------------------------

def _half_space(x, t, flux, k, kappa):
    """Temperature rise of a half-space heated by ``flux`` at x = 0 from t = 0."""
    s = math.sqrt(kappa * t)
    return 2.0 * flux / k * (s / math.sqrt(math.pi) * math.exp(-x * x / (4.0 * kappa * t))
                             - 0.5 * x * math.erfc(x / (2.0 * s)))


def _slab_surface_rise(t, flux, k, kappa, depth):
    """Surface rise of a layer of ``depth`` with an insulated base: the
    half-space solution plus its images at 2 n depth (Carslaw and Jaeger
    1959, section 3.3)."""
    return _half_space(0.0, t, flux, k, kappa) + 2.0 * sum(
        _half_space(2.0 * n * depth, t, flux, k, kappa) for n in range(1, 60))


def test_the_sand_on_its_mesh_against_the_exact_solution_keeps_every_joule(record_property):
    """100 W m^-2 into the THAI sand at the definition's step (1200 s) and
    mesh (2 cm top cell, stretch 1.2, 19 cells), compared with the exact
    series for the skin rise after 1 h, 1 d, 10 d, 100 d and 300 d.

    The relative errors of the skin rise are reported, not judged: they are
    recorded as ``sand_skin_rise_relative_error_<steps>`` properties (in
    pytest's JUnit XML, ``--junitxml``) and printed (``-rP``). No accuracy
    requirement for this ground has been derived, so none is asserted. When
    this was written they were -2.6e-2 at 1 h (backward Euler's first-order
    transient), then +1.77e-3, +2.27e-3, +1.52e-3 and +6.1e-4.

    What is asserted is conservation: a backward-Euler finite-volume step
    with a prescribed flux at the top and an insulated base stores exactly
    the flux that enters, so the stored energy equals flux x time to
    round-off (measured 5e-15 relative; asserted to 1e-13)."""
    _, sand = resolve(SAND)
    sub = build_surface(sand.config.surface).substrate
    assert sub.bottom_heat_flux == 0.0
    stepper = BackwardEulerSubstrate(sub)
    flux, dt, k, kappa, depth = 100.0, 1200.0, 2.0, 1.0e-6, 3.0
    state = sub.initial_state(1)
    marks = (3, 72, 720, 7200, 21600)
    for n in range(1, max(marks) + 1):
        state, report = stepper.step(state, dt, flux=flux)
        if n in marks:
            t = n * dt
            rise = float(sub.surface_temperature(state)[0]) - 300.0
            exact = _slab_surface_rise(t, flux, k, kappa, depth)
            error = (rise - exact) / exact
            record_property(f"sand_skin_rise_relative_error_{n}", error)
            print(f"sand skin rise after {t / 86400.0:g} d: {rise:.6g} K, exact "
                  f"{exact:.6g} K, relative error {error:+.3e}")
            assert float(sub.energy(state)[0]) == pytest.approx(flux * t, rel=1e-13)


# -- the ground driven by the physics ------------------------------------------------------

def _gray_physics(surface, *, sensible=None, interval=1):
    radiation = Radiation(GrayLongwave(OpticalDepthProfile([(1.0, 1.0)], equator=2.0)),
                          GrayShortwave(OpticalDepthProfile([(1.0, 1.0)], equator=0.2)))
    return ColumnPhysics(radiation, gravity=9.12, cp=846.0, gas_constant=188.9,
                         insolation=_Uniform(450.0), surface=surface,
                         radiation_interval=interval, sensible=sensible)


class _Uniform:
    def __init__(self, flux):
        self.flux = flux

    def __call__(self, latitude, longitude, t):
        n = np.asarray(latitude).size
        return np.full(n, self.flux), np.full(n, 0.5)


def _columns(ncol=3, nlev=8):
    p = np.linspace(0.0, 1.0e5, nlev + 1)
    p_int = np.repeat(p[:, None], ncol, axis=1) * np.linspace(0.97, 1.03, ncol)[None, :]
    temperature = np.linspace(180.0, 285.0, nlev)[:, None] + np.linspace(-5, 5, ncol)[None, :]
    return p_int, temperature


def _sand(**changes):
    _, sand = resolve(SAND)
    return build_surface({**sand.config.surface, **changes})


_FHZ06 = {"roughness_length": 0.01, "critical_richardson": 1.0, "gustiness": 0.0}


@pytest.mark.parametrize("sensible", [None, _FHZ06, {**_FHZ06, "implicit": True}],
                         ids=["radiation-only", "explicit", "implicit"])
def test_what_the_air_gives_up_arrives_in_the_ground(sensible):
    """Ten coupled calls on three gray columns with the ground 20 K warmer
    than the air: each call the ground's enthalpy grows by exactly
    ``surface_net`` dt; ``surface_net`` + ``sensible`` is the radiation's
    net downward flux at the bottom, so the column's energy tendency plus
    the ground's is the top-of-atmosphere net flux; and the lowest layer's
    heating carries the realized sensible flux."""
    surface = _sand(initial_temperature=305.0)
    physics = _gray_physics(surface, sensible=sensible, interval=2)
    exchange = ConductiveSurfaceExchange(physics, 3)
    p_int, temperature = _columns()
    lat, lon = np.zeros(3), np.zeros(3)
    wind = np.full(3, 7.0)
    dt = 1200.0
    sub = surface.substrate
    start = sub.energy(exchange.state).copy()
    skins = [exchange.surface_temperature.copy()]
    for call in range(10):
        before = sub.energy(exchange.state).copy()
        raw = physics.compute(p_int, temperature, call * dt, latitude=lat, longitude=lon,
                              surface_temperature=exchange.surface_temperature,
                              wind_speed=wind if sensible else None,
                              exchange_window=2 * dt, surface_step=dt)
        out = exchange.step(raw, p_int, dt)
        stored = (sub.energy(exchange.state) - before) / dt
        assert np.allclose(stored, out.surface_net, rtol=1e-12, atol=1e-9)
        assert np.allclose(exchange.report.energy_tendency, out.surface_net, rtol=1e-12,
                           atol=1e-9)
        bottom = out.fluxes.bottom_net_down
        assert np.allclose(out.surface_net + out.sensible, bottom, rtol=0, atol=1e-10)
        assert np.allclose(out.column_energy_tendency + out.surface_net,
                           out.fluxes.toa_net_down, rtol=0, atol=1e-9)
        column_heat = (physics.cp / physics.gravity
                       * (out.heating * np.diff(p_int, axis=0)).sum(axis=0))
        assert np.allclose(column_heat, out.column_energy_tendency, rtol=1e-12, atol=1e-9)
        if sensible is None:
            assert np.array_equal(out.sensible, raw.sensible)
        skins.append(exchange.surface_temperature.copy())
    # the ground is stepped: it cools towards the air and its interior responds
    assert np.all(skins[-1] < skins[0])
    assert np.all(sub.energy(exchange.state) < start)
    assert np.all(exchange.state.anomaly[1] < 5.0)               # the second cell too
    assert np.all(np.diff(np.array(skins)[:, 0]) != 0.0)          # every call steps it


def test_the_implicit_exchange_over_a_one_cell_ground_has_the_closed_form():
    """A ground of one very conductive cell is a slab of Cs = C depth.
    Backward Euler for that cell with the radiation's net flux R and the
    linearized sensible flux gives, eliminating T_s',

        F' = (F + k s R / Cs) / (1 + k w / Ca + k s / Cs),

    which is the slab's implicit formula plus the radiative warming of the
    ground during the step (k s R / Cs; the slab formula leaves it out,
    so the two agree when R = 0). Checked against that closed form, and
    against the slab formula where R is taken out."""
    depth, cap = 1.0, 2.0e6                       # Cs = 2e6 J m^-2 K^-1
    cs = cap * depth
    cell = Stratum.volumetric(depth, cap, 1.0e6, name="well mixed").to_dict()
    conductive = build_surface({"kind": "conductive", "strata": [cell],
                                "mesh": {"kind": "interfaces", "interfaces": [0.0, depth]},
                                "albedo": 0.3, "emissivity": 1.0, "geothermal_flux": 0.0,
                                "initial_temperature": 305.0})
    sensible = {**_FHZ06, "implicit": True}
    p_int, temperature = _columns()
    wind, lat, lon, dt = np.full(3, 9.0), np.zeros(3), np.zeros(3), 1200.0
    window = 2 * dt
    kwargs = dict(latitude=lat, longitude=lon, wind_speed=wind, exchange_window=window,
                  surface_step=dt)

    slab_physics = _gray_physics(SlabSurface(cs, albedo=0.3, emissivity=1.0),
                                 sensible=sensible)
    slab = slab_physics.compute(p_int, temperature, 0.0,
                                surface_temperature=np.full(3, 305.0), **kwargs)
    physics = _gray_physics(conductive, sensible=sensible)
    exchange = ConductiveSurfaceExchange(physics, 3)
    raw = physics.compute(p_int, temperature, 0.0,
                          surface_temperature=exchange.surface_temperature, **kwargs)
    out = exchange.step(raw, p_int, dt)

    ca = physics.cp * (p_int[-1] - p_int[-2]) / physics.gravity
    # d = k / (1 + k w / Ca), so k = d / (1 - d w / Ca)
    k = raw.sensible_derivative / (1.0 - raw.sensible_derivative * window / ca)
    f = raw.sensible * (1.0 + k * window / ca)          # the explicit flux
    r = raw.fluxes.bottom_net_down
    closed = (f + k * dt * r / cs) / (1.0 + k * (window / ca + dt / cs))
    # the cell's skin sits above its centre by the half-cell conduction
    # drop, |F| (depth / 2) / k_cell < 2e-4 K, so the agreement is to ~1e-5
    assert np.allclose(out.sensible, closed, rtol=2e-5)
    assert np.allclose(slab.sensible, f / (1.0 + k * (window / ca + dt / cs)), rtol=1e-12)
    assert np.allclose(exchange.surface_temperature, 305.0 + dt * (r - closed) / cs, atol=2e-4)
    # the air's heating differs from the slab's only in the lowest layer
    assert np.array_equal(out.heating[:-1], slab.heating[:-1])
    per_flux = physics.gravity / (physics.cp * (p_int[-1] - p_int[-2]))
    assert np.allclose(out.heating[-1] - slab.heating[-1],
                       per_flux * (out.sensible - slab.sensible), rtol=1e-9, atol=1e-15)


def test_the_ground_emits_only_through_the_radiation_scheme():
    """With no sensible flux and no atmosphere absorbing, a ground at 300 K
    under no sunlight loses sigma T^4 (emissivity 1): the radiation scheme's
    emission is the only one."""
    surface = _sand()
    radiation = Radiation(GrayLongwave(OpticalDepthProfile([(1.0, 1.0)], equator=1e-12)),
                          None)
    physics = ColumnPhysics(radiation, gravity=9.12, cp=846.0, gas_constant=188.9,
                            surface=surface)
    exchange = ConductiveSurfaceExchange(physics, 2)
    p_int, temperature = _columns(ncol=2)
    out = exchange.step(physics.compute(p_int, temperature, 0.0, latitude=np.zeros(2),
                                        longitude=np.zeros(2),
                                        surface_temperature=exchange.surface_temperature),
                        p_int, 1200.0)
    assert np.allclose(out.surface_net, -STEFAN_BOLTZMANN * 300.0 ** 4, rtol=1e-9)


def test_geothermal_heat_enters_the_ground_and_both_energy_budgets():
    """The sand with 2 W m^-2 entering its base (an arbitrary nonzero
    input), driven ten calls by the gray physics with explicit sensible heat:
    every call the step reports that flux as ``bottom``, the ground's
    enthalpy grows by ``surface_net + G`` per unit time (round-off, as in
    the test above), and the budget the run accumulates
    (``accumulate_substrate_budget``) turns into residuals
    (``ground_energy_residuals``) that equal the Newton residual exactly,
    as with no geothermal flux. Counting only ``surface_net`` would leave
    G in both residuals."""
    from tropoi.run.radiative.experiment import ground_energy_residuals
    from tropoi.temporal.column_coupling import accumulate_substrate_budget
    G = 2.0
    surface = _sand(geothermal_flux=G)
    physics = _gray_physics(surface, sensible=_FHZ06)
    exchange = ConductiveSurfaceExchange(physics, 3)
    p_int, temperature = _columns()
    lat, lon, wind, dt = np.zeros(3), np.zeros(3), np.full(3, 7.0), 1200.0
    weights = np.array([0.2, 0.3, 0.5])
    sub = surface.substrate
    budget = dict.fromkeys(("surface_net", "column_energy_tendency", "substrate_energy_tendency",
                            "substrate_geothermal", "substrate_residual"), 0.0)
    start = float((weights * sub.energy(exchange.state)).sum())
    calls = 10
    for call in range(calls):
        before = sub.energy(exchange.state).copy()
        raw = physics.compute(p_int, temperature, call * dt, latitude=lat, longitude=lon,
                              surface_temperature=exchange.surface_temperature,
                              wind_speed=wind, exchange_window=2 * dt, surface_step=dt)
        out = exchange.step(raw, p_int, dt)
        report = exchange.report
        assert np.array_equal(report.bottom, np.full(3, G))
        stored = (sub.energy(exchange.state) - before) / dt
        assert np.allclose(stored, out.surface_net + G, rtol=1e-12, atol=1e-9)
        for key in ("surface_net", "column_energy_tendency"):
            budget[key] += dt * float((weights * getattr(out, key)).sum())
        accumulate_substrate_budget(budget, report, weights, dt)
    elapsed = calls * dt
    means = {k: v / elapsed for k, v in budget.items()}
    assert means["substrate_geothermal"] == pytest.approx(G, rel=1e-15)
    substrate_rate = (float((weights * sub.energy(exchange.state)).sum()) - start) / elapsed
    # the air is held fixed here, so its energy changes at exactly its
    # column tendency and the system residual is the substrate's
    substrate, system = ground_energy_residuals(means["column_energy_tendency"],
                                                substrate_rate, means)
    assert substrate == pytest.approx(means["substrate_residual"], abs=1e-9)
    assert system == pytest.approx(means["substrate_residual"], abs=1e-9)
