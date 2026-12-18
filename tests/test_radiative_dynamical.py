"""The dynamical core in non-Earth regimes, and its coupling to column physics.

Three separate questions, kept separate on purpose:

* does the dry core behave on each planet's constants and stretched grid
  with NO radiation (rest stays at rest, the semi-implicit operator is a
  valid linearization, adiabatic energy is conserved to a measured level)?
* does the lagged physics hook leave an unforced run untouched and is a
  coupled run reproducible across a checkpoint?
* does the coupled model's energy change equal what the fluxes say?

Host-only tests (configuration, single column) run on CPU CI; the rest need
CUDA and skip without it.
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pytest

from tropoi.physics.planets import PLANETS
from tropoi.physics.radiation.tables import KTableError
from tropoi.run.radiative.config import PRESETS, RadiativeConfig
from tropoi.run.radiative.model import (build_physics, build_sigma, reference_column)


def _has_cuda() -> bool:
    try:
        import cupy
        return bool(cupy.is_available())
    except Exception:
        return False


needs_cuda = pytest.mark.skipif(not _has_cuda(), reason="needs CuPy and a CUDA GPU")


def _tiny(cfg: RadiativeConfig, **changes) -> RadiativeConfig:
    """A configuration small enough for a test (evolves T9 on 16 x 32)."""
    return cfg.with_(l_max=10, retained_truncation=9, nlat=16, nlon=32, **changes)


def _planet_config(name: str, **changes) -> RadiativeConfig:
    """An unforced configuration on a planet's constants and stretched grid."""
    body = PLANETS[name]
    spec = body.vertical_grid
    return _tiny(RadiativeConfig(
        experiment_id=f"{name}-regime", radius=body.radius, omega=body.rotation_rate,
        gravity=body.gravity, gas_constant=body.gas_constant, cp=body.cp,
        reference_pressure=body.reference_pressure, l_max=10, retained_truncation=9,
        nlat=16, nlon=32,
        vertical={"kind": "stretched", "nlev": 12, "sigma_top": spec.sigma_top,
                  "linear_scale": spec.linear_scale},
        dt=600.0, days=1, t_ref=body.temperature_range[1],
        longwave={"kind": "power_law", "tau0": 1.0},
        insolation={"kind": "uniform", "flux": 100.0}, shortwave={"kind": "transparent"},
        surface={"heat_capacity": 1.0e7},
        initial={"kind": "isothermal", "temperature": body.reference_temperature}), **changes)


EVIDENCE = pathlib.Path(__file__).resolve().parents[1] / "docs" / "radiation" / "evidence"

# (preset, evidence run with frictional heating, evidence run without, their hashes)
PRESET_IDENTITIES = [
    ("earth-gray-dry", "earth-gray-dry-heated-T21L25-300d", "earth-gray-dry-T21L25-300d",
     "748cec4b", "e31ae183937da3bc9c5a63cbaf5c889bbeefc384a2f70b81e529b7a6965890d5"),
    ("jupiter-schneider-liu", "jupiter-sl09-heated-T21L30-200d-colab",
     "jupiter-sl09-T21L30-200d",
     "0d029212", "80f280d2005fd86a2415f29dabbd90e126e75232b98bbe203b88fd913333d189"),
]


def _recorded(run: str) -> dict:
    return json.loads((EVIDENCE / run / "config.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("preset, heated, unheated, heated_prefix, unheated_digest",
                         PRESET_IDENTITIES)
def test_presets_default_to_frictional_heating_and_name_the_recorded_runs(
        preset, heated, unheated, heated_prefix, unheated_digest):
    """An eddying run without frictional heating fails the energy criteria
    A2/A3 (README §6), so the presets turn it on. Both formulations stay
    reachable by name and both keep the identity of the evidence already
    recorded for them: the heated default is the configuration of the
    committed heated run, and ``frictional_heating=False`` is the
    configuration of the committed unheated run, hash for hash."""
    from insolation_migration import assert_same_experiment_apart_from_insolation
    on = PRESETS[preset]()
    assert on.frictional_heating is True
    assert_same_experiment_apart_from_insolation(on, _recorded(heated)["config"])
    off = PRESETS[preset](frictional_heating=False)
    assert off.frictional_heating is False
    assert "frictional_heating" not in off.to_dict()
    assert_same_experiment_apart_from_insolation(off, _recorded(unheated)["config"])
    assert _recorded(unheated)["config_sha256"] == unheated_digest
    assert _recorded(heated)["config_sha256"].startswith(heated_prefix)
    # Presets whose insolation form did not change keep the recorded hashes.
    if on.to_dict()["insolation"] == _recorded(heated)["config"]["insolation"]:
        assert on.sha256() == _recorded(heated)["config_sha256"]
        assert off.sha256() == unheated_digest
    assert RadiativeConfig.from_dict(json.loads(on.canonical_json())) == on
    assert RadiativeConfig.from_dict(json.loads(off.canonical_json())) == off


def test_a_configuration_written_before_the_default_changed_still_means_unheated():
    """Configurations recorded before the option existed have no
    ``frictional_heating`` key. The dataclass default stays False, so such a
    file still loads as the unheated experiment with its recorded hash (and
    an existing run directory keeps resuming as what it is)."""
    for run in ("earth-gray-dry-T21L25-300d", "jupiter-sl09-T21L30-200d"):
        doc = _recorded(run)
        assert "frictional_heating" not in doc["config"]
        cfg = RadiativeConfig.from_dict(doc["config"])
        assert cfg.frictional_heating is False
        assert cfg.sha256() == doc["config_sha256"]


def test_an_explicit_experiment_id_is_kept_whatever_the_heating():
    for preset in PRESETS:
        for heating in (True, False):
            cfg = PRESETS[preset]("my-run", frictional_heating=heating)
            assert cfg.experiment_id == "my-run"
            assert cfg.frictional_heating is heating


@pytest.mark.parametrize("preset, heated, unheated, heated_prefix, unheated_digest",
                         PRESET_IDENTITIES)
def test_the_command_line_resolves_the_heating_flags(capsys, tmp_path, preset, heated, unheated,
                                                     heated_prefix, unheated_digest):
    from tropoi.run.radiative.__main__ import main

    def digest(*argv) -> str:
        assert main(["show-config", *argv]) == 0
        return json.loads(capsys.readouterr().out)["config_sha256"]

    heated_digest = _recorded(heated)["config_sha256"]
    preset_on = PRESETS[preset]().sha256()
    preset_off = PRESETS[preset](frictional_heating=False).sha256()
    assert digest("--preset", preset) == preset_on
    assert digest("--preset", preset, "--frictional-heating") == preset_on
    assert digest("--preset", preset, "--no-frictional-heating") == preset_off
    # a configuration file means what it says unless a flag overrides it
    files = {}
    for run in (heated, unheated):
        files[run] = tmp_path / f"{run}.json"
        files[run].write_text(json.dumps(_recorded(run)["config"]), encoding="utf-8")
    assert digest("--config", str(files[unheated])) == unheated_digest
    assert digest("--config", str(files[heated])) == heated_digest
    assert digest("--config", str(files[heated]), "--no-frictional-heating") != heated_digest


def test_the_terrestrial_day_places_no_condition_on_dt_or_the_radiation_interval():
    """Issue #99. A day of 86400 s is a reporting unit: Isca's 110 s Mars step
    and a radiation interval that does not divide a day's steps are
    admissible, and each daily event falls on the first step that reaches
    it. Where dt divides a day the schedule is the exact one it always was."""
    earth = PRESETS["earth-gray-dry"]()
    assert earth.steps_per_day == 72 and earth.total_steps == 72 * earth.days
    assert earth.with_(radiation_interval=5).radiation_interval == 5
    mars = PRESETS["dev-mars-gray-flat-bl"]().with_(dt=110.0, days=2)
    assert mars.steps_per_day == 786                        # 785.45... steps
    assert mars.total_steps == 1571                         # 1570.9... steps
    assert mars.step_at(0.0) == 0
    assert mars.step_at(110.0) == 1 and mars.step_at(110.5) == 2
    # a ratio that is an integer up to rounding is not pushed a step late
    seventh = earth.with_(dt=86400.0 / 7.0)
    assert seventh.steps_per_day == 7 and seventh.total_steps == 7 * earth.days


def test_the_report_schedule_shared_by_the_runner_and_the_readers():
    """tropoi.temporal.schedule: report k is the state after the first step
    reaching k * period, at that step's time. A step longer than the period
    completes several reports at once and is counted as the last of them."""
    from tropoi.temporal.schedule import last_report, report_time, step_at
    day = 86400.0
    assert [step_at(k * day, 110.0) for k in range(3)] == [0, 786, 1571]
    assert [report_time(k, 110.0, day) for k in range(3)] == [0.0, 86460.0, 172810.0]
    assert report_time(5, 600.0, day) == 5 * day         # dt divides a day: exact
    assert last_report(785, 110.0, day) == 0 and last_report(786, 110.0, day) == 1
    # 1.5-day steps: step 1 completes day 1, step 2 days 2 and 3, step 3 none
    assert [last_report(n, 1.5 * day, day) for n in range(5)] == [0, 1, 3, 4, 6]
    assert last_report(4, 1.5 * day, day, start=4) == 6       # start only shortens the search


def test_step_at_is_never_materially_early_at_large_step_indices():
    """The rounding slack is a few ulps of T, not a multiple of the step
    index: checked against exact rational arithmetic up to 1e12 steps."""
    import math
    import random
    from fractions import Fraction
    from tropoi.temporal.schedule import step_at
    # a ratio 1e-6 above an integer at 1e9 steps (1.1e-4 s past a step):
    # a tolerance scaled by the index (1e-9 * 1e9 = one step) rounded it down
    n, dt = 10 ** 9, 110.0
    assert step_at(n * dt + 1e-6 * dt, dt) == n + 1
    assert step_at(n * dt + 0.5 * dt, dt) == n + 1
    assert step_at(n * dt, dt) == n and step_at(n * dt - 1e-3 * dt, dt) == n
    assert step_at(10 ** 6 * 86400.0, 110.0) == 785454546          # 1e6 days
    rng = random.Random(99)
    for _ in range(20000):
        dt = rng.choice([110.0, 600.0, 900.0, 86400.0 / 7.0, rng.uniform(1.0, 2000.0)])
        k = rng.choice([rng.randrange(10 ** 3), rng.randrange(10 ** 9), rng.randrange(10 ** 12)])
        days = rng.randrange(10 ** 7)                           # <= 8.7e11 steps at dt >= 1 s
        seconds = rng.choice([k * dt, (k + rng.random()) * dt, days * 86400.0])
        got = step_at(seconds, dt)
        exact = math.ceil(Fraction(seconds) / Fraction(dt))     # first n with n*dt >= T
        assert got in (exact, exact - 1), (seconds, dt, got, exact)
        if got == exact - 1:
            # early only by rounding: the slack plus the product's own
            # rounding, below 1e-15 * T (the documented bound)
            deficit = Fraction(seconds) - Fraction(got) * Fraction(dt)
            assert deficit <= Fraction(1, 10 ** 15) * Fraction(seconds), (seconds, dt)


@pytest.mark.parametrize("seconds", [[0.0, float("nan"), 172810.0],
                                     [0.0, 86460.0, float("inf")],
                                     [0.0, 86460.0, 86460.0], [0.0, 86460.0]])
def test_the_viewer_refuses_an_invalid_recorded_time_axis(tmp_path, seconds):
    """series.json "seconds" must be finite, strictly increasing and one per
    day; an edited or damaged archive is refused rather than plotted."""
    from tropoi.representation.archive.viewer_diagnostics import diagnostics
    (tmp_path / "series.json").write_text(json.dumps(
        {"day": [0, 1, 2], "seconds": seconds, "global_mean_T": [1.0, 2.0, 3.0]}))
    with pytest.raises(ValueError, match="Invalid daily diagnostic axis"):
        diagnostics(tmp_path, None, None)


# ---------------------------------------------------------------- host only
def test_presets_are_valid_hashable_and_round_trip():
    seen = set()
    for factory in PRESETS.values():
        cfg = factory()
        again = RadiativeConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
        assert again == cfg and again.sha256() == cfg.sha256()
        assert cfg.with_(dt=2.0 * cfg.dt).sha256() != cfg.sha256()
        seen.add(cfg.sha256())
        expected = cfg.vertical.get("nlev", len(cfg.vertical.get("sigma", ())) - 1)
        assert build_sigma(cfg).nlev == expected
    assert len(seen) == len(PRESETS)
    assert PRESETS["earth-gray-dry"]().with_(dt=7.0).dt == 7.0       # issue #99
    with pytest.raises(ValueError, match="dt must be finite and > 0"):
        PRESETS["earth-gray-dry"]().with_(dt=0.0)
    misspelt = PRESETS["earth-gray-dry"]().with_(longwave={"kind": "frierson",
                                                             "tau_equatr": 6.0})
    with pytest.raises(ValueError, match="unknown keys"):
        build_physics(misspelt)


@pytest.mark.parametrize("preset", PRESETS)
def test_preset_builds_column_physics(preset):
    try:
        physics = build_physics(PRESETS[preset]())
    except KTableError as exc:
        if preset.startswith("dev-thai-") and " not found in " in str(exc):
            pytest.skip(str(exc))
        raise
    assert physics.signature()["kind"] == "column_physics"


def test_reference_column_of_the_jupiter_preset_is_in_energy_balance():
    ref = reference_column(PRESETS["jupiter-schneider-liu"](), tolerance=1e-3)
    assert ref["converged"]
    assert ref["olr"] == pytest.approx(ref["absorbed_stellar"] + 5.7, abs=0.05)
    assert ref["surface_temperature"] is None


# ---------------------------------------------------------------- GPU
@needs_cuda
@pytest.mark.parametrize("planet", ["mars", "venus", "titan", "jupiter"])
def test_rest_stays_at_rest_on_each_planet_and_its_stretched_grid(planet):
    """Isothermal rest must have an exactly zero tendency whatever the gas
    constants, radius, rotation and vertical grid (the discrete hydrostatic
    and pressure-gradient terms cancel identically)."""
    import cupy as cp
    from tropoi.run.radiative.model import build_model
    from tropoi.spatial.states.primitive_equations import isothermal_rest_state
    cfg = _planet_config(planet)
    model = build_model(cfg)
    x = isothermal_rest_state(cfg.l_max, model.nlev,
                              temperature=PLANETS[planet].reference_temperature,
                              surface_pressure=cfg.reference_pressure).coeffs
    tend = model.tendency(x)
    scale = float(cp.abs(x[2 * model.nlev]).max()) / 86400.0          # K per day
    assert float(cp.abs(tend).max()) <= 1e-9 * scale


@needs_cuda
@pytest.mark.parametrize("planet", ["earth", "mars", "jupiter"])
def test_adiabatic_energy_is_conserved_up_to_what_hyperdiffusion_removes(planet):
    """A resting, stratified column with a seeded 5 m/s rotational flow, no
    physics, one day (tools/radiation/adiabatic_energy.py is the same
    experiment for every preset; docs/radiation/README.md, "Energy").

    The bounds below are REGRESSION ENVELOPES around measurements made on
    2026-11-10 (MX110, T9 L12). They are not acceptance criteria and were
    not derived from a requirement; they exist so a change in this
    behaviour is noticed.

    Measured, total energy change over one day as a fraction of the initial
    kinetic energy: without hyperdiffusion Earth -1.1 %, Mars -1.0 %,
    Jupiter -1.7 % (the cause of this residual has not been identified);
    with del^8 hyperdiffusion Earth -2.9 %, Mars -2.4 %, Jupiter -89 %
    (52 W m^-2 for a 5 m/s flow in a 100-bar column). Hyperdiffusion removes
    kinetic energy and does not return it as heat, so it is a pure sink of
    total energy.

    Not established: where the kinetic energy that disappears WITHOUT
    hyperdiffusion (18-27 % in a day) goes. The enthalpy term of the
    diagnostic rises by nearly the same amount, which is consistent with
    conversion to potential/internal energy, but no term-by-term transfer
    (pressure work against the kinetic-energy tendency) was computed."""
    import cupy as cp
    from tropoi.run.radiative.model import build_model, build_stepper, initial_state
    from tropoi.temporal.column_coupling import global_energy
    body = PLANETS[planet]
    change = {}
    for label, efold in (("conservative", 1.0e9), ("hyperdiffusion", 0.1)):
        cfg = _planet_config(planet, perturbation_wind=5.0, perturbation_lmax=4,
                             hyperdiffusion_efold_days=efold)
        model = build_model(cfg)
        x0, _, _ = initial_state(cfg)
        K = model.nlev
        profile = body.reference_temperature * model.sigma.full_levels_array() ** (0.5 * cfg.kappa)
        x0[2 * K:3 * K, 0, 0] = cp.asarray(np.maximum(profile, 0.4 * body.reference_temperature))             * math.sqrt(4.0 * math.pi)
        stepper = build_stepper(cfg, model, None)
        stepper.initialize(x0, 0.0)
        e0 = global_energy(model, x0, cfg.gravity)
        for _ in range(cfg.steps_per_day):
            stepper.step()
        e1 = global_energy(model, stepper.state, cfg.gravity)
        assert bool(cp.isfinite(stepper.state).all())
        assert e1["mean_surface_pressure"] == pytest.approx(e0["mean_surface_pressure"], rel=2e-6)
        change[label] = (e1["total"] - e0["total"]) / e0["kinetic"]
    assert abs(change["conservative"]) < 0.03, change
    assert change["hyperdiffusion"] <= change["conservative"] + 1e-6      # only ever a sink
    if planet == "jupiter":
        assert -0.95 < change["hyperdiffusion"] < -0.8, change
    else:
        assert abs(change["hyperdiffusion"]) < 0.05, change


@needs_cuda
def test_lagged_terms_default_changes_nothing_and_a_zero_term_is_exact():
    import cupy as cp
    from tropoi.run.radiative.model import build_model, build_stepper, initial_state
    cfg = _planet_config("earth", perturbation_wind=3.0)
    model = build_model(cfg)
    x0, _, _ = initial_state(cfg)

    class Zero:
        calls = []

        def signature(self):
            return {"kind": "zero"}

        def __call__(self, x, t, window):
            Zero.calls.append((t, window))
            return cp.zeros_like(x)

    plain = build_stepper(cfg, model, None)
    hooked = build_stepper(cfg, model, Zero())
    plain.initialize(x0, 0.0)
    hooked.initialize(x0, 0.0)
    for _ in range(4):
        plain.step()
        hooked.step()
    assert bool((plain.state == hooked.state).all())
    # startup is called with the old level and a window of dt, leapfrog with 2 dt
    assert Zero.calls[0] == (0.0, cfg.dt)
    assert [w for _, w in Zero.calls[1:]] == [2 * cfg.dt] * 3
    assert [t for t, _ in Zero.calls[1:]] == [0.0, cfg.dt, 2 * cfg.dt]
    assert hooked.state_dict()["hooks"][-1] == {"role": "lagged", "kind": "zero"}
    assert all(h["role"] != "lagged" for h in plain.state_dict()["hooks"])


@needs_cuda
def test_coupled_energy_budget_closes_and_a_resumed_run_is_identical(tmp_path):
    """Jupiter physics at T9 L12 for two days, hyperdiffusion OFF so that the
    residual isolates the coupling: (i) the daily change of the model's
    total energy equals the flux-implied tendency accumulated by the
    coupling (bound 5e-3 W m^-2, set before the first run of this test;
    measured 3e-3); (ii) stopping after day 1 and resuming gives the same
    bits as an uninterrupted run. The hyperdiffusion sink is asserted
    separately below."""
    from tropoi.run.radiative.experiment import RadiativeRun
    cfg = _tiny(PRESETS["jupiter-schneider-liu"](days=2), experiment_id="jup-test",
                vertical={"kind": "uniform", "nlev": 12}, checkpoint_every_days=1,
                state_every_days=1, perturbation_wind=1.0, hyperdiffusion_efold_days=1.0e9,
                frictional_heating=False)
    full = RadiativeRun(cfg, tmp_path / "full", allow_dirty=True, log=lambda s: None)
    assert full.run()["status"] == "completed"
    series = json.loads((tmp_path / "full" / "series.json").read_text())
    assert max(abs(r) for r in series["energy_residual"]) < 5e-3
    assert series["olr"][-1] == pytest.approx(14.0, abs=0.5)
    assert series["bottom_net_down"][-1] == pytest.approx(0.0, abs=1e-10)
    assert series["interior"][-1] == pytest.approx(5.7)

    part = RadiativeRun(cfg, tmp_path / "split", allow_dirty=True, log=lambda s: None)
    part.run(until_day=1)
    resumed = RadiativeRun(cfg, tmp_path / "split", allow_dirty=True, log=lambda s: None)
    assert resumed.run()["status"] == "completed"
    a = np.load(tmp_path / "full" / "states" / "state-d00002.npy")
    b = np.load(tmp_path / "split" / "states" / "state-d00002.npy")
    assert np.array_equal(a, b)


@needs_cuda
def test_with_hyperdiffusion_the_budget_residual_is_the_kinetic_energy_it_deletes(tmp_path):
    """Same run, one day, del^8 on (0.1 day at the cut). Measured: residual
    -0.0578 W m^-2, kinetic-energy change -0.0591 W m^-2 (89 % of a 1 m/s
    seed). The coupled budget does not close on a fast rotator at this
    resolution, by the amount hyperdiffusion removes; nothing returns it as
    heat. This test records that, it does not excuse it."""
    from tropoi.run.radiative.experiment import RadiativeRun
    cfg = _tiny(PRESETS["jupiter-schneider-liu"](days=1), experiment_id="jup-hyper",
                vertical={"kind": "uniform", "nlev": 12}, checkpoint_every_days=1,
                state_every_days=1, perturbation_wind=1.0, frictional_heating=False)
    RadiativeRun(cfg, tmp_path / "run", allow_dirty=True, log=lambda s: None).run()
    series = json.loads((tmp_path / "run" / "series.json").read_text())
    kinetic_rate = (series["energy_kinetic"][1] - series["energy_kinetic"][0]) / 86400.0
    assert kinetic_rate < -0.04
    assert series["energy_residual"][-1] == pytest.approx(kinetic_rate, rel=0.1)


@needs_cuda
def test_surface_exchange_conserves_energy_between_surface_and_atmosphere(tmp_path):
    """Gray dry Earth for one day: what leaves the slab enters the
    atmosphere. The atmosphere's residual and the slab's heat content change
    are both checked against the accumulated fluxes."""
    from tropoi.run.radiative.experiment import RadiativeRun
    cfg = _tiny(PRESETS["earth-gray-dry"](days=1), experiment_id="earth-test",
                vertical={"kind": "frierson", "nlev": 10}, checkpoint_every_days=1,
                state_every_days=1, frictional_heating=False)
    run = RadiativeRun(cfg, tmp_path / "earth", allow_dirty=True, log=lambda s: None)
    ts0 = float((run.coupling.weights * run.coupling.surface_temperature).sum())
    run.run()
    series = json.loads((tmp_path / "earth" / "series.json").read_text())
    assert abs(series["energy_residual"][-1]) < 0.02 * abs(series["column_energy_tendency"][-1])
    # Every model step, the RK4 startup step included, advances the slab and
    # enters the means, so the accumulated time is the whole day.
    accumulated_seconds = 86400.0
    assert run.coupling.budget_time == 0.0       # reset by the daily sample
    slab_heat = cfg.surface["heat_capacity"] * (series["mean_surface_temperature"][-1] - ts0)
    assert slab_heat == pytest.approx(series["surface_net"][-1] * accumulated_seconds, rel=1e-9)
    assert series["sensible"][-1] > 0.0          # the warm slab heats the air



@needs_cuda
def test_frictional_heating_returns_what_hyperdiffusion_removes_adiabatic():
    """Jupiter constants, T9 L12, 5 m/s seed, one day, no physics. Without
    del^8 the total energy changes by dE0; with del^8 by dE8 (89 % of the
    kinetic energy, the documented sink). Criterion, fixed before the first
    run: with frictional heating the change differs from dE0 by less than
    5 % of |dE8|, i.e. at least 95 % of the deleted energy comes back."""
    import cupy as cp
    from tropoi.run.radiative.model import build_model, build_stepper, initial_state
    from tropoi.temporal.column_coupling import global_energy
    body = PLANETS["jupiter"]

    def change(**options):
        cfg = _planet_config("jupiter", perturbation_wind=5.0, perturbation_lmax=4, **options)
        model = build_model(cfg)
        x0, _, _ = initial_state(cfg)
        K = model.nlev
        profile = body.reference_temperature * model.sigma.full_levels_array() ** (0.5 * cfg.kappa)
        x0[2 * K:3 * K, 0, 0] = cp.asarray(np.maximum(profile, 0.4 * body.reference_temperature)) \
            * math.sqrt(4.0 * math.pi)
        stepper = build_stepper(cfg, model, None)
        stepper.initialize(x0, 0.0)
        e0 = global_energy(model, x0, cfg.gravity)
        for _ in range(cfg.steps_per_day):
            stepper.step()
        e1 = global_energy(model, stepper.state, cfg.gravity)
        return e1["total"] - e0["total"], e0["kinetic"]

    d_none, kinetic = change(hyperdiffusion_efold_days=1.0e9)
    d_sink, _ = change()
    d_heat, _ = change(frictional_heating=True)
    assert d_sink < -0.5 * kinetic                       # the sink is there
    assert abs(d_heat - d_none) < 0.05 * abs(d_sink)


@needs_cuda
def test_with_frictional_heating_the_coupled_budget_closes_with_hyperdiffusion_on(tmp_path):
    """The run of the del^8 test above with frictional heating on. Criterion,
    fixed before the first run: the same 5e-3 W m^-2 bound the coupling
    meets with del^8 off (the residual without the heating is 0.058)."""
    from tropoi.run.radiative.experiment import RadiativeRun
    cfg = _tiny(PRESETS["jupiter-schneider-liu"](days=1), experiment_id="jup-heat",
                vertical={"kind": "uniform", "nlev": 12}, checkpoint_every_days=1,
                state_every_days=1, perturbation_wind=1.0, frictional_heating=True)
    RadiativeRun(cfg, tmp_path / "run", allow_dirty=True, log=lambda s: None).run()
    series = json.loads((tmp_path / "run" / "series.json").read_text())
    print("residual", series["energy_residual"])
    assert abs(series["energy_residual"][-1]) < 5e-3


@needs_cuda
@pytest.mark.parametrize("dt, interval", [
    (1200.0, 4),    # a day of 72 steps is 18 intervals: resumes on a refresh
    (1200.0, 5),    # day 1 ends two calls into an interval: held fluxes resume
    (1100.0, 3),    # dt does not divide a day: day 1 ends at step 79, 86900 s
])
def test_a_resumed_run_with_held_radiation_is_identical(tmp_path, dt, interval):
    """Fluxes held between radiation calls, the run stopped after day 1 and
    resumed: the same bits as the uninterrupted run, whatever dt and the
    interval are, because the checkpoint carries the held fluxes and the
    schedule's phase (issue #99)."""
    from tropoi.run.radiative.experiment import RadiativeRun
    cfg = _tiny(PRESETS["earth-gray-dry"](days=2), experiment_id="earth-held",
                vertical={"kind": "frierson", "nlev": 10}, checkpoint_every_days=1,
                state_every_days=1, radiation_interval=interval, frictional_heating=False,
                dt=dt)
    RadiativeRun(cfg, tmp_path / "full", allow_dirty=True, log=lambda s: None).run()
    part = RadiativeRun(cfg, tmp_path / "split", allow_dirty=True, log=lambda s: None)
    part.run(until_day=1)
    assert part.step == cfg.steps_per_day
    held = part.coupling.state_dict()["radiation"]
    assert held["calls"] == cfg.steps_per_day and held["fluxes"] is not None
    resumed = RadiativeRun(cfg, tmp_path / "split", allow_dirty=True, log=lambda s: None)
    assert resumed.run()["status"] == "completed"
    assert resumed.step == cfg.total_steps
    for name in ("state", "surface"):
        a = np.load(tmp_path / "full" / "states" / f"{name}-d00002.npy")
        b = np.load(tmp_path / "split" / "states" / f"{name}-d00002.npy")
        assert np.array_equal(a, b)
    series = json.loads((tmp_path / "full" / "series.json").read_text())
    assert series == json.loads((tmp_path / "split" / "series.json").read_text())
    assert series["day"] == [0, 1, 2]
    assert series["seconds"] == [0.0, cfg.steps_per_day * dt, cfg.total_steps * dt]
    # the readers place the saved states and the series at those times
    from tropoi.representation.archive.capsule import open_storage
    from tropoi.representation.archive.viewer_diagnostics import diagnostics
    assert open_storage(tmp_path / "full").times.tolist() == series["seconds"][1:]
    run_cfg = json.loads((tmp_path / "full" / "config.json").read_text())["config"]
    axes = diagnostics(tmp_path / "full", None, run_cfg)[1]
    assert axes["daily"]["values"] == series["seconds"]
    assert abs(series["energy_residual"][-1]) < 0.02 * abs(series["column_energy_tendency"][-1])
    if (dt, interval) == (1200.0, 4):
        _resume_a_checkpoint_from_before_the_schedule_was_saved(cfg, tmp_path, series)


def _resume_a_checkpoint_from_before_the_schedule_was_saved(cfg, tmp_path, series):
    """The day-1 checkpoint rewritten as an earlier version wrote it (no
    held radiation, no sample step, no "seconds"; dt divides a day and the
    interval divides its steps, as that version required): resumed now, the
    run restarts the radiation schedule and backfills each earlier sample's
    time, so its series and the viewer's axis are complete."""
    import shutil
    from tropoi.representation.archive.viewer_diagnostics import diagnostics
    from tropoi.run.held_suarez.checkpoint import read_checkpoint, write_checkpoint
    from tropoi.run.radiative.experiment import RadiativeRun
    legacy = tmp_path / "legacy"
    shutil.copytree(tmp_path / "split", legacy)
    shutil.rmtree(legacy / "checkpoints")
    shutil.copytree(tmp_path / "full" / "checkpoints", legacy / "checkpoints")
    ckpts = sorted((legacy / "checkpoints").glob("*.npz"))
    for extra in ckpts[1:]:
        extra.unlink()                                  # keep only day 1's
    arrays, meta = read_checkpoint(ckpts[0])
    assert meta["stepper"]["step"] == cfg.steps_per_day
    arrays = {k: v for k, v in arrays.items() if not k.startswith("radiation_")}
    meta["coupling"] = {k: meta["coupling"][k] for k in ("budget_time", "budget")}
    meta.pop("sample_step")
    meta["series"].pop("seconds")
    ckpts[0].unlink()
    write_checkpoint(legacy / "checkpoints", cfg.steps_per_day, arrays, meta)
    resumed = RadiativeRun(cfg, legacy, allow_dirty=True, log=lambda s: None)
    assert resumed.run()["status"] == "completed"
    got = json.loads((legacy / "series.json").read_text())
    assert got["day"] == series["day"] and got["seconds"] == series["seconds"]
    run_cfg = json.loads((legacy / "config.json").read_text())["config"]
    assert diagnostics(legacy, None, run_cfg)[1]["daily"]["values"] == series["seconds"]



@needs_cuda
def test_a_step_longer_than_a_day_is_recorded_once_as_the_last_day_it_completes(tmp_path):
    """dt = 1.5 days (adiabatic, so only the schedule is under test): step 1
    ends day 1, step 2 ends days 2 and 3 at one model time, so the run
    records day 3 once, and every record's time is step_at(d) * dt."""
    from tropoi.representation.archive.capsule import open_storage
    from tropoi.run.radiative.experiment import RadiativeRun
    cfg = _tiny(PRESETS["earth-gray-dry"](days=3), experiment_id="earth-long-step",
                vertical={"kind": "frierson", "nlev": 10}, checkpoint_every_days=2,
                state_every_days=2, frictional_heating=False, dt=1.5 * 86400.0)
    run = RadiativeRun(cfg, tmp_path / "run", physics=False, allow_dirty=True,
                       log=lambda s: None)
    assert run.run()["status"] == "completed" and run.step == cfg.total_steps == 2
    series = json.loads((tmp_path / "run" / "series.json").read_text())
    assert series["day"] == [0, 1, 3]
    assert series["seconds"] == [0.0, 129600.0, 259200.0]
    # day 2 is scheduled and was completed by step 2, recorded as day 3
    assert sorted(p.name for p in (tmp_path / "run" / "states").iterdir()) == ["state-d00003.npy"]
    assert open_storage(tmp_path / "run").times.tolist() == [259200.0]


ISCA_GREY_MARS_BK = [  # Isca exp/test_cases/grey_mars, commit d1321ac3
    0.0, 1.53008955e-04, 4.63790800e-04, 1.10977640e-03, 2.37044150e-03, 4.74479200e-03,
    9.12245300e-03, 1.70677050e-02, 3.12516100e-02, 5.59939500e-02, 9.76165000e-02,
    1.63754900e-01, 2.60315150e-01, 3.85974250e-01, 5.28084800e-01, 6.65956600e-01,
    7.81088000e-01, 8.65400050e-01, 9.21109250e-01, 9.55343500e-01, 9.75416950e-01,
    9.86856800e-01, 9.93269300e-01, 9.96830200e-01, 9.98799150e-01, 1.0]


def test_the_flat_mars_development_preset_matches_m_i_where_it_claims_to():
    """docs/radiation/MARS_MI_PLAN.md section 1: Table 1 of Thomson & Vallis
    (2019) and the Isca values it leaves implicit. The two substitutes for
    the missing boundary layer are present and are not hidden."""
    from tropoi.physics.radiation.gray import VerticalPathShortwave
    from tropoi.run.radiative.model import build_insolation
    cfg = PRESETS["dev-mars-gray-flat"]()
    assert cfg.experiment_id == "dev-mars-gray-flat-heated-T21L25"
    assert PRESETS["dev-mars-gray-flat"](frictional_heating=False).experiment_id == \
        "dev-mars-gray-flat-T21L25"
    assert cfg.frictional_heating is True
    assert (cfg.radius, cfg.gravity, cfg.gas_constant, cfg.reference_pressure) == \
        (3.396e6, 3.71, 192.0, 610.0)
    assert cfg.kappa == pytest.approx(0.22727, rel=1e-12)
    assert cfg.omega == pytest.approx(2.0 * math.pi / 88308.0, rel=1e-15)
    assert cfg.omega == pytest.approx(7.12e-5, rel=1e-3)                      # Table 1
    assert cfg.surface["heat_capacity"] == pytest.approx(2.0 * 1.035e3 * 3989.24495292815)
    assert cfg.surface["albedo"] == 0.3
    assert cfg.initial == {"kind": "isothermal", "temperature": 264.0}
    assert list(build_sigma(cfg).interfaces) == ISCA_GREY_MARS_BK
    assert build_sigma(cfg).nlev == 25
    # labelled substitutes (no boundary-layer diffusion or surface stress yet)
    assert cfg.drag == {"kind": "held_suarez", "k_f_per_day": 1.0, "sigma_b": 0.7}
    assert cfg.convection == {"timescale": 0.0}
    # radiation: eq. 14 and eq. 15 with Isca's fixed 610 Pa reference
    physics = build_physics(cfg)
    assert isinstance(physics.radiation.shortwave, VerticalPathShortwave)
    assert physics.radiation.shortwave.profile.terms == ((1.0, 4.0),)
    assert physics.radiation.shortwave.profile.reference == 610.0
    assert physics.radiation.longwave.profile.terms == ((1.0, 1.0),)
    assert physics.radiation.longwave.profile.reference == 610.0
    # diurnal + seasonal forcing, year starting at the northern spring equinox
    ins = build_insolation(cfg.insolation)
    ill = ins.illumination
    assert ill.mean_solar_day == pytest.approx(88440.0, rel=1e-13)
    assert ill.subsolar_point(0.0)[1] == pytest.approx(0.0, abs=1e-12)   # noon at 0E
    ls0 = ill.solar_longitude(0.0)
    assert min(ls0, 2.0 * math.pi - ls0) == pytest.approx(0.0, abs=1e-12)
    t_peri = cfg.insolation["time_of_perihelion"]
    assert math.degrees(ill.solar_longitude(t_peri)) % 360.0 == pytest.approx(250.85, abs=1e-9)
    assert ill.eccentricity == 0.0935
    assert RadiativeConfig.from_dict(json.loads(cfg.canonical_json())) == cfg


@needs_cuda
def test_flat_mars_one_day_is_stable_and_closes_atmosphere_and_slab_budgets(tmp_path):
    """The development preset at T9 for one day (diurnal and seasonal
    forcing, vertical-path shortwave, 610 Pa). Measured before this test
    was written: residual -0.0056 W m^-2 against 106 W m^-2 absorbed. The
    bound is the pilot's M2 daily bound, 1e-2 F."""
    from tropoi.run.radiative.experiment import RadiativeRun
    cfg = _tiny(PRESETS["dev-mars-gray-flat"](days=1), experiment_id="mars-test")
    run = RadiativeRun(cfg, tmp_path / "mars", allow_dirty=True, log=lambda s: None)
    ts0 = float((run.coupling.weights * run.coupling.surface_temperature).sum())
    assert run.run()["status"] == "completed"
    series = json.loads((tmp_path / "mars" / "series.json").read_text())
    absorbed = series["absorbed_stellar"][-1]
    assert absorbed == pytest.approx(105.0, rel=0.05)
    assert abs(series["energy_residual"][-1]) < 1e-2 * absorbed
    assert series["max_abs_u"][-1] < 150.0
    assert 100.0 < series["t_min"][-1] and series["t_max"][-1] < 400.0
    slab_heat = cfg.surface["heat_capacity"] * (series["mean_surface_temperature"][-1] - ts0)
    assert slab_heat == pytest.approx(series["surface_net"][-1] * 86400.0, rel=1e-9)


def test_rayleigh_sponge_rates_are_iscas_damping_driver():
    """Isca damping_driver `rayleigh` (d1321ac3): momentum only, rate
    (1 / tau) ((p_b - p) / p_b)^2 where p < p_b, here at p = sigma p_ref."""
    from tropoi.temporal.tendencies.drag import rayleigh_sponge_damping
    sigma = build_sigma(PRESETS["dev-mars-gray-flat"]()).full_levels_array()
    K, n = sigma.size, 23
    d = rayleigh_sponge_damping(sigma, n, reference_pressure=610.0, bottom_pressure=0.5,
                                efold_days=0.125)
    p = sigma * 610.0
    expected = np.where(p < 0.5, (1.0 / (0.125 * 86400.0)) * ((0.5 - p) / 0.5) ** 2, 0.0)
    np.testing.assert_allclose(d.rates[0:K], expected[:, None] * np.ones((1, n)), rtol=1e-14)
    np.testing.assert_allclose(d.rates[K:2 * K], expected[:, None] * np.ones((1, n)), rtol=1e-14)
    assert not d.rates[2 * K:].any()                      # temperature and ln p_s untouched
    assert np.count_nonzero(expected) >= 2 and expected[-1] == 0.0
    assert d.name == "rayleigh_sponge"


def test_the_sponge_is_left_out_of_configurations_without_it():
    """Adding the field must not move any recorded identity: the two Mars
    pilot runs (evidence of PR #35) keep their hashes."""
    ev = pathlib.Path(__file__).resolve().parents[1] / "docs" / "radiation" / "evidence"
    for preset_kw, run in (({}, "dev-mars-gray-flat-heated-T21L25-30d-b3aaef8-l4"),
                           ({"frictional_heating": False}, "dev-mars-gray-flat-T21L25-30d-b3aaef8-l4")):
        from insolation_migration import assert_same_experiment_apart_from_insolation
        cfg = PRESETS["dev-mars-gray-flat"](**preset_kw)
        assert cfg.sponge is None and "sponge" not in cfg.to_dict()
        assert_same_experiment_apart_from_insolation(
            cfg, json.loads((ev / run / "config.json").read_text())["config"])


def test_the_sponge_preset_differs_from_the_pilot_by_the_sponge_alone():
    base = PRESETS["dev-mars-gray-flat"]()
    cfg = PRESETS["dev-mars-gray-flat-sponge"]()
    assert cfg.experiment_id == "dev-mars-gray-flat-sponge-heated-T21L25"
    assert PRESETS["dev-mars-gray-flat-sponge"](frictional_heating=False).experiment_id == \
        "dev-mars-gray-flat-sponge-T21L25"
    assert cfg.sponge == {"bottom_pressure": 0.5, "efold_days": 0.125}
    assert cfg.with_(sponge=None, experiment_id=base.experiment_id) == base
    assert RadiativeConfig.from_dict(json.loads(cfg.canonical_json())) == cfg


@needs_cuda
def test_flat_mars_with_the_sponge_returns_its_loss_and_closes_the_budget(tmp_path):
    """One T9 day with the sponge and frictional heating: the sponge is one of
    the stepper's dampers, so the heating returns its kinetic-energy loss; the
    coupled residual meets the pilot's M2 daily bound, 1e-2 F."""
    from tropoi.run.radiative.experiment import RadiativeRun
    from tropoi.run.radiative.model import build_model, build_stepper
    cfg = _tiny(PRESETS["dev-mars-gray-flat-sponge"](days=1), experiment_id="mars-sponge-test")
    names = [d.name for d in build_stepper(cfg, build_model(cfg), None).dampers]
    assert "rayleigh_sponge" in names
    RadiativeRun(cfg, tmp_path / "run", allow_dirty=True, log=lambda s: None).run()
    series = json.loads((tmp_path / "run" / "series.json").read_text())
    assert abs(series["energy_residual"][-1]) < 1e-2 * series["absorbed_stellar"][-1]
    assert series["max_abs_u"][-1] < 150.0


def test_the_implicit_exchange_preset_moves_no_recorded_identity():
    """MARS_MI_PLAN §2d, I2: the flag lives only in the new preset. The
    pilot and sponge runs keep their recorded hashes."""
    ev = pathlib.Path(__file__).resolve().parents[1] / "docs" / "radiation" / "evidence"
    for preset, kw, run in (
            ("dev-mars-gray-flat", {}, "dev-mars-gray-flat-heated-T21L25-30d-b3aaef8-l4"),
            ("dev-mars-gray-flat-sponge", {}, "dev-mars-gray-flat-sponge-heated-T21L25-30d-e38890e-l4"),
            ("dev-mars-gray-flat-sponge", {"frictional_heating": False},
             "dev-mars-gray-flat-sponge-T21L25-30d-e38890e-l4")):
        from insolation_migration import assert_same_experiment_apart_from_insolation
        cfg = PRESETS[preset](**kw)
        assert "implicit" not in cfg.sensible
        assert_same_experiment_apart_from_insolation(
            cfg, json.loads((ev / run / "config.json").read_text())["config"])
    cfg = PRESETS["dev-mars-gray-flat-sponge-implicit"]()
    assert cfg.experiment_id == "dev-mars-gray-flat-sponge-implicit-heated-T21L25"
    assert cfg.days == 60 and cfg.sensible["implicit"] is True
    base = PRESETS["dev-mars-gray-flat-sponge"]()
    assert cfg.with_(sensible={k: v for k, v in cfg.sensible.items() if k != "implicit"},
                     days=30, experiment_id=base.experiment_id) == base


@needs_cuda
def test_flat_mars_with_the_implicit_exchange_closes_the_budget(tmp_path):
    """One T9 day of the implicit preset: the coupling passes its window, the
    same flux leaves the slab, and the budgets close as for the explicit one."""
    from tropoi.run.radiative.experiment import RadiativeRun
    cfg = _tiny(PRESETS["dev-mars-gray-flat-sponge-implicit"](days=1),
                experiment_id="mars-implicit-test")
    run = RadiativeRun(cfg, tmp_path / "run", allow_dirty=True, log=lambda s: None)
    ts0 = float((run.coupling.weights * run.coupling.surface_temperature).sum())
    run.run()
    series = json.loads((tmp_path / "run" / "series.json").read_text())
    assert abs(series["energy_residual"][-1]) < 1e-2 * series["absorbed_stellar"][-1]
    slab_heat = cfg.surface["heat_capacity"] * (series["mean_surface_temperature"][-1] - ts0)
    assert slab_heat == pytest.approx(series["surface_net"][-1] * 86400.0, rel=1e-9)


def _sand_surface(**changes) -> dict:
    """The THAI sand of ``dev-thai-ben2-ck-layer-linear-sand`` as a
    configuration's ``surface``."""
    from tropoi.physics.materials import Stratum
    sand = Stratum.volumetric(3.0, 2.0e6, 2.0, name="THAI sand").to_dict()
    return {"kind": "conductive", "strata": [sand],
            "mesh": {"kind": "stratified", "top_thickness": 0.02, "max_stretch": 1.2},
            "albedo": 0.3, "emissivity": 1.0, "geothermal_flux": 0.0,
            "initial_temperature": 285.0, "max_iterations": 50, **changes}


@needs_cuda
@pytest.mark.parametrize("implicit", [False, True])
def test_a_conductive_ground_closes_its_budget_and_resumes_identically(
        tmp_path, implicit, record_property):
    """Gray dry Earth over the THAI sand at T9 for two days, hyperdiffusion
    and frictional heating off so that nothing else moves energy. Asserted:
    (i) the sand's stored enthalpy changes by the flux it took plus its
    Newton residuals, day by day (``substrate_energy_residual`` against
    ``substrate_newton_residual``: an identity, so to round-off, 1e-9
    W m^-2); (ii) the Newton solve converged (residual ratio <= 1); (iii)
    the sand is stepped below its skin; (iv) stopping after day 1 and
    resuming gives the same bits, sand included.

    Reported, not judged (no requirement for them has been derived): the
    atmosphere's energy residual and the system residual (atmosphere plus
    sand against what crossed the top), each as a fraction of the column
    tendency, and the Newton residual itself, recorded as properties
    (``--junitxml``) and printed (``-rP``)."""
    from tropoi.run.radiative.experiment import RadiativeRun
    base = PRESETS["earth-gray-dry"](days=2)
    sensible = dict(base.sensible, implicit=True) if implicit else base.sensible
    cfg = _tiny(base, experiment_id="earth-sand-test", vertical={"kind": "frierson", "nlev": 10},
                checkpoint_every_days=1, state_every_days=1, frictional_heating=False,
                hyperdiffusion_efold_days=1.0e9, surface=_sand_surface(), sensible=sensible)
    full = RadiativeRun(cfg, tmp_path / "full", allow_dirty=True, log=lambda s: None)
    assert full.coupling.exchange is not None
    assert full.run()["status"] == "completed"
    series = json.loads((tmp_path / "full" / "series.json").read_text())
    # the samples are days 0, 1, 2; a residual needs the previous sample, so
    # its list starts at day 1
    assert series["day"] == [0, 1, 2]
    assert len(series["substrate_energy_residual"]) == 2
    for i, day in enumerate((1, 2)):
        tendency = abs(series["column_energy_tendency"][day])
        # the identity dE/dt = absorbed + sum(Newton residuals), exactly;
        # the residuals are tiny because the ground's own law is linear here
        assert abs(series["substrate_energy_residual"][i]
                   - series["substrate_newton_residual"][day]) < 1e-9
        reported = {"energy_residual_fraction": series["energy_residual"][i] / tendency,
                    "system_energy_residual_fraction":
                        series["system_energy_residual"][i] / tendency,
                    "substrate_newton_residual": series["substrate_newton_residual"][day]}
        for name, value in reported.items():
            record_property(f"{name}_day{day}", value)
            print(f"day {day}: {name} = {value:+.3e}")
        assert series["substrate_max_iterations"][day] >= 1
        assert series["substrate_max_residual_ratio"][day] <= 1.0
    assert series["substrate_energy"][2] != series["substrate_energy"][0]
    cells = np.load(tmp_path / "full" / "states" / "substrate-d00002.npy")
    assert cells.shape == (19, 16 * 32)
    assert np.ptp(cells[1]) > 0.0 and np.any(cells[1] != 285.0)

    part = RadiativeRun(cfg, tmp_path / "split", allow_dirty=True, log=lambda s: None)
    part.run(until_day=1)
    resumed = RadiativeRun(cfg, tmp_path / "split", allow_dirty=True, log=lambda s: None)
    assert resumed.run()["status"] == "completed"
    for name in ("state", "surface", "substrate"):
        a = np.load(tmp_path / "full" / "states" / f"{name}-d00002.npy")
        b = np.load(tmp_path / "split" / "states" / f"{name}-d00002.npy")
        assert np.array_equal(a, b), name


def _without_the_cpu_radiation_library(monkeypatch):
    """Make the native CPU radiation library look unbuilt (as on a native
    Windows install, where setup.py builds none)."""
    import importlib.util
    from tropoi.numerics.native import build
    from tropoi.physics.native.library import LIBRARY
    from tropoi.physics.radiation import native
    real = importlib.util.find_spec
    monkeypatch.setattr(build.importlib.util, "find_spec",
                        lambda name, *a: None if name == LIBRARY.module else real(name, *a))
    monkeypatch.setattr(native, "_HOST", None)


def test_column_without_the_cpu_library_is_a_refusal_with_build_instructions(
        monkeypatch, capsys):
    """The CLI's refusal contract (exit 2) covers a missing native library:
    one line naming it and how to build it, no traceback."""
    from tropoi.numerics.native.build import REBUILD
    from tropoi.run.radiative.__main__ import main
    _without_the_cpu_radiation_library(monkeypatch)
    assert main(["column", "--preset", "jupiter-schneider-liu"]) == 2
    out = capsys.readouterr().out
    assert out.startswith("REFUSED: the native CPU library tropoi.physics._radiation_native "
                          "is not built")
    assert REBUILD in out


@needs_cuda
def test_a_gpu_radiative_convective_start_needs_no_cpu_library(monkeypatch):
    """A GPU run solves its initial column on the GPU, so the Jupiter preset
    starts where no CPU library is built (native Windows)."""
    from tropoi.run.radiative.model import initial_state
    _without_the_cpu_radiation_library(monkeypatch)
    cfg = PRESETS["jupiter-schneider-liu"]()
    x0, surface_t, info = initial_state(cfg)
    assert info["converged"] and surface_t is None
    assert info["olr"] == pytest.approx(14.05, abs=0.01)     # 14.047 on the CPU library
    assert len(info["temperature_profile"]) == build_sigma(cfg).nlev


def test_state_every_steps_is_off_by_default_keeps_old_hashes_and_round_trips():
    base = next(iter(PRESETS.values()))()
    assert base.state_every_steps == 0
    assert "state_every_steps" not in base.to_dict()
    snap = base.with_(state_every_steps=122)
    assert snap.to_dict()["state_every_steps"] == 122
    assert snap.sha256() != base.sha256()
    assert RadiativeConfig.from_dict(snap.to_dict()) == snap
    with pytest.raises(ValueError, match="state_every_steps"):
        base.with_(state_every_steps=-1)
