"""The analytic flows of the Williamson suite, and the inputs that select them.

The flows are checked against the shallow-water equations themselves: every
derivative is an eighth-order finite difference of the analytic fields, so a
wrong sign, a wrong rotation or a dropped forcing term shows up at O(1).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tropoi.run.swe.config import SWE_FLOW_SCENARIOS, SWE_SCENARIOS, SWERunConfig
from tropoi.spatial.environment import Sphere
from tropoi.spatial.truncation import product_truncation_cut
from tropoi.spatial.williamson_flows import (FLOWS, coriolis, mean_height,
                                             resolve_parameters, translating_low_forcing)

ROOT = Path(__file__).resolve().parents[1]
RADIUS, OMEGA, GRAVITY = 6.37122e6, 7.292e-5, 9.80616
_WEIGHTS = {1: 4 / 5, 2: -1 / 5, 3: 4 / 105, 4: -1 / 280}


def _sphere(alpha=0.0):
    return Sphere(RADIUS, OMEGA, GRAVITY, alpha)


def _residual(name, alpha, *, forcing=None, t=4.0e4):
    """Largest residual of eqs. 11-13 over the size of the Coriolis term."""
    s = _sphere(alpha)
    p = resolve_parameters(name, {}, s)
    rng = np.random.default_rng(1)
    lon, lat = rng.uniform(-3, 3, 300), rng.uniform(-1.3, 1.3, 300)
    if name == "translating_low":           # half of the points inside the low
        lon[:150] = math.radians(p["lon_deg"]) + p["u0"] * t / RADIUS + rng.normal(0, 0.12, 150)
        lat[:150] = math.radians(p["lat_deg"]) + rng.normal(0, 0.1, 150)

    def fields(dlon=0.0, dlat=0.0, dt=0.0):
        return np.array(FLOWS[name].fields(lon + dlon, lat + dlat, t + dt, p, s))

    def derivative(axis, step):
        total = 0.0
        for k, w in _WEIGHTS.items():
            shift = [0.0, 0.0, 0.0]
            shift[axis] = k * step
            total = total + w * (fields(*shift) - fields(*(-x for x in shift)))
        return total / step

    u, v, h = fields()
    x, y, dt = derivative(0, 2e-3), derivative(1, 2e-3), derivative(2, 100.0)
    f, c, tan = coriolis(lon, lat, s), np.cos(lat), np.tan(lat)

    def total(k):
        return dt[k] + u / (RADIUS * c) * x[k] + v / RADIUS * y[k]

    r = [total(0) - u * v * tan / RADIUS + GRAVITY / (RADIUS * c) * x[2] - f * v,
         total(1) + u * u * tan / RADIUS + GRAVITY / RADIUS * y[2] + f * u,
         GRAVITY * (total(2) + h / (RADIUS * c) * (x[0] + c * y[1] - v * np.sin(lat)))]
    if forcing:
        r = [a - b for a, b in zip(r, translating_low_forcing(lon, lat, t, p, s))]
    scale = np.abs(f * u).max()
    return max(np.abs(r[0]).max() / scale, np.abs(r[1]).max() / scale,
               np.abs(r[2]).max() / (scale * np.hypot(u, v).max()))


@pytest.mark.parametrize("name", ["solid_body", "compact_jet"])
@pytest.mark.parametrize("alpha", [0.0, 0.05, math.pi / 3, math.pi / 2])
def test_the_steady_flows_solve_the_equations(name, alpha):
    assert _residual(name, alpha) < 1e-9


def test_the_translating_low_solves_the_forced_equations():
    assert _residual("translating_low", 0.0, forcing=True) < 1e-9
    assert _residual("translating_low", 0.0) > 0.1      # and only the forced ones


def test_the_bell_returns_after_one_turn():
    s = _sphere(math.pi / 2 - 0.05)
    p = resolve_parameters("cosine_bell", {}, s)
    lon, lat = np.meshgrid(np.linspace(-3, 3, 61), np.linspace(-1.5, 1.5, 41))
    start = FLOWS["cosine_bell"].fields(lon, lat, 0.0, p, s)[2]
    turned = FLOWS["cosine_bell"].fields(lon, lat, 12 * 86400.0, p, s)[2]
    assert start.max() > 900.0
    np.testing.assert_allclose(turned, start, atol=1e-9)


def test_mean_heights_match_independent_values():
    s = _sphere()
    # Closed form of case 2, and the mean height the MRI-JMA model logs for
    # case 6 (Yoshimura 2022, Williamson6/N319_640x320/sh/STDOUT).
    p = resolve_parameters("solid_body", {}, s)
    c = RADIUS * OMEGA * p["u0"] + 0.5 * p["u0"] ** 2
    assert mean_height("solid_body", p, s) == pytest.approx((2.94e4 - c / 3) / GRAVITY, rel=1e-13)
    wave = mean_height("rossby_haurwitz", resolve_parameters("rossby_haurwitz", {}, s), s)
    assert wave == pytest.approx(9522.99655640945, rel=1e-12)


@pytest.mark.parametrize("name,given,message", [
    ("solid_body", {"h0": 1.0}, "no parameter"),
    ("solid_body", {"u0": math.nan}, "finite"),
    ("cosine_bell", {"radius_rad": 0.0}, "radius_rad"),
    ("rossby_haurwitz", {"R": 4.5}, "integer"),
    ("compact_jet", {"lat_south_deg": 91.0}, "lat_south_deg"),
])
def test_bad_parameters_are_refused(name, given, message):
    with pytest.raises(ValueError, match=message):
        resolve_parameters(name, given, _sphere())


# -- configuration -------------------------------------------------------------------------

def test_the_catalogues_agree():
    assert set(SWE_FLOW_SCENARIOS) == set(FLOWS)
    assert set(FLOWS) < set(SWE_SCENARIOS)


NEW_KEYS = {"planet", "initial_parameters", "axis_angle_deg", "wind", "forcing",
            "hyperdiffusion_m4_s", "cfl_number"}


@pytest.mark.parametrize("explicit", [{}, {"scenario": "williamson5"}, {"topography": "mountain"}])
def test_runs_that_do_not_use_the_new_inputs_record_none(explicit):
    assert not NEW_KEYS & set(SWERunConfig.resolve(explicit).to_run_config_dict())


def test_a_flow_records_every_parameter_and_the_depth_it_implies():
    config = SWERunConfig.resolve({
        "scenario": "solid_body", "radius_m": RADIUS, "axis_angle_deg": 45.0,
        "initial_parameters": {"gh0": 3.0e4}, "cfl_number": 0.25}).to_run_config_dict()
    assert config["initial_parameters"].keys() == {"u0", "gh0"}
    assert config["initial_parameters"]["gh0"] == 3.0e4
    assert config["planet"]["derived"]["dynamical_radius_m"] == RADIUS
    assert "radius_earth_units" not in config
    assert config["axis_angle_deg"] == 45.0 and config["cfl_number"] == 0.25
    assert config["mean_depth_m"] < 3.0e4 / GRAVITY


@pytest.mark.parametrize("explicit,message", [
    ({"scenario": "solid_body", "mean_depth_m": 3000.0}, "mean depth follows"),
    ({"scenario": "solid_body", "topography": "mountain"}, "flat bottom"),
    ({"scenario": "rest", "initial_parameters": {"u0": 1.0}}, "takes no --initial"),
    ({"scenario": "solid_body", "forcing": "translating_low"}, "maintains the scenario"),
    ({"scenario": "translating_low", "axis_angle_deg": 1.0}, "coordinate axis only"),
    ({"scenario": "williamson5", "axis_angle_deg": 1.0}, "williamson5"),
    ({"scenario": "williamson2", "axis_angle_deg": 1.0}, "solid_body"),
    ({"radius_m": 1e6, "radius_earth_units": 1.0}, "not both"),
    ({"wind": "calm"}, "wind must be"),
    ({"hyperdiffusion_m4_s": -1.0}, "hyperdiffusion"),
])
def test_contradictory_inputs_are_refused(explicit, message):
    with pytest.raises(ValueError, match=message):
        SWERunConfig.resolve(explicit)


CASE_5 = {"scenario": "solid_body", "topography": "cone", "mountain_height_m": 2000.0,
          "mountain_lat_deg": 30.0, "mountain_lon_deg": -90.0, "mountain_width_deg": 20.0,
          "radius_m": RADIUS, "day_hours": 2 * math.pi / OMEGA / 3600.0,
          "initial_parameters": {"u0": 20.0, "gh0": 5960.0 * GRAVITY}}


def test_case_5_can_be_composed_from_explicit_inputs():
    composed = SWERunConfig.resolve(CASE_5).to_run_config_dict()
    named = SWERunConfig.resolve({"scenario": "williamson5"}).to_run_config_dict()
    for key in ("topography", "w5_cone_height_m", "w5_cone_radius_rad", "w5_cone_lat_deg",
                "w5_cone_lon_deg", "w5_projection", "day_hours", "gravity"):
        assert composed[key] == named[key], key
    assert composed["mean_depth_m"] == pytest.approx(named["mean_depth_m"], rel=1e-14)


@pytest.mark.parametrize("name,scenario", [
    ("williamson1", "cosine_bell"), ("williamson2-tilted", "solid_body"),
    ("williamson3", "compact_jet"), ("williamson4", "translating_low"),
    ("williamson6", "rossby_haurwitz")])
def test_the_documents_state_the_published_cases(name, scenario):
    from tropoi.run.experiment import resolve
    config = resolve(name)[1].config
    published = resolve_parameters(scenario, {}, _sphere())
    assert config.scenario == scenario
    assert dict(config.initial_parameters) == pytest.approx(published, rel=1e-15)
    assert config.radius_m == RADIUS and config.gravity == GRAVITY
    assert 2 * math.pi / (config.day_hours * 3600) == pytest.approx(OMEGA, rel=1e-15)


def test_the_cone_stays_clear_of_the_poles():
    with pytest.raises(ValueError, match="pole"):
        SWERunConfig.resolve({**CASE_5, "mountain_lat_deg": 75.0})


def _swe_parser_error(capsys, *flags):
    from tropoi.cli.main import main
    with pytest.raises(SystemExit) as stop:
        main(["run", "swe", *flags])
    assert stop.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize("flags,message", [
    (("--scenario", "solid_body", "--initial", "u0"), "NAME=NUMBER"),
    (("--scenario", "solid_body", "--initial", "u0=1", "--initial", "u0=2"), "twice"),
    (("--rotation-rate", "1e-4", "--day-hours", "24"), "not both"),
    (("--rotation-rate", "-1"), "rotation-rate"),
    (("--initial-state", "somewhere", "--wind", "prescribed"), "--wind"),
])
def test_command_line_errors(flags, message, capsys):
    assert message in _swe_parser_error(capsys, *flags)


# -- the solver (CUDA) -----------------------------------------------------------------------

def _has_cuda():
    try:
        import cupy as cp
        return cp.is_available()
    except Exception:
        return False


cuda = pytest.mark.skipif(not _has_cuda(), reason="CUDA/CuPy not available")


def _model(scenario, lmax, **explicit):
    from tropoi.spatial.initialization.swe import flow_state
    from tropoi.temporal.models import build_swe_model

    config = SWERunConfig.resolve({
        "scenario": scenario, "lmax": lmax, "radius_m": RADIUS,
        "day_hours": 2 * math.pi / OMEGA / 3600.0, **explicit}).to_run_config_dict()
    model = build_swe_model(config)
    state, error = flow_state(scenario, model, config["initial_parameters"])
    return model, state, error, config


@cuda
def test_the_tilted_coriolis_parameter():
    import cupy as cp

    model, *_ = _model("solid_body", 10, axis_angle_deg=60.0)
    lon = cp.asnumpy(model.grid.point_longitudes)
    lat = cp.asnumpy(model.grid.point_latitudes)
    expected = coriolis(lon, lat, _sphere(math.radians(60.0)))
    for found in (model.sh.inv_transform(model.f_lm).real, model.coriolis_on_state_grid()):
        np.testing.assert_allclose(cp.asnumpy(found), expected, atol=1e-17)


@cuda
@pytest.mark.parametrize("angle", [0.0, 60.0])
def test_the_balanced_jet_converges_to_a_steady_state(angle):
    import cupy as cp

    size = [float(cp.abs(m.tendency(s.coeffs)[1]).max()) for m, s, *_ in
            (_model("compact_jet", n, axis_angle_deg=angle) for n in (21, 42))]
    assert size[1] < size[0] / 10


@cuda
def test_prescribed_advection_is_rk4_of_a_pure_rotation():
    """alpha = 0: every retained coefficient turns at m u0 / a, whatever its degree,
    and one step multiplies it by RK4's amplification factor."""
    import cupy as cp
    from tropoi.temporal.integration import rk4_step_array

    model, state, _, config = _model("cosine_bell", 30, wind="prescribed")
    dt = 1800.0
    z = -1j * np.arange(31) * config["initial_parameters"]["u0"] / RADIUS * dt
    factor = 1 + z + z ** 2 / 2 + z ** 3 / 6 + z ** 4 / 24
    before = cp.asnumpy(state.coeffs)
    after = cp.asnumpy(rk4_step_array(model.tendency, state.coeffs, 0.0, dt))
    np.testing.assert_array_equal(after[:2], before[:2])
    np.testing.assert_allclose(after[2], before[2] * factor, atol=1e-13 * np.abs(before[2]).max())
    assert not before[2][product_truncation_cut(30) + 1:].any()


@cuda
def test_the_composed_case_5_is_the_named_one():
    import cupy as cp
    from tropoi.spatial.initialization.swe import flow_state, make_swe_ic
    from tropoi.temporal.models import build_swe_model

    config = SWERunConfig.resolve({**CASE_5, "lmax": 42}).to_run_config_dict()
    model = build_swe_model(config)
    state, _ = flow_state("solid_body", model, config["initial_parameters"])
    named = build_swe_model(SWERunConfig.resolve(
        {"scenario": "williamson5", "lmax": 42}).to_run_config_dict())
    expected = make_swe_ic("williamson5", named)
    assert bool((model.phi_s_anom_lm == named.phi_s_anom_lm).all())
    for a, b in zip(state.coeffs, expected.coeffs):
        assert float(cp.abs(a - b).max()) <= 1e-12 * float(cp.abs(expected.coeffs).max())


@cuda
def test_the_forcing_follows_the_low():
    """The forcing at a later time is the pattern re-evaluated there."""
    import cupy as cp

    model, _, _, config = _model("translating_low", 42, forcing="translating_low")
    p = config["initial_parameters"]
    t = 1.0e5
    moved = dict(p, lon_deg=p["lon_deg"] + math.degrees(p["u0"] * t / RADIUS))
    from tropoi.spatial.initialization.swe import translating_low_tendency
    expected = cp.asnumpy(translating_low_tendency(model, moved))
    found = cp.asnumpy(model.forcing(t))
    for a, b in zip(found, expected):
        np.testing.assert_allclose(a, b, atol=1e-6 * np.abs(b).max())


# Printed by NCAR's STSWM (Hack and Jakob 1992, single precision) for its 64 x 128 Gauss grid:
# largest wind (m/s), then smallest, largest, mean and variance of the height (m, m^2). Its case 3
# is tilted by pi/2 - 0.05 and its case 4 starts the low at longitude 0, the paper's at -7 pi/12.
NCAR = {
    "cosine_bell": (0.0, {}, (38.59923553, 0.0, 986.8870850, 8.224093437, 4706.853027)),
    "solid_body": (0.0, {}, (38.59923553, 1095.480347, 2996.985840, 2363.036133, 322669.5938)),
    "compact_jet": (math.pi / 2 - 0.05, {},
                    (38.61068726, 2097.862793, 2998.168701, 2791.804443, 110703.3281)),
    "translating_low": (0.0, {"lon_deg": 0.0},
                        (39.70940399, 10081.57910, 10644.68848, 10514.60547, 31612.80469)),
}


@pytest.mark.parametrize("name", NCAR)
def test_the_flows_have_the_statistics_of_ncars_own_code(name):
    """An implementation that shares nothing with this one, so a misread parameter shows."""
    alpha, parameters, expected = NCAR[name]
    x, w = np.polynomial.legendre.leggauss(64)
    lon, lat = np.meshgrid(2 * np.pi * np.arange(128) / 128, np.arcsin(x))
    weight = w[:, None] / 256
    s = _sphere(alpha)
    u, v, h = FLOWS[name].fields(lon, lat, 0.0, resolve_parameters(name, parameters, s), s)
    mean = (h * weight).sum()
    found = (np.hypot(u, v).max(), h.min(), h.max(), mean, ((h - mean) ** 2 * weight).sum())
    # Its sums over 8192 points in single precision (eps 1.2e-7) carry errors of about 1e-5.
    np.testing.assert_allclose(found, expected, rtol=5e-5, atol=1e-9)


def test_the_validator_reads_the_planet_of_the_named_case_5():
    """``williamson5`` implies the paper's sphere, which its record does not repeat; mass
    and energy then keep the change the run's own report gives over 15 days."""
    from tools.williamson.validate import Run, invariants

    run = Run(ROOT / "examples" / "W5.trop")
    assert run.sphere.radius == 6.37122e6
    assert run.sphere.omega == pytest.approx(7.292e-5, rel=1e-15)
    keep = [0, -1]
    run.times, run.zeta, run.delta, run.h = (x[keep] for x in (run.times, run.zeta, run.delta, run.h))
    mass, energy, _ = invariants(run)[-1]
    assert abs(mass) < 1e-14
    assert energy == pytest.approx(-7.92e-7, rel=0.01)
