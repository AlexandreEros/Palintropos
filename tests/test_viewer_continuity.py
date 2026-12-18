"""Continuity diagnostics from archived coefficients through the Explorer."""
from dataclasses import replace
import math

import numpy as np
import pytest

from test_atmosphere_view import SIGMA, write_pe_capsule
from test_viewer_four_coordinates import axis, evaluate, fixed
from tropoi.representation.archive.pe_context import PEColumnContext
from tropoi.representation.diagnostics.held_suarez_sections import state_grid
from tropoi.representation.diagnostics.pe_continuity import (
    STAGGERING, continuity_surface, reconstruct_continuity)
from tropoi.representation.visual.viewer_server import ViewerSession, provider_for


def test_manufactured_nonuniform_column():
    # ln(pₛ) = ln(p₀) + b sin φ, δ_k = a_k sin φ. The degree-one
    # divergent wind is v_k = −R a_k cos φ / 2, so the nonlinear
    # continuity integrand is a_k [sin φ − b cos²φ / 2].
    context = PEColumnContext("manufactured", "test", 3, (0., .2, .7, 1.),
                              287., 1004., 6.4e6, 10., None, "flat")
    a = 1e-5 * np.array([4., -2., 1.])
    b, p0 = .2, 1e5
    frame = np.zeros((10, 4, 4), complex)
    frame[3:6, 1, 0] = a * math.sqrt(4 * math.pi / 3)
    frame[6:9, 0, 0] = 250 * math.sqrt(4 * math.pi)
    frame[-1, 0, 0] = math.log(p0) * math.sqrt(4 * math.pi)
    frame[-1, 1, 0] = b * math.sqrt(4 * math.pi / 3)
    lat, lon = [-60, -30, 0, 30, 60], [0, 95]
    sin_lat = np.broadcast_to(np.sin(np.radians(lat))[:, None], (len(lat), len(lon)))
    p = p0 * np.exp(b * sin_lat)
    shape = sin_lat - b / 2 * (1 - sin_lat ** 2)
    sigma = np.asarray(context.sigma_interfaces)[:, None, None]
    ds = np.diff(sigma, axis=0)
    # These cumulative coefficients are integrated analytically across the
    # three prescribed layers, including the two boundary faces.
    integral = 1e-5 * np.array([0., .8, -.2, .1])[:, None, None] * shape
    expected = {
        "sigma_dot": sigma * integral[-1] - integral,
        "surface_pressure_tendency": -p * integral[-1],
        "mass_flux_divergence": p / context.gravity * a[:, None, None] * shape,
        "cumulative_mass_flux_divergence": p / context.gravity * integral,
    }
    actual = {}
    for name in STAGGERING:
        actual[name], ps = reconstruct_continuity(frame, context, lat, lon, name)
        np.testing.assert_allclose(ps, p, rtol=5e-15)
        np.testing.assert_allclose(actual[name], expected[name], rtol=3e-14, atol=1e-20)
    sigma_dot = actual["sigma_dot"]
    tendency = actual["surface_pressure_tendency"]
    mass = actual["mass_flux_divergence"]
    cumulative = actual["cumulative_mass_flux_divergence"]
    np.testing.assert_array_equal(sigma_dot[[0, -1]], 0)
    np.testing.assert_array_equal(cumulative[0], 0)
    np.testing.assert_allclose(cumulative[-1], -tendency / context.gravity)
    np.testing.assert_allclose(np.diff(cumulative, axis=0), ds * mass)
    np.testing.assert_allclose(ds * (tendency / context.gravity + mass) +
                               ps / context.gravity * np.diff(sigma_dot, axis=0), 0, atol=4e-17)
    assert sigma_dot[1, -1, 0] < 0 < sigma_dot[2, -1, 0]
    assert mass[0, -1, 0] > 0 > tendency[-1, 0]

    # Each fixed interface agrees with its native index, including σ = 0
    # and the terrain. The height for each finite face is isothermal here.
    for k, s in enumerate(context.sigma_interfaces):
        field = "cumulative_mass_flux_divergence"
        fixed_sigma, mask, _ = continuity_surface(frame, context, lat, lon, field, "sigma", s)
        np.testing.assert_array_equal(fixed_sigma, cumulative[k])
        np.testing.assert_array_equal(mask, 0)
        if k:
            height = -context.r_dry * 250 * math.log(s) / context.gravity
            fixed_height, mask, _ = continuity_surface(
                frame, context, lat, lon, field, "height_above_surface", height)
            np.testing.assert_allclose(fixed_height, cumulative[k], atol=3e-16)
            np.testing.assert_array_equal(mask, 0)
    _, mask, _ = continuity_surface(frame, context, lat, lon, "sigma_dot", "pressure", 1.01 * p0)
    np.testing.assert_array_equal(mask[:, 0], [1, 1, 1, 0, 0])
    _, mask, _ = continuity_surface(frame, context, lat, lon, "sigma_dot", "height_above_surface", -1)
    np.testing.assert_array_equal(mask, 1)
    frame[:6] = 0
    for name in STAGGERING:
        values, _ = reconstruct_continuity(frame, context, lat, lon, name)
        np.testing.assert_array_equal(values, 0)


def test_agrees_with_pe_solver_product_and_state_grids():
    from test_pe_tendency import _band_limited_state, _has_cuda, _make_model, _make_planet

    if not _has_cuda():
        pytest.skip("CUDA required for direct solver comparison")
    model = _make_model(_make_planet(), nlev=4)
    state = _band_limited_state(model, seed=23)
    frame = state.coeffs.get()
    context = PEColumnContext("solver check", "test", model.l_max, model.sigma.interfaces,
                              model.r_dry, model.cp_dry, model.R, 9.81, None, "flat")
    lat, lon, _ = state_grid(model.grid.nlat, model.grid.nlon)
    product = model._tendency_product_fields(state.coeffs)
    diagnostic = model.continuity_diagnostics(state)
    assert (model._ps.geometry.nlat, model._ps.geometry.nlon) == (lat.size, lon.size)
    p_native = np.exp(product["lnps"].get().reshape(lat.size, lon.size))
    tested = {}
    for field in STAGGERING:
        tested[field], ps = reconstruct_continuity(frame, context, lat, lon, field)
        np.testing.assert_allclose(ps, p_native, rtol=2e-13)
    for source in (product, diagnostic):
        np.testing.assert_allclose(tested["sigma_dot"], source["sigma_dot"].get().reshape(tested["sigma_dot"].shape),
                                   rtol=1e-11, atol=1e-18)
        np.testing.assert_allclose(tested["surface_pressure_tendency"],
                                   p_native * source["dlnps_dt"].get().reshape(p_native.shape),
                                   rtol=1e-11, atol=1e-13)
        g = source["g_full"].get().reshape(tested["mass_flux_divergence"].shape)
        np.testing.assert_allclose(tested["mass_flux_divergence"], p_native / context.gravity * g,
                                   rtol=1e-11, atol=1e-14)
        np.testing.assert_allclose(np.diff(tested["cumulative_mass_flux_divergence"], axis=0),
                                   np.diff(model.sigma.interfaces)[:, None, None] * p_native / context.gravity * g,
                                   rtol=1e-11, atol=1e-14)


@pytest.fixture
def capsule(tmp_path):
    return write_pe_capsule(tmp_path / "pe", times=[0., 3600., 18000.])[0]


def test_explorer_coordinates_and_reduction_order(capsule):
    session = ViewerSession([capsule])
    provider = provider_for(session.roots[0], session.manifests[0])
    t = dict(role="fixed", index=1)
    base = dict(quantity="sigma_dot", longitude=fixed(42), latitude=fixed(27), time=t,
                options=dict(snap=False))
    sigma = evaluate(session, **base, vertical=dict(role="y", representation="sigma"))
    assert sigma["y"]["values"] == list(SIGMA)
    assert sigma["y"]["downward"] and sigma["y"]["scale"] == "linear"
    assert sigma["values"][0] == sigma["values"][-1] == 0
    pressure = evaluate(session, **base, vertical=dict(role="y", representation="pressure"))
    assert pressure["y"]["values"][0] == 0 and pressure["y"]["scale"] == "linear"
    np.testing.assert_array_equal(pressure["values"], sigma["values"])
    height = evaluate(session, **base, vertical=dict(role="y", representation="height_above_surface"))
    assert height["y"]["values"][-1] == 0
    np.testing.assert_array_equal(height["values"], sigma["values"][1:])
    top = provider.slice(1, "sigma_dot", "sigma", 0)
    np.testing.assert_array_equal(top["values"], 0)
    np.testing.assert_array_equal(top["mask"], 0)
    zero_pressure = provider.slice(1, "sigma_dot", "pressure", 0)
    np.testing.assert_array_equal(zero_pressure["values"], top["values"])
    np.testing.assert_array_equal(zero_pressure["height"], top["height"])
    ground = provider.slice(1, "sigma_dot", "height_above_surface", 0)
    np.testing.assert_array_equal(ground["values"], 0)
    np.testing.assert_allclose(ground["height"], ground["terrain"], atol=1e-12)

    div = dict(quantity="mass_flux_divergence", latitude=axis("x"), longitude=dict(role="reduce"),
               vertical=dict(role="y", representation="sigma"))
    fields = [np.array(evaluate(session, **div, time=dict(role="fixed", index=i))["values"]) for i in range(3)]
    averaged = evaluate(session, **div, time=dict(role="reduce", first=0, last=2))
    from tropoi.representation.visual.selection import time_weights
    weights = time_weights([0., 3600., 18000.])
    np.testing.assert_allclose(averaged["values"], np.average(fields, weights=weights, axis=0))
    assert averaged["y"]["values"] == list(provider._context.full_levels)
    frames = [provider._read("state", i) for i in range(3)]
    lat, lon, _ = state_grid(provider.geometry["nlat"], provider.geometry["nlon"])
    pre_mean, _ = reconstruct_continuity(np.average(frames, weights=weights, axis=0),
                                         provider._context, lat, lon, "mass_flux_divergence")
    assert np.max(np.abs(np.asarray(averaged["values"]) - pre_mean.mean(axis=-1)[:, ::-1])) > 1e-4
    extrema = evaluate(session, **dict(base, time=dict(role="x", first=0, last=2)),
                       vertical=dict(role="reduce", op="max"))
    assert len(extrema["values"]) == 3
    assert extrema["values"][1] == max(sigma["values"])

    tendency = evaluate(session, quantity="surface_pressure_tendency", longitude=axis("x"),
                        latitude=axis("y"), vertical=dict(role="none"), time=t)
    assert tendency["presentation"]["units"] == "Pa s⁻¹"
    assert tendency["coordinates"]["vertical"]["role"] == "none"
    us = provider._read("state", 1)
    masked, mask, _ = continuity_surface(us, provider._context, provider.lat, provider.lon,
                                         "mass_flux_divergence", "sigma", .99)
    assert np.all(mask == 3) and np.isfinite(masked).all()


def test_gravity_free_runs_keep_sigma_velocity_and_pressure_tendency(tmp_path):
    root, frames, _ = write_pe_capsule(tmp_path / "flat", terrain=False)
    session = ViewerSession([root])
    fields = session.manifests[0]["explorer"]["quantities"]
    assert {"sigma_dot", "surface_pressure_tendency"} <= fields.keys()
    assert "mass_flux_divergence" not in fields and "cumulative_mass_flux_divergence" not in fields
    p = provider_for(session.roots[0], session.manifests[0])
    assert p._context.gravity is None
    values, _ = reconstruct_continuity(frames[0], p._context, [40], [0], "sigma_dot")
    with_gravity, _ = reconstruct_continuity(frames[0], replace(p._context, gravity=9.81), [40], [0], "sigma_dot")
    np.testing.assert_array_equal(values, with_gravity)


@pytest.mark.parametrize("field", ["sigma_dot", "cumulative_mass_flux_divergence"])
def test_interface_map_uses_interface_geometry(capsule, field):
    session = ViewerSession([capsule])
    provider = provider_for(session.roots[0], session.manifests[0])
    for level in (0, 1, len(SIGMA) - 1):
        result = evaluate(session, quantity=field, longitude=axis("x"), latitude=axis("y"),
                          vertical=dict(role="fixed", representation="native", value=level),
                          time=dict(role="fixed", index=1))
        globe = provider.slice(1, field, "native", level)
        columns = np.searchsorted(provider.lon, np.asarray(result["x"]["values"]) % 360)
        np.testing.assert_allclose(result["companions"]["interface_height"]["values"],
                                   globe["height"][:, columns], atol=1e-8)
