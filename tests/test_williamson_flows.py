"""The analytic flows of the Williamson suite, and the inputs that select them.

The flows are checked against the shallow-water equations themselves: every
derivative is an eighth-order finite difference of the analytic fields, so a
wrong sign, a wrong rotation or a dropped forcing term shows up at O(1).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tropoi.spatial.williamson_flows import (FLOWS, Sphere, coriolis, mean_height,
                                             resolve_parameters, translating_low_forcing)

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
