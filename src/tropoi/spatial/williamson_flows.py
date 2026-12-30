"""Analytic flows of the Williamson et al. (1992) shallow-water suite (NumPy).

Each flow is a family of (wind, height) fields on the sphere with named
parameters; the paper's values are the defaults. The run configuration, the
initial states and the validation tool all evaluate these same functions, and
nothing here knows about a grid, a transform or the solver.

``u``, ``v`` are the eastward/northward wind (m/s) and ``h`` the height of the
free surface (m) at longitude ``lon`` and latitude ``lat`` (rad) and time ``t``
(s). Equation numbers refer to the paper (J. Comput. Phys. 102, 211-224;
report ORNL/TM-11595).

Every flow is written about its own axis. The axis is tilted by ``alpha`` from
the pole of the coordinates towards longitude 180, as in eqs. 75-76 and
106-113, and the planet rotates about the same axis:
``f = 2 Omega (sin(lat) cos(alpha) - cos(lon) cos(lat) sin(alpha))``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np

__all__ = ["FLOWS", "Flow", "Sphere", "resolve_parameters", "mean_height", "coriolis",
           "translating_low_forcing"]

TWELVE_DAYS_S = 12.0 * 86400.0
_QUADRATURE = 240      # Gauss-Legendre nodes of the one-dimensional balance integrals


@dataclass(frozen=True)
class Sphere:
    """The planet as the flows need it; ``alpha`` (rad) tilts the axis."""

    radius: float
    omega: float
    gravity: float
    alpha: float = 0.0


@dataclass(frozen=True)
class Flow:
    """``parameters`` maps a name to ``(unit, default, meaning)``; a default may be a
    function of the sphere. ``solution`` says what ``fields`` is for ``t > 0``."""

    description: str
    parameters: Mapping[str, tuple]
    fields: Callable
    solution: str
    tilts: bool = True


# -- the tilted axis ---------------------------------------------------------------------

def _to_axis(lon, lat, alpha):
    """Longitude and latitude about the flow's axis (eqs. 108-111)."""
    x, y, z = np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)
    ca, sa = math.cos(alpha), math.sin(alpha)
    xp, zp = ca * x + sa * z, ca * z - sa * x
    return np.arctan2(y, xp), np.arctan2(zp, np.hypot(xp, y))


def _from_axis(lon, lat, lonp, latp, up, vp, alpha):
    """East and north components at (lon, lat) of a wind given about the axis."""
    if alpha == 0.0:
        return up, vp
    xp = -up * np.sin(lonp) - vp * np.sin(latp) * np.cos(lonp)
    y = up * np.cos(lonp) - vp * np.sin(latp) * np.sin(lonp)
    zp = vp * np.cos(latp)
    ca, sa = math.cos(alpha), math.sin(alpha)
    x, z = ca * xp - sa * zp, sa * xp + ca * zp
    return (-x * np.sin(lon) + y * np.cos(lon),
            -(x * np.cos(lon) + y * np.sin(lon)) * np.sin(lat) + z * np.cos(lat))


def coriolis(lon, lat, sphere: Sphere):
    """``f`` for rotation about the tilted axis (eqs. 96, 113)."""
    return 2.0 * sphere.omega * (np.sin(lat) * math.cos(sphere.alpha)
                                 - np.cos(lon) * np.cos(lat) * math.sin(sphere.alpha))


def _balance_integral(latp, wind, sphere, lower):
    """``a * integral(lower..latp) of (2 Omega sin + wind tan / a) wind`` (eqs. 115, 127)."""
    values, inverse = np.unique(np.asarray(latp, dtype=float), return_inverse=True)
    x, w = np.polynomial.legendre.leggauss(_QUADRATURE)
    half = 0.5 * np.maximum(values - lower, 0.0)[:, None]
    s = lower + half * (x[None, :] + 1.0)
    u = wind(s)
    integral = np.sum(half * w * (2.0 * sphere.omega * np.sin(s) * sphere.radius
                                  + u * np.tan(s)) * u, axis=1)
    return integral[inverse].reshape(np.shape(latp))


# -- the flows ---------------------------------------------------------------------------

def _twelve_day_wind(sphere):
    return 2.0 * math.pi * sphere.radius / TWELVE_DAYS_S


def _solid_body(lon, lat, t, p, s):
    lonp, latp = _to_axis(lon, lat, s.alpha)
    u, v = _from_axis(lon, lat, lonp, latp, p["u0"] * np.cos(latp), np.zeros_like(latp), s.alpha)
    amplitude = s.radius * s.omega * p["u0"] + 0.5 * p["u0"] ** 2
    return u, v, (p["gh0"] - amplitude * np.sin(latp) ** 2) / s.gravity


def _cosine_bell(lon, lat, t, p, s):
    lonp, latp = _to_axis(lon, lat, s.alpha)
    u, v = _from_axis(lon, lat, lonp, latp, p["u0"] * np.cos(latp), np.zeros_like(latp), s.alpha)
    lonc, latc = _to_axis(math.radians(p["lon_deg"]), math.radians(p["lat_deg"]), s.alpha)
    lonc = lonc + p["u0"] * t / s.radius
    # The haversine keeps full precision at the centre, where arccos (eq. 80) does not.
    q = np.sin(0.5 * (latp - latc)) ** 2 + np.cos(latp) * np.cos(latc) * np.sin(0.5 * (lonp - lonc)) ** 2
    r = 2.0 * np.arcsin(np.minimum(np.sqrt(q), 1.0))
    width = p["radius_rad"]
    return u, v, np.where(r < width, 0.5 * p["h0"] * (1.0 + np.cos(np.pi * r / width)), 0.0)


def _compact_wind(latp, p):
    south, north, xe = math.radians(p["lat_south_deg"]), math.radians(p["lat_north_deg"]), p["xe"]
    x = xe * (np.asarray(latp) - south) / (north - south)
    inside = (x > 0.0) & (x < xe)
    y = np.where(inside, x, 0.5 * xe)
    return np.where(inside, p["u0"] * np.exp(4.0 / xe - 1.0 / y - 1.0 / (xe - y)), 0.0)


def _compact_jet(lon, lat, t, p, s):
    lonp, latp = _to_axis(lon, lat, s.alpha)
    u, v = _from_axis(lon, lat, lonp, latp, _compact_wind(latp, p), np.zeros_like(latp), s.alpha)
    south, north = math.radians(p["lat_south_deg"]), math.radians(p["lat_north_deg"])
    fall = _balance_integral(np.minimum(latp, north), lambda x: _compact_wind(x, p), s, south)
    return u, v, (p["gh0"] - fall) / s.gravity


def _jet(lat, p):
    return p["u0"] * np.sin(2.0 * lat) ** 14


def _low(lon, lat, t, p, s):
    """The low's streamfunction (eqs. 128-129) and its derivatives in lon and lat."""
    lat0 = math.radians(p["lat_deg"])
    f0 = 2.0 * s.omega * math.sin(0.25 * math.pi)
    d = lon - p["u0"] * t / s.radius - math.radians(p["lon_deg"])
    sl, cl, s0, c0 = np.sin(lat), np.cos(lat), math.sin(lat0), math.cos(lat0)
    c = s0 * sl + c0 * cl * np.cos(d)
    q = np.maximum(1.0 + c, 1e-300)
    sigma = p["sigma"]
    psi = p["depth"] * p["gh0"] / f0 * np.exp(-sigma * np.maximum(2.0 - q, 0.0) / q)
    g1 = psi * 2.0 * sigma / q ** 2
    g2 = np.where(psi != 0.0, g1 * (2.0 * sigma / q ** 2 - 2.0 / q), 0.0)
    c_x, c_y = -c0 * cl * np.sin(d), s0 * cl - c0 * sl * np.cos(d)
    c_xx, c_xy, c_yy = -c0 * cl * np.cos(d), c0 * sl * np.sin(d), -c
    return (psi, g1 * c_x, g1 * c_y, g2 * c_x ** 2 + g1 * c_xx,
            g2 * c_x * c_y + g1 * c_xy, g2 * c_y ** 2 + g1 * c_yy)


def _translating_low(lon, lat, t, p, s):
    psi, psi_x, psi_y, *_ = _low(lon, lat, t, p, s)
    f = 2.0 * s.omega * np.sin(lat)
    mean = p["gh0"] - _balance_integral(lat, lambda x: _jet(x, p), s, -0.5 * math.pi)
    return (_jet(lat, p) - psi_y / s.radius, psi_x / (s.radius * np.cos(lat)),
            (mean + f * psi) / s.gravity)


def translating_low_forcing(lon, lat, t, p, s):
    """``(F_u, F_v, g F_h)`` of eqs. 120-122: what must be added to the shallow-water
    equations for the translating low to solve them exactly.

    With ``g h = g hbar(lat) + f psi`` and the wind ``(ubar - psi_lat/a, psi_lon/(a cos))``
    the zonal pressure gradient cancels ``f v``, the divergence is zero, and the
    pattern moves east unchanged, so ``d/dt = -(u0/a) d/dlon``.
    """
    a, sl, cl = s.radius, np.sin(lat), np.cos(lat)
    psi, psi_x, psi_y, psi_xx, psi_xy, psi_yy = _low(lon, lat, t, p, s)
    f, f_y = 2.0 * s.omega * sl, 2.0 * s.omega * cl
    ubar = _jet(lat, p)
    ubar_y = p["u0"] * 28.0 * np.sin(2.0 * lat) ** 13 * np.cos(2.0 * lat)
    u, v = ubar - psi_y / a, psi_x / (a * cl)
    u_x, u_y = -psi_xy / a, ubar_y - psi_yy / a
    v_x, v_y = psi_xx / (a * cl), (psi_xy + psi_x * sl / cl) / (a * cl)
    phi_x = f * psi_x
    phi_y = -(a * f + ubar * sl / cl) * ubar + f_y * psi + f * psi_y
    along = u / (a * cl) - p["u0"] / a            # advection in lon, in the moving frame
    return (along * u_x + v / a * u_y - u * v * sl / (a * cl),
            along * v_x + v / a * v_y + u ** 2 * sl / (a * cl) + phi_y / a + f * u,
            along * phi_x + v / a * phi_y)


def _rossby_haurwitz(lon, lat, t, p, s):
    lonp, latp = _to_axis(lon, lat, s.alpha)
    a, w, k, r = s.radius, p["omega"], p["K"], int(p["R"])
    c, sn = np.cos(latp), np.sin(latp)
    up = a * w * c + a * k * c ** (r - 1) * (r * sn ** 2 - c ** 2) * np.cos(r * lonp)
    vp = -a * k * r * c ** (r - 1) * sn * np.sin(r * lonp)
    u, v = _from_axis(lon, lat, lonp, latp, up, vp, s.alpha)
    big_a = (0.5 * w * (2.0 * s.omega + w) * c ** 2
             + 0.25 * k ** 2 * ((r + 1) * c ** (2 * r + 2) + (2 * r * r - r - 2) * c ** (2 * r)
                                - 2 * r * r * c ** (2 * r - 2)))
    big_b = (2.0 * (s.omega + w) * k / ((r + 1) * (r + 2)) * c ** r
             * ((r * r + 2 * r + 2) - (r + 1) ** 2 * c ** 2))
    big_c = 0.25 * k ** 2 * c ** (2 * r) * ((r + 1) * c ** 2 - (r + 2))
    h = p["h0"] + a * a / s.gravity * (big_a + big_b * np.cos(r * lonp) + big_c * np.cos(2 * r * lonp))
    return u, v, h


_U0 = ("m/s", _twelve_day_wind, "wind on the axis' equator (default: once round in 12 days)")

FLOWS: dict[str, Flow] = {
    "cosine_bell": Flow(
        "Cosine bell carried by solid-body rotation: Williamson case 1 with --wind prescribed.",
        {"u0": _U0, "h0": ("m", 1000.0, "height of the bell"),
         "radius_rad": ("rad", 1.0 / 3.0, "angular radius of the bell"),
         "lon_deg": ("deg", -90.0, "longitude of its centre"),
         "lat_deg": ("deg", 0.0, "latitude of its centre")},
        _cosine_bell, "exact when the wind is prescribed"),
    "solid_body": Flow(
        "Zonal flow in nonlinear geostrophic balance: Williamson case 2 on a flat bottom.",
        {"u0": _U0, "gh0": ("m2/s2", 2.94e4, "free-surface geopotential on the axis' equator")},
        _solid_body, "exact and steady on a flat bottom"),
    "compact_jet": Flow(
        "Balanced zonal jet that is exactly zero outside a latitude band: Williamson case 3.",
        {"u0": _U0, "gh0": ("m2/s2", 2.94e4, "geopotential south of the jet"),
         "lat_south_deg": ("deg", -30.0, "southern edge of the jet"),
         "lat_north_deg": ("deg", 90.0, "northern edge of the jet"),
         "xe": ("1", 0.3, "x_e of the bump function (eqs. 101-103)")},
        _compact_jet, "exact and steady on a flat bottom"),
    "translating_low": Flow(
        "Low carried along a mid-latitude jet: Williamson case 4 with --forcing translating_low.",
        {"u0": ("m/s", 20.0, "peak wind of the jet and speed of the low"),
         "gh0": ("m2/s2", 1.0e5, "background geopotential"),
         "depth": ("1", -0.03, "psi_0 f_0 / (g h_0) of the low, f_0 at 45 N"),
         "sigma": ("1", 12.74244 ** 2, "sharpness of the low (eq. 128)"),
         "lon_deg": ("deg", -105.0, "initial longitude of the low"),
         "lat_deg": ("deg", 45.0, "latitude of the low")},
        _translating_low, "exact with its forcing", tilts=False),
    "rossby_haurwitz": Flow(
        "Rossby-Haurwitz wave with a balanced height: Williamson case 6.",
        {"omega": ("1/s", 7.848e-6, "zonal rotation rate"),
         "K": ("1/s", 7.848e-6, "amplitude of the wave"),
         "R": ("1", 4.0, "zonal wavenumber (an integer)"),
         "h0": ("m", 8000.0, "height at the axis' poles")},
        _rossby_haurwitz, "initial state only: no analytic solution"),
}


def resolve_parameters(name: str, given: Mapping, sphere: Sphere) -> dict:
    """All parameters of a flow as floats: ``given`` over the paper's defaults."""
    flow = FLOWS[name]
    unknown = sorted(set(given) - set(flow.parameters))
    if unknown:
        raise ValueError(f"scenario {name!r} has no parameter {unknown}; it takes "
                         f"{sorted(flow.parameters)}")
    out = {}
    for key, (_, default, _) in flow.parameters.items():
        value = float(given[key]) if key in given else (default(sphere) if callable(default) else default)
        if not math.isfinite(value):
            raise ValueError(f"{name}: {key} must be finite, got {value}")
        out[key] = value
    if name == "cosine_bell" and not 0.0 < out["radius_rad"] <= math.pi:
        raise ValueError(f"{name}: radius_rad must be in (0, pi], got {out['radius_rad']}")
    if name == "compact_jet" and not (-90.0 <= out["lat_south_deg"] < out["lat_north_deg"] <= 90.0
                                      and out["xe"] > 0.0):
        raise ValueError(f"{name}: needs -90 <= lat_south_deg < lat_north_deg <= 90 and xe > 0")
    if name == "rossby_haurwitz" and not (out["R"] >= 1 and out["R"] == int(out["R"])):
        raise ValueError(f"{name}: R must be a positive integer, got {out['R']}")
    if name == "translating_low" and not out["sigma"] > 0.0:
        raise ValueError(f"{name}: sigma must be > 0, got {out['sigma']}")
    if sphere.alpha != 0.0 and not flow.tilts:
        raise ValueError(f"scenario {name!r} is defined about the coordinate axis only "
                         "(--axis-angle-deg 0)")
    return out


def mean_height(name: str, p: Mapping, sphere: Sphere) -> float:
    """Mean of ``h`` over the sphere (m); it does not depend on time or on the tilt."""
    if name == "cosine_bell":           # closed form; the bell's edge defeats quadrature
        width = p["radius_rad"]
        k2 = (math.pi / width) ** 2
        if abs(k2 - 1.0) < 1e-12:
            overlap = 0.0
        else:
            overlap = (1.0 + math.cos(width)) / (1.0 - k2)
        return 0.25 * p["h0"] * ((1.0 - math.cos(width)) + overlap)
    x, w = np.polynomial.legendre.leggauss(256)
    lon = 2.0 * np.pi * np.arange(256) / 256
    upright = Sphere(sphere.radius, sphere.omega, sphere.gravity)
    h = FLOWS[name].fields(lon[None, :] * np.ones((256, 1)),
                           np.arcsin(x)[:, None] * np.ones((1, 256)), 0.0, p, upright)[2]
    return float(0.5 * np.sum(w * h.mean(axis=1)))
