"""Surfaces of constant pressure: what the engine reads for them (host side, no CuPy).

The rules are those of ``diagnostics.pe_surfaces``, the CPU reference: a level stands at the pressure
its hydrostatic scheme implies (``SigmaGrid.hydrostatic_full_levels``), values are linear in ln sigma
between two levels, and nothing is extrapolated. A sample without a value says why: below the ground,
above the highest full level, or between the ground and the lowest one.

At a pressure p the level pair is that of sigma = p / p_s, so it varies with p_s over the map. The
engine synthesises only the levels that p_s can reach. :func:`log_ps_bounds` bounds ln p_s everywhere
from samples on a grid: ln p_s is a sum of spherical harmonics of degree at most L, along a great circle
a trigonometric polynomial of degree at most L, so by Bernstein's inequality |f''| <= L^2 max|f|. Its
largest value A lies within a distance d of a sample, where f is at least A (1 - (L d)^2 / 2).
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from tropoi.spatial.sigma_coordinate import SigmaGrid

#: why a sample has no value (the codes of diagnostics.pe_surfaces)
BELOW_GROUND, ABOVE_TOP, BELOW_BOTTOM = 1, 2, 3
#: such a sample is a NaN that carries its code; one with OUTSIDE would be an error of the level window
NAN, OUTSIDE = 0x7FC00000, 4
#: quantities with a value on a surface of constant pressure, and the parts interpolated for each
PARTS = dict(temperature=("temperature",), geopotential=("geopotential",), density=("temperature",),
             u=("u",), v=("v",), wind_speed=("u", "v"), kinetic_energy=("u", "v"),
             u_div=("u_div",), v_div=("v_div",))
WHY_NOT = dict(zeta="vorticity is a derivative along σ surfaces: it stays on them",
               delta="divergence is a derivative along σ surfaces: it stays on them",
               pressure="pressure is constant on a pressure surface")


def on_pressure(sel) -> bool:
    """The vertical of a selection is pressure: ``pressure=p`` (Pa) where it is fixed, ``along="pressure"``
    where it is an axis, whose pressures come with the points of the other axes."""
    v = sel.get("vertical") or {}
    return "pressure" in v or v.get("along") == "pressure"


def round_pressures(low, high) -> np.ndarray:
    """``low``, the round pressures between, ``high``: what a step along the track goes to."""
    decades = 10.0 ** np.arange(math.floor(math.log10(low)), math.ceil(math.log10(high)))
    at = np.outer(decades, (1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9)).ravel()
    return np.concatenate([[low], at[(at > low * (1 + 1e-9)) & (at < high * (1 - 1e-9))], [high]])


def typical_ps(low, high) -> tuple:
    """The least, greatest and typical surface pressure (Pa) of a run from the extremes of ln p_s in each
    of its saved states; the typical one is that of their middle."""
    return tuple(float(v) for v in np.exp([np.min(low), np.max(high), np.mean([low, high])]))


def steady(p, typical) -> float:
    """A pressure that stays the same while ``p`` moves a little: a multiple of a tenth in ln p, on the side
    where the levels are."""
    k = math.log(p) / 0.1
    return math.exp(0.1 * (math.floor(k) if p > typical / 2 else math.ceil(k)))


def view(info, ps):
    """``info`` with pressure as its vertical coordinate. ``ps``: the least, greatest and typical surface
    pressure of the run (Pa). It runs over the pressures the run has a value at, somewhere and sometime."""
    x = positions(info)
    levels = round_pressures(math.exp(x[0]) * ps[0], math.exp(x[-1]) * ps[1])
    return replace(info, full_levels=levels, interfaces=None, vertical="pressure")


def refusal(info, qid) -> str:
    """Why quantity ``qid`` of this run has no surfaces of constant pressure; empty when it has."""
    if qid in WHY_NOT:
        return WHY_NOT[qid]
    if qid not in PARTS or info.solver != "pe":
        return "not a quantity of the atmosphere's levels"
    if "ln_ps" not in info.fields:
        return "this archive does not store ln pₛ"
    faces = info.interfaces
    if info.nlev < 2 or faces is None or faces.size != info.nlev + 1 or faces[0] != 0 or faces[-1] != 1:
        return "pressure surfaces need at least two layers and σ interfaces from 0 to 1"
    return ""


def positions(info) -> np.ndarray:
    """ln sigma of the full levels, at the pressures the hydrostatic scheme implies."""
    return np.log(SigmaGrid(tuple(float(s) for s in info.interfaces)).hydrostatic_full_levels)


def sampling(l_max: int):
    """(latitudes, longitudes, d) in degrees and radians: a grid no point of the sphere is farther
    than ``d`` from, with l_max d <= 1/2."""
    n = max(4, math.ceil(math.pi * l_max * math.sqrt(2.0)))        # steps from pole to pole
    lat, lon = np.linspace(-90.0, 90.0, n + 1), np.arange(2 * n) * 180.0 / n - 180.0
    return lat, lon, math.pi / n / math.sqrt(2.0)


def log_ps_bounds(low, high, l_max: int, d: float):
    """Bounds of ln p_s on the whole sphere from its extremes on the grid of :func:`sampling`."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    mid, half = (low + high) / 2, (high - low) / 2 / (1.0 - (l_max * d) ** 2 / 2)
    slack = 4 * np.finfo(np.float32).eps * np.maximum(np.abs(low), np.abs(high))       # the engine's float32
    return mid - half - slack, mid + half + slack


def window(x, log_p, low: float, high: float):
    """(first, count) of the levels that ``log_p`` (Pa) can fall between where ln p_s lies in
    [low, high]; ``x`` are the positions. At least two levels, so that there is a pair."""
    top, bottom = float(np.min(log_p)) - high, float(np.max(log_p)) - low      # ln sigma, least and greatest
    K = x.size
    a = int(np.clip(np.searchsorted(x, top, side="right") - 1, 0, K - 2))
    b = int(np.clip(np.searchsorted(x, bottom, side="left"), a + 1, K - 1))
    return a, b - a + 1


__all__ = ["BELOW_GROUND", "ABOVE_TOP", "BELOW_BOTTOM", "NAN", "OUTSIDE", "PARTS", "on_pressure", "round_pressures", "typical_ps", "steady", "view",
           "refusal", "positions", "sampling", "log_ps_bounds", "window"]
