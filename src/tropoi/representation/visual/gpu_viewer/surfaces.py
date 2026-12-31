"""Surfaces of constant pressure or geopotential height: what the engine reads for them (host side, no CuPy).

The rules are those of ``diagnostics.pe_surfaces``, the CPU reference: a level stands at the pressure
its hydrostatic scheme implies (``SigmaGrid.hydrostatic_full_levels``), values are linear in ln sigma
between two levels, and nothing is extrapolated. A sample without a value says why: below the ground,
above the highest full level, or between the ground and the lowest one.

At a pressure p the level pair is that of sigma = p / p_s, so it varies with p_s over the map. The
engine synthesises only the levels that p_s can reach. :func:`field_bounds` bounds ln p_s everywhere
from samples on a grid: ln p_s is a sum of spherical harmonics of degree at most L, along a great circle
a trigonometric polynomial of degree at most L, so by Bernstein's inequality |f''| <= L^2 max|f|. Its
largest value A lies within a distance d of a sample, where f is at least A (1 - (L d)^2 / 2).

At a geopotential height Z the pair is the two levels whose hydrostatic geopotentials enclose g Z in the
column, and ln sigma is read between them. The geopotential of a level is a field of degree at most L too, so
the same bounds, of every level in every state, say which levels a height can fall between.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from tropoi.spatial.sigma_coordinate import SigmaGrid

from .catalog import ALONG_LEVELS, QUANTITIES, unavailable
from .overlays import nice_step

#: the vertical coordinates that are interpolated to, sample by sample
SURFACES = ("pressure", "height")

#: why a sample has no value (the codes of diagnostics.pe_surfaces)
BELOW_GROUND, ABOVE_TOP, BELOW_BOTTOM = 1, 2, 3
#: such a sample is a NaN that carries its code; one with OUTSIDE would be an error of the level window
NAN, OUTSIDE = 0x7FC00000, 4
#: quantities with a value on such a surface, and the parts interpolated for each
_PARTS = dict(temperature=("temperature",), geopotential=("geopotential",), density=("temperature",),
             u=("u",), v=("v",), wind_speed=("u", "v"), kinetic_energy=("u", "v"),
             u_div=("u_div",), v_div=("v_div",))
PARTS = dict(pressure=_PARTS, height={**{q: p for q, p in _PARTS.items() if q != "geopotential"}, "pressure": ()})
_ON_SIGMA = dict(zeta="vorticity is a derivative along σ surfaces: it stays on them",
                 delta="divergence is a derivative along σ surfaces: it stays on them",
                 **{q.id: ALONG_LEVELS for q in QUANTITIES.values() if q.eddy})
WHY_NOT = dict(pressure=dict(_ON_SIGMA, pressure="pressure is constant on a pressure surface"),
               height=dict(_ON_SIGMA, geopotential="geopotential is constant on a surface of geopotential height"))


def surface(sel) -> str:
    """The surfaces a selection is on, "pressure" or "height", or "" for native levels and σ. The vertical has
    ``pressure=p`` (Pa) or ``height=z`` (m) where it is fixed, and ``along="pressure"`` or ``along="height"``
    where it is an axis, whose values come with the points of the other axes."""
    v = sel.get("vertical") or {}
    return next((k for k in SURFACES if k in v or v.get("along") == k), "")


def round_pressures(low, high) -> np.ndarray:
    """``low``, the round pressures between, ``high``: what a step along the track goes to."""
    decades = 10.0 ** np.arange(math.floor(math.log10(low)), math.ceil(math.log10(high)))
    at = np.outer(decades, (1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9)).ravel()
    return np.concatenate([[low], at[(at > low * (1 + 1e-9)) & (at < high * (1 - 1e-9))], [high]])


def round_heights(low, high) -> np.ndarray:
    """``low``, the round heights between, ``high`` (m)."""
    step = nice_step((high - low) / 25)
    at = step * np.arange(math.floor(low / step), math.ceil(high / step) + 1)
    return np.concatenate([[low], at[(at > low + step / 1000) & (at < high - step / 1000)], [high]])


def typical_ps(low, high) -> tuple:
    """The least, greatest and typical surface pressure (Pa) of a run from the extremes of ln p_s in each
    of its saved states; the typical one is that of their middle."""
    return tuple(float(v) for v in np.exp([np.min(low), np.max(high), np.mean([low, high])]))


def typical_heights(low, high, gravity) -> tuple:
    """(least, greatest, (typical height of each level, top to bottom)) in m, from the extremes of the
    geopotential of each level in each saved state. The first two are the ends of the heights with a value."""
    return (float(np.min(low[:, -1]) / gravity), float(np.max(high[:, 0]) / gravity),
            tuple(float(v) for v in (np.asarray(low) + high).mean(axis=0) / 2 / gravity))


def steady(kind, v, typical) -> float:
    """A pressure or height that stays the same while ``v`` moves a little, on the side where the levels are:
    a multiple of a tenth in ln p, or of a sixtieth of the heights. ``typical``: typical_ps or typical_heights."""
    if kind == "height":
        step = (typical[1] - typical[0]) / 60
        k = (v - typical[0]) / step
        return typical[0] + step * (math.floor(k) if k > 30 else math.ceil(k))
    k = math.log(v) / 0.1
    return math.exp(0.1 * (math.floor(k) if v > typical[2] / 2 else math.ceil(k)))


def view(info, kind, typical):
    """``info`` with ``kind`` as its vertical coordinate, over the pressures (Pa) or heights (m) the run has a
    value at, somewhere and sometime. ``typical``: typical_ps or typical_heights of the run."""
    if kind == "height":
        levels = round_heights(*typical[:2])
    else:
        x = positions(info)
        levels = round_pressures(math.exp(x[0]) * typical[0], math.exp(x[-1]) * typical[1])
    return replace(info, full_levels=levels, interfaces=None, vertical=kind)


def convert(info, v, old, new, ps, heights) -> float:
    """The value of the vertical ``new`` at about the level ``v`` of ``old``, in the run's typical column."""
    x = positions(info)
    s = (float(np.interp(v, heights[2][::-1], x[::-1])) if old == "height"
         else math.log(max(v / (ps[2] if old == "pressure" else 1.0), 1e-300)))         # σ = 0: the topmost
    if new == "height":
        return float(np.interp(s, x, heights[2]))
    return math.exp(s) * (ps[2] if new == "pressure" else 1.0)


def refusal(info, qid, kind="pressure") -> str:
    """Why quantity ``qid`` of this run has no surfaces of constant ``kind``; empty when it has."""
    if qid in WHY_NOT[kind]:
        return WHY_NOT[kind][qid]
    if qid not in PARTS[kind] and not QUANTITIES[qid].formed or info.solver != "pe":
        return "not a quantity of the atmosphere's levels"
    if "ln_ps" not in info.fields:
        return "this archive does not store ln pₛ"
    faces = info.interfaces
    if info.nlev < 2 or faces is None or faces.size != info.nlev + 1 or faces[0] != 0 or faces[-1] != 1:
        return "such surfaces need at least two layers and σ interfaces from 0 to 1"
    if QUANTITIES[qid].formed and unavailable(info, qid):
        return unavailable(info, qid)
    return unavailable(info, "geopotential") if kind == "height" else ""


def positions(info) -> np.ndarray:
    """ln sigma of the full levels, at the pressures the hydrostatic scheme implies."""
    return np.log(SigmaGrid(tuple(float(s) for s in info.interfaces)).hydrostatic_full_levels)


def sampling(l_max: int):
    """(latitudes, longitudes, d) in degrees and radians: a grid no point of the sphere is farther
    than ``d`` from, with l_max d <= 1/2."""
    n = max(4, math.ceil(math.pi * l_max * math.sqrt(2.0)))        # steps from pole to pole
    lat, lon = np.linspace(-90.0, 90.0, n + 1), np.arange(2 * n) * 180.0 / n - 180.0
    return lat, lon, math.pi / n / math.sqrt(2.0)


def field_bounds(low, high, l_max: int, d: float):
    """Bounds of a field of degree at most l_max on the whole sphere from its extremes on the grid of
    :func:`sampling`."""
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


def height_window(phi, low, high):
    """(first, count) of the levels between which the geopotentials ``phi`` can lie, where that of level k is
    in [low[k], high[k]]. At least two levels."""
    K = low.size
    above, below = np.flatnonzero(low >= np.max(phi)), np.flatnonzero(high <= np.min(phi))
    a = int(min(above[-1], K - 2)) if above.size else 0
    b = int(max(below[0], a + 1)) if below.size else K - 1
    return a, b - a + 1


__all__ = ["BELOW_GROUND", "ABOVE_TOP", "BELOW_BOTTOM", "NAN", "OUTSIDE", "PARTS", "SURFACES", "surface", "round_pressures",
           "round_heights", "typical_ps", "typical_heights", "steady", "view", "convert", "refusal", "positions",
           "sampling", "field_bounds", "window", "height_window"]
