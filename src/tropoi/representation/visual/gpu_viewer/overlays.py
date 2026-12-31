"""The lines a plot can carry (host side, no CuPy).

Each quantity has lines of its own, with one switch:

* vorticity: contours of the streamfunction ψ (psi_lm = zeta_lm / lambda_l). They are the
  streamlines of the rotational wind r x grad ψ, which keeps larger ψ on its right.
* divergence: streamlines of the conservative wind grad χ (chi_lm = delta_lm / lambda_l).
* geopotential: contours labelled with the geopotential height Φ/g in km.
* ln pₛ and air pressure: isobars labelled in hPa or bar.
* wind speed and the components of the wind, σ̇, ω and w: streamlines of the wind in the plane of the plot, a map or a section.
* the streamfunctions ψ and Ψ: contours of themselves, with arrows.

Instead of its own, a plot can have those of another field over its colours (``CHOICES``), the wind over the temperature, say: the
streamlines of the whole wind in its plane, the contours of the streamfunction of its solenoidal part (planes.py), or those of the
meridional mass streamfunction, which is always that of the mean round the parallels, wherever the section lies.

lambda_l = -l (l + 1) / a^2 is the Laplacian's eigenvalue; the l = 0 term is zero.

Streamlines are those of the Ben 2 clip (ben2_wind_clip.py, PR #151): short midpoint traces both ways
from fixed positions, made again in every frame, so they deform with the wind and never reshuffle.
Their seeds are a golden-ratio lattice like the globe's (sphere_streamlines.fibonacci_seeds, PR #91),
uniform on the map: no two share a latitude, so a zonal flow does not stack them into rows. The
clip clamps cos(latitude) at 0.12; here the metric is exact, because the map reaches the poles.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import surfaces
from .catalog import QUANTITIES, directed, has_vertical, unavailable
from .figures import nice_step, pressure_unit, unit_text
from .helmholtz import CLOSED, OPEN

CONTOURS, STREAMLINES = "contours", "streamlines"


@dataclass(frozen=True)
class Lines:
    kind: str
    button: str
    draws: tuple                 # quantities evaluated: a scalar, or (eastward, northward)
    meaning: str = ""


LINES = {
    "zeta": Lines(CONTOURS, "Streamfunction contours", ("psi",), "the rotational wind follows them"),
    "delta": Lines(STREAMLINES, "Conservative wind", ("u_div", "v_div"),
                   "conservative wind ∇χ, the part of the wind that carries the divergence"),
    "geopotential": Lines(CONTOURS, "Height contours", ()),
    "free_surface_geopotential": Lines(CONTOURS, "Height contours", ()),
    "ln_ps": Lines(CONTOURS, "Isobars", ()),
    "pressure": Lines(CONTOURS, "Isobars", ()),
    "wind_speed": Lines(STREAMLINES, "Wind streamlines", ("u", "v"), "full horizontal wind"),
}
#: streamlines of the wind in the plane of the plot, whichever it is
FLOW = Lines(STREAMLINES, "Wind streamlines", (), "the wind in this plane")
LINES.update(dict.fromkeys(("u", "v", "sigma_dot", "omega", "vertical_velocity"), FLOW))
LINES.update(dict.fromkeys(("flux_streamfunction", "wind_streamfunction", "mass_streamfunction"), Lines(CONTOURS, "Contours, with arrows", (), "")))
#: what can be drawn over any plot in the place of its quantity's own lines
CHOICES = {
    "flow": FLOW,
    "mass": Lines(CONTOURS, "Solenoidal mass flux", ("flux_streamfunction",), "the solenoidal part of the mass flux in this plane follows them"),
    "wind": Lines(CONTOURS, "Solenoidal wind", ("wind_streamfunction",), "the solenoidal part of the wind in this plane follows them"),
    "overturning": Lines(CONTOURS, "Overturning Ψ", ("mass_streamfunction",), "of the mean round each parallel"),
}
#: quantities that are streamfunctions of the flow in a plane
PLANES = ("flux_streamfunction", "wind_streamfunction", "mass_streamfunction")
SPACE = ("longitude", "latitude", "vertical")
#: names of the two sides of each coordinate, in the order of ``sel["sides"]``
SIDES = dict(longitude=("west", "east"), latitude=("south", "north"), vertical=("top", "bottom"))

#: contours aimed at between the extremes over the saved states
TARGET = 14
#: streamlines: steps each way and their length in degrees of the map (the Ben 2 clip's)
STEPS, STEP_DEG = 23, 0.66
#: in the plane of a section: the length of a step in pixels, and the fraction of its root mean square below which a flow is calm
STEP_PX, CALM = 1.75, 0.03
SEEDS, GOLDEN = 450, (math.sqrt(5.0) - 1.0) / 2.0
#: below this fraction of the field's largest wind a streamline shortens, down to nothing in calm air
QUIET = 0.01


def seeds(count: int = SEEDS) -> np.ndarray:
    """(longitude, latitude) in degrees of the streamline seeds, uniform on the map."""
    i = np.arange(count) + 0.5
    return np.stack([(i * GOLDEN % 1.0) * 360.0 - 180.0, i / count * 176.0 - 88.0], -1).astype(np.float32)


def of(quantity, which="own") -> Lines | None:
    """The lines ``which`` (a key of CHOICES, or "own") over a plot of ``quantity``."""
    return CHOICES.get(which) or LINES.get(quantity)


def is_map(sel) -> bool:
    return not directed(sel) and {sel[c]["role"] for c in ("latitude", "longitude")} == {"x", "y"}


def in_space(sel) -> bool:
    """Both axes are coordinates in space."""
    return not directed(sel) and sum((sel.get(c) or dict(role="none"))["role"] in ("x", "y") for c in SPACE) == 2


def plane_refusal(info, sel) -> str:
    """Why ``sel`` has no plane with a streamfunction of its flow; empty when it has."""
    if directed(sel):
        return "it is drawn in a plane of longitude, latitude or σ, not of wavenumbers"
    if "frequency" in sel:
        return "it is of the flow at one time or its mean, not of its oscillations"
    if "anomaly" in sel:
        return "it belongs to the whole flow in the plane"
    if sel.get("weighting"):
        return "it is integrated over the third coordinate, with pₛ in it or without: it has no pₛ weights to add"
    if not in_space(sel):
        return "it belongs to a plane: give the two axes to two of longitude, latitude and the vertical"
    roles = {c: (sel.get(c) or dict(role="none"))["role"] for c in ("time", *SPACE)}
    if roles["vertical"] == "none":
        return "it is of the wind at a level, and this plot has none"
    for c in ("time", *SPACE):
        if roles[c] == "reduce" and sel[c].get("op", "mean") != "mean":
            return f"it is of a slice or a mean, not of a {sel[c]['op']} over {c if c != 'vertical' else 'σ'}"
    if roles["vertical"] not in ("x", "y") and surfaces.surface(sel):
        return "a surface of constant pressure or height can meet the ground: on σ the plane is whole"
    if roles["longitude"] == "reduce" and not info.quadrature:
        return "this archive's native grid has no parallels to take a mean round"
    return ""


def drawn(sel, qid) -> dict:
    """The selection of the quantity ``qid`` whose lines go over the plot of ``sel``."""
    out = {**{k: v for k, v in sel.items() if k not in ("anomaly", "weighting")}, "quantity": qid}
    if qid == "mass_streamfunction":
        out["longitude"] = dict(role="reduce", op="mean")
    return out


def refusal(quantity: str, sel, which="own", info=None) -> str:
    """Why the plot of ``sel`` cannot carry its quantity's lines, or those of ``which``; empty when it can. ``info``: the archive,
    whose fields the lines of others than maps need."""
    line = of(quantity, which)
    if line is None:
        return "this quantity has no lines of its own"
    if "anomaly" in sel and which == "own":
        return "these lines are of the whole field, not of its zonal anomaly"
    if "frequency" in sel:
        return "lines follow a field at one time, not its oscillations"
    if which != "own" and info is not None and QUANTITIES[quantity].grid is not None:
        return "this quantity is saved on a grid, at times and levels of its own"
    if quantity == "wind_speed" and not is_map(sel):
        line = FLOW
    if line is FLOW or which != "own":
        if why := _no_plane(line, sel, info):
            return why
    elif quantity in PLANES:
        return "" if in_space(sel) else "lines are drawn on planes of two coordinates in space"
    elif not is_map(sel):
        return "lines are drawn on latitude × longitude maps"
    if line.draws or line is FLOW:         # ψ and the winds combine linearly; extremes do not
        for c, name in (("time", "time"), ("vertical", "σ"), ("latitude", "latitude"), ("longitude", "longitude")):
            part = sel.get(c) or {}
            if part.get("role") == "reduce" and part.get("op", "mean") != "mean":
                return f"lines follow the wind at one {name} or its mean, not a {part['op']} over {name}"
    return ""


def _no_plane(line, sel, info) -> str:
    """Why the wind in the plane of ``sel``, or the streamfunction ``line`` draws, is not to be had."""
    if not in_space(sel):
        return "these lines are drawn on planes of two coordinates in space"
    if line.draws == ("mass_streamfunction",):
        if {(sel.get(c) or {}).get("role") for c in ("latitude", "vertical")} != {"x", "y"}:
            return "Ψ is drawn on planes of latitude and the vertical"
    elif line is not FLOW:
        if info is not None and (why := plane_refusal(info, drawn(sel, line.draws[0]))):
            return why
    if info is None:
        return ""
    if line is FLOW and is_map(sel):
        if (sel.get("vertical") or dict(role="none"))["role"] == "none" and has_vertical(info, QUANTITIES["u"]):
            return "they are of the wind at a level, and this plot has none"
        return unavailable(info, "u")
    kind = surfaces.surface(sel)
    return unavailable(info, line.draws[0] if line.draws else {"": "sigma_dot", "pressure": "omega", "height": "vertical_velocity"}[kind])


def contour_unit(quantity: str, info, high: float):
    """(factor, unit) from SI to the unit contours are labelled in; ``high`` is the largest value."""
    if quantity in PLANES:
        e = 3 * math.floor(math.log10(high) / 3) if high > 0 else 0
        return 10.0 ** -e, ("× " if e else "") + unit_text(QUANTITIES[quantity].units, e)
    if quantity in ("ln_ps", "pressure"):
        return pressure_unit(high)
    if quantity == "zeta":
        return 1e-6, "× 10⁶ m² s⁻¹"
    return 1.0 / (1000.0 * float(info.gravity)), "km"


def interval(lo: float, hi: float) -> float:
    """A round interval that puts about TARGET contours between two extremes."""
    return nice_step((hi - lo) / TARGET) if math.isfinite(hi - lo) and hi > lo else 0.0


__all__ = ["CONTOURS", "STREAMLINES", "LINES", "CHOICES", "FLOW", "CLOSED", "OPEN", "PLANES", "SIDES", "SPACE", "Lines", "of", "drawn", "is_map", "in_space", "plane_refusal", "STEPS", "STEP_DEG", "QUIET", "seeds", "refusal",
           "contour_unit", "interval", "nice_step"]
