"""The lines each quantity's map can carry (host side, no CuPy).

One quantity, one kind of line, one switch:

* vorticity: contours of the streamfunction ψ (psi_lm = zeta_lm / lambda_l). They are the
  streamlines of the rotational wind r x grad ψ, which keeps larger ψ on its right.
* divergence: streamlines of the conservative wind grad χ (chi_lm = delta_lm / lambda_l).
* geopotential: contours labelled with the geopotential height Φ/g in km.
* ln pₛ and air pressure: isobars labelled in hPa or bar.
* wind speed: streamlines of the full horizontal wind.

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

from .catalog import directed
from .figures import pressure_unit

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

#: contours aimed at between the extremes over the saved states
TARGET = 14
#: streamlines: steps each way and their length in degrees of the map (the Ben 2 clip's)
STEPS, STEP_DEG = 23, 0.66
SEEDS, GOLDEN = 450, (math.sqrt(5.0) - 1.0) / 2.0
#: below this fraction of the field's largest wind a streamline shortens, down to nothing in calm air
QUIET = 0.01


def seeds(count: int = SEEDS) -> np.ndarray:
    """(longitude, latitude) in degrees of the streamline seeds, uniform on the map."""
    i = np.arange(count) + 0.5
    return np.stack([(i * GOLDEN % 1.0) * 360.0 - 180.0, i / count * 176.0 - 88.0], -1).astype(np.float32)


def refusal(quantity: str, sel) -> str:
    """Why the plot of ``sel`` cannot carry its quantity's lines; empty when it can."""
    if quantity not in LINES:
        return "this quantity has no lines of its own"
    if "anomaly" in sel:
        return "these lines are of the whole field, not of its zonal anomaly"
    if "frequency" in sel:
        return "lines follow a field at one time, not its oscillations"
    if directed(sel) or {sel[c]["role"] for c in ("latitude", "longitude")} != {"x", "y"}:
        return "lines are drawn on latitude × longitude maps"
    if LINES[quantity].draws:              # ψ and the winds combine linearly; extremes do not
        for c, name in (("time", "time"), ("vertical", "σ")):
            part = sel.get(c) or {}
            if part.get("role") == "reduce" and part.get("op", "mean") != "mean":
                return f"lines follow the wind at one {name} or its mean, not a {part['op']} over {name}"
    return ""


def contour_unit(quantity: str, info, high: float):
    """(factor, unit) from SI to the unit contours are labelled in; ``high`` is the largest value."""
    if quantity in ("ln_ps", "pressure"):
        return pressure_unit(high)
    if quantity == "zeta":
        return 1e-6, "× 10⁶ m² s⁻¹"
    return 1.0 / (1000.0 * float(info.gravity)), "km"


def nice_step(raw: float) -> float:
    """The smallest of 1, 2, 2.5, 5 x 10^k at least ``raw`` (the Viewer's niceStep)."""
    base = 10.0 ** math.floor(math.log10(raw))
    step = next(f * base for f in (1, 2, 2.5, 5, 10) if f * base >= raw * (1 - 1e-12))
    return float(f"{step:.3g}")


def interval(lo: float, hi: float) -> float:
    """A round interval that puts about TARGET contours between two extremes."""
    return nice_step((hi - lo) / TARGET) if math.isfinite(hi - lo) and hi > lo else 0.0


__all__ = ["CONTOURS", "STREAMLINES", "LINES", "Lines", "STEPS", "STEP_DEG", "QUIET", "seeds", "refusal",
           "contour_unit", "interval", "nice_step"]
