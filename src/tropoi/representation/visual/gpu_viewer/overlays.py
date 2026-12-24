"""What can be drawn over a map, whatever quantity its colours show (host side, no CuPy).

A contour overlay is a scalar evaluated like any other quantity, in display units, so that its
interval and labels are round numbers in the unit named in the legend:

* ψ, the streamfunction: psi_lm = zeta_lm / lambda_l. Its contours are the streamlines of the
  rotational wind r x grad psi, which keeps larger ψ on its right.
* χ, the velocity potential: chi_lm = delta_lm / lambda_l. The divergent wind is grad chi: normal
  to the contours on the sphere, towards larger χ.
* Φ/g, the geopotential height of the selected σ level or of the free surface.
* pₛ, the isobars of the surface.

lambda_l = -l (l + 1) / a^2 is the Laplacian's eigenvalue; the l = 0 term is zero.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

TANGENT, NORMAL = 1, 2         # arrows along the contour, or across it


@dataclass(frozen=True)
class ContourOverlay:
    id: str
    button: str
    name: str
    quantities: tuple            # the first one this archive has is drawn
    arrows: int = 0
    meaning: str = ""


CONTOURS = {o.id: o for o in (
    ContourOverlay("psi", "ψ", "streamfunction ψ", ("psi",), TANGENT,
                   "arrows: rotational wind, along the contours"),
    ContourOverlay("chi", "χ", "velocity potential χ", ("chi",), NORMAL,
                   "arrows: divergent wind, normal to the contours on the sphere"),
    ContourOverlay("height", "Φ/g", "geopotential height Φ/g", ("geopotential", "free_surface_geopotential")),
    ContourOverlay("pressure", "pₛ", "surface pressure", ("surface_pressure",)),
)}

#: contours aimed at between the extremes over the saved states
TARGET = 14


def display_unit(overlay_id: str, info, high: float):
    """(factor from SI, unit) in which contours of an overlay are labelled."""
    if overlay_id == "height":
        return 1.0 / (1000.0 * float(info.gravity)), "km"
    if overlay_id == "pressure":
        return (1e-5, "bar") if high >= 1e6 else (1e-2, "hPa")
    return 1e-6, "× 10⁶ m² s⁻¹"


def map_refusal(sel) -> str:
    """Why nothing can be drawn over the plot of ``sel``; empty when it is a map."""
    if sel.get("domain") == "spectral" or {sel[c]["role"] for c in ("latitude", "longitude")} != {"x", "y"}:
        return "overlays are drawn on latitude × longitude maps"
    for c in ("time", "vertical"):
        part = sel.get(c) or {}
        if part.get("role") == "reduce" and part.get("op", "mean") != "mean":
            return f"overlays follow a value or a mean of {"time" if c == "time" else "σ"}, not its {part['op']}"
    return ""


def nice_step(raw: float) -> float:
    """The smallest of 1, 2, 2.5, 5 x 10^k at least ``raw`` (the Viewer's niceStep)."""
    base = 10.0 ** math.floor(math.log10(raw))
    step = next(f * base for f in (1, 2, 2.5, 5, 10) if f * base >= raw * (1 - 1e-12))
    return float(f"{step:.3g}")


def interval(lo: float, hi: float) -> float:
    """A round interval that puts about TARGET contours between two extremes."""
    return nice_step((hi - lo) / TARGET) if math.isfinite(hi - lo) and hi > lo else 0.0


__all__ = ["ContourOverlay", "CONTOURS", "TANGENT", "NORMAL", "display_unit", "map_refusal", "interval", "nice_step"]
