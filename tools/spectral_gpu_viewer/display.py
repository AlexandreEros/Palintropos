"""Display sampling: where an axis is evaluated and which sample each pixel shows.

Time and the vertical are discrete: an axis along them shows the saved states
or native full levels, each drawn over its cell (edges at midpoints; ln sigma
for the vertical, drawn downward). Latitude and longitude are continuous: an
axis along them is evaluated at uniformly spaced sample centres, one per
pixel unless the frame's work budget asks for fewer (a selection that also
expands many saved states or levels). The pixel maps send each pixel to the
sample whose cell contains it; values are never averaged between samples.
"""
from __future__ import annotations

import math

import numpy as np

from engine import COORDS, QUANTITIES, has_vertical

#: evaluated points (time x level x latitude x longitude) one frame may cost
DEFAULT_BUDGET = 16_000_000


def expanded_count(info, sel, c, q):
    """Native samples a non-axis coordinate contributes before reduction (1 if folded/fixed)."""
    part = sel.get(c) or {"role": "none"}
    if part["role"] != "reduce":
        return 1
    linear_fold = part.get("op", "mean") == "mean" and q.linear
    if c == "time":
        return 1 if linear_fold else part["last"] - part["first"] + 1
    if c == "vertical":
        return info.nlev
    if linear_fold:            # good enough for the budget (fold order details ignored)
        return 1
    return info.nlat if c == "latitude" else info.nlon


def axis_counts(info, sel, pixels: dict, budget: int = DEFAULT_BUDGET):
    """Sample counts for continuous axes (lat/lon) within the budget."""
    q = QUANTITIES[sel["quantity"]]
    fixed_cost = 1
    cont = {}
    for c in COORDS:
        role = (sel.get(c) or {"role": "none"})["role"]
        if role in ("x", "y"):
            if c == "time":
                fixed_cost *= sel["time"]["last"] - sel["time"]["first"] + 1
            elif c == "vertical":
                fixed_cost *= info.nlev
            else:
                cont[c] = pixels[role]
        else:
            fixed_cost *= expanded_count(info, sel, c, q)
    allowed = max(budget // max(fixed_cost, 1), 1)
    want = math.prod(cont.values()) if cont else 1
    if want > allowed:
        f = (allowed / want) ** (1.0 / len(cont))
        cont = {c: max(8, int(n * f)) for c, n in cont.items()}
    return cont


def axis_spec(info, sel, c, n=None):
    """Positions, display coordinate, edges and range of the axis along ``c``."""
    if c == "longitude":
        pos = -180.0 + (np.arange(n) + 0.5) * 360.0 / n
        return dict(coordinate=c, positions=pos, display=pos, edges=np.linspace(-180, 180, n + 1),
                    range=(-180.0, 180.0), label="Longitude (°E)", uniform=True)
    if c == "latitude":
        pos = -90.0 + (np.arange(n) + 0.5) * 180.0 / n
        return dict(coordinate=c, positions=pos, display=pos, edges=np.linspace(-90, 90, n + 1),
                    range=(-90.0, 90.0), label="Latitude (°N)", uniform=True)
    if c == "time":
        t = sel["time"]
        secs = info.times[t["first"]:t["last"] + 1]
        if secs.size == 1:
            edges = np.array([secs[0] - 0.5, secs[0] + 0.5])
        else:
            mid = (secs[1:] + secs[:-1]) / 2
            edges = np.concatenate([[secs[0] - (mid[0] - secs[0])], mid, [secs[-1] + (secs[-1] - mid[-1])]])
        return dict(coordinate=c, positions=secs, display=secs, edges=edges,
                    range=(edges[0], edges[-1]), label="Elapsed time (days of 86 400 s)", uniform=False)
    full = info.full_levels
    ls = np.log(full)
    if ls.size == 1:
        edges = np.array([ls[0] - 0.5, ls[0] + 0.5])
    else:
        mid = (ls[1:] + ls[:-1]) / 2
        edges = np.concatenate([[ls[0] - (mid[0] - ls[0])], mid, [ls[-1] + (ls[-1] - mid[-1])]])
    return dict(coordinate=c, positions=full.copy(), display=ls, edges=edges,
                range=(edges[-1], edges[0]),          # downward: largest sigma at the bottom
                label="σ (native full levels, log scale)", uniform=False)


def pixel_map(spec, npx: int) -> np.ndarray:
    """For each pixel (0 = left/bottom) the index of the sample it shows (-1 none)."""
    d0, d1 = spec["range"]
    d = d0 + (np.arange(npx) + 0.5) / npx * (d1 - d0)
    e = spec["edges"]
    if e[-1] < e[0]:
        raise ValueError("edges must increase")
    idx = np.searchsorted(e, d, side="right") - 1
    idx[(d < e[0]) | (d > e[-1])] = -1
    return np.clip(idx, -1, spec["positions"].size - 1).astype(np.int32)


def build(info, sel, pw: int, ph: int, budget: int = DEFAULT_BUDGET):
    """Axis specs, engine points and pixel maps for a 2-D selection on a pw x ph plot."""
    roles = {c: (sel.get(c) or {"role": "none"})["role"] for c in COORDS}
    xc = next(c for c in COORDS if roles[c] == "x")
    yc = next(c for c in COORDS if roles[c] == "y")
    counts = axis_counts(info, sel, {"x": pw, "y": ph}, budget)
    sx = axis_spec(info, sel, xc, counts.get(xc))
    sy = axis_spec(info, sel, yc, counts.get(yc))
    points = {s["coordinate"]: s["positions"] for s in (sx, sy) if s["coordinate"] in ("latitude", "longitude")}
    return dict(x=sx, y=sy, points=points, ix=pixel_map(sx, pw), iy=pixel_map(sy, ph), counts=counts)


def ticks(spec, npx: int, max_ticks: int = 8):
    """(pixel, text) ticks along an axis."""
    c = spec["coordinate"]
    d0, d1 = spec["range"]

    def px(d):
        return (d - d0) / (d1 - d0) * npx

    out = []
    if c in ("longitude", "latitude"):
        step = 60 if c == "longitude" else 30
        for v in np.arange(-180, 181, step):
            if min(d0, d1) <= v <= max(d0, d1):
                out.append((px(v), f"{v:g}"))
    elif c == "time":
        days0, days1 = d0 / 86400.0, d1 / 86400.0
        span = max(days1 - days0, 1e-9)
        raw = span / max_ticks
        mag = 10 ** math.floor(math.log10(raw))
        step = next(s * mag for s in (1, 2, 5, 10) if s * mag >= raw)
        v = math.ceil(days0 / step) * step
        while v <= days1:
            out.append((px(v * 86400.0), f"{v:g}"))
            v += step
    else:
        lo, hi = sorted((d0, d1))
        cand = [(e, mant) for e in range(-12, 1) for mant in (1, 3)
                if mant * 10.0 ** e <= 1 and lo <= math.log(mant * 10.0 ** e) <= hi]
        if len(cand) > max_ticks:                 # decades only, then every k-th decade
            dec = [c for c in cand if c[1] == 1]
            k = max(1, math.ceil(len(dec) / max_ticks))
            cand = [c for c in dec if c[0] % k == 0]
        for e, mant in cand:
            s = mant * 10.0 ** e
            out.append((px(math.log(s)), f"{s:g}"))
    return out


__all__ = ["build", "ticks", "axis_spec", "pixel_map", "axis_counts", "DEFAULT_BUDGET", "has_vertical"]
