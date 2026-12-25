"""Display sampling: where an axis is evaluated and which sample each pixel shows.

A selection has two plot axes (a field), one (a line: a series along x, a
profile along y) or none (a single value).

Time and the vertical are discrete: an axis along them shows the saved states
or native full levels, each drawn over its cell. The vertical is drawn
downward, linear in sigma by default (cells bounded by the archive's layer
interfaces, the Viewer's rule) or logarithmic (edges at midpoints in ln sigma).
Latitude and longitude are continuous: an axis along them is evaluated at
uniformly spaced sample centres, one per pixel unless the frame's work budget
asks for fewer (a selection that also expands many saved states or levels).

The colour map sends each pixel to the sample whose cell contains it; values
are never averaged between samples. Contours need a continuous field: they
interpolate linearly between the neighbouring samples (in ln sigma along the
vertical, the rule of a fixed sigma surface, whichever scale is drawn). The
smooth colour map does the same along the vertical only; other axes keep their
cells (``smooth`` brackets).
"""
from __future__ import annotations

import math

import numpy as np

from .archive import native_nodes
from .catalog import COORDINATES, QUANTITIES, coordinates, has_vertical
from .overlays import nice_step

#: evaluated points (time x level x latitude x longitude) one frame may cost
DEFAULT_BUDGET = 16_000_000
SIGMA_SCALES = ("linear", "log")
#: half-width (pixels) around a pixel in which line segments and dots can touch it
LINE_REACH = 4.0


def expanded_count(info, sel, c, q):
    """Native samples a non-axis coordinate contributes before reduction (1 if folded/fixed)."""
    part = sel.get(c) or {"role": "none"}
    if part["role"] != "reduce":
        return 1
    if c in ("degree", "order"):
        return info.l_max + 1
    linear_fold = part.get("op", "mean") == "mean" and q.linear
    if sel.get("weighting") and c != "vertical" and has_vertical(info, q):    # p_s weights: expanded
        linear_fold = False
    if c == "time":
        return 1 if linear_fold else part["last"] - part["first"] + 1
    if c == "vertical":
        return 1 if linear_fold else info.nlev
    if linear_fold:            # good enough for the budget (fold order details ignored)
        return 1
    return info.nlat if c == "latitude" else info.nlon


def axis_counts(info, sel, pixels: dict, budget: int = DEFAULT_BUDGET):
    """Sample counts for continuous axes (lat/lon) within the budget."""
    q = QUANTITIES[sel["quantity"]]
    if info.gridded:                         # native nodes: nothing is synthesised
        return {}
    fixed_cost = 1
    cont = {}
    for c in coordinates(sel):
        role = (sel.get(c) or {"role": "none"})["role"]
        if role in ("x", "y"):
            if c == "time":
                fixed_cost *= sel["time"]["last"] - sel["time"]["first"] + 1
            elif c == "vertical":
                fixed_cost *= info.nlev
            elif c in ("degree", "order"):
                fixed_cost *= info.l_max + 1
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


def axis_spec(info, sel, c, n=None, sigma_scale="linear"):
    """Positions, display coordinate, edges and range of the axis along ``c``."""
    if c in ("degree", "order"):             # wavenumbers 0..L, one cell each
        pos = np.arange(info.l_max + 1, dtype=np.float64)
        return dict(coordinate=c, positions=pos, display=pos, edges=np.arange(info.l_max + 2) - 0.5,
                    range=(-0.5, info.l_max + 0.5), label=COORDINATES[c].label, uniform=False)
    if info.gridded and c in ("longitude", "latitude"):
        pos, _ = native_nodes(info)[c == "longitude"]
        lo, hi = (-180.0, 180.0) if c == "longitude" else (-90.0, 90.0)
        mid = (pos[1:] + pos[:-1]) / 2
        return dict(coordinate=c, positions=pos, display=pos, edges=np.concatenate([[lo], mid, [hi]]),
                    range=(lo, hi), label=COORDINATES[c].label, uniform=False, native=True)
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
    if sigma_scale not in SIGMA_SCALES:
        raise ValueError(sigma_scale)
    if full[0] <= 0:                         # interfaces start at sigma = 0: no logarithm
        sigma_scale = "linear"
    disp = full.copy() if sigma_scale == "linear" else np.log(full)
    faces = info.interfaces
    if sigma_scale == "linear" and faces is not None and faces.size == full.size + 1:
        edges = faces.copy()
    elif disp.size == 1:
        edges = np.array([disp[0] - 0.5, disp[0] + 0.5])
    else:
        mid = (disp[1:] + disp[:-1]) / 2
        edges = np.concatenate([[disp[0] - (mid[0] - disp[0])], mid, [disp[-1] + (disp[-1] - mid[-1])]])
    if sigma_scale == "linear" and info.vertical == "σ":
        edges = np.clip(edges, 0.0, 1.0)
    return dict(coordinate=c, positions=full.copy(), display=disp, edges=edges,
                range=(edges[-1], edges[0]),          # downward: largest sigma at the bottom
                label=info.vertical_label[:-1] + (", log scale)" if sigma_scale == "log" else ")"),
                uniform=False, scale=sigma_scale, linear=info.gridded)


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


def pixel_bracket(spec, npx: int):
    """(i0, i1, w) per pixel: the neighbouring samples and the weight of the second, for
    linear interpolation. Constant beyond the outermost samples (half a cell), periodic in
    longitude."""
    d0, d1 = spec["range"]
    d = d0 + (np.arange(npx) + 0.5) / npx * (d1 - d0)
    p = spec["display"]                      # increasing
    if spec["coordinate"] == "vertical" and not spec["linear"]:    # sigma levels: in ln sigma
        p = np.log(spec["positions"])
        if spec["scale"] == "linear":
            d = np.log(np.maximum(d, 1e-300))
    n = p.size
    if n == 1:
        z = np.zeros(npx, np.int32)
        return z, z, np.zeros(npx, np.float32)
    i0 = np.clip(np.searchsorted(p, d, side="right") - 1, 0, n - 2)
    i1 = i0 + 1
    w = np.clip((d - p[i0]) / (p[i1] - p[i0]), 0.0, 1.0)
    if spec["coordinate"] == "longitude":
        out = (d < p[0]) | (d > p[-1])
        gap = p[0] + 360.0 - p[-1]
        i0, i1 = np.where(out, n - 1, i0), np.where(out, 0, i1)
        w = np.where(out, ((d - p[-1]) % 360.0) / gap, w)
    return i0.astype(np.int32), i1.astype(np.int32), w.astype(np.float32)


def nearest_bracket(spec, npx: int):
    """(i, i, 0) per pixel: the cell's own sample, as a bracket (no interpolation)."""
    i = np.clip(pixel_map(spec, npx), 0, None).astype(np.int32)
    return i, i, np.zeros(npx, np.float32)


def line_geometry(spec, npx: int):
    """Sample positions in pixels along the coordinate's axis and, per pixel, the first and
    last segment (i, i + 1) that can touch it."""
    d0, d1 = spec["range"]
    p = (spec["display"] - d0) / (d1 - d0) * npx
    n = p.size
    down = n > 1 and p[-1] < p[0]
    q = p[::-1] if down else p
    c = np.arange(npx) + 0.5
    first = np.clip(np.searchsorted(q, c - LINE_REACH, side="left") - 1, 0, max(n - 2, 0))
    last = np.clip(np.searchsorted(q, c + LINE_REACH, side="right") - 1, -1, max(n - 2, 0))
    if down:
        first, last = n - 2 - last, n - 2 - first
    return p.astype(np.float32), first.astype(np.int32), last.astype(np.int32)


def build(info, sel, pw: int, ph: int, budget: int = DEFAULT_BUDGET, sigma_scale: str = "linear"):
    """Axis specs, engine points and pixel maps of a selection on a pw x ph plot.
    ``kind`` is field (two axes), line (one; the other spec is None) or value (none)."""
    cs = coordinates(sel)
    roles = {c: (sel.get(c) or {"role": "none"})["role"] for c in cs}
    counts = axis_counts(info, sel, {"x": pw, "y": ph}, budget)
    specs = {}
    for a in ("x", "y"):
        c = next((c for c in cs if roles[c] == a), None)
        specs[a] = None if c is None else axis_spec(info, sel, c, counts.get(c), sigma_scale)
    sx, sy = specs["x"], specs["y"]
    points = {s["coordinate"]: s["positions"] for s in (sx, sy)
              if s is not None and s["coordinate"] in ("latitude", "longitude")}
    spectral = sel.get("domain") == "spectral"
    lay = dict(x=sx, y=sy, points=points, counts=counts,
               kind=("value", "line", "field")[(sx is not None) + (sy is not None)],
               log=spectral and sel.get("scale", "log") == "log")
    lay["phase"] = spectral and sel.get("value") == "amplitude" and lay["kind"] == "field"
    if lay["kind"] == "field":
        lay.update(ix=pixel_map(sx, pw), iy=pixel_map(sy, ph),
                   bx=pixel_bracket(sx, pw), by=pixel_bracket(sy, ph))
        if "vertical" in (sx["coordinate"], sy["coordinate"]):    # smooth colour map: along sigma only
            lay["smooth"] = tuple(pixel_bracket(s, n) if s["coordinate"] == "vertical" else nearest_bracket(s, n)
                                  for s, n in ((sx, pw), (sy, ph)))
    elif lay["kind"] == "line":
        spec, npx = (sx, pw) if sx is not None else (sy, ph)
        lay["line"] = line_geometry(spec, npx)
        n = spec["positions"].size                 # mark the discrete samples when they are few
        lay["dots"] = COORDINATES[spec["coordinate"]].discrete and n <= 200
    return lay


def value_ticks(lo: float, hi: float, npx: int, max_ticks: int = 8):
    """(pixel, text) ticks of a value axis from lo to hi."""
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        return []
    step = nice_step((hi - lo) / max_ticks)
    return [((k * step - lo) / (hi - lo) * npx, level_text(k * step, step))
            for k in range(math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9) + 1)]


def log_ticks(lo: float, hi: float, npx: int, max_ticks: int = 8):
    """(pixel, text) ticks of a value axis in log10 units: decades (every k-th when many), with
    2 and 5 between them when the axis spans less than two decades."""
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        return []
    k = max(1, math.ceil((hi - lo) / max_ticks))
    vals = [(e, 1) for e in range(math.ceil(lo), math.floor(hi) + 1) if e % k == 0]
    if hi - lo < 2:
        vals += [(e, m) for e in range(math.floor(lo), math.ceil(hi) + 1) for m in (2, 5)
                 if lo <= e + math.log10(m) <= hi]
    return [((e + math.log10(m) - lo) / (hi - lo) * npx, power_text(e + math.log10(m))) for e, m in sorted(vals)]


def power_text(x: float) -> str:
    """10 ** x written briefly (a log10 value shown in its own units)."""
    v = 10.0 ** x
    return f"{v:.3g}" if 1e-3 <= v < 1e4 else f"{v:.2g}".replace("e+0", "e").replace("e-0", "e-").replace("e+", "e")


def short_text(v: float) -> str:
    """A limit in at most eight characters, so that it fits beside the colour bar."""
    if v == 0 or 1e-3 <= abs(v) < 1e4:
        return f"{v:.4g}"
    m, e = f"{v:.2e}".split("e")
    return f"{m}e{int(e)}"


def level_text(v: float, step: float) -> str:
    """A multiple of ``step`` written with the digits the step needs."""
    if abs(v) < step * 1e-6:
        return "0"
    e = math.floor(math.log10(step))
    sig = len(f"{step:.5e}".split("e")[0].rstrip("0").replace(".", ""))   # digits of the step
    digits = max(0, sig - 1 - e)                   # decimals that resolve the step
    top = math.floor(math.log10(abs(v)))
    if top >= 6 or digits > 4:
        m, x = f"{v:.{max(0, top + digits)}e}".split("e")
        return f"{m.rstrip('0').rstrip('.') if '.' in m else m}e{int(x)}"
    return f"{v:.{digits}f}"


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
    elif c in ("degree", "order"):
        hi = max(d0, d1)
        step = next(s for s in (1, 2, 5, 10, 20, 50, 100) if hi / s <= max_ticks)
        out += [(px(v), f"{v}") for v in range(0, int(hi) + 1, step)]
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
    elif spec["scale"] == "linear":
        lo, hi = sorted((d0, d1))
        step = nice_step((hi - lo) / max_ticks)
        out += [(px(k * step), f"{k * step:g}")
                for k in range(math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9) + 1)]
    else:
        lo, hi = sorted((d0, d1))
        cand = [(e, mant) for e in range(-12, 4) for mant in (1, 3)
                if lo <= math.log(mant * 10.0 ** e) <= hi]
        if len(cand) > max_ticks:                 # decades only, then every k-th decade
            dec = [c for c in cand if c[1] == 1]
            k = max(1, math.ceil(len(dec) / max_ticks))
            cand = [c for c in dec if c[0] % k == 0]
        for e, mant in cand:
            s = mant * 10.0 ** e
            out.append((px(math.log(s)), f"{s:g}"))
    return out


__all__ = ["build", "ticks", "value_ticks", "level_text", "nice_step", "axis_spec", "pixel_map",
           "pixel_bracket", "nearest_bracket", "line_geometry", "log_ticks", "power_text", "axis_counts", "expanded_count", "SIGMA_SCALES",
           "DEFAULT_BUDGET", "has_vertical"]
