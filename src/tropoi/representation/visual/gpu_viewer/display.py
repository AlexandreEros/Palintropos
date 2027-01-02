"""Display sampling: where an axis is evaluated and which sample each pixel shows.

A selection has two plot axes (a field), one (a line: a series along x, a
profile along y) or none (a single value).

Time and the vertical are discrete: an axis along them shows the saved states
or native full levels, each drawn over its cell. The vertical is drawn
downward, linear in sigma by default (cells bounded by the archive's layer
interfaces, the Viewer's rule) or logarithmic (edges at midpoints in ln sigma).
Degree and order are drawn on a logarithmic axis, one cell to each number; 0, which has
no logarithm, has a cell of its own set before 1. Frequency is logarithmic too, with a cell to each frequency of
the window and its ticks at round periods. Cells that are no frequency of the window have their names for ticks and a line where they end:
the mean, the oscillation fitted at half a cycle, and at the ends of a range of power the sums of what lies beyond it; that of coefficients runs from the fastest wave to the west to the
fastest to the east and is linear. Where it crosses the order, the order is linear too, unless both are asked for otherwise
(``wave_scale``), and ticks count cycles: waves of one phase speed then lie on a straight line (:func:`rays`). Latitude and longitude are continuous: an axis along them is evaluated at
uniformly spaced sample centres, one per pixel unless the frame's work budget
asks for fewer (a selection that also expands many saved states or levels).

The colour map sends each pixel to the sample whose cell contains it; values
are never averaged between samples. Contours need a continuous field: they
interpolate linearly between the neighbouring samples (in ln sigma along the
vertical, the rule of a fixed sigma surface, whichever scale is drawn). The
smooth colour map does the same along the vertical only; other axes keep their
cells (``smooth`` brackets).

An axis of longitude, latitude or the vertical can be given a range (``first``, ``last``), a longitude's running eastward: the plot is then of
that part alone. Quantities that are linear in σ between the interfaces of the layers have their samples there, and are interpolated so.
"""
from __future__ import annotations

import math

import numpy as np

from . import periods
from .archive import native_nodes
from .catalog import COORDINATES, QUANTITIES, coordinates, faces_shown, has_vertical, levels_shown, waves
from .clock import Clock
from .figures import latitude_text, level_text, longitude_text, nice_step, power_label, surface_unit, tick_text, tidy, unit_text
from .surfaces import SURFACES, surface
from .theme import PALE, pixel

#: evaluated points (time x level x latitude x longitude) one frame may cost
DEFAULT_BUDGET = 16_000_000
#: samples (state x level x latitude x longitude x part) that a mean of a formed quantity may cost to be as fine as the run:
#: about 6 s of an MX110, once
MEAN_BUDGET = 1_200_000_000
SIGMA_SCALES = ("linear", "log")
#: angles (degrees, were the plot square) that the lines of one phase speed are drawn near
RAYS = (20.0, 40.0, 62.0, 76.0)
#: half-width (pixels) around a pixel in which line segments and dots can touch it
LINE_REACH = 4.0


def expanded_count(info, sel, c, q):
    """Native samples a non-axis coordinate contributes before reduction (1 if folded/fixed)."""
    part = sel.get(c) or {"role": "none"}
    if part["role"] != "reduce":
        return 1
    if c in ("degree", "order"):
        return info.l_max + 1
    if "frequency" in sel and c not in ("time", "frequency"):       # the mean of the power is of every sample
        if sel.get("value", "power") != "power":
            return 1
        return info.nlev if c == "vertical" else info.nlat if c == "latitude" else info.nlon
    linear_fold = part.get("op", "mean") == "mean" and q.linear and not surface(sel)
    if sel.get("weighting") and c != "vertical" and has_vertical(info, q):    # p_s weights: expanded
        linear_fold = False
    if c == "time":
        return 1 if linear_fold else part["last"] - part["first"] + 1
    if c == "vertical":
        return 1 if linear_fold else info.nlev
    if linear_fold:            # good enough for the budget (fold order details ignored)
        return 1
    return info.nlat if c == "latitude" else info.nlon


def mean_cost(info, sel, q) -> int:
    """The samples of its parts that a mean over time of a formed quantity takes with axes as fine as the run."""
    n = (len(q.formed) + 1) * info.nlev * (sel["time"]["last"] - sel["time"]["first"] + 1)
    for c, whole in (("latitude", info.nlat), ("longitude", info.nlon)):
        n *= 1 if sel[c]["role"] == "fixed" else whole
    return n


def axis_counts(info, sel, pixels: dict, budget: int = DEFAULT_BUDGET):
    """Sample counts for continuous axes (lat/lon) within the budget."""
    q = QUANTITIES[sel["quantity"]]
    if info.gridded:                         # native nodes: nothing is synthesised
        return {}
    if q.plane:                              # interpolated from a grid of its own
        return {c: pixels[sel[c]["role"]] for c in ("latitude", "longitude", "vertical")
                if sel[c]["role"] in ("x", "y") and (c != "vertical" or surface(sel))}
    # a mean round a parallel, where it is not the order 0, reads every native longitude
    fixed_cost = info.nlon if "anomaly" in sel and not q.linear and sel["longitude"]["role"] == "fixed" else 1
    if q.formed:                             # its parts, at every level
        fixed_cost *= (len(q.formed) + 1) * (1 if sel["vertical"]["role"] in ("x", "y", "reduce") and not surface(sel) else info.nlev)
    cont = {}
    if "frequency" in sel:                   # each transform is two fields, and a quantity not linear all its states
        w = periods.windows(info.times, sel)
        fixed_cost *= 2 * w.starts.size * (1 if sel.get("value") == "signal" else w.f.size)
        if not q.linear or surface(sel):
            fixed_cost = max(fixed_cost, w.last - w.first + 1)
    for c in coordinates(sel):
        role = (sel.get(c) or {"role": "none"})["role"]
        if "frequency" in sel and c in ("time", "frequency"):
            continue
        if role in ("x", "y"):
            if c == "time":
                fixed_cost *= sel["time"]["last"] - sel["time"]["first"] + 1
            elif c == "vertical" and surface(sel):
                cont[c] = pixels[role]
            elif c == "vertical":
                fixed_cost *= info.nlev
            elif c in ("degree", "order"):
                fixed_cost *= info.l_max + 1
            else:
                cont[c] = pixels[role]
        else:
            fixed_cost *= expanded_count(info, sel, c, q)
            if c == "vertical" and surface(sel):   # at least two levels, and ln p_s; for a height also their Φ
                fixed_cost *= 3 if surface(sel) == "pressure" else 6
    formed_mean = q.formed and sel["time"]["role"] == "reduce" and "frequency" not in sel
    if formed_mean:                          # found once, and kept
        budget *= 8
    allowed = max(budget // max(fixed_cost, 1), 1)
    want = math.prod(cont.values()) if cont else 1
    if want > allowed:
        f = (allowed / want) ** (1.0 / len(cont))
        least = {"latitude": info.nlat, "longitude": info.nlon, "vertical": 4 * info.nlev}       # as fine as the run
        if not q.formed or (mean_cost(info, sel, q) > MEAN_BUDGET if formed_mean else len(cont) > 1):
            least = {}
        cont = {c: max(8, int(n * f), min(least.get(c, 0), n)) for c, n in cont.items()}
    return cont


def axis_spec(info, sel, c, n=None, sigma_scale="linear", even=False):
    """Positions, display coordinate, edges and range of the axis along ``c``; ``even``: cells of one width for the order,
    and a frequency in cycles."""
    if c in ("degree", "order"):             # wavenumbers 0..L, one cell each
        pos = np.arange(info.l_max + 1, dtype=np.float64)
        if even:
            return dict(coordinate=c, positions=pos, display=pos, edges=np.arange(pos.size + 1) - 0.5, range=(-0.5, pos.size - 0.5),
                        label=COORDINATES[c].label, uniform=False, apart=1, even=True, cuts=[(0.5, 1.0)])
        w = math.log(1.5)                    # 1 lies in the middle of its cell, and so does 0 of the one before
        edges = np.concatenate([[-2 * w, -w], np.log(pos[1:] + 0.5)])
        first = int(c == "degree" and sel["quantity"] == "kinetic_energy")       # the wind has no degree 0
        return dict(coordinate=c, positions=pos, display=np.concatenate([[-1.5 * w], np.log(pos[1:])]), edges=edges,
                    range=(edges[first], edges[-1]), label=COORDINATES[c].label, uniform=False, apart=1,
                    cuts=[] if first else [(edges[1], w)])
    if c == "frequency":
        return dict(frequency_spec(periods.windows(info.times, sel)), even=even)
    if info.gridded and c in ("longitude", "latitude"):
        pos, _ = native_nodes(info)[c == "longitude"]
        lo, hi = (-180.0, 180.0) if c == "longitude" else (-90.0, 90.0)
        mid = (pos[1:] + pos[:-1]) / 2
        return dict(coordinate=c, positions=pos, display=pos, edges=np.concatenate([[lo], mid, [hi]]),
                    range=(lo, hi), label=COORDINATES[c].label, uniform=False, native=True)
    if c in ("longitude", "latitude"):
        a, b = horizontal_range(sel, c)
        pos = a + (np.arange(n) + 0.5) * (b - a) / n
        return dict(coordinate=c, positions=pos, display=pos, edges=np.linspace(a, b, n + 1), range=(a, b), round=c == "longitude" and b - a >= 360,
                    label=COORDINATES[c].label, uniform=True)
    if c == "time":
        t = sel["time"]
        secs = (periods.windows(info.times, sel).centres if "frequency" in sel else
                info.times[t["first"]:t["last"] + 1])
        if secs.size == 1:
            edges = np.array([secs[0] - 0.5, secs[0] + 0.5])
        else:
            mid = (secs[1:] + secs[:-1]) / 2
            edges = np.concatenate([[secs[0] - (mid[0] - secs[0])], mid, [secs[-1] + (secs[-1] - mid[-1])]])
        return dict(coordinate=c, positions=secs, display=secs, edges=edges,
                    range=(edges[0], edges[-1]), label="Elapsed time", uniform=False)
    full, part = info.full_levels, sel[c]
    if sigma_scale not in SIGMA_SCALES:
        raise ValueError(sigma_scale)
    if info.staggered:
        return staggered_spec(info, part, sigma_scale)
    if full[0] <= 0 or info.vertical == "height":     # interfaces start at sigma = 0: no logarithm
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
    if info.vertical in SURFACES:            # any value: a sample per pixel, evenly spaced on the scale
        factor = surface_unit(info.vertical, full[-1])[0]
        whole = full[[0, -1]] if part.get("first") is None else np.clip([part["first"], part["last"]], full[0], full[-1])
        ends = whole * factor if sigma_scale == "linear" else np.log(whole * factor)
        edges = np.linspace(*ends, n + 1)
        disp = (edges[1:] + edges[:-1]) / 2
        return dict(coordinate=c, positions=(disp if sigma_scale == "linear" else np.exp(disp)) / factor, display=disp,
                    edges=edges, range=(edges[0], edges[-1]) if info.vertical == "height" else (edges[-1], edges[0]),
                    uniform=True, scale=sigma_scale, linear=True, along=info.vertical, top=float(full[-1]),
                    label=info.vertical_label[:-1] + (", log scale)" if sigma_scale == "log" else ")"))
    if sigma_scale == "linear" and info.vertical == "σ":
        edges = np.clip(edges, 0.0, 1.0)
    shown = (edges[-1], edges[0])
    if part.get("first") is not None and not info.gridded:
        k = levels_shown(full, part)
        full, disp, edges = full[k], disp[k], edges[k[0]:k[-1] + 2]
        lo, hi = (v if sigma_scale == "linear" else math.log(max(v, 1e-300)) for v in (part["first"], part["last"]))
        shown = min(hi, edges[-1]), max(lo, edges[0])
    return dict(coordinate=c, positions=full.copy(), display=disp, edges=edges,
                range=shown,                          # downward: largest sigma at the bottom
                label=info.vertical_label[:-1] + (", log scale)" if sigma_scale == "log" else ")"),
                uniform=False, scale=sigma_scale, linear=info.gridded)


def horizontal_range(sel, c) -> tuple:
    """(first, last) of an axis of longitude or latitude, in degrees; a longitude's last is east of its first."""
    a, b = (-180.0, 180.0) if c == "longitude" else (-90.0, 90.0)
    part = sel[c]
    if part.get("first") is None or part.get("last") is None:
        return a, b
    first, last = float(part["first"]), float(part["last"])
    if c == "latitude":
        return tuple(sorted((first, last)))
    return (first, first + (last - first) % 360.0) if (last - first) % 360.0 else (a, b)


def staggered_spec(info, part, scale):
    """The axis of what is linear in σ between the interfaces: a cell round each of them, half of one at both ends of the range."""
    pos = faces_shown(info.interfaces, part)
    if scale == "log":                         # σ = 0 is nowhere: the axis ends in the middle of the first layer
        disp = np.log(np.maximum(pos, info.interfaces[1] / 2))
        if disp.size > 2 and disp[1] <= disp[0]:
            pos, disp = pos[1:], disp[1:]
    else:
        disp = pos.copy()
    edges = np.concatenate([disp[:1], (disp[1:] + disp[:-1]) / 2, disp[-1:]])
    return dict(coordinate="vertical", positions=pos, display=disp, edges=edges, range=(edges[-1], edges[0]), uniform=False, scale=scale, linear=True,
                staggered=True, label=info.vertical_label[:-1] + (", log scale)" if scale == "log" else ")"))


def frequency_spec(w):
    """The axis of the frequencies of the windows ``w``. ``positions`` is NaN for a sum of what lies beyond the range;
    ``cuts``: where cells of another kind begin, with the width of the narrower neighbour; ``names``: what they are."""
    every, signed, kind = w.f, w.signed, w.status()
    mean = bool((every == 0).any())
    f = every if signed else every[every > 0]
    if f.size == 0:                            # the range holds the mean alone
        disp, edges = np.zeros(1), np.array([-0.5, 0.5])
    else:
        disp = f.copy() if signed else np.log(f)
        mid = (f[1:] + f[:-1]) / 2             # halfway between frequencies; those of the slowest waves meet at 0
        half = (f[1] - f[0]) / 2 if f.size > 1 and f[0] * f[1] > 0 else np.abs(f[f != 0]).min() / 2 if f.any() else 1.0
        edges = np.concatenate([[f[0] - half], mid, [f[-1] + half]])
        edges = edges if signed else np.log(edges)
    wide = (edges[-1] - edges[0]) * periods.MEAN / (1 - periods.MEAN)        # as the mean has on the slider
    low, high = ([p.size > 0 for p in w.hidden] or [False, False])
    for there, of in ((mean and not signed and f.size > 0, None), (low, "beyond")):
        if there:
            disp, edges = np.concatenate([[edges[0] - wide / 2], disp]), np.concatenate([[edges[0] - wide], edges])
        if there and of:
            every, kind = np.concatenate([[np.nan], every]), np.concatenate([[of], kind])
    if high:
        disp, edges = np.concatenate([disp, [edges[-1] + wide / 2]]), np.concatenate([edges, [edges[-1] + wide]])
        every, kind = np.concatenate([every, [np.nan]]), np.concatenate([kind, ["beyond"]])
    own, size = kind == "native", np.diff(edges)
    names = [(float(disp[i]), "mean" if kind[i] == "mean" else "fitted" if kind[i] == "fitted" else
              "rest" if signed else "slower" if i == 0 else "faster")
             for i in np.flatnonzero(~own) if kind[i] in ("mean", "beyond") or not signed]
    out = dict(coordinate="frequency", positions=every, display=disp, edges=edges, range=(edges[0], edges[-1]), label="Period",
               uniform=False, signed=signed, names=names, longest=float(1 / np.abs(every[own]).min()) if own.any() else 0.0,
               shortest=float(1 / np.abs(every[own]).max()) if own.any() else 0.0,
               cuts=[(float(edges[i + 1]), float(min(size[i], size[i + 1]))) for i in np.flatnonzero(kind[1:] != kind[:-1])])
    first = int(own.argmax()) if own.any() else own.size
    return dict(out, apart=0 if signed else first, rest=int(high)) | (dict(apart=int(low)) if signed else {})


def crowded(info, sel, lay, pw: int, ph: int) -> str:
    """Why a signal cannot be drawn along time here: more states than pixels, and oscillations too fast for the pixels to tell,
    which would show as slower ones. Empty when it can."""
    a = next((a for a in ("x", "y") if lay[a] is not None and lay[a]["coordinate"] == "time"), None)
    if sel.get("value") != "signal" or a is None:
        return ""
    w, n = periods.windows(info.times, sel), pw if a == "x" else ph
    every = w.starts.size / n * w.dt           # between the states two pixels show
    if every <= w.dt or 2 * every * (np.abs(w.f).max() + 2 / w.length) < 1:
        return ""
    return (f"{w.starts.size} states on {n} pixels would show these oscillations as slower ones: choose a shorter range of time, "
            "or leave out the fastest periods")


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
    elif spec.get("staggered"):              # interfaces: in sigma
        p, d = spec["positions"], np.exp(d) if spec["scale"] == "log" else d
    n = p.size
    if n == 1:
        z = np.zeros(npx, np.int32)
        return z, z, np.zeros(npx, np.float32)
    i0 = np.clip(np.searchsorted(p, d, side="right") - 1, 0, n - 2)
    i1 = i0 + 1
    w = np.clip((d - p[i0]) / (p[i1] - p[i0]), 0.0, 1.0)
    if spec["coordinate"] == "longitude" and spec.get("round", True):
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


def build(info, sel, pw: int, ph: int, budget: int = DEFAULT_BUDGET, sigma_scale: str = "linear", wave_scale: str = "linear"):
    """Axis specs, engine points and pixel maps of a selection on a pw x ph plot.
    ``kind`` is field (two axes), line (one; the other spec is None) or value (none)."""
    cs = coordinates(sel)
    roles = {c: (sel.get(c) or {"role": "none"})["role"] for c in cs}
    counts = axis_counts(info, sel, {"x": pw, "y": ph}, budget)
    specs, even = {}, wave_scale == "linear" and all(roles.get(c) in ("x", "y") for c in ("order", "frequency"))
    for a in ("x", "y"):
        c = next((c for c in cs if roles[c] == a), None)
        specs[a] = None if c is None else axis_spec(info, sel, c, counts.get(c), sigma_scale, even)
    sx, sy = specs["x"], specs["y"]
    points = {s["coordinate"]: s["positions"] for s in (sx, sy)
              if s is not None and (s["coordinate"] in ("latitude", "longitude") or s.get("along"))}
    value = sel.get("value", "power")
    lay = dict(x=sx, y=sy, points=points, counts=counts,
               kind=("value", "line", "field")[(sx is not None) + (sy is not None)],
               log=waves(sel) and value != "coherence" and sel.get("scale", "log") == "log")
    lay["coarse"] = bool(QUANTITIES[sel["quantity"]].formed) and roles["time"] == "reduce" and any(
        counts.get(c, n) < n for c, n in (("latitude", info.nlat), ("longitude", info.nlon)))
    lay["phase"] = waves(sel) and value != "power" and lay["kind"] == "field"
    if lay["kind"] == "field":
        lay.update(ix=pixel_map(sx, pw), iy=pixel_map(sy, ph),
                   bx=pixel_bracket(sx, pw), by=pixel_bracket(sy, ph))
        if any(s["coordinate"] == "vertical" and not s.get("along") for s in (sx, sy)):    # smooth colour map: along sigma only
            lay["smooth"] = tuple(pixel_bracket(s, n) if s["coordinate"] == "vertical" else nearest_bracket(s, n)
                                  for s, n in ((sx, pw), (sy, ph)))
    elif lay["kind"] == "line":
        spec, npx = (sx, pw) if sx is not None else (sy, ph)
        lay["line"] = line_geometry(spec, npx)
        lay["apart"], lay["rest"] = spec.get("apart", 0), spec.get("rest", 0)
        n = spec["positions"].size                 # mark the discrete samples when they are few
        lay["dots"] = COORDINATES[spec["coordinate"]].discrete and not spec.get("along") and n <= 200
    return lay


def value_ticks(lo: float, hi: float, npx: int, max_ticks: int = 8, e: int = 0):
    """(pixel, text) ticks of a value axis from lo to hi, written in units of 10^e. Where the values differ so little
    that a tick would take an exponent of its own, fewer of them, at rounder values."""
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        return []
    every = []
    for most in range(max_ticks, 1, -1):
        step = nice_step((hi - lo) / most)
        ticks = [((k * step - lo) / (hi - lo) * npx, tick_text(k * step, step, e))
                 for k in range(math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9) + 1)]
        every = every or ticks
        if len(ticks) > 1 and not any("e" in text for _, text in ticks):
            return ticks
    return every


def log_ticks(lo: float, hi: float, npx: int, max_ticks: int = 8):
    """(pixel, text) ticks of a value axis in log10 units: decades (every k-th when many), with
    2 and 5 between them when the axis spans less than two decades."""
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        return []
    k = max(1, math.ceil((hi - lo) / max_ticks))
    at = [float(e) for e in range(math.ceil(lo), math.floor(hi) + 1) if e % k == 0]
    if hi - lo < 2:
        at += [e + math.log10(m) for e in range(math.floor(lo), math.ceil(hi) + 1) for m in (2, 5)
               if lo <= e + math.log10(m) <= hi]
    return [((x - lo) / (hi - lo) * npx, power_label(x)) for x in sorted(at)]


def spaced(groups, gap):
    """The (pixel, text) ticks of ``groups``, the important ones first, that keep ``gap`` pixels between them."""
    out = []
    for group in groups:
        out += [t for t in group if all(abs(t[0] - o[0]) >= gap for o in out)]
    return sorted(out)


def wavelength_ticks(spec, npx: int, radius: float, gap: int = 62):
    """(pixel, text) of round wavelengths 2 pi a / n, in km, along an axis of the degree."""
    d0, d1 = spec["range"]
    around = 2 * math.pi * radius / 1e3
    groups = [[], [], []]
    for e in range(math.floor(math.log10(around)) + 1):
        for m in range(1, 10):
            d = math.log(around / (m * 10.0 ** e))
            if -0.02 <= d <= d1:
                groups[0 if m in (1, 2, 5) else 1 if m in (3, 7) else 2].append(((d - d0) / (d1 - d0) * npx, tidy(f"{m * 10 ** e}")))
    return spaced(groups[:2] if len(groups[0]) + len(groups[1]) > 2 else groups, gap)


def dial(f, v, w: int, h: int, frac, slowest: float = 0.0):
    """The spectrum ``v`` at the frequencies ``f`` as a mask (h, w) of coverage from 0 to 255, its largest value as
    high as the mask; ``frac`` gives the place of a frequency along the width. What is fitted below ``slowest``, the first
    of the window's own, stands alone: nothing is drawn from one to the other."""
    x = np.array([frac(a) for a in f]) * w
    c = np.arange(w) + 0.5
    v = np.nan_to_num(np.asarray(v, dtype=np.float64))
    top = np.interp(c, x, v)
    top[c < x[0]] = 0                          # where the mean has its place
    fitted = np.abs(f) < slowest * (1 - 1e-6)
    for i in np.flatnonzero(fitted):           # a bar of three pixels
        near = [x[j] for j in (i - 1, i + 1) if 0 <= j < x.size]
        top[(c > min(x[i], *near)) & (c < max(x[i], *near))] = 0
    for i in np.flatnonzero(fitted):
        top[np.abs(c - x[i]) <= 1.5] = v[i]
    np.maximum.at(top, np.clip(x.astype(int), 0, w - 1), v)       # a narrow peak between two pixels stays
    top *= h / max(float(v.max(initial=0.0)), 1e-300)
    up = h - 1 - np.arange(h)[:, None]
    return np.rint(255 * np.clip(top[None, :] - up, 0.0, 1.0)).astype(np.uint8)


def phase_key(hues, n) -> np.ndarray:
    """The colours of complex values (engine.present_phase): magnitude from the least at the bottom row to the greatest at the
    top, in a column for each of ``hues``; (n, len(hues)) RGBA words, the first row the lowest."""
    a = ((np.arange(n) + 0.5) / n)[:, None]
    hue, out = np.asarray(hues), np.uint32(0xFF000000)
    for shift in (0, 8, 16):
        full = (hue >> shift & 255).astype(float)
        pale = pixel(PALE) >> shift & 255
        out = out | (pale + a * (full - pale) + 0.5).astype(np.uint32) << np.uint32(shift)
    return out


def cycle_power(spec, clock) -> int:
    """The power of ten that the ticks of cycles are in: 0, or a multiple of 3 where they are few in the unit of ``clock``."""
    top = clock.unit.seconds / spec["shortest"] if spec["shortest"] else 1.0
    return 3 * math.floor(math.log10(top) / 3) if top < 0.1 or top >= 1e5 else 0


def cycle_ticks(spec, npx: int, gap: float, clock=Clock()):
    """(pixel, text) of round frequencies, in cycles of 10^``cycle_power`` per unit of ``clock``, on both sides of 0, and of the ``names``."""
    d0, d1 = spec["range"]
    out = []
    for d, text in spec["names"]:
        x = (d - d0) / (d1 - d0) * npx
        if all(abs(x - o[0]) >= gap for o in out):
            out.append((x, text))
    if not spec["shortest"]:
        return out
    unit = 10.0 ** cycle_power(spec, clock) / clock.unit.seconds
    top = 1.0001 / spec["shortest"]
    step = nice_step((d1 - d0) / unit / npx * gap * 1.3)
    for k in sorted(range(-math.floor(top / unit / step), math.floor(top / unit / step) + 1), key=abs):
        x = (k * step * unit - d0) / (d1 - d0) * npx
        if k and 0 <= x <= npx and all(abs(x - o[0]) >= gap for o in out):
            out.append((x, tick_text(abs(k) * step, step) + (" E" if k > 0 else " W")))
    return sorted(out)


def rays(lay, clock=Clock()) -> list:
    """Lines of one phase speed across a plot of linear order and signed frequency: (turns round the planet per unit of ``clock``,
    east positive; its two ends, as fractions of the plot's width and height from the lower left). A wave of order m and frequency f
    has f = m s, so a steeper line is a faster wave. They begin beside m = 0, which has no phase speed, and stay among the
    frequencies shown. None where the axes are others."""
    specs = {lay[a]["coordinate"]: lay[a] for a in ("x", "y") if lay[a] is not None}
    order, freq = specs.get("order"), specs.get("frequency")
    if order is None or freq is None or not (order.get("even") and freq["signed"] and freq["shortest"]):
        return []
    (m0, m1), (f0, f1), unit = order["range"], freq["range"], clock.unit.seconds
    there = freq["positions"][np.isfinite(freq["positions"])]
    slow, fast = float(there.min()), float(there.max())
    wide, high = (1.0 / (m1 - m0), 1.0 / (f1 - f0))          # of an order, and of a frequency, as fractions
    out, speeds = [], set()
    for angle in RAYS:
        s = math.tan(math.radians(angle)) * wide / high * unit
        e = math.floor(math.log10(s))
        speeds.add(min((m * 10.0 ** k for k in (e, e + 1) for m in (1, 2, 5)), key=lambda v: abs(math.log(v / s))))
    for s in (sign * v for v in sorted(speeds) for sign in (1, -1)):
        near, far = (slow, fast) if s > 0 else (-fast, -slow)
        a, b = max(0.5, near * unit / abs(s)), min(m1, far * unit / abs(s))
        if b - a >= 1:
            ends = [((v - m0) * wide, (v * s / unit - f0) * high) for v in (a, b)]
            out.append((s, *(ends if lay["x"] is order else [p[::-1] for p in ends])))
    return out


def ray_mask(lines, pw: int, ph: int, dash: float = 7.0) -> np.ndarray:
    """The dashes of ``rays`` as coverage (ph, pw) from 0 to 255, the first row at the top."""
    y, x = np.mgrid[0:ph, 0:pw] + 0.5
    y = ph - y
    out = np.zeros((ph, pw))
    for _, (x0, y0), (x1, y1) in lines:
        ax, ay, dx, dy = x0 * pw, y0 * ph, (x1 - x0) * pw, (y1 - y0) * ph
        size = math.hypot(dx, dy)
        along = ((x - ax) * dx + (y - ay) * dy) / size
        off = np.abs((x - ax) * dy - (y - ay) * dx) / size
        out = np.maximum(out, np.clip(1.1 - off, 0, 1) * ((along >= 0) & (along <= size) & (along % (2 * dash) < dash)))
    return np.rint(255 * out).astype(np.uint8)


def period_ticks(spec, npx: int, gap: float, clock=Clock()):
    """(pixel, text) of round periods, in the unit of ``clock``, along an axis of frequency and of the ``names`` on it; of a signed
    one, on both sides of 0."""
    d0, d1 = spec["range"]
    signed = spec["signed"]
    groups = [[], [], []]
    unit = clock.unit.seconds
    decades = range(math.floor(math.log10(spec["shortest"] / unit)), math.ceil(math.log10(spec["longest"] / unit)) + 1) if spec["longest"] else ()
    for e in decades:
        for m in (1, 2, 3, 5, 7):
            P = m * 10.0 ** e * unit
            if not 0.9999 * spec["shortest"] <= P <= 1.0001 * spec["longest"]:
                continue
            for sign in (1, -1) if signed else (1,):
                d = sign / P if signed else -math.log(P)
                if min(d0, d1) <= d <= max(d0, d1):
                    groups[0 if m == 1 else 1 if m in (2, 5) else 2].append(((d - d0) / (d1 - d0) * npx, clock.length(P, bare=True) + (" E" if sign > 0 else " W") * signed))
    if clock.unit.id == "s" and gap > 30:              # side by side, "3 × 10⁵" is wider than a number of days
        gap *= 1.4
    still = -d0 / (d1 - d0) * npx if signed else 0     # the fast ones first, which lie apart
    out = []
    for d, text in sorted(spec["names"], key=lambda n: n[1] == "fitted"):
        x = (d - d0) / (d1 - d0) * npx
        if all(abs(x - o[0]) >= gap for o in out):
            out.append((x, text))
    for t in (t for g in groups for t in sorted(g, key=lambda t: -abs(t[0] - still))):
        if all(abs(t[0] - o[0]) >= gap for o in out):
            out.append(t)
    return sorted(out)


def time_power(spec, clock) -> int:
    """The power of ten that the ticks of an axis of time are in: 0, or a multiple of 3 for numbers of six digits and more."""
    top = max(abs(d) for d in spec["range"]) / clock.unit.seconds
    return 3 * math.floor(math.log10(top) / 3) if top >= 1e5 else 0


def ticks(spec, npx: int, max_ticks: int = 8, gap: float = 38, clock=Clock(), alone=False):
    """(pixel, text) ticks along an axis; ``gap``: pixels between those of frequency; times are in the unit of ``clock``, and
    in the power of ten that stands beside the axis (wording.axis_note), or with it where they are ``alone``."""
    c = spec["coordinate"]
    d0, d1 = spec["range"]

    def px(d):
        return (d - d0) / (d1 - d0) * npx

    out = []
    if c == "frequency":
        return (cycle_ticks if spec.get("even") and spec["signed"] else period_ticks)(spec, npx, gap, clock)
    if c in ("longitude", "latitude"):
        wide = abs(d1 - d0)
        step = (60 if c == "longitude" else 30) if wide >= 180 else next((s for s in (30, 15, 10, 5, 2) if wide / s >= 4), 1)
        for v in np.arange(-180, 541, step):
            if min(d0, d1) <= v <= max(d0, d1):
                out.append((px(v), longitude_text((v + 180) % 360 - 180) if c == "longitude" else latitude_text(v)))
    elif c in ("degree", "order"):
        if spec.get("even"):
            step = max(1, round(nice_step((d1 - d0) / npx * 30)))
            return [(px(n), f"{n}") for n in range(0, spec["positions"].size, step)]
        groups = [[], [], [], []]
        for n, d in enumerate(spec["display"]):
            if d >= d0 and not int(str(n)[1:] or 0):       # one digit and zeros
                groups[{0: 0, 1: 0, 2: 1, 5: 1, 3: 2, 7: 2}.get(int(str(n)[0]), 3)].append((px(d), f"{n}"))
        out += spaced(groups, 26)
    elif c == "time":
        e = time_power(spec, clock)
        unit = clock.unit.seconds * 10.0 ** e
        after = f" × {unit_text('', e)}" if e and alone else ""
        t0, t1 = d0 / unit, d1 / unit
        step = nice_step(max(t1 - t0, 1e-9 / 10.0 ** e) / max_ticks)
        out += [(px(k * step * unit), tick_text(k * step, step) + after * bool(k))
                for k in range(math.ceil(t0 / step - 1e-9), math.floor(t1 / step + 1e-9) + 1)]
    elif spec["scale"] == "linear":
        lo, hi = sorted((d0, d1))
        step = nice_step((hi - lo) / max_ticks)
        out += [(px(k * step), tidy(f"{k * step:g}"))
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
            out.append((px(math.log(mant * 10.0 ** e)), power_label(e + math.log10(mant))))
    return out


__all__ = ["build", "crowded", "cycle_power", "ray_mask", "rays", "dial", "frequency_spec", "ticks", "time_power", "value_ticks", "wavelength_ticks", "level_text", "nice_step", "axis_spec", "pixel_map",
           "pixel_bracket", "nearest_bracket", "line_geometry", "log_ticks", "axis_counts", "expanded_count", "SIGMA_SCALES",
           "DEFAULT_BUDGET", "has_vertical", "horizontal_range", "staggered_spec"]
