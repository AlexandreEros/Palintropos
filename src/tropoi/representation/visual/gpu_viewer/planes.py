"""The solenoidal part of the flow in the plane of a plot: any two of longitude, latitude and σ, on the GPU.

What crosses the edges of a grid of cells in the plane is counted, as it is through the whole of the third coordinate that is
shown: a slice, or the integral over its range. With the area element of a sphere of radius a, and pₛ dσ / g the mass over a unit
of area between two σ surfaces, the mass that goes in a second

    east through dφ dσ        pₛ u a dφ dσ / g,
    north through dλ dσ       pₛ v a cos φ dλ dσ / g,
    down through dλ dφ        pₛ σ̇ a² cos φ dλ dφ / g.

What leaves a cell in these three ways, and the change of its pₛ, add up to zero: this is the model's continuity equation. The streamfunction of the
wind has the same without pₛ / g: V and σ̇ themselves, every unit of σ counted alike. The integral over a layer is the solver's,
over the third coordinate a quadrature (every native longitude of a whole circle; Gauss–Legendre points in a part of it, or in
latitude), and along an edge the value in its middle times its length.

ψ is that of the solenoidal part of these transports (helmholtz.py): east or north = +∂ψ/∂σ and down = −∂ψ/∂x in a section, so that it is
the meridional mass streamfunction where the mean over the circle is steady; east = −∂ψ/∂φ and north = +∂ψ/∂λ on a map, so that
it is the ψ of the vorticity where the sphere is whole. Its contours have the flow along them, larger ψ on the right of it on a map
and in a section with σ downward. The two differ, by χ, where air leaves the plane: across a slice of longitude, say.

The part taken off is the least one in the lengths of the plane, a dφ, a cos φ dλ and H dσ / σ. H = R T̄ / g is one length for the
run, T̄ the mean temperature of its mass over the states saved, and a layer is H Δσ / σ thick at its full level, the uppermost one
too, which in truth has no end.

Sides, all for the user to set (``sel["sides"]``): closed, ψ constant and no solenoidal flow across; or open, χ constant and the
flow free to cross. By default the ends of the column are closed and the cuts of a range open. A pole is a point, always closed; the
whole circle of longitude has no sides. ψ is 0 at the first closed side of a section, and has a mean of 0 over a map without one.

Means are of the transports, state by state, before the solution, which is linear in them. On an axis of pressure or height, ψ is
found on σ and drawn where the surfaces lie, at their mean pₛ and temperature.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import cupy as cp
import numpy as np

from . import columns, helmholtz, surfaces
from .catalog import CONTINUITY, QUANTITIES, SelectionError, directed, faces_shown, layer_weights, unavailable
from .helmholtz import CLOSED, OPEN, PERIODIC

SPACE = ("longitude", "latitude", "vertical")
#: names of the two sides of each coordinate, in the order of ``sel["sides"]``
SIDES = dict(longitude=("west", "east"), latitude=("south", "north"), vertical=("top", "bottom"))
#: edges of the grid to the shortest wave of the archive, along a circle, and their least and greatest number
PER_WAVE, FEWEST, MOST = 12, 48, 512
#: Gauss–Legendre points of the third coordinate to the shortest wave in its range, and the fewest
POINTS_PER_WAVE, FEW_POINTS = 4, 8


@dataclass
class _PlanePlan:
    """What a streamfunction in a plane was made from (the window asks a plan for these)."""
    q: object
    coords: dict
    notes: list = field(default_factory=list)
    tptr: np.ndarray | None = None
    mass_plan: None = None
    column: None = None
    grid: object = None                # the :class:`_Grid`, and the transports, for the checks
    along: tuple = ()


@dataclass
class _Grid:
    one: str                           # the coordinate of the first index of ψ: longitude, or latitude in its section
    two: str                           # latitude on a map, else vertical
    third: str
    corners: tuple                     # degrees, degrees or σ
    ends: tuple                        # for each of the two, its sides
    points: np.ndarray                 # of the third coordinate, for a section: degrees
    weights: np.ndarray                # radians
    H: float


def refusal(info, sel) -> str:
    """Why ``sel`` has no plane with a streamfunction of its flow; empty when it has."""
    if directed(sel):
        return "it is drawn in a plane of longitude, latitude or σ, not of wavenumbers"
    if "frequency" in sel:
        return "it is of the flow at one time or its mean, not of its oscillations"
    if "anomaly" in sel:
        return "it belongs to the whole flow in the plane"
    if sel.get("weighting"):
        return "it is integrated over the third coordinate, with pₛ in it or without: it has no pₛ weights to add"
    roles = {c: (sel.get(c) or dict(role="none"))["role"] for c in ("time", *SPACE)}
    if sum(roles[c] in ("x", "y") for c in SPACE) != 2:
        return "it belongs to a plane: give the two axes to two of longitude, latitude and " + ("σ" if not surfaces.surface(sel) else surfaces.surface(sel))
    for c in ("time", *SPACE):
        if roles[c] == "reduce" and sel[c].get("op", "mean") != "mean":
            return f"it is of a slice or a mean, not of a {sel[c]['op']} over {c if c != 'vertical' else 'σ'}"
    if roles["vertical"] not in ("x", "y") and surfaces.surface(sel):
        return "a surface of constant pressure or height can meet the ground: on σ the plane is whole"
    if roles["longitude"] == "reduce" and not info.quadrature:
        return "this archive's native grid has no parallels to take a mean round"
    return ""


def span(sel, c, whole):
    """(first, last) of the coordinate, a longitude range eastward from its first."""
    part = sel[c]
    if part.get("first") is None or part.get("last") is None:
        return whole
    a, b = float(part["first"]), float(part["last"])
    if c != "longitude":
        a, b = sorted((a, b))
        return max(a, whole[0]), min(b, whole[1])
    width = (b - a) % 360.0
    return whole if width == 0 or width > 360 - 1e-9 else (a, a + width)


def sides_of(sel, c, ends, whole) -> tuple:
    """The two sides of the coordinate: as ``sel`` says, else closed at the ends of the column and open at a cut."""
    if c == "longitude" and ends[1] - ends[0] >= 360 - 1e-9:
        return PERIODIC, PERIODIC
    asked = tuple((sel.get("sides") or {}).get(c, (None, None)))
    if len(asked) != 2 or not set(asked) <= {None, CLOSED, OPEN}:
        raise SelectionError(f"the sides of {c} are two, each closed or open")
    real = tuple(c != "longitude" and abs(a - b) < 1e-9 for a, b in zip(ends, whole))
    return tuple(CLOSED if r and c == "latitude" else a or (CLOSED if r else OPEN) for a, r in zip(asked, real))


def scale_height(eng) -> float:
    """H = R T̄ / g (m), T̄ the mean over the sphere, the mass of a column over uniform pₛ, and the saved states."""
    if "plane H" not in eng._bounds:
        info = eng.info
        rows = info.fields["temperature"]
        with eng.stream:
            mean = eng.arch.A[:, rows["row0"]:rows["row0"] + rows["count"], 0].real.mean(axis=0)
        T = float(np.diff(info.interfaces) @ eng.fetch(mean).astype(np.float64)) / math.sqrt(4 * math.pi)
        eng._bounds["plane H"] = float(info.gas_constant) * T / float(info.gravity) if info.gas_constant and info.gravity else 1.0e4
    return eng._bounds["plane H"]


def _count(info, degrees):
    return int(np.clip(math.ceil(PER_WAVE * info.l_max * degrees / 360.0), FEWEST, MOST))


def _quadrature(info, sel, c):
    """(points in degrees, weights in radians) over the third coordinate of a section; a slice stands for a degree."""
    part = sel[c]
    if part["role"] == "fixed":
        return np.array([float(part["value"])]), np.array([math.radians(1.0)])
    a, b = span(sel, c, (-90.0, 90.0) if c == "latitude" else (-180.0, 180.0))
    if c == "longitude" and b - a >= 360 - 1e-9:
        return np.arange(info.nlon) * 360.0 / info.nlon, np.full(info.nlon, 2 * math.pi / info.nlon)
    x, w = np.polynomial.legendre.leggauss(max(FEW_POINTS, math.ceil(POINTS_PER_WAVE * info.l_max * (b - a) / 360.0)))
    return a + (x + 1) * (b - a) / 2, w * math.radians(b - a) / 2


def make_grid(eng, sel) -> _Grid:
    """The cells of the plane ``sel`` shows and what lies across it."""
    info, whole = eng.info, dict(longitude=(-180.0, 180.0), latitude=(-90.0, 90.0), vertical=(0.0, 1.0))
    third = next(c for c in SPACE if sel[c]["role"] not in ("x", "y"))
    one, two = (c for c in SPACE if c != third)
    corners, ends = [], []
    for c in (one, two):
        part = sel[c] if not (c == "vertical" and surfaces.surface(sel)) else {}       # a range of heights is one of the picture
        a, b = span({c: part}, c, whole[c])
        if not b > a:
            raise SelectionError(f"the range of {c if c != 'vertical' else 'σ'} is empty")
        ends.append(sides_of(sel, c, (a, b), whole[c]))
        if c == "vertical":
            corners.append(faces_shown(info.interfaces, part))
        else:
            n = _count(info, b - a)
            corners.append(a + np.arange(n + (ends[-1][0] != PERIODIC)) * (b - a) / n)
    points, weights = (None, None) if third == "vertical" else _quadrature(info, sel, third)
    return _Grid(one, two, third, tuple(corners), tuple(ends), points, weights, scale_height(eng))


def _lengths(info, g):
    """The two coordinates for the solver (helmholtz.side), in units of a for a map."""
    x, y = g.corners
    per = g.ends[0][0] == PERIODIC
    dx = np.full(x.size, math.radians(360.0 / x.size)) if per else np.radians(np.diff(x))
    if g.third == "vertical":                      # a cos φ dλ and a dφ: their ratio is one factor of φ
        dy, cos = np.radians(np.diff(y)), np.cos(np.radians(y))
        with np.errstate(divide="ignore"):
            across = np.where(np.abs(y) > 90 - 1e-9, np.inf, helmholtz.halves(dy) / np.maximum(cos, 1e-300))
        return helmholtz.side(dx, helmholtz.halves(dx, per), g.ends[0]), helmholtz.side(dy / np.cos(np.radians((y[1:] + y[:-1]) / 2)), across, g.ends[1])
    along = info.radius * (1.0 if g.one == "latitude" else float((np.cos(np.radians(g.points)) * g.weights).sum() / g.weights.sum()))
    full = (y[1:] + y[:-1]) / 2
    thick = g.H * np.diff(y) / full
    return helmholtz.side(along * dx, helmholtz.halves(along * dx, per), g.ends[0]), helmholtz.side(thick, helmholtz.halves(thick), g.ends[1])


def _solver(eng, g):
    key = ("plane", g.one, g.two, g.ends, *(tuple(c.round(9)) for c in g.corners), () if g.points is None else tuple(g.points.round(9)), g.H)
    kept = eng._bounds.setdefault("solvers", {})
    if key not in kept:
        while len(kept) >= 8:
            kept.pop(next(iter(kept)))
        kept[key] = helmholtz.solver(*_lengths(eng.info, g), cp, cp.float64)
    return kept[key]


class _Fields:
    """The synthesised parts of the transports at one set of points, for every saved state in turn."""

    def __init__(self, eng, sel, names, lat, lon, interpolate_time):
        from .engine import make_plan
        self.eng, self.names = eng, names
        levels = dict(role="reduce", op="max") if sel["vertical"]["role"] in ("x", "y") else sel["vertical"]
        time = dict(sel["time"], op="max") if sel["time"]["role"] == "reduce" else sel["time"]           # every state a sample
        base = dict(time=time, latitude=dict(role="y"), longitude=dict(role="x"), **({"band": sel["band"]} if "band" in sel else {}))
        self.plans = [make_plan(eng.info, dict(base, quantity=n, vertical=levels if QUANTITIES[n].levels else dict(role="none")),
                                dict(latitude=lat, longitude=lon), interpolate_time) for n in names]
        self.setups = [eng._setup(p) for p in self.plans]
        self.states = self.setups[0]["nT"]
        self.per_t = sum(x["per_t"] for x in self.setups) + 16 * eng.info.nlev * len(lat) * len(lon)

    def __call__(self, t0, nt):
        return columns.fields(self.eng, self.setups, self.names, (), t0, nt, lambda name: None)


def transports(eng, sel, g, mass, interpolate_time=False):
    """(along1, along2, plan of a field) of the plane ``g``: float32, kg/s or m²/s, of the slice or over the range."""
    from .engine import time_cell_weights
    info, a = eng.info, eng.info.radius
    unit = a / float(info.gravity) if mass else a                # times a length
    x, y = g.corners
    per = g.ends[0][0] == PERIODIC
    dx = 360.0 / x.size if per else np.diff(x)
    x_mid = x + dx / 2 if per else (x[1:] + x[:-1]) / 2
    dx = np.radians(np.broadcast_to(dx, x_mid.shape))
    also = ("ln_ps",) * mass
    up = lambda v: eng.up(np.ascontiguousarray(v, dtype=np.float32))[0]                    # noqa: E731
    if g.third == "vertical":
        y_mid, dy = (y[1:] + y[:-1]) / 2, np.radians(np.diff(y))
        part = sel["vertical"]
        depth = 1.0
        if part["role"] == "reduce":
            ends = info.interfaces[[0, -1]] if part.get("first") is None else (part["first"], part["last"])
            depth = float(layer_weights(info.interfaces, *ends).sum())       # the mean over σ, times its range
        sets = [_Fields(eng, sel, ("u", *also), y_mid, x, interpolate_time), _Fields(eng, sel, ("v", *also), y, x_mid, interpolate_time)]
        by = [up(unit * depth * dy)[:, None], up(unit * depth * np.cos(np.radians(y)))[:, None] * up(dx)]

        def crossed(which, f):
            flow = f["uv"[which]][:, 0]
            return (flow * cp.exp(f["ln_ps"][:, 0]) if mass else flow) * by[which]
    else:
        meridional = g.one == "latitude"                          # else the plane of longitude and σ
        flow = "v" if meridional else "u"
        faces = info.interfaces
        parts = columns.above(faces, y)
        layers = np.diff(parts, axis=0)                           # the part of each native layer between two corners
        cos = np.cos(np.radians(x if meridional else g.points))
        first = unit * g.weights if not meridional else unit * g.weights[None, :] * cos[:, None]
        if meridional:
            area = unit * a * (np.sin(np.radians(x[1:])) - np.sin(np.radians(x[:-1])))[:, None] * g.weights[None, :]
        else:
            area = unit * a * dx[None, :] * (cos * g.weights)[:, None]
        ways = [(x, g.points), (x_mid, g.points)]
        lat_lon = ways if meridional else [w[::-1] for w in ways]
        sets = [_Fields(eng, sel, (flow, *also), *lat_lon[0], interpolate_time),
                _Fields(eng, sel, (*CONTINUITY, *also), *lat_lon[1], interpolate_time)]
        by = [up(first if meridional else first[:, None] * np.ones(x.size)), up(area)]
        weights = [layers, columns.upward(faces, y)]
        axis = 3 if meridional else 2

        def crossed(which, f):
            X = f[flow] if which == 0 else columns.continuity(f)[0]
            X = columns.over_layers(eng, weights[which], X)
            return ((X * cp.exp(f["ln_ps"]) if mass else X) * by[which]).sum(axis=axis)                # (t, σ, x)
    out = []
    t = sel["time"]
    for which, s in enumerate(sets):
        w = None
        if t["role"] == "reduce":
            w = time_cell_weights(s.plans[0].coords["time"].positions)
            w = np.full(s.states, 1.0 / s.states) if w is None else w / w.sum()
        nt, total = max(1, min(s.states, eng.CHUNK_BYTES // max(s.per_t, 1))), None
        for t0 in range(0, s.states, nt):
            n = min(nt, s.states - t0)
            F = crossed(which, s(t0, n))
            F = F[0] if w is None else (F * up(w[t0:t0 + n])[:, None, None]).sum(axis=0)
            total = F if total is None else total + F
        out.append(total.T)
    return out[0], out[1], sets[0].plans[0]


def solve(eng, sel, mass, interpolate_time=False):
    """(ψ at the corners, float64; the grid; the transports; plan of a field)."""
    g = make_grid(eng, sel)
    one, two, plan = transports(eng, sel, g, mass, interpolate_time)
    psi = _solver(eng, g)(one.astype(cp.float64), two.astype(cp.float64))
    if g.third == "vertical":                       # ψ with u = −∂ψ/∂φ, as that of the vorticity
        psi = -psi
        poles = [abs(abs(v) - 90) < 1e-9 for v in g.corners[1][[0, -1]]]
        if all(p or e == OPEN for p, e in zip(poles, g.ends[1])) and CLOSED not in g.ends[0]:
            per = g.ends[0][0] == PERIODIC
            w1 = np.ones(g.corners[0].size) if per else helmholtz.halves(np.diff(g.corners[0]))
            w2 = helmholtz.halves(np.diff(g.corners[1])) * np.cos(np.radians(g.corners[1]))
            psi = psi - eng.up(w1 / w1.sum())[0] @ psi @ eng.up(w2 / w2.sum())[0]
    return psi, g, (one, two), plan


def evaluate(eng, sel, points=None, interpolate_time=False):
    """(values (y, x), plan) of a streamfunction in the plane of the two axes of ``sel``; ``points`` as for the engine."""
    from .engine import CoordPlan
    q, info, points = QUANTITIES[sel["quantity"]], eng.info, points or {}
    why = unavailable(info, q.id) or refusal(info, sel)
    if why:
        raise SelectionError(f"{q.name}: {why}")
    kind = surfaces.surface(sel)
    with eng.stream:
        psi, g, along, part = solve(eng, sel, q.id == "flux_streamfunction", interpolate_time)
        out = {}
        for axis, c in enumerate((g.one, g.two)):
            if c == "vertical":
                out[c] = np.asarray(g.corners[1] if not kind else points[c], dtype=np.float64)
                continue
            out[c] = np.asarray(points[c], dtype=np.float64)
            x = g.corners[axis]
            to = out[c]
            if c == "longitude" and g.ends[axis][0] != PERIODIC:
                to = x[0] + (to - x[0] + 1e-9) % 360.0 - 1e-9
            P = helmholtz.interpolation(x, to, 360.0 if g.ends[axis][0] == PERIODIC else None)
            if g.ends[axis][0] != PERIODIC:
                P[(to < x[0] - 1e-6) | (to > x[-1] + 1e-6)] = np.nan
            P = eng.up(P)[0]
            psi = P @ psi if axis == 0 else psi @ P.T
        V = psi.T.astype(cp.float32)                              # (second, first)
        if kind:
            V = _placed(eng, sel, g, kind, V, out)
        if sel[g.one]["role"] == "y":
            V = V.T
        V = cp.ascontiguousarray(V)
    coords = {"time": part.coords["time"]}
    if coords["time"].role == "reduce":
        coords["time"] = replace(coords["time"], op="mean")
    for c in SPACE:
        r = sel[c]["role"]
        coords[c] = CoordPlan(r, n=out[c].size, positions=out[c]) if c in out else CoordPlan(r, op="mean" if r == "reduce" else None, positions=g.points)
    return V, _PlanePlan(q, coords, _notes(sel, g, kind), part.tptr, grid=g, along=along)


def _notes(sel, g, kind) -> list:
    said = []
    for c, ends in ((g.one, g.ends[0]), (g.two, g.ends[1])):
        if ends[0] != PERIODIC:
            said.append(f"{SIDES[c][0]} {ends[0]}, {SIDES[c][1]} {ends[1]}")
    out = ["sides: " + "; ".join(said) if said else "no sides"]
    third = sel[g.third]["role"]
    if g.third != "vertical":
        out.append(f"through {'a degree of' if third == 'fixed' else 'the range of'} {g.third}")
        out.append(f"lengths a dφ, a cos φ dλ and H dσ/σ, H = {g.H / 1e3:.3g} km")
    elif third == "reduce":
        out.append("integrated over the range of σ")
    else:
        out.append("for a unit of σ")
    if kind:
        out.append(f"found on σ, drawn at the {kind} of its surfaces" + (" in their mean" if "reduce" in (third, sel["time"]["role"]) else ""))
    return out


def _placed(eng, sel, g, kind, V, out):
    """ψ (σ corners, x) on the surfaces of pressure or height ``out["vertical"]``, through the pₛ and temperature of each column of the section."""
    from .engine import _flat
    info, up, first = eng.info, eng.up, g.one
    base = {**{k: v for k, v in sel.items() if k not in ("sides", "band")}, first: dict(role="x")}
    points = {first: out[first]}

    def at(name, vertical):
        t = {} if name != "terrain" else dict(time=dict(role="fixed", index=0))
        return eng.evaluate(dict(base, quantity=name, vertical=vertical, **t), points)[0]
    none = np.uint64(0)
    lps, T, below, target = cp.log(at("surface_pressure", dict(role="none"))), none, none, out["vertical"]
    if kind == "height":
        T = at("temperature", dict(role="y"))
        below = up((float(info.gas_constant) * columns.below_weights(info.interfaces)).astype(np.float32))[0] @ T
        below = below + at("terrain", dict(role="none")) * np.float32(info.gravity)
        target = target * float(info.gravity)
    W = cp.empty((target.size, V.shape[1]), dtype=cp.float32)
    face, to = up(np.asarray(info.interfaces, np.float32), np.asarray(target, np.float32))
    columns._kernel(eng)(_flat(W.size, 128), (128,), (V, lps, T, below, np.float32(info.gas_constant or 0.0), np.int64(1), np.int32(info.nlev), face,
                                                      np.int64(V.shape[1]), to, np.int32(target.size), W))
    return W


__all__ = ["SIDES", "SPACE", "refusal", "make_grid", "transports", "solve", "evaluate", "scale_height"]
