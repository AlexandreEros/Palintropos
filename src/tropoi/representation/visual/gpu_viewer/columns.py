"""The vertical motion of a saved state, and the meridional mass streamfunction: quantities formed column by column.

A saved state of the primitive equations holds no vertical velocity. It follows from continuity, by the solver's own sums
(``temporal/tendencies/PRIMITIVE_EQUATIONS.md``; the CPU reference is ``diagnostics.pe_continuity``). In each layer k

    G = δ + V · ∇ln pₛ,        σ̇(s) = s Σ G Δσ − Σ G |layer above s|,

the first sum over the whole column and the second over what lies above s: σ̇ is 0 at σ = 0 and σ = 1, and linear in σ within a
layer. It is a sum over the layers with fixed weights (:func:`above`), exact at any σ. From it

    ω = Dp/Dt = pₛ (σ̇ + σ D ln pₛ/Dt) = pₛ (σ V · ∇ln pₛ − Σ G |layer above|)                          at the full levels,
    w = Dz/Dt = (∂Φ/∂t + V · ∇Φ − R T σ̇ / σ) / g,   z = Φ / g,                                         at the full levels,

with Φ the model's hydrostatic sum and its gradient taken along σ, at the σ where that sum places the level
(``SigmaGrid.hydrostatic_full_levels``), and ∂Φ/∂σ = −R T / σ, exact in its isothermal layers.

All of these but ∂Φ/∂t come from one state. That term needs the heating, which is not saved, so it is found from the states
beside it: the three-point difference for uneven times. What changes within two of their intervals is not in it, and a cycle of
exactly that kind, the day of the planet, would come out as another one; where the saved states cannot tell the day (fewer than
two in each), the term is left out and the notes say so. A mean over time has no such trouble: the mean of ∂Φ/∂t over a
range is the difference of its two ends over its length, whatever happened between.

The meridional mass streamfunction is Ψ(φ, σ) = (2πa cos φ / g) Σ [pₛ v] |layer above σ|, [ ] the mean of the product round the
parallel, at each time before any mean over time (``pe_structure.mass_streamfunction``). Ψ > 0 where the flow above goes north. Its
value at σ = 1 is the net flow through the parallel; it is not forced to 0.

Everything here is formed from the synthesised fields at each sample and then reduced like any other quantity. On a surface of
constant pressure or height, what lies at the interfaces is linear in σ between them and the height of a σ is that of an
isothermal layer, as in ``pe_continuity``; the rest is linear in ln σ between levels, as everywhere (surfaces.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import cupy as cp
import numpy as np

from tropoi.spatial.sigma_coordinate import SigmaGrid, hydrostatic_geopotential

from . import surfaces
from .catalog import (NO_SURFACE_MEAN, QUANTITIES, SelectionError, faces_shown, has_vertical, unavailable)
from .terrain import hydrostatic_weights

_SRC = r"""
// Values at the interfaces, A[t][j][i], at the surfaces ``at``: V[t][p][i], linear in sigma between two of the K + 1 interfaces ``face``.
// Pressures: at = p, and lps = ln p_s. Heights: at = g z, T[t][k][i] the temperature, B[t][k][i] the geopotential of the interface
// below layer k. A sample without a value is a NaN with the code of surfaces.py: 1 below the ground.
extern "C" __global__ void at_surface(const float* __restrict__ A, const float* __restrict__ lps, const float* __restrict__ T,
        const float* __restrict__ B, float gas, long long nt, int K, const float* __restrict__ face, long long nI,
        const float* __restrict__ at, int nP, float* __restrict__ V)
{
    long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x + (long long)blockIdx.y * gridDim.x * blockDim.x;
    if (id >= nt * nP * nI) return;
    long long tp = id / nI, i = id - tp * nI, t = tp / nP;
    float x = at[tp - t * nP], s;
    if (T) {
        const float* b = B + t * K * nI + i;
        if (x < b[(K - 1) * nI]) { V[id] = __int_as_float(0x7fc00000 | 1); return; }
        int lo = -1, hi = K - 1;                      // the layer whose lower interface is the first not above x
        while (hi - lo > 1) { int m = (lo + hi) / 2; if (x < b[m * nI]) lo = m; else hi = m; }
        s = face[hi + 1] * expf(fminf(0.f, (b[hi * nI] - x) / (gas * T[(t * K + hi) * nI + i])));
    } else {
        s = x * expf(-lps[t * nI + i]);
        if (s > 1.f) { V[id] = __int_as_float(0x7fc00000 | 1); return; }
    }
    int lo = 0, hi = K;
    while (hi - lo > 1) { int m = (lo + hi) / 2; if (face[m] <= s) lo = m; else hi = m; }
    const float* a = A + (t * (K + 1) + lo) * nI + i;
    V[id] = a[0] + (s - face[lo]) / (face[lo + 1] - face[lo]) * (a[nI] - a[0]);
}
"""


@dataclass
class _Column:
    """How a plan's samples are formed: the plans of the parts, and the weights of the layers."""
    parts: dict                        # name -> engine.Plan, every level a sample of its own
    taps: np.ndarray                   # (samples, native samples): the vertical samples from the levels or the interfaces
    still: tuple = ()                  # parts that do not change, read once
    kind: str = ""                     # "pressure" or "height" where the samples are on such surfaces
    at: np.ndarray | None = None       # the surfaces: p, or g z
    cos: np.ndarray | None = None      # cos(latitude) of the rows
    terms: tuple = ("tendency", "slope", "sigma")          # those of w that enter
    notes: list = field(default_factory=list)


def above(faces, at) -> np.ndarray:
    """(positions, layers): the thickness in σ of the part of each layer that lies above each position."""
    faces, at = np.asarray(faces, dtype=np.float64), np.atleast_1d(np.asarray(at, dtype=np.float64))
    return np.clip(at[:, None] - faces[None, :-1], 0.0, np.diff(faces)[None, :])


def upward(faces, at) -> np.ndarray:
    """(positions, layers): the weights of G in σ̇ at each position."""
    return np.atleast_1d(np.asarray(at, dtype=np.float64))[:, None] * np.diff(faces)[None, :] - above(faces, at)


def solar_day(sky) -> float | None:
    """The period of the light at one place (s); None where it has none, or the run does not tell."""
    if not sky.turning or sky.locked:
        return None
    rate = abs(sky.light.rotation.angular_speed - sky.light.mean_motion)
    return 2 * math.pi / rate if rate > 0 else None


def derivative(times):
    """(states, weights), both (times, 3 or fewer): ∂/∂t at each saved time as a sum over it and its two neighbours, second order
    for uneven times."""
    t = np.asarray(times, dtype=np.float64)
    S = t.size
    near = np.tile(np.arange(S), (S, 1)) if S < 3 else np.clip(np.arange(S) - 1, 0, S - 3)[:, None] + np.arange(3)
    x = t[near]
    if S < 3:
        return near, np.tile([-1.0, 1.0], (S, 1)) / (t[-1] - t[0])
    w = [(2 * t - x[:, b] - x[:, c]) / ((x[:, a] - x[:, b]) * (x[:, a] - x[:, c])) for a, b, c in ((0, 1, 2), (1, 0, 2), (2, 0, 1))]
    return near, np.stack(w, axis=1)


def _tendency(info, plan, sel):
    """(taps in time of ∂/∂t for each sample of ``plan``, what to say of them); None where the states cannot tell it."""
    times, t = info.times, sel["time"]
    if times.size < 2:
        return None, "without ∂z/∂t: one state"
    # the mean of a derivative is the change between the ends only where the samples stay at their σ
    if not surfaces.surface(sel) and t["role"] == "reduce" and t.get("op", "mean") == "mean" and (last := int(t.get("last", times.size - 1))) > (first := int(t.get("first", 0))):
        n, span = plan.tptr.size - 1, times[last] - times[first]
        taps = (np.arange(n + 1) * 2, np.tile([first, last], n), np.tile([-1.0 / span, 1.0 / span], n))
        return taps, "∂z/∂t from the ends"
    used = np.unique(plan.ts)
    near = np.unique(np.clip(np.concatenate([used - 1, used, used + 1]), 0, times.size - 1))
    dt, day = float(np.diff(times[near]).max()), solar_day(info.sky)
    if day is not None and dt >= day / 2:
        return None, f"without ∂z/∂t: states {dt / day:.2g} solar days apart"
    base = max(int(near[0]) - 1, 0)                  # the states the differences reach, not the whole run
    reach, D = derivative(times[base:int(near[-1]) + 2])
    ptr, ts, tw = [0], [], []
    for a, b in zip(plan.tptr[:-1], plan.tptr[1:]):
        at = plan.ts[a:b] - base
        hit, back = np.unique(reach[at], return_inverse=True)
        row = np.bincount(back.ravel(), (np.asarray(plan.tw[a:b], dtype=np.float64)[:, None] * D[at]).ravel())
        ts.extend((hit + base).tolist())
        tw.extend(row.tolist())
        ptr.append(len(ts))
    x = 2 * math.pi * dt / day if day else 0.0
    said = "∂z/∂t from states " + (f"{day / dt:.3g} to a solar day ({100 * math.sin(x) / x:.0f} % of a daily cycle)" if day else "nearby")
    return (ptr, ts, tw), said


def make_plan(info, sel, points=None, interpolate_time=False, terms=_Column.terms):
    """The engine's plan of a quantity formed column by column (``formed``); ``sel`` is the engine's (engine.make_plan)."""
    from .engine import CoordPlan
    from .engine import make_plan as plan_of
    q, v, kind = QUANTITIES[sel["quantity"]], sel.get("vertical") or dict(role="none"), surfaces.surface(sel)
    if why := unavailable(info, q.id):
        raise SelectionError(f"{q.name}: {why}")
    if q.plane:
        raise SelectionError(f"{q.name}: it belongs to a plane of two coordinates in space")
    if v["role"] == "none":
        raise SelectionError(f"{q.name} has a vertical coordinate: give it a role")
    zonal = q.id == "mass_streamfunction"
    if zonal:
        h = sel["longitude"]
        if h["role"] != "reduce" or h.get("op", "mean") != "mean" or h.get("first") is not None and (h["last"] - h["first"]) % 360 != 0:
            raise SelectionError(f"{q.name}: it is of the mean over the whole circle of longitude")
    if zonal and sel.get("weighting"):
        raise SelectionError(f"{q.name}: it is a flow of mass already, with no pₛ weights to add")
    if kind and sel.get("weighting"):
        raise SelectionError(f"{q.name}: pₛ weights belong to σ layers")
    if kind and v["role"] == "reduce":
        raise SelectionError(f"{q.name}: {NO_SURFACE_MEAN.format(kind)}")
    own = {k: s for k, s in sel.items() if k != "anomaly"}
    whole = {**own, "vertical": dict(role="reduce", op="max")}         # every level a sample of its own
    base = plan_of(info, {**(whole if kind or q.faces else own), "quantity": "delta"}, points, interpolate_time, allow_fold=False)
    names = [n for n in q.formed if not (info.terrain.flat and n.startswith("terrain"))]
    if kind == "height":
        names += [n for n in ("temperature", "terrain") if n not in names]
    if kind and "ln_ps" not in names:
        names.append("ln_ps")
    parts = {}
    for name in names:
        part = {k: s for k, s in {**whole, "quantity": name}.items() if k != "weighting"}
        if not has_vertical(info, QUANTITIES[name]):
            part["vertical"] = dict(role="none")
        if name.startswith("terrain"):
            part["time"] = dict(role="fixed", index=0)
            part.pop("band", None)
        parts[name] = plan_of(info, part, points, interpolate_time, allow_fold=False)
    c = _Column(parts, None, tuple(n for n in names if n.startswith("terrain")), kind, cos=np.sqrt(1 - parts["v"].lat_x ** 2), terms=terms)
    coords, faces = dict(base.coords), info.interfaces
    if "thickness" in parts:
        taps, said = _tendency(info, base, sel) if "tendency" in terms else (None, "without ∂z/∂t")
        c.notes.append(said)
        if taps is None:
            del parts["thickness"]
        else:
            ptr, ts, tw = (np.asarray(a, d) for a, d in zip(taps, (np.int32, np.int32, np.float32)))
            parts["thickness"] = replace(parts["thickness"], tptr=ptr, ts=ts, tw=tw)
    notes = [n for n in base.notes if q.faces is False and not kind or not n.startswith("vertical")]
    if kind:
        at = np.atleast_1d(np.asarray(v[kind] if v["role"] == "fixed" else points["vertical"], dtype=np.float64))
        if not np.isfinite(at).all() or kind == "pressure" and (at <= 0).any():
            raise SelectionError("a pressure must be positive" if kind == "pressure" else "a height must be finite")
        c.at = at if kind == "pressure" else at * float(info.gravity)
        c.taps = np.eye(info.nlev + q.faces)
        coords["vertical"] = CoordPlan(v["role"], n=at.size, positions=at)
        notes.append(f"{kind}: linear in {'σ between interfaces' if q.faces else 'ln σ between levels'}, at every sample before any mean")
    elif q.faces:
        coords["vertical"] = _between(faces, v, CoordPlan)
        c.taps = _weights(faces, coords["vertical"].positions)
        if v["role"] == "reduce" and v.get("op", "mean") == "mean":
            notes.append(f"vertical mean: linear in σ between the interfaces, over {coords['vertical'].n} layers")
    else:
        K = info.nlev
        c.taps = np.zeros((base.kptr.size - 1, K))
        for j, (a, b) in enumerate(zip(base.kptr[:-1], base.kptr[1:])):
            np.add.at(c.taps[j], base.kl[a:b], np.where(base.kmask[j], np.nan, base.kw[a:b]))
            c.taps[j, :] = np.nan if base.kmask[j] else c.taps[j]
    if zonal:
        coords["longitude"] = CoordPlan("reduce", op="mean", fold=True, n=1)
        notes.append("[pₛ v]: the product at every native longitude, then its mean")
    out = replace(base, q=q, coords=coords, notes=notes + c.notes, column=c, band=None)
    if "anomaly" in sel:
        if zonal:
            raise SelectionError(f"{q.name}: it is of the mean round each parallel")
        out.parallel = make_plan(info, {**{k: s for k, s in own.items() if k != "weighting"}, "longitude": dict(role="reduce", op="max")},
                                 points, interpolate_time, terms)
    return out


def _between(faces, v, CoordPlan):
    """The vertical samples of what is linear in σ between the interfaces."""
    if v["role"] == "fixed":
        s = float(faces[int(v["level"])]) if "level" in v else float(v["sigma"])
        return CoordPlan("fixed", positions=np.array([s]))
    ends = faces_shown(faces, v)
    if v["role"] == "reduce" and v.get("op", "mean") == "mean":
        if ends.size < 2:
            raise SelectionError("no part of a layer lies in the range")
        thick = np.diff(ends)                        # the mean of a line over a layer is its value in the middle
        return CoordPlan("reduce", op="mean", n=thick.size, positions=(ends[1:] + ends[:-1]) / 2, weights=thick / thick.sum())
    return CoordPlan(v["role"], op=v.get("op") if v["role"] == "reduce" else None, n=ends.size, positions=ends)


def _weights(faces, at):
    """(positions, interfaces): linear interpolation in σ; NaN outside the column."""
    at, W = np.asarray(at, dtype=np.float64), np.zeros((len(at), faces.size))
    k = np.clip(np.searchsorted(faces, at, side="right") - 1, 0, faces.size - 2)
    w = (at - faces[k]) / (faces[k + 1] - faces[k])
    j = np.arange(at.size)
    W[j, k], W[j, k + 1] = 1 - w, w
    W[(at < 0) | (at > 1)] = np.nan
    return W


def at_one_longitude(plan):
    """``plan`` with a single longitude taken as a mean over it: the same sum, as a matrix product over the coefficients
    in place of one sum over degree for every order."""
    return replace(plan, lon_avg=True) if plan.lon_rad.size == 1 and not plan.lon_fold else plan


def prepared(eng, plan) -> list:
    """The parts of ``plan``, set up for :func:`samples`."""
    setups = [eng._setup(at_one_longitude(p)) for p in plan.column.parts.values()]
    x = dict(setups[0], formed=plan, names=list(plan.column.parts))
    size = plan.lat_x.size * plan.lon_rad.size
    x["per_t"] += 4 * size * (5 * eng.info.nlev + 2 * plan.column.taps.shape[0])           # what is formed on the way
    if plan.parallel is not None:
        x["round"] = prepared(eng, plan.parallel)
        x["per_t"] += sum(s["per_t"] for s in x["round"])
    return [x, *setups[1:]]


def fields(eng, setups, names, still, t0, nt, mark) -> dict:
    """The parts at the saved-state samples t0 .. t0 + nt, each [t, level, lat, lon]."""
    return {n: eng._chunk(x, 0 if n in still else t0, 1 if n in still else nt, mark) for n, x in zip(names, setups)}


def over_layers(eng, M, X):
    """(t, samples, lat, lon): the sums over the layers of ``X`` with the weights ``M`` (samples, layers)."""
    out = eng.up(np.asarray(M, np.float32))[0] @ X.reshape(X.shape[0], X.shape[1], -1)
    return out.reshape(X.shape[0], -1, *X.shape[2:])


def continuity(f):
    """(G, V · ∇ln pₛ) in each layer."""
    advected = f["u"] * f["ln_ps_x"] + f["v"] * f["ln_ps_y"]
    return f["delta"] + advected, advected


def _formed(eng, q, c, f):
    """The quantity at its native vertical samples through ``taps``."""
    info, taps = eng.info, c.taps
    faces, grid = info.interfaces, SigmaGrid(tuple(float(s) for s in info.interfaces))
    if q.id == "mass_streamfunction":
        flux = (cp.exp(f["ln_ps"]) * f["v"]).mean(axis=3, keepdims=True)
        X = over_layers(eng, taps @ above(faces, faces), flux)
        return X * eng.up((2 * math.pi * info.radius / info.gravity * c.cos).astype(np.float32))[0][:, None]
    G, advected = continuity(f)
    if q.id == "sigma_dot":
        return over_layers(eng, taps @ upward(faces, faces), G)
    if q.id == "omega":
        full = np.asarray(info.full_levels, dtype=np.float64)
        return cp.exp(f["ln_ps"]) * (over_layers(eng, taps * full, advected) - over_layers(eng, taps @ above(faces, full), G))
    place, X = np.asarray(grid.hydrostatic_full_levels), None
    if "slope" in c.terms:
        ex, ey = f["thickness_x"], f["thickness_y"]
        if "terrain_x" in f:
            g = np.float32(info.gravity)
            ex, ey = ex + g * f["terrain_x"], ey + g * f["terrain_y"]
        X = f["u"] * ex + f["v"] * ey
    if "sigma" in c.terms:
        rise = -np.float32(info.gas_constant) * f["temperature"] * over_layers(eng, upward(faces, place) / place[:, None], G)
        X = rise if X is None else X + rise
    if "thickness" in f:
        X = f["thickness"] if X is None else X + f["thickness"]
    if X is None:
        X = cp.zeros_like(f["temperature"])
    X = X / np.float32(info.gravity)
    return X if np.array_equal(taps, np.eye(len(place))) else over_layers(eng, taps, X)


def samples(eng, setups, t0, nt, mark):
    """V[t, vertical sample, lat, lon] of a plan of :func:`make_plan`, before any reduction (of Ψ, after that over longitude)."""
    from .engine import _departures
    x = setups[0]
    plan = x["formed"]
    c, q = plan.column, plan.q
    f = fields(eng, setups, x["names"], c.still, t0, nt, mark)
    X = _formed(eng, q, c, f)
    if c.kind:
        X = _on_surface(eng, q, c, f, X)
    mark("form")
    if plan.parallel is not None:
        X = _departures(X, samples(eng, x["round"], t0, nt, mark))
    return X


def _on_surface(eng, q, c, f, X):
    """``X`` at the native samples taken to surfaces of constant pressure or height."""
    from .engine import _flat
    info, nt, up = eng.info, X.shape[0], eng.up
    if q.id == "mass_streamfunction":                # the column is that of the zonal mean
        f = {n: (cp.log(cp.exp(a).mean(axis=3, keepdims=True)) if n == "ln_ps" else a.mean(axis=3, keepdims=True))
             for n, a in f.items() if n in ("ln_ps", "temperature", "terrain")}
    nI, nP, K = X.shape[2] * X.shape[3], c.at.size, info.nlev
    V = cp.empty((nt, nP) + X.shape[2:], dtype=cp.float32)
    none, gas = np.uint64(0), np.float32(info.gas_constant or 0.0)
    ground = None if c.kind == "pressure" else f["terrain"] * np.float32(info.gravity)
    if q.faces:
        T = below = none
        if ground is not None:
            T = cp.ascontiguousarray(f["temperature"])
            below = over_layers(eng, float(info.gas_constant) * below_weights(info.interfaces), T) + ground
        face, at = up(np.asarray(info.interfaces, np.float32), np.asarray(c.at, np.float32))
        _kernel(eng)(_flat(V.size, 128), (128,), (X, f["ln_ps"], T, below, gas, np.int64(nt), np.int32(K), face, np.int64(nI), at, np.int32(nP), V))
        return V
    x = surfaces.positions(info).astype(np.float32)
    if ground is None:
        x, at = up(x, np.log(c.at).astype(np.float32))
        eng.k_pressure(_flat(V.size, 128), (128,), (X, none, f["ln_ps"], np.int64(nt), np.int32(K), np.int32(0), x, np.int32(K), np.int64(nI),
                                                    at, np.int32(nP), np.int32(0), gas, V))
        return V
    phi = over_layers(eng, float(info.gas_constant) * hydrostatic_weights(info.interfaces), f["temperature"]) + ground
    x, at = up(x, np.asarray(c.at, np.float32))
    eng.k_height(_flat(V.size, 128), (128,), (X, none, phi, cp.ascontiguousarray(ground), f["ln_ps"], np.int64(nt), np.int32(K), np.int32(0),
                                              x, np.int32(K), np.int64(nI), at, np.int32(nP), np.int32(0), gas, V))
    return V


def below_weights(interfaces) -> np.ndarray:
    """(layers, layers): the geopotential of the interface below each layer, less that of the ground, over R, from the temperatures."""
    grid = SigmaGrid(tuple(float(s) for s in interfaces))
    return hydrostatic_geopotential(grid, np.eye(grid.nlev), 0.0, 1.0)[1]


#: bytes of finished values kept on the GPU for each run
KEPT_BYTES = 32 << 20


def key(sel, points, blend) -> tuple:
    """What an evaluation depends on, for :func:`keep`."""
    return (repr(sorted((k, repr(v)) for k, v in sel.items())), bool(blend),
            tuple((c, np.asarray(p, dtype=np.float64).tobytes()) for c, p in sorted((points or {}).items())))


def keep(kept, key, out) -> None:
    """Add (values, plan) to ``kept``, and drop the oldest where they take too much room."""
    kept[key] = out
    while sum(v.nbytes for v, _ in kept.values()) > KEPT_BYTES and len(kept) > 1:
        kept.pop(next(iter(kept)))


_KERNELS = {}


def _kernel(eng):
    device = cp.cuda.Device().id
    if device not in _KERNELS:
        _KERNELS[device] = cp.RawModule(code=_SRC, options=("--std=c++14",)).get_function("at_surface")
    return _KERNELS[device]


__all__ = ["key", "keep", "above", "upward", "below_weights", "derivative", "solar_day", "make_plan", "prepared", "fields", "over_layers", "continuity", "samples"]
