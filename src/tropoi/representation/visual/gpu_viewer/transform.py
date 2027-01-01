"""Oscillations in time on the GPU: the power, magnitude or coherence of a quantity at each frequency, and its mean at 0.

One transform, the product of the windows' rows (periods.py) with the saved states, in one of two places. A
quantity that is linear in the stored coefficients is transformed as coefficients, and only the few results
are synthesised; any other one (wind speed, a pressure surface, a gridded field) is synthesised at every saved
state, held, and transformed as values.

Means over space of a magnitude or a coherence are taken before it, of the field: the spectrum of the mean.
Means of power are taken after it, of the power: the mean of the spectra. A wave that travels around a circle
of latitude vanishes from the first and stays in the second.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field, replace

import cupy as cp
import numpy as np

from . import periods, surfaces
from .catalog import QUANTITIES, SelectionError
from .engine import (CoordPlan, _key, fmax_reduce, fmin_reduce, make_grid_plan, make_parallel_plan, make_plan, make_spectral_plan,
                     make_surface_plan, one_meridian)

HOLD = 400 * 2**20             # bytes of synthesised states held at once, at most
KEPT = 64 * 2**20              # bytes of the transform of a compact file's functions of time that are kept whole
ROWS = 32 * 2**20              # bytes of the windows' rows on the device at once: longer matrices are sent in blocks


@dataclass
class WavePlan:
    """What :func:`evaluate` did: the windows, and the coordinates' plans as in engine.Plan."""
    q: object
    coords: dict
    windows: periods.Windows
    value: str
    notes: list = field(default_factory=list)
    mass_plan: None = None


def evaluate(eng, sel, points=None):
    """(values, plan) of a selection with ``frequency``. ``sel["value"]``: power or signal, (y, x); or amplitude or
    coherence, (2, y, x) with the phase in degrees second. An axis whose selection asks for what is ``beyond`` its range has
    the sums of the power of the window's own frequencies below and above it as its first and last cell, where there are any. ``scale`` log gives log10 of power or amplitude."""
    q, value = QUANTITIES[sel["quantity"]], sel.get("value", "power")
    periods.check(sel)
    if q.id == "terrain":
        raise SelectionError("elevation does not change: it has no frequencies")
    w = periods.windows(eng.info.on(q).times, sel)
    with eng.stream:
        source = (_Coefficients if sel.get("domain") == "spectral" else _Parallels if sel.get("domain") == "parallels" else
                  _Fields if q.linear and q.grid is None and not surfaces.surface(sel) else _Values)(eng, sel, points, w)
        reference = None
        if value == "coherence":
            if w.starts.size < 3:
                raise SelectionError(f"coherence needs three windows or more, and here is {w.starts.size}: "
                                     "choose a shorter window")
            at = {**sel, "value": "amplitude", **{c: dict(role="fixed", **p) for c, p in sel["reference"].items()}}
            if sel["vertical"]["role"] == "none":
                at["vertical"] = sel["vertical"]
            single = _Fields if isinstance(source, _Fields) else _Values
            reference = single(eng, at, None, w).complex(slice(None), slice(None)).reshape(w.starts.size, w.f.size)
        cube = _reduced(eng, sel, w, source, value, reference)
        if any(f.size for f in w.hidden):
            whole = {**sel, "frequency": dict(role="reduce", op="sum")}
            low, high = ([_reduced(eng, whole, at, source.at(at), value, None)] if at.f.size else []
                         for at in (replace(w, f=f, summed=True, hidden=()) for f in w.hidden))
            cube = cp.concatenate([*low, cube, *high], axis=1)
        v = eng._arrange(cube, sel)
        log = value not in ("coherence", "signal") and sel.get("scale", "linear") == "log"
        polar = sel.get("domain") == "parallels"         # an order vanishes at the poles, which is not to be masked

        def scaled(a):
            return cp.where(a >= 0 if polar else a > 0, cp.log10(cp.maximum(a, 1e-38)), cp.nan).astype(cp.float32) if log else a.astype(cp.float32)

        if value in ("power", "signal"):
            out = cp.ascontiguousarray(scaled(v))
        else:
            out = cp.ascontiguousarray(cp.stack([scaled(cp.abs(v)), cp.degrees(cp.angle(v)).astype(cp.float32)]))
    t, f = sel["time"], sel["frequency"]
    coords = dict(source.coords)
    coords["time"] = CoordPlan(t["role"], op=t.get("op", "mean") if t["role"] == "reduce" else None, positions=w.centres)
    coords["frequency"] = CoordPlan(f["role"], op=f.get("op", "sum") if f["role"] == "reduce" else None, positions=w.f)
    return out, WavePlan(q, coords, w, value, list(source.notes))


def _reduced(eng, sel, w, source, value, reference):
    """The cube (time, frequency, vertical, latitude or n, longitude or m) with every reduction made."""
    t, f, nW, nF = sel["time"], sel["frequency"], w.starts.size, 1 if value == "signal" else w.f.size
    room = max(1, eng.CHUNK_BYTES // max(2 * source.bytes, 1))       # transforms made at once
    fb, wb = (min(nF, max(1, room // nW)), nW) if nW <= room else (1, room)
    scale = eng.up(w.scale("power").astype(np.float32))[0]
    done, over = [], None
    for f0 in range(0, nF, fb):
        fs = slice(f0, min(f0 + fb, nF))
        out, acc = [], None
        for w0 in range(0, nW, wb):
            ws = slice(w0, min(w0 + wb, nW))
            Z = source.pair(ws, fs)[:, :, 0] if value == "signal" else source.complex(ws, fs) if value != "power" else source.power(ws, fs) * scale[None, fs, None, None, None]
            if value == "coherence":
                R = reference[ws, fs][..., None, None, None]
                parts = [(Z * R.conj()).sum(axis=0, keepdims=True), (cp.abs(Z) ** 2).sum(axis=0, keepdims=True),
                         (cp.abs(R) ** 2).sum(axis=0, keepdims=True)]
                acc = parts if acc is None else [a + b for a, b in zip(acc, parts)]
            elif t["role"] == "reduce":
                acc = _join(acc, Z, 0, t.get("op", "mean"))
            else:
                out.append(Z)
        if value == "coherence":
            cross, field_, point = acc
            both = field_ * point
            acc = cp.where(both > 0, cp.abs(cross) * cross / cp.maximum(both, 1e-38), cp.nan)      # |.| = coherence
        elif acc is not None and t.get("op", "mean") == "mean":
            acc = acc / nW
        Z = acc if acc is not None else out[0] if len(out) == 1 else cp.concatenate(out)
        if f["role"] == "reduce":
            over = _join(over, Z, 1, f.get("op", "sum"))
        else:
            done.append(Z)
    return over if over is not None else done[0] if len(done) == 1 else cp.concatenate(done, axis=1)


def _join(acc, Z, axis, op):
    """``Z`` reduced along ``axis`` and added to what came before; a mean is a sum here."""
    if op in ("min", "max"):
        Z = (fmin_reduce if op == "min" else fmax_reduce)(Z, axis=axis, keepdims=True)
        return Z if acc is None else (cp.fmin if op == "min" else cp.fmax)(acc, Z)
    Z = Z.sum(axis=axis, keepdims=True)
    return Z if acc is None else acc + Z


class _Source:
    """What a transform reads. ``held``: the saved states read, (state, anything), float32. Of a compact file these are the
    functions of time at those states, and ``fields`` what each is multiplied by: the functions are transformed, few as they are, and
    no state is formed."""
    notes = ()
    fields = None

    def __init__(self, eng, sel, points, w):
        self.eng, self.w, self.value, self.points = eng, w, sel.get("value", "power"), points
        self.name()
        self.prepare(sel, points)
        if w.states.size < w.last - w.first + 1:         # states between them that are off the even sequence
            self.held = self.held[cp.asarray(w.states - w.first)]
        # a constant gives zero at every frequency but 0, where it is put back; without it, rounding of a large one is not left over
        first = self.held[:1]
        self.held = self.held - first
        self.first = first if self.fields is None else first @ self.fields

    def name(self):
        self.key = self.w.kind(self.value), _key(np.array([self.w.n]), np.array([self.w.dt]), self.w.f)

    def at(self, w):
        """The same states, seen through ``w``, which differs in its frequencies."""
        other = copy(self)
        other.w = w
        other.name()
        return other

    def states(self, sel):
        """``sel`` at every saved state read, one sample each, for the planners of the engine."""
        return {**{k: v for k, v in sel.items() if k not in ("frequency", "window", "value", "scale", "reference", "detrend")},
                "time": dict(role="reduce", op="max", first=self.w.first, last=self.w.last)}

    def transform(self, ws, fs):
        """(window, frequency, cos or sin, ...) as float32 of the held states."""
        if self.fields is None:
            T = self.seen(ws, fs)
        else:
            nF = 1 if self.value == "signal" else self.w.f.size
            small = 8 * self.w.starts.size * nF * self.held.shape[1] <= KEPT
            X = cp.ascontiguousarray(self.functions()[ws, fs] if small else self.seen(ws, fs))
            T = (X.reshape(-1, X.shape[3]) @ self.fields).reshape(X.shape[:3] + (-1,))
        for k in self.means(fs):
            T[:, k, 0] += self.first
        return T

    def seen(self, ws, fs):
        """(window, frequency, cos or sin, ...): the held numbers through the windows ``ws`` at the frequencies ``fs``."""
        w, starts, parts = self.w, self.w.places[ws].tolist(), []
        for B in self.rows(fs):
            out = [B @ self.held[s:s + w.n] for s in starts]
            parts.append((out[0][None] if len(out) == 1 else cp.stack(out)).reshape(len(out), -1, 2, self.held.shape[1]))
        return parts[0] if len(parts) == 1 else cp.concatenate(parts, axis=1)

    def functions(self):
        """(window, frequency, cos or sin, function): the transform of the functions of time themselves, every window and frequency, where
        that is at most KEPT bytes. It is the same for every quantity: the long matrix of the rows is only passed through."""
        eng, w = self.eng, self.w
        key = "functions", self.key, _key(w.states, w.starts)
        T = eng.memo.get(key)
        if T is None:
            signal = self.value == "signal"
            nF, most = 1 if signal else w.f.size, max(1, ROWS // (8 * w.n))
            T = cp.empty((w.starts.size, nF, 2, self.held.shape[1]), dtype=cp.float32)
            for a in range(0, nF, most):
                B = cp.asarray(np.ascontiguousarray(w.rows(self.value, slice(None) if signal else slice(a, min(a + most, nF)))).astype(np.float32)).reshape(-1, w.n)
                for i, s in enumerate(w.places.tolist()):
                    T[i, a:a + most] = (B @ self.held[s:s + w.n]).reshape(-1, 2, self.held.shape[1])
            eng.memo[key] = T
        return T

    def rows(self, fs):
        """The windows' rows at the frequencies ``fs``, (cos and sin of each, state), on the device. A matrix of more
        than ROWS bytes stays in the computer's memory, the last one used, and comes in blocks of frequencies."""
        eng, w, key = self.eng, self.w, ("rows", self.key)
        most = max(1, ROWS // (8 * w.n))
        if self.value == "signal" or w.f.size <= most:
            B = eng.memo.get(key)
            if B is None:
                B = eng.memo[key] = eng.up(w.rows(self.value).astype(np.float32))[0]
            yield cp.ascontiguousarray(B[fs]).reshape(-1, w.n)
            return
        if eng.long_rows is None or eng.long_rows[0] != key:
            eng.long_rows = key, np.concatenate([w.rows(self.value, slice(a, a + most)).astype(np.float32)
                                                 for a in range(0, w.f.size, most)])
        first, last, _ = fs.indices(w.f.size)
        for a in range(first, last, most):
            yield eng.up(eng.long_rows[1][a:min(a + most, last)].reshape(-1, w.n))[0]

    def means(self, fs):
        """Where in ``fs`` the mean is: at the frequency 0, or in a signal that has it."""
        if self.value == "signal":
            return [0] * bool((self.w.f == 0).any())
        return np.flatnonzero(self.w.f[fs] == 0).tolist()

    def turned(self, Z, ws, fs):
        """Complex amplitudes with their phase brought to the middle of the range."""
        w = self.w
        by = w.turn()[ws, fs] * w.scale("amplitude")[None, fs]
        return Z * self.eng.up(by.astype(np.complex64))[0][..., None, None, None]

    def complex(self, ws, fs):
        V = self.pair(ws, fs)
        return self.turned(V[:, :, 0] - 1j * V[:, :, 1], ws, fs)

    def power(self, ws, fs):
        V = self.pair(ws, fs)
        P = V[:, :, 0] ** 2 + V[:, :, 1] ** 2
        shape = P.shape
        P = self.eng._spatial(P.reshape((-1,) + shape[2:]), self.coords)
        return P.reshape(shape[:2] + P.shape[1:])


    def coefficients(self, x, n):
        """Hold the coefficients of the ``n`` samples of the plan set up as ``x``."""
        if self.eng.info.basis is None or x["still"]:
            self.held = self.eng._coefficients(x, 0, n).view(cp.float32).reshape(n, -1)
        else:
            self.held, self.fields = self.eng._factors(x, 0, n)


class _Fields(_Source):
    """A quantity linear in the coefficients: transformed as coefficients, then synthesised."""

    def prepare(self, sel, points):
        eng = self.eng
        plan = make_plan(eng.info, self.states(sel), points, allow_fold=self.value != "power")
        self.x, self.coords = eng._setup(plan), plan.coords
        self.notes = [n for n in plan.notes if not n.startswith("folded")]
        self.coefficients(self.x, plan.tptr.size - 1)
        self.bytes = self.x["per_t"]

    def pair(self, ws, fs):
        """(window, frequency, cos or sin, level, latitude, longitude); means are made unless power is wanted."""
        eng, x = self.eng, self.x
        T = self.transform(ws, fs)
        n = T.shape[0] * T.shape[1] * 2
        C = cp.ascontiguousarray(T).reshape(-1, 2 * eng.nk).view(cp.complex64)
        name = (x["ckey"], self.key, tuple(self.w.starts[ws].tolist()), fs.start, fs.stop)
        V = eng._synthesis(x, C, name, n, lambda name: None, still=True)
        if self.value != "power":
            V = eng._spatial(V, self.coords)
        V = V.reshape(T.shape[:3] + V.shape[1:])
        for k in self.means(fs) if not x["plan"].anomaly else ():      # the constant part of a quantity, a mean depth, is in its mean only
            V[:, k, 0] += np.float32(eng._parameters(x["q"])[0])
        return V


class _Values(_Source):
    """Any other quantity: synthesised at every saved state, held, and transformed as values."""

    def prepare(self, sel, points):
        eng = self.eng
        states, mean = self.states(sel), self.value != "power"
        name = ("held", repr(sorted((k, repr(v)) for k, v in states.items())), mean,
                _key(*(np.asarray(v, dtype=np.float64) for _, v in sorted((points or {}).items()))))
        got = eng.memo.get(name)
        if got is None:
            got = eng.memo[name] = self.synthesised(states, points, mean)
        V, self.coords, self.notes = got.values, got.coords, got.notes
        self.shape = V.shape[1:]
        self.held = V.reshape(V.shape[0], -1)
        self.bytes = 4 * self.held.shape[1] * 3

    def synthesised(self, sel, points, mean):
        eng, q, info = self.eng, QUANTITIES[sel["quantity"]], self.eng.info
        kind = surfaces.surface(sel)
        if q.grid is not None:
            plan = make_grid_plan(info.on(q), sel, points)
            g = info.grids[q.grid]
            held = eng.arch.grids.get(g.array)
            if held is None:
                raise SelectionError(f"{q.name}: the {g.array} array does not fit in this GPU's memory")
            t, *at = (plan.index[c] for c in ("time", "vertical", "latitude", "longitude"))
            at = [cp.asarray(i) for i in at]
            chunks, count = (lambda t0, nt: eng._nodes(g, *held, t[t0:t0 + nt], *at, plan.anomaly)), t.size
            size = int(np.prod([i.size for i in at]))
            per = 4 * (size if not plan.anomaly else at[0].size * at[1].size * held[0].shape[-1]) * len(g.planes)
        else:
            if kind and not q.formed:
                why = surfaces.refusal(info, q.id, kind)
                if why:
                    raise SelectionError(f"{q.name}: {why}")
                plan = make_surface_plan(info, sel, eng.level_bounds(kind, sel), points)
                setups = [eng._setup(p) for p in (*plan.parts, plan.ps, plan.phi, plan.ground) if p is not None]
                levels = plan.at.size

                def chunks(t0, nt):
                    return eng._surface(setups, plan, t0, nt, lambda name: None)
            else:
                plan = make_plan(info, sel, points, allow_fold=mean)
                setups = eng._prepared(plan)
                levels = plan.coords["vertical"].n

                def chunks(t0, nt):
                    return eng._samples(setups, t0, nt, lambda name: None)
            count = setups[0]["nT"]
            size = levels * setups[0]["nPhi"] * setups[0]["nLam"]
            per = sum(s["per_t"] for s in setups) + 4 * size
        if not mean and 4 * size * count > HOLD:
            raise SelectionError(f"{count} saved states of {size} samples do not fit in the memory set aside: "
                                 "narrow a range, or slice one more coordinate")
        nt, out = max(1, eng.CHUNK_BYTES // max(per, 1)), None
        for t0 in range(0, count, nt):
            V = chunks(t0, min(nt, count - t0))
            if mean:
                V = eng._spatial(V, plan.coords)
            if out is None:
                out = cp.empty((count,) + V.shape[1:], dtype=cp.float32)
            out[t0:t0 + V.shape[0]] = V
        notes = [n for n in plan.notes if not n.startswith("folded")]
        return _Held(out, plan.coords, notes, out.nbytes)

    def pair(self, ws, fs):
        T = self.transform(ws, fs)
        return T.reshape(T.shape[:3] + self.shape)


@dataclass
class _Held:
    values: object
    coords: dict
    notes: list
    nbytes: int


class _Coefficients(_Source):
    """The coefficients of degree n and order m themselves, each frequency in its two senses: a positive one is
    a wave that travels east. Of the zonal mean, m = 0, half is in each."""

    def prepare(self, sel, points):
        eng, info = self.eng, self.eng.info
        still = {k: v for k, v in sel.items() if k not in ("frequency", "window", "reference", "detrend")}
        plan = make_spectral_plan(info, {**still, "time": dict(role="fixed", index=self.w.first)})
        sp, fold = plan.sp, plan.value != "power"
        base = dict(quantity="zeta" if sp.ke else sp.id, time=self.states(sel)["time"],
                    vertical=sel.get("vertical") or dict(role="none"),
                    latitude=dict(role="fixed", value=0.0), longitude=dict(role="fixed", value=0.0))
        g = make_plan(info, base, allow_fold=fold)
        fields = [dict(name=f, x=eng._setup(make_plan(info, {**base, "quantity": f}, allow_fold=fold))) for f in sp.fields]
        self.plan = replace(plan, taps=g)
        self.coords = {**plan.coords, "vertical": g.coords["vertical"]}
        self.notes = plan.notes
        n = g.tptr.size - 1
        self.nK = g.kptr.size - 1
        parts = []
        for f in fields:
            self.coefficients(f["x"], n)
            parts.append((self.held if self.fields is None else self.fields).reshape(-1, self.nK, 1, 2 * eng.nk))
        C = cp.ascontiguousarray(parts[0] if len(parts) == 1 else cp.concatenate(parts, axis=2)).reshape(len(parts[0]), -1)
        self.nB = len(parts)
        if self.fields is None:
            self.held = C
        else:
            self.fields = C
        self.bytes = 8 * self.nK * (self.nB * eng.nk + 2 * (eng.L + 1) ** 2)

    def rotating(self, ws, fs):
        """(window, frequency, level, field, coefficient kept), complex."""
        eng = self.eng
        T = self.transform(ws, fs)
        C = cp.ascontiguousarray(T).view(cp.complex64).reshape(T.shape[:3] + (self.nK, self.nB, eng.nk))
        f = eng.up(self.w.f[fs].astype(np.float32))[0][None, :, None, None, None]
        return periods.senses(C[:, :, 0], C[:, :, 1], f)[..., eng._kept(self.plan.keep)]

    def triangle(self, vals, dtype, blank):
        eng, L = self.eng, self.eng.L
        _, idx_l, idx_m = eng._spectral_factors(self.plan.sp, self.plan.keep, dtype == cp.float32)
        shape = vals.shape
        tri = cp.full((shape[0] * shape[1], self.nK, L + 1, L + 1), blank, dtype=dtype)
        tri[:, :, idx_l, idx_m] = vals.reshape(-1, self.nK, vals.shape[-1])
        tri = eng._spatial(eng._spectral_reduce(tri, self.plan), self.coords, ("vertical",))
        return tri.reshape(shape[:2] + tri.shape[1:])

    def complex(self, ws, fs):
        factor = self.eng._spectral_factors(self.plan.sp, self.plan.keep, False)[0]
        return self.turned(self.triangle(self.rotating(ws, fs)[:, :, :, 0] * factor, cp.complex64, cp.nan + 0j), ws, fs)

    def power(self, ws, fs):
        factor = self.eng._spectral_factors(self.plan.sp, self.plan.keep, True)[0]
        Z = self.rotating(ws, fs)
        return self.triangle((Z.real ** 2 + Z.imag ** 2).sum(axis=3) * factor, cp.float32, cp.nan)


class _Parallels(_Source):
    """The waves round each parallel, by order m, each frequency in its two senses as in :class:`_Coefficients`: transformed as
    coefficients, then summed over degree."""

    def prepare(self, sel, points):
        eng, info = self.eng, self.eng.info
        still = {k: v for k, v in sel.items() if k not in ("frequency", "window", "reference", "detrend")}
        self.plan = make_parallel_plan(info, {**still, "time": dict(role="fixed", index=self.w.first)}, points)
        taps = make_plan(info, one_meridian(self.states(sel)), points, allow_fold=self.value != "power")
        self.x, self.notes = eng._setup(taps), self.plan.notes
        self.coords = {**self.plan.coords, **{c: taps.coords[c] for c in ("vertical", "latitude")}}
        self.coefficients(self.x, taps.tptr.size - 1)
        self.bytes = self.x["per_t"] + 16 * self.x["nK"] * self.x["nPhi"] * eng.MM

    def cube(self, ws, fs, power):
        """(window, frequency, level, latitude, order), every reduction but those of time and frequency made."""
        eng, w = self.eng, self.w
        T = self.transform(ws, fs)
        shape, n = T.shape[:2], T.shape[0] * T.shape[1]
        C = cp.ascontiguousarray(T).view(cp.complex64)
        f = eng.up(w.f[fs].astype(np.float32))[0][None, :, None]
        C = cp.ascontiguousarray(periods.senses(C[:, :, 0], C[:, :, 1], f)).reshape(-1, eng.nk)
        G = eng._orders(self.x, C, (self.x["ckey"], self.key, "senses", tuple(w.starts[ws].tolist()), fs.start, fs.stop), n)
        V = eng._waves_round(self.x, G, n, self.plan.keep, power, constant=np.tile(w.f[fs] == 0, shape[0]))
        V = eng._spatial(eng._spectral_reduce(V, self.plan), self.coords, ("latitude", "vertical"))
        return V.reshape(shape + V.shape[1:])

    def complex(self, ws, fs):
        return self.turned(self.cube(ws, fs, False), ws, fs)

    def power(self, ws, fs):
        return self.cube(ws, fs, True)


__all__ = ["evaluate", "WavePlan"]
