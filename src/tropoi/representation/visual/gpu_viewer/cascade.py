"""The spectrum of kinetic energy by degree, and below it the flux of energy between the degrees.

When kinetic energy is plotted against the degree n, summed over the order m, its picture has three panels
on one axis: the energy, with its divergent part and, if wanted, earlier states behind it (:class:`Earlier`); the flux Pi(n) of the
rotational wind (representation.diagnostics.energy_flux) at the time shown; and the same flux through the
whole run. The energy is the engine's. The flux is computed here on the CPU from the vorticity of the level
shown: the frame's own state at once, the rest of the run in a thread while the window goes on.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np

from tropoi.representation.diagnostics.energy_flux import energy_flux, energy_transfer

from . import display
from .theme import BACKGROUND, DIM, PLOT, TEXT, pixel, rgb

DOWNSCALE, UPSCALE, DIVERGENT, FAINT = "#e8835f", "#64a8d8", "#d9b344", "#4c4c48"
HEAD = 22                      # pixels above a spectrum by degree, for the wavelengths
BATCH = 8                      # states of the run computed between two looks at whether they are still wanted
SLOPES = ((-5 / 3, "n⁻⁵ᐟ³"), (-3, "n⁻³"))


def shown(sel) -> bool:
    """The selection is the energy by degree: power, summed over m, and nothing on the y axis."""
    return (sel["quantity"] == "kinetic_energy" and "frequency" not in sel and by_degree(sel) and sel["order"]["role"] == "reduce"
            and sel["order"].get("op", "sum") == "sum")


def by_degree(sel) -> bool:
    """A line plot along the degree."""
    return sel.get("domain") == "spectral" and sel["degree"]["role"] == "x" and not any(
        (sel.get(c) or {}).get("role") == "y" for c in ("time", "frequency", "vertical", "order"))


def panels(sel, ph) -> dict:
    """{panel: (top, height)} in pixels of a plot ``ph`` high; empty when the plot is one picture."""
    if not by_degree(sel):
        return {}
    if not shown(sel):
        return dict(values=(HEAD, ph - HEAD))
    gap = 25
    room = ph - HEAD - 2 * gap
    flux, run = round(0.2 * room), round(0.26 * room)
    values = room - flux - run
    return dict(values=(HEAD, values), flux=(HEAD + values + gap, flux), run=(ph - run, run))


@dataclass(frozen=True)
class Earlier:
    """The spectra of earlier times behind the energy: whether there are any, how many, and how far apart."""
    on: bool = True
    count: int = 7
    every: float | None = None     # in ``unit``; None: a sidereal day, or without one the time between saved states
    unit: str = ""                 # one of clock.Clock.units; "" the first of them
    mean: bool = False             # each is the mean over its interval, not the state at its start

    MOST = 30                      # lines that can still be told apart, and are quick to compute

    def spacing(self, clock, dt) -> float:
        """The time between two of them (s)."""
        if self.every is not None:
            return self.every * clock.using(self.unit).unit.seconds
        return clock.sky.day or dt

    def groups(self, times, i, spacing) -> list:
        """The saved states of each line behind state ``i``, oldest first: the one nearest to 1, 2, ... spacings
        before it or, of a mean, all from k to k - 1 spacings before it. Only what lies in the run; a state that is
        nearest to two of the times is there once."""
        if not self.on or times.size < 2 or not spacing > 0:
            return []
        slack, out = 1e-9 * max(spacing, abs(times[i])), []
        for k in range(self.count, 0, -1):
            start = times[i] - k * spacing
            if start < times[0] - slack:
                continue
            if self.mean:
                found = np.flatnonzero((times >= start - slack) & (times < start + spacing - slack))
            else:
                found = np.abs(times - start).argmin(keepdims=True)
            group = [int(j) for j in found]
            if group and group != [i] and group not in out:
                out.append(group)
        return out

    def text(self, clock, dt, found) -> str:
        """What the lines are, where ``found`` of them lie in the run."""
        every = clock.using(self.unit or clock.chosen).length(self.spacing(clock, dt))
        if not found:
            return f"No saved state lies {every} before this one"
        what = (f"mean{'s' * (found > 1)} over {'each of ' * (found > 1)}the {found if found > 1 else ''} interval{'s' * (found > 1)} of {every} before"
                if self.mean else f"{found} earlier state{'s' * (found > 1)}, {every} apart" if found > 1 else f"the state {every} before").replace("  ", " ")
        return f"Faint: {what}" + (f" ({found} of {self.count} in the run)" if found < self.count else "")


# -- the flux ------------------------------------------------------------------------
class Flux:
    """Pi(n) of the states of one archive on the device, at one level at a time."""

    def __init__(self, arch):
        self.arch, self.radius = arch, arch.info.radius
        self.column = self.run = self.ready = self.worker = self.values = None

    def refusal(self, plan) -> str:
        """Why the selection has no flux, or nothing."""
        co = plan.coords
        if co["vertical"].role == "reduce":
            return f"No flux for the {co['vertical'].op} over {self.arch.info.vertical}: it belongs to one level"
        if co["time"].role == "reduce" and co["time"].op != "mean":
            return f"No flux for the {co['time'].op} over time of each degree's energy"
        return ""

    def packed(self, states, column, functions=None):
        """Stored vorticity (state, coefficient) at the level ``column``: ((row, weight), ...). ``functions``: of a compact file, those of
        time at states that were not saved."""
        row0 = self.arch.info.fields["zeta"]["row0"]
        made = {} if functions is None else dict(functions=functions)
        return sum(w * self.arch.states(row0 + k, states.start or 0, states.stop, **made).astype(np.complex128) for k, w in column)

    def of(self, packed):
        """Pi (state, n) of packed vorticity (state, coefficient)."""
        L = self.arch.L
        zeta = np.zeros((len(packed), L + 1, L + 1), dtype=np.complex128)
        zeta[:, self.arch.tri_l, self.arch.tri_m] = packed
        return energy_flux(energy_transfer(zeta, radius=self.radius))

    def at(self, plan, kept=0, ranking=None) -> dict:
        """``now``, the flux the plan shows (None until the states it needs are done), ``run`` (state, n)
        with NaN for the states still to do, how many are ``done``, and the largest ``limit`` so far. ``kept``: of the states rebuilt
        from so many frequencies of ``ranking``, which the thread makes first."""
        why = self.refusal(plan)
        if why:
            return dict(why=why)
        g = plan.taps
        # a layer without levels has one row and no weights
        column = tuple((int(k), float(w)) for k, w in zip(g.kl, g.kw)) or ((0, 1.0),)
        if (column, kept) != self.column:      # the run follows once the level stays for a frame
            S = self.arch.info.times.size
            self.column, self.worker, self.values = (column, kept), None, []       # a list for each run: a thread left behind fills its own
            self.run, self.ready = np.full((S, self.arch.L + 1), np.nan), np.zeros(S, dtype=bool)
        elif self.worker is None:
            self.worker = threading.Thread(target=self.go, daemon=True, args=(
                self.packed(slice(None), column), self.run, self.ready, int(g.ts[0]), kept, ranking, self.values))
            self.worker.start()
        co, now, states = plan.coords["time"], None, [int(t) for t in g.ts]
        if g.functions is not None:            # the clocks at a time between two states, or at their phases: no blend and no saved state
            now = self.of(self.packed(slice(None), column, g.functions)).mean(axis=0)
        elif co.role == "reduce":
            if self.ready[states].all():
                now = np.average(self.run[states], axis=0, weights=co.weights)
        elif len(states) == 1 and self.ready[states[0]]:
            now = self.run[states[0]]
        else:                                  # between two states, of the blended vorticity: not a blend of fluxes
            blend = None
            if not kept:
                blend = sum(float(w) * self.packed(slice(t, t + 1), column) for t, w in zip(states, g.tw))
            elif self.values:
                blend = sum(float(w) * self.values[0][t:t + 1] for t, w in zip(states, g.tw))
            now = None if blend is None else self.of(blend)[0]
            if len(states) == 1 and now is not None:
                self.run[states[0]], self.ready[states[0]] = now, True
        done = self.ready.copy()
        top = [np.abs(a).max() for a in (self.run[done], now) if a is not None and a.size]
        return dict(why="", now=now, run=self.run, ready=done, done=int(done.sum()), limit=float(max(top, default=0.0)))

    def go(self, packed, run, ready, first, kept=0, ranking=None, values=None):
        """The thread: the whole run from the state ``first`` on, until another level is shown."""
        if kept:
            packed = ranking.rebuilt(packed, kept)
            values.append(packed)
        order = np.roll(np.arange(len(packed)), -first)
        for k in range(0, order.size, BATCH):
            todo = order[k:k + BATCH]
            todo = todo[~ready[todo]]
            if self.run is not run:
                return
            if todo.size:
                run[todo] = self.of(packed[todo])
                ready[todo] = True

    def finish(self):
        """Wait for the run (checks)."""
        if self.worker is not None:
            self.worker.join()


def scaled(flux, limit):
    """The square-root scale of both flux panels: -1 to 1, with the sign of the flux."""
    v = np.asarray(flux, dtype=float) / (limit or 1.0)
    return np.sign(v) * np.sqrt(np.abs(v))


# -- the picture ---------------------------------------------------------------------
def colours(v):
    """``v`` from -1 (to larger scales) to 1 (to smaller ones) as pixels, fading into the plot; NaN is not
    computed yet."""
    ends = np.where((v > 0)[..., None], rgb(DOWNSCALE), rgb(UPSCALE))
    a = np.nan_to_num(np.minimum(np.abs(v), 1.0))[..., None]
    c = np.round((1 - a) * np.array(rgb(PLOT)) + a * ends).astype(np.uint32)
    out = c[..., 0] | c[..., 1] << 8 | c[..., 2] << 16 | np.uint32(0xFF000000)
    return np.where(np.isnan(v), np.uint32(pixel(BACKGROUND)), out)


def bars(flux, limit, cells, h):
    """The flux of each degree as a bar from the middle of a panel ``h`` pixels high (row 0 at the bottom);
    ``cells`` is the degree under each pixel."""
    v = scaled(flux, limit)
    y = (np.arange(h) + 0.5 - h / 2) / (h / 2 - 3)
    v = np.where(cells >= 0, v[cells], 0.0)
    inside = (y[:, None] * v > 0) & (np.abs(y)[:, None] <= np.abs(v))
    out = np.where(inside, np.where(v > 0, pixel(DOWNSCALE), pixel(UPSCALE)), pixel(PLOT)).astype(np.uint32)
    out[h // 2] = np.where(inside[h // 2], out[h // 2], np.uint32(pixel(DIM)))
    return out


def time_axis(info):
    return display.axis_spec(info, dict(time=dict(first=0, last=info.times.size - 1)), "time")


def history(run, limit, cells, info, h):
    """The flux through the run, time upwards."""
    rows = display.pixel_map(time_axis(info), h)
    table = colours(scaled(run, limit))
    return np.where(cells >= 0, table[rows][:, cells], np.uint32(pixel(PLOT)))


def marks(sel, info, h):
    """Pixel rows of the flux through the run at the time shown, or at both ends of a mean."""
    t, spec = sel["time"], time_axis(info)
    at = [t["index"]] if t["role"] == "fixed" else [t["first"], t["last"]]
    secs = np.interp(at, np.arange(info.times.size), info.times)
    d0, d1 = spec["range"]
    return [int(min(max((s - d0) / (d1 - d0) * h, 0), h - 2)) for s in secs]


def guides(spec, npx, h, lims):
    """[(label, x, y)] of the slopes on the logarithmic panel, x a pixel column and y the height at it, NaN
    in the gaps of the dashes and outside. They start together, above the middle of the axis: guides for the
    eye, fitted to nothing."""
    L = spec["positions"][-1]
    d0, d1 = spec["range"]
    x = np.arange(npx)
    logn = (d0 + (x + 0.5) / npx * (d1 - d0)) / math.log(10)
    start = math.log10(max(L / 6, 2.0))
    out = []
    for slope, text in SLOPES:
        y = 0.86 * h + slope * (logn - start) / (lims[1] - lims[0]) * h
        off = (logn < start) | (logn > math.log10(L)) | (y < 1) | (y > h - 2) | (x % 12 >= 7)
        out.append((text, np.where(off, np.nan, y)))
    return out


def stroke(panel, y, colour):
    """A line one pixel wide through the heights ``y`` of each column, blended into ``panel``."""
    x = np.flatnonzero(~np.isnan(y))
    low = np.floor(y[x] - 0.5).astype(int)
    f = y[x] - 0.5 - low
    ink = np.array(rgb(colour), dtype=float)
    for row, a in ((low, 1 - f), (low + 1, f)):
        old = panel[row, x]
        under = np.stack([old >> s & 255 for s in (0, 8, 16)], -1).astype(float)
        c = np.round(under + a[:, None] * (ink - under)).astype(np.uint32)
        panel[row, x] = c[:, 0] | c[:, 1] << 8 | c[:, 2] << 16 | np.uint32(0xFF000000)


def paint(host, fr, lims, info, kept):
    """Draw into the finished frame ``host`` (row 0 at the bottom) what the engine did not: the slopes and
    both flux panels. ``kept`` holds the picture of the run while it does not change."""
    lay, got = fr["lay"], fr["flux"]
    ph = host.shape[0]

    def rows(name):
        top, h = lay["panels"][name]
        return host[ph - top - h:ph - top]

    if lay["log"]:
        values = rows("values")
        for _, y in guides(lay["x"], host.shape[1], len(values), lims):
            stroke(values, y, DIM)
    now, run, cells = rows("flux"), rows("run"), lay["cells"]
    if got["why"] or got["now"] is None:
        now[...] = pixel(PLOT)
    else:
        now[...] = bars(got["now"], got["limit"], cells, len(now))
    if got["why"]:
        run[...] = pixel(PLOT)
        return
    key = (id(got["run"]), got["done"], got["limit"], id(lay))
    if kept.get("key") != key:
        kept.update(key=key, picture=history(got["run"], got["limit"], cells, info, len(run)))
    run[...] = kept["picture"]
    for y in marks(fr["sel"], info, len(run)):
        run[y:y + 2] = pixel(TEXT)


__all__ = ["Flux", "shown", "by_degree", "panels", "Earlier", "paint", "guides", "marks", "time_axis", "scaled",
           "colours", "bars", "history", "DOWNSCALE", "UPSCALE", "DIVERGENT", "FAINT", "SLOPES"]
