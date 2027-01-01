"""Check what the viewer makes of a compact file against the same states held as any run's are.

The states that the file gives are summed in NumPy, in double precision, and put on the GPU as a run of saved states. Every kind
of plot of that run is compared with the same plot of the compact file, which is made without them: from the functions of time,
by the shorter sums that replace means of products over the states, and by transforming the functions in place of the states.
This tells that the viewer shows the file; what the file lacks of its run is recorded in it (``left_out``) and measured there.

The differences are printed as diagnostics, beside the largest value; no threshold decides.
"""
from __future__ import annotations

import time
from copy import copy
from dataclasses import replace

import cupy as cp
import numpy as np
from check_kept import LAT, LON, PRESSURE, plots

from tropoi.representation.visual.gpu_viewer import transform
from tropoi.representation.visual.gpu_viewer.archive import GpuArchive
from tropoi.representation.visual.gpu_viewer.catalog import QUANTITIES, SelectionError, available
from tropoi.representation.visual.gpu_viewer.engine import Engine

AT = 12                            # phases of the clocks compared
MOST = 400                         # states of the run compared: enough to be more than the functions of time


def stacked(arch, W, times):
    """The archive of the states ``W`` (state, function of time) of ``arch`` at ``times``, held one by one."""
    info, W = arch.info, W.astype(np.float64)

    def states(a):
        F = np.asarray(cp.asnumpy(a))
        return cp.asarray(np.tensordot(W, F, axes=1).astype(F.dtype))

    out = copy(arch)
    for name in {g.array for g in info.grids.values()}:
        arch.grids.get(name)
    on = arch.grids.timeless
    out.info = replace(info, basis=None, left_out={}, times=times,
                       grids={k: replace(g, times=times) if on[g.array] else g for k, g in info.grids.items()})
    out.A = states(arch.A)
    out.grids = {name: (states(v), places) if on[name] else (v, places) for name, (v, places) in arch.grids.held.items()}
    return out


def more(q, info, n):
    """(name, selection, points) of the plots that a compact file makes in a way of its own."""
    mean, over = dict(role="reduce", op="mean"), dict(role="reduce", op="mean", first=5, last=n - 6)
    levels = q.levels and info.on(q).nlev > 1
    v = dict(role="fixed", level=info.on(q).nlev // 2) if levels else dict(role="none") if not q.levels or not info.on(q).nlev else dict(role="fixed", level=0)
    base = dict(quantity=q.id, vertical=v)
    if levels:
        yield "section, mean over longitude and time", {**base, "time": over, "vertical": dict(role="y"), "latitude": dict(role="x"), "longitude": mean}, dict(latitude=LAT)
    yield "map of a band of degrees", {**base, "time": dict(role="fixed", index=n // 3), "latitude": dict(role="y"), "longitude": dict(role="x"), "band": dict(degree=[2, 12], order=[0, 9])}, dict(latitude=LAT, longitude=LON)
    yield "line over latitude, mean over time", {**base, "time": over, "latitude": dict(role="x"), "longitude": mean}, dict(latitude=LAT)
    yield "power of the coefficients, mean over time", {**base, "domain": "spectral", "time": over, "degree": dict(role="y"), "order": dict(role="x"), "value": "power", "scale": "linear"}, {}
    yield "power round parallels, mean over time", {**base, "domain": "parallels", "time": over, "latitude": dict(role="y"), "order": dict(role="x"), "value": "power", "scale": "linear"}, dict(latitude=LAT)
    yield "spectrum in time by latitude", {**base, "time": over, "frequency": dict(role="x"), "latitude": dict(role="y"), "longitude": dict(role="fixed", value=40.0), "value": "power"}, dict(latitude=LAT)
    yield "spectrum in time of each order", {**base, "domain": "spectral", "time": over, "frequency": dict(role="x"), "degree": dict(role="reduce", op="sum"), "order": dict(role="y"), "value": "power"}, {}
    if n < 48:                             # too few states for windows
        return
    dt, half, maps, both = float(np.diff(info.on(q).times).mean()), n // 2, dict(latitude=dict(role="y"), longitude=dict(role="x")), dict(latitude=LAT, longitude=LON)
    band = dict(first=3 / (half * dt), last=6.5 / (half * dt))
    yield "signal of a band, in a window", {**base, **maps, "window": half, "time": dict(role="fixed", index=n // 2), "value": "signal", "frequency": dict(role="reduce", op="sum", **band)}, both
    yield "signal of a band, line in time", {**base, "time": dict(role="x", first=0, last=n - 1), "value": "signal", "frequency": dict(role="reduce", op="sum", **band),
                                             "latitude": dict(role="fixed", value=30.0), "longitude": dict(role="fixed", value=40.0)}, {}
    yield "power of a band, windows", {**base, **maps, "window": half, "time": dict(mean, first=0, last=n - 1), "value": "power", "frequency": dict(role="reduce", op="sum", **band)}, both
    yield "one period less mean and trend", {**base, **maps, "time": dict(mean, first=0, last=n - 1), "detrend": True, "value": "amplitude", "frequency": dict(role="fixed", value=3 / (n * dt))}, both
    yield "coherence, windows", {**base, **maps, "window": n // 4, "time": dict(mean, first=0, last=n - 1), "value": "coherence", "frequency": dict(role="fixed", value=3 / (n // 4 * dt)),
                                 "reference": dict(latitude=dict(value=60.0), longitude=dict(value=0.0), **(dict(vertical=dict(level=v["level"])) if "level" in v else {}))}, both
    yield "frequency by order round parallels", {**base, "domain": "parallels", "time": over, "latitude": dict(role="reduce", op="mean"), "order": dict(role="x"), "frequency": dict(role="y"), "value": "power", "scale": "linear"}, dict(latitude=LAT)


def check_compact(info, log):
    if info.basis is None:
        log("not evaluated: a run with its saved states ('tropoi compact' makes the file of it)")
        return
    arch, n = GpuArchive(info, log=lambda *_: None), min(MOST, info.times.size)
    twin = stacked(arch, info.basis.table[:n], info.times[:n])
    eng, other = Engine(arch), Engine(twin)
    if "ln_ps" in info.fields:
        PRESSURE[0] = 0.5 * float(np.exp(twin.A[0, info.fields["ln_ps"]["row0"], 0].real.get() / np.sqrt(4 * np.pi)))
    between = np.random.default_rng(9).choice(info.times.size - 1, AT, replace=False) + 0.5
    clocks = {c.name: np.random.default_rng(k).random(AT) for k, c in enumerate(info.basis.clocks)}
    log(f"{info.basis.count} functions of time ({arch.A.nbytes / 2**20:.1f} MiB) against {n} states ({twin.A.nbytes / 2**20:.1f} MiB)")
    compare(info, eng, other, twin, n, log)
    bounded(info, eng, log)
    del other, twin
    twin = stacked(arch, np.concatenate([info.basis.between(x) for x in between]), 1e3 * info.times[-1] * np.arange(AT))
    log(f"at {AT} times between two states:")
    compare(info, eng, Engine(twin), twin, None, log, between=between)
    if clocks:
        del twin
        twin = stacked(arch, info.basis.at_phases(clocks), 1e3 * info.times[-1] * np.arange(AT))         # so far apart that no change in time is taken
        log(f"at {AT} phases of " + " and ".join(clocks) + ":")
        compare(info, eng, Engine(twin), twin, None, log, clocks)


def at_phases(q, info, clocks):
    """(name, selection of the twin, selection of the compact file, points) of plots at phases of the clocks."""
    for name, sel, points in plots(info, q, AT):
        if "frequency" not in sel and not (q.id == "vertical_velocity" and "mean" in name + sel["time"].get("op", "")):
            t = sel["time"]
            phases = {c: v[int(t["index"])] for c, v in clocks.items()} if t["role"] == "fixed" else {c: v[t.get("first", 0):t.get("last", AT - 1) + 1] for c, v in clocks.items()}
            yield name, sel, {**sel, "time": dict({k: v for k, v in t.items() if k in ("role", "op")}, phases=phases)}, points


def halfway(q, info, between):
    """The same at times between two saved states, which the clocks can carry beyond both. Not of gridded quantities, which show the nearest saved
    state, nor of w, whose change in time these states without neighbours do not have."""
    if q.grid is not None or q.id == "vertical_velocity":
        return
    for name, sel, points in plots(info, q, AT):
        t = sel["time"]
        if "frequency" not in sel and t["role"] == "fixed":
            yield name, sel, {**sel, "time": dict(t, index=between[int(t["index"])])}, points


def bounded(info, eng, log):
    """A transform in time in blocks of windows and frequencies, against the same with that of the functions of time held whole."""
    q, n = next(q for q in available(info) if q.id in ("temperature", "zeta", "phi")), info.times.size
    v = dict(role="fixed", level=info.on(q).nlev // 2) if q.levels and info.on(q).nlev else dict(role="none")
    sel = dict(quantity=q.id, vertical=v, window=max(n // 4, 8), time=dict(role="x"), frequency=dict(role="y"), value="power",
               latitude=dict(role="fixed", value=40.0), longitude=dict(role="reduce", op="mean"))
    got, most = [], transform.KEPT
    for transform.KEPT in (1 << 40, 0):
        eng.memo.clear()
        got.append(eng.fetch(eng.evaluate(sel, {})[0]).astype(np.float64))
    transform.KEPT = most
    log(f"power by time and frequency, in blocks and held whole: largest difference {np.nanmax(np.abs(got[1] - got[0])) / np.nanmax(np.abs(got[0])):.1e} of the largest value")


def compare(info, eng, other, twin, n, log, clocks=None, between=None):
    worst, count, refused = {}, 0, {}
    for q in available(info):
        S = twin.info.on(q).times.size
        S -= S == n                        # a change in time at the last state held would be of one side only
        if (clocks or between is not None) and S != AT:             # samples of its own, on no clock
            continue
        for name, sel, mine, points in at_phases(q, twin.info, clocks) if clocks else halfway(q, twin.info, between) if between is not None else ((a, b, b, c) for a, b, c in (*plots(twin.info, q, S), *more(q, twin.info, S))):
            try:
                want = other.fetch(other.evaluate(sel, points)[0]).astype(np.float64)
            except (SelectionError, KeyError, ValueError) as err:
                refused[name] = refused.get(name, 0) + 1
                try:
                    eng.evaluate(mine, points, between is not None)
                except (SelectionError, KeyError, ValueError):
                    continue
                raise AssertionError(f"{q.id}, {name}: shown of a compact file and refused of a run ({err})") from err
            got = eng.fetch(eng.evaluate(mine, points, between is not None)[0]).astype(np.float64)
            assert np.array_equal(np.isnan(got), np.isnan(want)), (q.id, name)
            if sel.get("value") in ("amplitude", "coherence") and len(want) == 2:       # magnitude and phase, which has no scale: as complex numbers
                got, want = (v[0] * np.exp(1j * np.radians(v[1])) for v in (got, want))
            if np.isnan(want).all():
                continue
            top = np.nanmax(np.abs(want))
            off = np.nanmax(np.abs(got - want)) / top if top > 0 else np.nanmax(np.abs(got))
            count += 1
            worst.setdefault(name, []).append((off, q.id, top, QUANTITIES[q.id].units))
    log(f"{count} plots, {sum(refused.values())} that neither has; largest differences as a share of the plot's largest value")
    for name, found in worst.items():
        log(f"    {name}: " + ", ".join(f"{off:.2g} ({qid}, up to {top:.4g} {units})" for off, qid, top, units in sorted(found, reverse=True)[:2]))


def run(infos, log=print):
    for info in infos:
        log(f"== {info.label}: {info.times.size} states, L = {info.l_max}, {info.nlev} levels")
        t0 = time.perf_counter()
        check_compact(info, log)
        log(f"took {time.perf_counter() - t0:.1f} s")
