"""Check the plots of a run rebuilt from its strongest frequencies against the host.

The whole run is rebuilt in NumPy, in double precision and by another route (a discrete Fourier transform of every row, its
other frequencies set to zero, and back; direct sums for the states outside the window), and put on the GPU in place of the
saved states. Every kind of plot of that run, made as any run's is, is then compared with the same plot of the saved run with
``kept`` in the selection. Nothing is shared but the order of the frequencies, and that is checked too: the share of the
variance said to be held against one less the variance of what is missing, and every frequency kept against the saved states.

The differences are printed as diagnostics, beside the largest value; no threshold decides.
"""
from __future__ import annotations

import time
from copy import copy

import cupy as cp
import numpy as np

from tropoi.representation.visual.gpu_viewer import fewer
from tropoi.representation.visual.gpu_viewer.archive import GpuArchive
from tropoi.representation.visual.gpu_viewer.catalog import QUANTITIES, SelectionError, available
from tropoi.representation.visual.gpu_viewer.engine import Engine

LAT, LON = np.linspace(-87.0, 87.0, 30), np.linspace(-177.0, 177.0, 60)


def rebuilt(x, ranking, kept):
    """The saved states ``x`` (state, anything) from the strongest ``kept`` frequencies and the mean, in double precision."""
    at, n = ranking.window, ranking.window.n
    shape, x = x.shape, np.asarray(x[at.states], dtype=np.complex128 if x.dtype.kind == "c" else np.float64).reshape(n, -1)
    F = np.fft.fft(x, axis=0)
    on = np.zeros(n, dtype=bool)
    k = ranking.order[:kept]
    on[0] = on[k] = on[-k] = True
    F[~on] = 0
    inside = np.fft.ifft(F, axis=0)
    out = np.empty((shape[0], x.shape[1]), dtype=np.complex128)
    for s in np.setdiff1d(np.arange(shape[0]), at.states):       # the series goes on
        j = np.fft.fftfreq(n, 1 / n)
        if n % 2 == 0:                         # the fastest is a cosine, half of it at each sense
            half = F[n // 2] * np.cos(np.pi * at.place[s]) / n
            j[n // 2] = 0
            out[s] = (F * np.exp(2j * np.pi * j * at.place[s] / n)[:, None]).sum(axis=0) / n - F[n // 2] / n + half
        else:
            out[s] = (F * np.exp(2j * np.pi * j * at.place[s] / n)[:, None]).sum(axis=0) / n
    out[at.states] = inside
    return (out if x.dtype.kind == "c" else out.real).reshape(shape)


def plots(info, q, S):
    """(name, selection, points) of the kinds of plot that a quantity can have."""
    t, lat, lon = dict(role="fixed", index=float(S // 2)), dict(role="y"), dict(role="x")
    both, mean = dict(latitude=LAT, longitude=LON), dict(role="reduce", op="mean")
    levels = q.levels and info.on(q).nlev > 1
    v = dict(role="fixed", level=info.on(q).nlev // 2) if levels else dict(role="none") if not q.levels or not info.on(q).nlev else dict(role="fixed", level=0)
    place = dict(latitude=dict(role="fixed", value=30.0), longitude=dict(role="fixed", value=40.0))
    base = dict(quantity=q.id, vertical=v)
    yield "map", {**base, "time": t, "latitude": lat, "longitude": lon}, both
    yield "map of the last state", {**base, "time": dict(role="fixed", index=S - 1), "latitude": lat, "longitude": lon}, both
    yield "map of the mean over time", {**base, "time": dict(mean, first=1, last=S - 1), "latitude": lat, "longitude": lon}, both
    yield "map of the maximum over time", {**base, "time": dict(role="reduce", op="max", first=0, last=min(S - 1, 99)), "latitude": lat, "longitude": lon}, both
    yield "time by latitude", {**base, "time": dict(role="x", first=0, last=S - 1), "latitude": lat, "longitude": place["longitude"]}, dict(latitude=LAT)
    yield "line in time", {**base, "time": dict(role="x", first=0, last=S - 1), **place}, {}
    yield "one period", {**base, "time": dict(mean, first=0, last=S - 1), "latitude": lat, "longitude": lon, "value": "amplitude",
                         "frequency": dict(role="fixed", value=0.11 / np.diff(info.on(q).times).mean())}, both
    if levels:
        yield "section, zonal mean", {**base, "time": t, "vertical": dict(role="y"), "latitude": dict(role="x"), "longitude": mean}, dict(latitude=LAT)
        yield "mean over the column", {**base, "time": t, "vertical": mean, "latitude": lat, "longitude": lon}, both
        yield "500 hPa times pₛ/1000 hPa", {**base, "time": t, "vertical": dict(role="fixed", pressure=PRESSURE[0]), "latitude": lat, "longitude": lon}, both
    yield "coefficients", {**base, "domain": "spectral", "time": t, "degree": dict(role="y"), "order": dict(role="x"), "value": "power", "scale": "linear"}, {}
    yield "waves round parallels", {**base, "domain": "parallels", "time": t, "latitude": lat, "order": dict(role="x"), "value": "amplitude", "scale": "linear"}, dict(latitude=LAT)


PRESSURE = [5e4]


def check_kept(info, log):
    arch = GpuArchive(info, log=lambda *_: None)
    eng, S = Engine(arch), info.times.size
    if why := fewer.refusal(info):
        log(f"not evaluated: {why}")
        return
    t0 = time.perf_counter()
    r = eng.rank()
    at = r.window
    log(f"{r.most} frequencies of {at.n} states of {S}, {at.dt:.6g} s apart, ranked in {time.perf_counter() - t0:.2f} s; "
        f"{'no' if info.sky.solar is None else f'{at.n * at.dt / info.sky.solar:.4f}'} solar days, "
        f"{'no' if info.sky.orbit is None else f'{at.n * at.dt / info.sky.orbit:.4f}'} orbits in the window")
    log("strongest: " + ", ".join(fewer.name(r, i, info.sky.solar, info.sky.orbit, _clock(info)) for i in range(min(8, r.most))))
    A = cp.asnumpy(arch.A)
    weights = fewer.weights(info, arch.tri_l, arch.tri_m)
    if "ln_ps" in info.fields:
        PRESSURE[0] = 0.5 * float(np.exp(A[0, info.fields["ln_ps"]["row0"], 0].real / np.sqrt(4 * np.pi)))
    for kept in sorted({1, 2, min(20, r.most), r.most // 2, r.most} - {0}):
        want = rebuilt(A, r, kept)
        x = A[at.states].astype(np.complex128)
        gone = x - want[at.states]
        x = x - x.mean(axis=0)
        for name, rows in weights.items():
            total, left = (sum((np.abs(y[:, k]) ** 2 @ w).mean() for k, w in rows.items()) for y in (x, gone))
            log(f"{kept} kept, variance of {name}: {100 * r.held[name][kept - 1]:.4f} % held, {100 * (1 - left / total):.4f} % by what is missing")
        if kept == r.most:
            log(f"{kept} kept, every one: the rebuilt states of the window differ from the saved ones by {np.abs(gone).max() / np.abs(A).max():.2g} of the largest coefficient")
        twin = copy(arch)
        twin.A = cp.asarray(want.astype(np.complex64))
        twin.grids = {n: g and (cp.asarray(rebuilt(cp.asnumpy(g[0]), r, kept).astype(np.float32)), g[1]) if g and g[0].shape[0] == S else g
                      for n, g in arch.grids.items()}
        compare_plots(info, eng, Engine(twin), kept, S, log)
        del twin


def compare_plots(info, eng, other, kept, S, log):
    worst, count, refused = {}, 0, 0
    for q in available(info):
        if q.grid is not None and info.on(q).times.size != S:
            continue
        for name, sel, points in plots(info, q, S):
            try:
                want = other.fetch(other.evaluate(sel, points)[0]).astype(np.float64)
            except (SelectionError, KeyError):
                refused += 1
                continue
            got = eng.fetch(eng.evaluate({**sel, "kept": kept}, points)[0]).astype(np.float64)
            assert np.array_equal(np.isnan(got), np.isnan(want)), (q.id, name)
            if sel.get("value") == "amplitude":               # magnitude and phase, which has no scale: as complex numbers
                got, want = (v[0] * np.exp(1j * np.radians(v[1])) for v in (got, want))
            if np.isnan(want).all():
                continue
            top = np.nanmax(np.abs(want))
            off = np.nanmax(np.abs(got - want)) / top if top > 0 else np.nanmax(np.abs(got))
            count += 1
            if off > worst.get(name, (-1,))[0]:
                worst[name] = off, q.id, top, QUANTITIES[q.id].units
    log(f"{kept} kept: {count} plots, {refused} that the run does not have; largest difference as a share of the plot's largest value")
    for name, (off, qid, top, units) in worst.items():
        log(f"    {name}: {off:.2g} ({qid}, up to {top:.4g} {units})")


def _clock(info):
    from tropoi.representation.visual.gpu_viewer.clock import Clock
    return Clock(info.sky)


def run(infos, log=print):
    for info in infos:
        log(f"== {info.label}: {info.times.size} states, L = {info.l_max}, {info.nlev} levels")
        t0 = time.perf_counter()
        check_kept(info, log)
        log(f"took {time.perf_counter() - t0:.1f} s")
