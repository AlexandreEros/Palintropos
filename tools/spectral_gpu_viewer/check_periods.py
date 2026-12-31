"""Check the frequencies of the GPU viewer against double-precision transforms on the host.

    tools/spectral_gpu_viewer/run.sh periods --archive RUN.trop

The host multiplies the stored coefficients by the windows' rows (periods.py) in double precision and
synthesises the result, or synthesises every saved state first where the quantity is not linear in them. Signals are compared with
the saved states drawn without frequencies, and what lies beyond a range with the sum over every period. The mean of
the window is compared with the time mean the viewer draws without frequencies, and an oscillation longer than the window
with NumPy's least squares, neither of which uses those rows. A small run is transformed again with states off its interval put among its own.
Of another model's output (a ``.gcm`` file) it transforms the native values themselves.
Differences are printed as shares of the largest value; no threshold decides. Frame times follow.
"""
from __future__ import annotations

import io
import time
import zipfile
from dataclasses import replace

import cupy as cp
import numpy as np
from check_surfaces import context_of, reference, reference_height

from tropoi.representation.archive.capsule import open_storage
from tropoi.representation.archive.external import External
from tropoi.representation.diagnostics.pe_surfaces import pressure_columns
from tropoi.representation.visual.gpu_viewer import periods
from tropoi.representation.visual.gpu_viewer.archive import GpuArchive
from tropoi.representation.visual.gpu_viewer.catalog import QUANTITIES, TWINS, SelectionError, available
from tropoi.representation.visual.gpu_viewer.engine import Engine
from tropoi.representation.visual.gpu_viewer.external import SOLVER
from tropoi.representation.visual.gpu_viewer.transform import _Values
from tropoi.spatial.transforms.host_synthesis import synthesize_latlon, synthesize_wind_latlon

LAT, LON = np.linspace(-87.0, 87.0, 30), np.arange(-180.0, 180.0, 12.0)
DAY = 86400.0


class Host:
    """The same numbers in double precision."""

    def __init__(self, arch, level):
        self.arch, self.info, self.level, self.wind = arch, arch.info, level, None

    def coefficients(self, name):
        """(state, l, m) of a stored field, at the level of the check."""
        f = self.info.fields[name]
        rows = cp.asnumpy(self.arch.A[:, f["row0"] + (self.level if f["levels"] else 0)])
        out = np.zeros((rows.shape[0], self.arch.L + 1, self.arch.L + 1), dtype=np.complex128)
        out[:, self.arch.tri_l, self.arch.tri_m] = rows
        return out

    def field(self, qid):
        """(state, lat, lon) of a quantity."""
        if qid in ("u", "v", "wind_speed", "kinetic_energy"):
            self.wind = self.wind or [synthesize_wind_latlon(a, b, self.info.radius, LAT, LON) 
                                      for a, b in zip(self.coefficients("zeta"), self.coefficients("delta"))]
            u, v = (np.stack([w[k] for w in self.wind]) for k in (0, 1))
            return dict(u=u, v=v, wind_speed=np.hypot(u, v), kinetic_energy=(u * u + v * v) / 2)[qid]
        name = dict(surface_pressure="ln_ps", layer_depth="phi").get(qid, qid)
        out = np.stack([synthesize_latlon(a, LAT, LON) for a in self.coefficients(name)])
        return np.exp(out) if qid == "surface_pressure" else self.info.mean_depth + out / self.info.gravity \
            if qid == "layer_depth" else out


def transformed(x, w, value):
    """(window, frequency, ...) of the series ``x`` (state, ...): complex amplitude, or power."""
    B = w.rows(value)
    x = x[w.states]
    out = np.stack([np.tensordot(B, x[s:s + w.n], axes=(2, 0)) for s in w.places])
    Z = out[:, :, 0] - 1j * out[:, :, 1]
    shape = (1, -1) + (1,) * (Z.ndim - 2)
    if value == "power":
        return np.abs(Z) ** 2 * w.scale("power").reshape(shape)
    return Z * w.scale("amplitude").reshape(shape) * w.turn().reshape(w.turn().shape + (1,) * (Z.ndim - 2))


def least_squares(x, cycles):
    """A constant and an oscillation of ``cycles`` in the series ``x`` (state, lat, lon), by NumPy with the taper as weights:
    its complex amplitude in the middle, and 2/3 of the weighted variance it explains beyond a constant."""
    n = x.shape[0]
    h, a = periods.taper(n), 2 * np.pi * cycles * (np.arange(n) - (n - 1) / 2) / n
    A, y = np.stack([np.ones(n), np.cos(a), np.sin(a)], axis=1), x.reshape(n, -1)
    root = np.sqrt(h)[:, None]
    c = np.linalg.lstsq(A * root, y * root, rcond=None)[0]
    explained = (h @ (y - h @ y / h.sum()) ** 2 - h @ (y - A @ c) ** 2) / h.sum() * 2 / 3
    return (c[1] - 1j * c[2]).reshape(x.shape[1:]), explained.reshape(x.shape[1:])


def misfit(got, want):
    d, top = np.abs(got - want), np.abs(want).max()
    return f"max {d.max() / top:.2g}, rms {np.sqrt((d ** 2).mean()) / top:.2g} of {top:.4g}"


def whole(eng, sel, points):
    """The complex values of an amplitude or coherence selection."""
    v = eng.fetch(eng.evaluate({**sel, "value": sel.get("value", "amplitude")}, points)[0]).astype(np.float64)
    return v[0] * np.exp(1j * np.radians(v[1]))


def check_native(eng, info, qid, log):
    """A gridded quantity, on its nodes: the run's own array."""
    grid = eng.info.grids[qid]
    with (zipfile.ZipFile(eng.info.root) if eng.info.root.is_file() else open(eng.info.root)) as z:
        array = np.load(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith(f"{grid.array}.npy")))))
    level = 0 if grid.levels is None else grid.levels.size // 2
    x = sum(sign * array[:, variable, level].real.astype(np.float64) for variable, sign in grid.planes)
    sel = dict(quantity=qid, time=dict(role="reduce", op="mean", first=0, last=grid.times.size - 1), latitude=dict(role="y"),
               longitude=dict(role="x"), frequency=dict(role="fixed", value=7.3 / (grid.times.size * periods.step(grid.times))),
               vertical=dict(role="none") if grid.levels is None else dict(role="fixed", level=level))
    want = transformed(x, periods.windows(grid.times, sel), "amplitude")[0, 0]
    got = whole(eng, sel, None)
    ways = {(a, b): np.roll(want[::a], b, axis=1) for a in (1, -1) for b in (0, want.shape[1] // 2)}
    best = min(ways, key=lambda k: np.abs(got - ways[k]).max())          # the array's own order of nodes
    log(f"  {qid}, on its nodes: {misfit(got, ways[best])}" + (f" (nodes reordered {best})" if best != (1, 0) else ""))


def check_surfaces_of(eng, info, every, at, map_, log):
    """On a surface of constant pressure and of constant height: every state interpolated by pe_surfaces, then transformed."""
    storage, context = open_storage(info.root), context_of(info)
    p, z = 250e2, 5000.0
    on = {"pressure": [], "height": []}
    for i in range(info.times.size):
        columns = pressure_columns(np.asarray(storage.frame(i)), context, LAT, LON, vorticity_divergence=False)
        on["pressure"].append(reference(columns, p, context.r_dry)[0])
        on["height"].append(reference_height(columns, z * context.gravity, context.r_dry)[0])
    for kind, value in (("pressure", p), ("height", z)):
        for qid in ("temperature", "wind_speed"):
            sel = dict(quantity=qid, time=every, frequency=at, vertical={"role": "fixed", kind: value}, **map_)
            want = transformed(np.stack([o[qid] for o in on[kind]]), periods.windows(info.times, sel), "amplitude")[0, 0]
            got = whole(eng, sel, dict(latitude=LAT, longitude=LON))
            log(f"  {qid} at {f'{p / 100:.0f} hPa' if kind == 'pressure' else f'{z / 1000:.0f} km'}: {misfit(got, want)}")


def check_signal(eng, info, here, flat, map_, points, log):
    """The signals of three bands add up to the map the viewer draws of the saved state, by another route; and one band against
    the saved states, taken from the engine, filtered in double precision by numpy.fft."""
    S = info.times.size
    n = max(S // 4, periods.LEAST + 1)
    n -= 1 - n % 2
    f = periods.frequencies(n, periods.step(info.times), detrend=True)
    a, b = (f[0] + f[1]) / 2, (f[2] + f[3]) / 2
    middle = S // 3 + n // 2
    log(f"signals in windows of {n} states, about state {middle}:")
    cases = [(q, flat(q)) for q in ("temperature", "zeta", "u", "ln_ps", "layer_depth", "surface_pressure", "wind_speed", "geopotential",
                                    "free_surface_geopotential", "surface_temperature", "ground_temperature") if q in here]
    if "temperature" in here:
        cases += [("temperature", dict(role="fixed", pressure=250e2)), ("wind_speed", dict(role="fixed", height=5000.0))]
    for qid, vertical in cases:
        if not info.on(QUANTITIES[qid]).nlev or not QUANTITIES[qid].levels:
            vertical = dict(role="none")
        base = dict(quantity=qid, vertical=vertical, **map_)
        time_ = dict(role="fixed", index=middle)
        part = lambda *ends: eng.fetch(eng.evaluate({**base, "time": time_, "value": "signal", "window": n, "frequency": dict(      # noqa: E731
            role="reduce", op="sum", **dict(zip(("first", "last"), ends)))}, points)[0]).astype(np.float64)
        plain = eng.fetch(eng.evaluate({**base, "time": time_}, points)[0]).astype(np.float64)
        low, band, high = part(0.0, a), part(a, b), part(b, 1.0)
        name = f"  {qid}" + (" on a surface" if {"pressure", "height"} & set(vertical) else "")
        log(f"{name}: three bands against the saved state {misfit(low + band + high, plain)}; all periods {misfit(part(), plain)}")
        x = np.stack([eng.fetch(eng.evaluate({**base, "time": dict(role="fixed", index=middle - n // 2 + i)}, points)[0]) for i in range(n)])
        h = periods.taper(n)[:, None, None]
        X = np.fft.rfft(h * (x.astype(np.float64) - (h * x).sum(axis=0) / h.sum()), axis=0)
        k = np.fft.rfftfreq(n, periods.step(info.times))
        X[(k < a) | (k > b)] = 0
        log(f"    the band against numpy.fft {misfit(band, np.fft.irfft(X, n, axis=0)[n // 2])}")


def check_beyond(eng, info, vert, every, points, log):
    """The cells beyond a range of power, with its sum, against the sum over every period of the window."""
    S, dt = info.times.size, periods.step(info.times)
    log("power beyond a range, with the sum over it, against the sum of every period:")
    n = max(S // 4, periods.LEAST)
    first, last = 1.5 / (n * dt), 3.5 / (n * dt)
    for name, more in (("several windows", dict(time=every)), ("along time", dict(time=dict(role="x", first=0, last=S - 1))),
                       ("detrended", dict(time=every, detrend=True)), ("by order", dict(time=every, domain="spectral"))):
        place = (dict(degree=dict(role="reduce", op="sum"), order=dict(role="reduce", op="sum")) if "domain" in more else
                 dict(latitude=dict(role="fixed", value=LAT[22]), longitude=dict(role="fixed", value=LON[7])))
        sel = dict(quantity="zeta", vertical=vert, value="power", window=n, **more, **place)
        get = lambda **f: eng.fetch(eng.evaluate({**sel, "frequency": f}, points)[0]).astype(np.float64)      # noqa: E731
        axis, ends = get(role="y", first=first, last=last, beyond=True), dict(first=first, last=last)
        shown, whole_ = get(role="reduce", op="sum", **ends), get(role="reduce", op="sum")
        log(f"  {name}: {misfit((axis[0] + axis[-1]).ravel() + shown.ravel(), whole_.ravel())}; "
            f"the cells between unchanged: {np.array_equal(axis[1:-1], get(role='y', **ends))}")


def check_uneven(info, log, every=5):
    """The run with a state off the interval put after every fifth one, and one at the end, all of them not numbers: ordinary plots have
    them, and every route of the transform gives what it gives without them."""
    arch = GpuArchive(info, log=lambda *_: None)
    S, t = info.times.size, info.times
    after = np.append(np.arange(every, S - 1, every), S - 1)
    more = np.append((t[after[:-1]] + 0.37 * (t[after[:-1] + 1] - t[after[:-1]])), t[-1] + 0.1 * (t[-1] - t[-2]))
    order = np.argsort(np.append(t, more))
    own = np.flatnonzero(order < S)
    vert = dict(role="fixed", level=info.nlev // 2) if info.nlev else dict(role="none")
    place, points = dict(latitude=dict(role="y"), longitude=dict(role="x")), dict(latitude=LAT, longitude=LON)
    n = max(S // 4, periods.LEAST)
    cases = {"linear": dict(place), "values": dict(place, quantity="wind_speed"), "power": dict(place, value="power"),
             "coefficients": dict(domain="spectral", value="power", degree=dict(role="y"), order=dict(role="x")),
             "round parallels": dict(domain="parallels", value="power", latitude=dict(role="y"), order=dict(role="x"))}

    def evaluated(info):
        arch.info = info
        eng, last = Engine(arch), info.times.size - 1
        out = {}
        for name, case in cases.items():
            sel = {"quantity": "zeta", "value": "amplitude", "vertical": vert, "window": n, **case,
                   "time": dict(role="reduce", op="mean", first=0, last=last)}
            out[name] = eng.fetch(eng.evaluate({**sel, "frequency": dict(role="fixed", value=3.3 / (n * periods.step(info.times)))}, points)[0])
        plain = eng.fetch(eng.evaluate(dict(quantity="zeta", vertical=vert, time=dict(role="fixed", index=last), **place), points)[0])
        return out, plain

    want, _ = evaluated(info)
    A = cp.full((order.size,) + arch.A.shape[1:], cp.nan, dtype=arch.A.dtype)
    A[cp.asarray(own)] = arch.A
    arch.A = A
    got, plain = evaluated(replace(info, times=np.append(t, more)[order]))
    log(f"{more.size} states off the interval put among {S}, against the run without them:")
    for name in cases:
        a, b = got[name], want[name]
        log(f"  {name}: {misfit(np.nan_to_num(a), np.nan_to_num(b))}; no value lost: {np.array_equal(np.isnan(a), np.isnan(b))}")
    log(f"  the last of them, all NaN, is on an ordinary map: {bool(np.isnan(plain).all())}")
    arch.free()


def check_external(info, log):
    """The output of another model: its native values at one level, on its own nodes and rows."""
    arch = GpuArchive(info, log=lambda *_: None)
    eng = Engine(arch)
    log(f"{info.run_id}: {info.times.size} saved states {periods.step(info.times) / DAY:.5g} days apart")
    names = [q for q in ("temperature", "u", "v", "wind_speed", "surface_temperature", "lw_up") if TWINS[q] in info.grids]
    for own in names:
        qid, grid = TWINS[own], info.grids[TWINS[own]]
        S, dt = grid.times.size, periods.step(grid.times)
        level = 0 if grid.levels is None else grid.levels.size // 2
        with External(info.root) as z:
            x = np.concatenate([np.array(part[:, level], dtype=np.float64) for part in z.quantity(own)])
        rows = np.asarray(grid.nodes[1]) / np.sum(grid.nodes[1])
        every = dict(role="reduce", op="mean", first=0, last=S - 1)
        vertical = dict(role="none") if grid.levels is None else dict(role="fixed", level=level)
        sel = dict(quantity=qid, time=every, frequency=dict(role="fixed", value=7.3 / (S * dt)), vertical=vertical,
                   latitude=dict(role="y"), longitude=dict(role="x"))
        got, want = whole(eng, sel, None), transformed(x, periods.windows(grid.times, sel), "amplitude")[0, 0]
        ways = {(a, b): np.roll(want[::a], b, axis=1) for a in (1, -1) for b in (0, want.shape[1] // 2)}
        log(f"  {own}, map of one frequency: {misfit(got, min(ways.values(), key=lambda w: np.abs(got - w).max()))}")
        mean = dict(role="reduce", op="mean")
        sel.update(frequency=dict(role="x"), latitude=mean, longitude=mean)
        w = periods.windows(grid.times, sel)
        want = (transformed(x, w, "power")[0].mean(axis=-1) * rows).sum(axis=-1)
        t0 = time.perf_counter()
        got = eng.fetch(eng.evaluate({**sel, "value": "power"})[0]).reshape(-1)
        took = (time.perf_counter() - t0) * 1e3
        log(f"    spectrum of its power, mean over the sphere: {misfit(got, want)}; {took:.0f} ms; "
            f"most at {1 / w.f[got.argmax()] / DAY:.3g} days")
    log(f"  GPU memory in the pool: {cp.get_default_memory_pool().total_bytes() / 2**20:.0f} MiB")
    arch.free()


def check_archive(info, log):
    arch = GpuArchive(info, log=lambda *_: None)
    eng = Engine(arch)
    kept, k = periods.sequence(info.times), (info.nlev or 1) // 2
    S = kept.size                          # of the states frequencies are found from
    host, points = Host(arch, k), dict(latitude=LAT, longitude=LON)
    dt = periods.step(info.times)
    here = {q.id for q in available(info)}
    log(f"{info.run_id}: {S} of {info.times.size} saved states, {dt / DAY:.4g} days apart")
    vert = dict(role="fixed", level=k) if info.nlev else dict(role="none")
    flat = lambda q: vert if q not in ("ln_ps", "surface_pressure") else dict(role="none")      # noqa: E731
    every, map_ = dict(role="reduce", op="mean", first=int(kept[0]), last=int(kept[-1])), dict(latitude=dict(role="y"), longitude=dict(role="x"))
    f0 = 7.3 / (S * dt)                    # between two frequencies of the window
    at = dict(role="fixed", value=f0)

    log("maps of one frequency, magnitude and phase as one complex number:")
    for qid in ("temperature", "zeta", "delta", "u", "ln_ps", "layer_depth", "surface_pressure", "wind_speed", "kinetic_energy"):
        if qid not in here:
            continue
        sel = dict(quantity=qid, time=every, frequency=at, vertical=flat(qid), **map_)
        w = periods.windows(info.times, sel)
        want = transformed(host.field(qid), w, "amplitude")[0, 0]
        log(f"  {qid}: {misfit(whole(eng, sel, points), want)}")
        if QUANTITIES[qid].linear:          # the other route to the same numbers
            with eng.stream:
                v = _Values(eng, {**sel, "value": "amplitude"}, points, w)
                Z = eng.fetch(v.complex(slice(0, 1), slice(0, 1)))
            log(f"    synthesised first, then transformed: {misfit(Z[0, 0, 0], want)}")

    log("the mean of the window, and an oscillation that has done 0.6 of a cycle in it:")
    for qid in ("temperature", "zeta", "u", "ln_ps", "layer_depth", "surface_pressure", "wind_speed", "geopotential", "free_surface_geopotential"):
        if qid not in here:
            continue
        base = dict(quantity=qid, time=every, vertical=flat(qid), **map_)
        got = whole(eng, {**base, "frequency": dict(role="fixed", value=0.0)}, points)
        plain = eng.fetch(eng.evaluate(base, points)[0]).astype(np.float64)
        log(f"  {qid}: mean against the time mean {misfit(got, plain)}")
        for value in ("amplitude", "power") if "geopotential" not in qid else ():        # the host has none of it
            sel = {**base, "frequency": dict(role="fixed", value=0.6 / (S * dt)), "value": value}
            z, explained = least_squares(host.field(qid)[kept], 0.6)
            v = whole(eng, sel, points) if value == "amplitude" else eng.fetch(eng.evaluate(sel, points)[0]).astype(np.float64)
            log(f"    {value} against least squares: {misfit(v, z if value == 'amplitude' else explained)}")

    log("quantities formed from others, against the transform of their maps of each state:")
    for qid in ("sigma_dot", "omega", "vertical_velocity"):
        if qid not in here or S > 150:
            continue
        x = np.full((info.times.size, LAT.size, LON.size), np.nan)
        for t in kept:
            x[t] = eng.fetch(eng.evaluate(dict(quantity=qid, time=dict(role="fixed", index=int(t)), vertical=vert, **map_), points)[0])
        sel = dict(quantity=qid, time=every, frequency=at, vertical=vert, **map_)
        w = periods.windows(info.times, sel)
        log(f"  {qid}: {misfit(whole(eng, sel, points), transformed(x, w, 'amplitude')[0, 0])}")

    log("the same with the mean and the trend removed first:")
    for qid in ("temperature", "zeta", "wind_speed"):
        if qid in here:
            sel = dict(quantity=qid, time=every, frequency=at, vertical=flat(qid), detrend=True, **map_)
            log(f"  {qid}: {misfit(whole(eng, sel, points), transformed(host.field(qid), periods.windows(info.times, sel), 'amplitude')[0, 0])}")

    check_signal(eng, info, here, flat, map_, points, log)
    check_beyond(eng, info, vert, every, points, log)

    for qid in ("surface_temperature", "ground_temperature"):
        if qid in here:
            check_native(eng, info.on(QUANTITIES[qid]), qid, log)
    if info.interfaces is not None and S <= 100:         # the reference takes the whole column of every state
        check_surfaces_of(eng, info, every, at, map_, log)

    qid = "zeta"
    x = host.field(qid)
    n = max(periods.LEAST, S // 4)
    log(f"windows of {n} states of {qid}:")
    base = dict(quantity=qid, vertical=vert, window=n, value="power")
    sel = dict(base, time=dict(role="y", first=int(kept[0]), last=int(kept[-1])), frequency=dict(role="x"), latitude=dict(role="fixed", value=LAT[22]),
               longitude=dict(role="fixed", value=LON[7]))
    w = periods.windows(info.times, sel)
    got = eng.fetch(eng.evaluate(sel, points)[0])
    log(f"  power by time and frequency at a point: {misfit(got, transformed(x[:, 22, 7], w, 'power'))}")
    sel = dict(base, time=every, frequency=at, value="coherence", **map_,
               reference=dict(latitude=dict(value=LAT[22]), longitude=dict(value=LON[7]), vertical=dict(level=k)))
    w = periods.windows(info.times, sel)
    Z = transformed(x, w, "amplitude")[:, 0]
    R = Z[:, 22, 7][:, None, None]
    cross = (Z * R.conj()).sum(axis=0)
    want = np.abs(cross) * cross / ((np.abs(Z) ** 2).sum(axis=0) * (np.abs(R) ** 2).sum(axis=0))
    log(f"  coherence with a point, {w.starts.size} windows: {misfit(whole(eng, sel, points), want)}")
    sel = dict(quantity=qid, vertical=vert, value="power", time=every, frequency=dict(role="y"), latitude=dict(role="x"),
               longitude=dict(role="reduce", op="mean"))
    if info.quadrature:
        w = periods.windows(info.times, sel)
        lon = np.arange(info.nlon) * 360 / info.nlon
        series = np.stack([synthesize_latlon(a, LAT, lon) for a in host.coefficients(qid)])
        want = transformed(series, w, "power")[0].mean(axis=-1)
        log(f"  zonal mean of the power, frequency by latitude: {misfit(eng.fetch(eng.evaluate(sel, points)[0]), want)}")

    log("coefficients, each frequency in both senses:")
    n, m = dict(degree=dict(role="reduce", op="sum")), dict(order=dict(role="x"))
    sel = dict(domain="spectral", quantity=qid, value="power", time=every, frequency=dict(role="y"), vertical=vert, **n, **m)
    w = periods.windows(info.times, sel)
    B, a = w.rows("power"), host.coefficients(qid)[w.states]
    CS = np.tensordot(B, a, axes=(2, 0))
    Z = CS[:, 0] + 1j * np.sign(w.f)[:, None, None] * CS[:, 1]
    share = np.where(np.arange(info.l_max + 1) == 0, 1.0, 2.0) / (4 * np.pi)
    want = (np.abs(Z) ** 2).sum(axis=1) * share * w.scale("power")[:, None]
    got = eng.fetch(eng.evaluate(sel, {})[0])
    log(f"  power by order and frequency, the mean apart: {misfit(got[w.f != 0], want[w.f != 0])}")
    log(f"  power of the mean by order: {misfit(got[w.f == 0], want[w.f == 0])}")
    summed = float(eng.fetch(eng.evaluate({**sel, "frequency": dict(role="reduce", op="sum"), "order": dict(role="reduce", op="sum")}, {})[0]).reshape(-1)[0])
    one = dict(quantity=qid, vertical=vert, value="power", time=every, frequency=dict(role="reduce", op="sum"),
               latitude=dict(role="reduce", op="mean"), longitude=dict(role="reduce", op="mean"))
    if info.quadrature:
        total = float(eng.fetch(eng.evaluate(one, points)[0]).reshape(-1)[0])
        log(f"  its sum over the window's own frequencies {summed:.6g}; the variance of the field, mean over the sphere, {total:.6g}")

    log("frame times (ms), each frequency new:")
    big = dict(latitude=np.linspace(-90, 90, 237), longitude=np.linspace(-180, 180, 474, endpoint=False))
    half = max(periods.LEAST, S // 8)
    cases = [("map of one frequency", dict(quantity=qid, vertical=vert, time=every, **map_), big, "amplitude"),
             ("map of its power", dict(quantity=qid, vertical=vert, time=every, **map_), big, "power"),
             ("map, a window at a time", dict(quantity=qid, vertical=vert, window=half, time=dict(role="fixed", index=S // 2), **map_), big, "amplitude"),
             ("map of a signal", dict(quantity=qid, vertical=vert, window=half, time=dict(role="fixed", index=S // 2),
                                      frequency=dict(role="reduce", op="sum", first=3 / (half * dt), last=6 / (half * dt)), **map_), big, "signal"),
             ("map of coherence", dict(quantity=qid, vertical=vert, window=half, time=every, **map_,
                                       reference=dict(latitude=dict(value=60.0), longitude=dict(value=0.0), vertical=dict(level=k))), big, "coherence"),
             ("frequency by latitude, zonal mean of power", dict(quantity=qid, vertical=vert, time=every, frequency=dict(role="x"),
                                                                latitude=dict(role="y"), longitude=dict(role="reduce", op="mean")), big, "power"),
             ("the same of a range", dict(quantity=qid, vertical=vert, time=every, latitude=dict(role="y"), longitude=dict(role="reduce", op="mean"),
                                          frequency=dict(role="x", first=0.05 / dt, last=0.1 / dt)), big, "power"),
             ("the same with what lies beyond", dict(quantity=qid, vertical=vert, time=every, latitude=dict(role="y"), longitude=dict(role="reduce", op="mean"),
                                                     frequency=dict(role="x", first=0.05 / dt, last=0.1 / dt, beyond=True)), big, "power"),
             ("spectrogram of a point", dict(quantity=qid, vertical=vert, window=half, time=dict(role="x", first=int(kept[0]), last=int(kept[-1])),
                                             frequency=dict(role="y"), latitude=dict(role="fixed", value=60.0), longitude=dict(role="fixed", value=0.0)), big, "power")]
    if "kinetic_energy" in here:
        small = {c: v[::2] for c, v in big.items()}
        cases.append(("map of kinetic energy's", dict(quantity="kinetic_energy", vertical=vert, time=every, **map_), small, "amplitude"))
    for name, sel, pts, value in cases:
        took = []
        for j in range(6):
            s = dict(sel, value=value)
            s.setdefault("frequency", dict(role="fixed", value=(3 + 1.37 * j) / (S * dt) + 1 / (half * dt)))
            if s["time"]["role"] == "fixed":
                s["time"] = dict(role="fixed", index=S // 2 + j)
            cp.cuda.Device().synchronize()
            t0 = time.perf_counter()
            eng.evaluate(s, pts)
            cp.cuda.Device().synchronize()
            took.append((time.perf_counter() - t0) * 1e3)
        log(f"  {name}: first {took[0]:.1f}, then {np.median(took[1:]):.1f}")
    try:
        eng.evaluate(dict(quantity=qid, vertical=vert, time=dict(role="x", first=int(kept[0]), last=int(kept[-1])), frequency=at, value="power",
                          latitude=dict(role="fixed", value=0.0), longitude=dict(role="fixed", value=0.0)))
    except SelectionError as err:
        log(f"refused as it should be: {err}")
    arch.free()


def run(infos, log=print):
    for info in infos:
        (check_external if info.solver == SOLVER else check_archive)(info, log)
        if info.solver != SOLVER and info.state_bytes() < 2**28 and not periods.left_out(info.times).size:      # held twice
            check_uneven(info, log)
