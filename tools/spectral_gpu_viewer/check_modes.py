"""Check the vertical modes against double precision on the host.

    tools/spectral_gpu_viewer/run.sh modes --archive RUN.trop

A mode is a sum over the layers, a_j = sum_k w_k p_j(σ_k) f_k. The reference makes it on the host in double precision from the stored
coefficients: of the fields synthesised there on every level, of the coefficients themselves, of their Fourier sums, and of the
saved states' for oscillations. Three identities tie the modes to what the viewer computes without them: mode 0 is the mean over the
column, the squares add up to the mean of the square, and the sum of a_j p_j gives the levels back. Differences are shares of the
largest value, of all modes together and of each mode's own; no threshold decides. Frame times follow.
"""
from __future__ import annotations

import time

import cupy as cp
import numpy as np
from check_fields import frame
from check_parallels import LAT, Host, misfit

from tropoi.representation.visual.gpu_viewer import periods
from tropoi.representation.visual.gpu_viewer.archive import GpuArchive, triangle
from tropoi.representation.visual.gpu_viewer.catalog import QUANTITIES, SelectionError, available, no_modes, vertical_modes
from tropoi.representation.visual.gpu_viewer.engine import Engine

SUM, X, Y = dict(role="reduce", op="sum"), dict(role="x"), dict(role="y")


def each(got, want) -> str:
    """The difference as a share of the largest value, and the largest of the shares of each mode's own; modes first."""
    own = np.nanmax(np.abs(got - want), axis=tuple(range(1, want.ndim))) / np.nanmax(np.abs(want), axis=tuple(range(1, want.ndim)))
    return f"{misfit(got, want)}, of its own largest value {own.max():.1e} (mode {own.argmax()})"


def check(info, log):
    arch = GpuArchive(info, log=lambda *_: None)
    eng, S = Engine(arch), info.times.size
    log(f"{info.run_id}: {S} saved states, L = {arch.L}, {info.nlev} levels")
    here = [q.id for q in available(info) if not no_modes(info.on(q), q)]
    log("  offered: " + ", ".join(here))
    if not here:
        refused(eng, info, log)
        return
    P, w = vertical_modes(info)
    K = info.nlev
    x = (2 * info.full_levels - info.interfaces[0] - info.interfaces[-1]) / (info.interfaces[-1] - info.interfaces[0])
    log(f"the basis: orthonormal to {np.abs((P * w) @ P.T - np.eye(K)).max():.1e}, complete to {np.abs(P.T @ P * w - np.eye(K)).max():.1e}")
    far = [np.sqrt(w @ (P[j] - np.sqrt(2 * j + 1) * np.polynomial.legendre.legval(x, [0] * j + [1])) ** 2) for j in range(K)]
    log("  distance of mode j from the Legendre polynomial of degree j, rms over the mass: "
        + ", ".join(f"{j}: {far[j]:.2g}" for j in (*range(min(K, 9)), *range(10, K, 5))))
    top = info.full_levels < 0.01
    log(f"  share of the square of mode j above σ = 0.01 ({top.sum()} layers): " + ", ".join(f"{j}: {w[top] @ P[j, top] ** 2:.2f}" for j in range(0, K, 5)))

    lon = np.arange(2 * arch.L + 4) * 360.0 / (2 * arch.L + 4)
    points = dict(latitude=LAT, longitude=lon)
    now = dict(role="fixed", index=S - 1)
    W = P * w

    def get(sel, at=points):
        return eng.fetch(eng.evaluate(sel, at)[0]).astype(np.float64)

    def modes(qid, **more):
        return {**dict(quantity=qid, vertical_domain="modes", time=now, mode=X, latitude=Y, longitude=dict(role="fixed", value=float(lon[7])), scale="linear"), **more}

    hosts = [Host(arch, k) for k in range(K)]
    log("amplitudes by mode and latitude on a meridian, against the levels synthesised on the host (geopotential, pressure, density: the viewer's levels):")
    for qid in here:
        if qid in ("geopotential", "pressure", "density"):
            f = get(dict(quantity=qid, time=now, vertical=X, latitude=Y, longitude=modes(qid)["longitude"])).T
        else:
            f = [h.fields({"wind_speed": "kinetic_energy"}.get(qid, qid), S - 1) for h in hosts]
            f = np.array([sum(a**2 for a in v) if len(v) == 2 else v[0] for v in f])[:, :, 7]
            f = np.sqrt(2 * f) if qid == "wind_speed" else f
        want, got = W @ f, get(modes(qid)).T
        square = get(modes(qid, value="power")).T
        mean = get(dict(quantity=qid, time=now, vertical=dict(role="reduce", op="mean"), latitude=Y, longitude=modes(qid)["longitude"]))
        total = get(modes(qid, value="power", mode=SUM)).ravel()
        log(f"  {qid}: {each(got, want)}; mode 0 against the mean over σ {misfit(got[0], mean)}; squares {misfit(square, want ** 2)}; "
            f"their sum against the mean of the square {misfit(total, w @ f ** 2)}; the levels from all modes {misfit(P.T @ got, f)}")

    log("maps, reductions in the viewer's order (longitude, latitude, modes, time), against the host:")
    for qid in [q for q in ("temperature", "wind_speed") if q in here]:
        f = np.array([h.fields("kinetic_energy" if qid == "wind_speed" else qid, S - 1) for h in hosts])
        f = np.sqrt(2 * (f ** 2).sum(axis=1)) if qid == "wind_speed" else f[:, 0]
        a = np.tensordot(W, f, 1)
        said = []
        for j in (0, 1, 3, K // 2):
            said.append(f"mode {j} {misfit(get(modes(qid, mode=dict(role='fixed', value=j), longitude=X)), a[j])}")
        for name, part, want in (("sum of squares", {}, (a ** 2).sum(axis=0)), ("of modes 1 to 5", dict(first=1, last=5), (a[1:6] ** 2).sum(axis=0)),
                                 ("largest square", dict(op="max"), (a ** 2).max(axis=0))):
            said.append(f"{name} {misfit(get(modes(qid, value='power', mode={**SUM, **part}, longitude=X)), want)}")
        log(f"  {qid}: " + "; ".join(said))

    log("coefficients by mode, against those projected on the host:")
    _, tl, tm = triangle(arch.L)
    factor = np.where(tm == 0, 1.0, 2.0) / (4 * np.pi)
    for qid in [q for q in ("temperature", "zeta") if q in here]:
        c = W @ np.array(frame(arch, qid, S - 1))[:, tl, tm]
        share = np.abs(c) ** 2 * factor
        for which, number in (("degree", tl), ("order", tm)):
            want = np.stack([np.bincount(number, s, arch.L + 1) for s in share])
            other = {"degree": "order", "order": "degree"}[which]
            got = get({**modes(qid), "domain": "spectral", "value": "power", which: Y, other: SUM}).T
            log(f"  {qid}, power by {which} and mode: {each(got, want)}")
        total = get({**modes(qid), "domain": "spectral", "value": "power", "mode": SUM, "degree": X, "order": SUM}).ravel()
        level = get(dict(domain="spectral", quantity=qid, scale="linear", value="power", time=now, vertical=dict(role="reduce", op="mean"), degree=X, order=SUM)).ravel()
        log(f"  {qid}, power by degree, summed over the modes against its mean over σ: {misfit(total, level)}")
    if "kinetic_energy" in here:
        ke = {**modes("kinetic_energy"), "domain": "spectral", "value": "power", "degree": X, "order": SUM, "mode": SUM}
        level = get(dict(domain="spectral", quantity="kinetic_energy", scale="linear", value="power", time=now, vertical=dict(role="reduce", op="mean"), degree=X, order=SUM)).ravel()
        log(f"  kinetic energy by degree, summed over the modes of the wind against its mean over σ: {misfit(get(ke).ravel()[1:], level[1:])}")
    log("waves round each parallel by mode, against the host:")
    for qid in [q for q in ("temperature", "u") if q in here]:
        Z = np.tensordot(W, np.array([h.waves(qid, S - 1)[0] for h in hosts]), 1)            # mode, latitude, order
        at = dict(role="fixed", value=float(LAT[11]))
        sel = {**{k: v for k, v in modes(qid).items() if k != "longitude"}, "domain": "parallels", "value": "power", "latitude": at, "order": Y}
        m, a = get({**sel, "value": "amplitude"}, dict(latitude=LAT))
        zone = m * np.exp(1j * np.radians(a))
        log(f"  {qid} at {LAT[11]:g}°: power {each(np.nan_to_num(get(sel, dict(latitude=LAT)).T), np.abs(Z[:, 11]) ** 2)}; complex value {np.nanmax(np.abs(zone.T - Z[:, 11])) / np.abs(Z[:, 11]).max():.1e}")
    if "kinetic_energy" in here:
        Z = np.tensordot(W, np.array([h.waves("kinetic_energy", S - 1) for h in hosts]), 1)           # mode, component, latitude, order
        want = (np.abs(Z[:, :, 11]) ** 2).sum(axis=1)
        sel = {**{k: v for k, v in modes("kinetic_energy").items() if k != "longitude"}, "domain": "parallels", "value": "power", "latitude": at, "order": Y}
        got = np.nan_to_num(get(sel, dict(latitude=LAT)).T)
        level = np.nan_to_num(get({**{k: v for k, v in sel.items() if k not in ("mode", "vertical_domain")}, "vertical": dict(role="reduce", op="mean")}, dict(latitude=LAT)))
        log(f"  kinetic energy at {LAT[11]:g}°, of the wind's modes: {each(got, want)}; summed over the modes against its mean over σ {misfit(got.sum(axis=0), level.ravel())}")
    oscillations(eng, info, hosts, W, here, modes, get, log)
    refused(eng, info, log)
    log("frame times (ms), each time new; median of 40:")
    fine = dict(latitude=np.linspace(-90, 90, 474), longitude=np.linspace(-180, 180, 812))
    for name, sel in (("map of mode 1, temperature", modes("temperature", mode=dict(role="fixed", value=1), longitude=X)),
                      ("map of mode 1, wind speed", modes("wind_speed", mode=dict(role="fixed", value=1), longitude=X)),
                      ("latitude x mode, temperature", modes("temperature")), ("latitude x mode, wind speed", modes("wind_speed")),
                      ("latitude x mode, power of the zonal wind round each parallel", modes("u", value="power", longitude=dict(role="reduce", op="mean"))),
                      ("degree x mode, temperature", {**modes("temperature"), "domain": "spectral", "value": "power", "degree": Y, "order": SUM})):
        took = []
        for j in range(40):
            t0 = time.perf_counter()
            eng.evaluate({**sel, "time": dict(role="fixed", index=(j * 7) % S)}, fine)
            eng.stream.synchronize()
            took.append((time.perf_counter() - t0) * 1e3)
        log(f"  {name}: {np.median(took[2:]):.1f}")
    del eng
    arch.free()
    cp.get_default_memory_pool().free_all_blocks()


def oscillations(eng, info, hosts, W, here, modes, get, log):
    """Modes by frequency, at a point and by order."""
    log("oscillations by mode, against the host's modes of every saved state:")
    n = min(info.times.size, 48)
    if "kinetic_energy" in here:
        for domain, other in (("spectral", dict(degree=Y, order=SUM)), ("parallels", dict(latitude=dict(role="fixed", value=float(LAT[11])), order=Y))):
            sel = {**{k: v for k, v in modes("kinetic_energy").items() if k not in ("latitude", "longitude")}, **other, "domain": domain, "value": "power", "mode": SUM,
                   "time": dict(role="reduce", op="mean", first=0, last=n - 1), "frequency": X}
            level = {**{k: v for k, v in sel.items() if k not in ("mode", "vertical_domain")}, "vertical": dict(role="reduce", op="mean")}
            log(f"  kinetic energy, {domain}, power summed over the modes of the wind against its mean over σ: {misfit(*(np.nan_to_num(get(s)) for s in (sel, level)))}")
    every, at = dict(role="reduce", op="mean", first=0, last=n - 1), dict(role="fixed", value=float(LAT[11]))
    for qid in [q for q in ("temperature", "wind_speed") if q in here]:
        sel = modes(qid, time=every, frequency=Y, latitude=at, value="power")
        try:
            win = periods.windows(info.times, sel)
        except SelectionError as err:
            log(f"  {qid}: {err}")
            return
        f = np.array([[h.fields("kinetic_energy" if qid == "wind_speed" else qid, t) for h in hosts] for t in range(n)])[..., 11, 7]
        a = (np.sqrt(2 * (f ** 2).sum(axis=2)) if qid == "wind_speed" else f[:, :, 0]) @ W.T          # state, mode
        still = win.f == 0
        for value in ("power", "amplitude"):
            CS = np.tensordot(win.rows(value), a, axes=(2, 0))
            got = get({**sel, "value": value})
            want = (CS ** 2).sum(axis=1) * win.scale(value)[:, None] if value == "power" else np.hypot(CS[:, 0], CS[:, 1]) * win.scale(value)[:, None]
            got = got if value == "power" else got[0]
            log(f"  {qid}, {value}: {misfit(got[~still], want[~still])}; of the mean {misfit(got[still], want[still])}")
        total = get({**sel, "mode": SUM}).ravel()
        mean = get(dict(quantity=qid, scale="linear", value="power", time=every, frequency=Y, vertical=dict(role="reduce", op="mean"), latitude=at, longitude=sel["longitude"])).ravel()
        log(f"  {qid}, power summed over the modes against its mean over σ: {misfit(total[~still], mean[~still])}")
        k = 3
        short = {**sel, "window": max(n // 4, periods.LEAST), "value": "coherence", "frequency": X, "mode": Y,
                 "reference": dict(latitude=dict(value=at["value"]), longitude=dict(value=sel["longitude"]["value"]), mode=dict(value=k))}
        w = periods.windows(info.times, short)
        Z = np.array([np.tensordot(w.rows("coherence"), a[i:i + w.n], axes=(2, 0)) for i in w.starts])       # window, frequency, cos or sin, mode
        Z = Z[:, :, 0] - 1j * Z[:, :, 1]
        cross = np.abs((Z * Z[:, :, k:k + 1].conj()).sum(axis=0)) ** 2 / ((np.abs(Z) ** 2).sum(axis=0) * (np.abs(Z[:, :, k:k + 1]) ** 2).sum(axis=0))
        size = np.sqrt((np.abs(Z) ** 2).mean(axis=0) * np.minimum(1, (np.abs(Z[:, :, k:k + 1]) ** 2).mean(axis=0) / (np.abs(Z) ** 2).mean(axis=0))).T
        off, size = np.abs(get(short)[0] - cross.T), size * float(w.scale("amplitude").max()) / np.abs(a).max()       # the weaker of the two series
        log(f"  {qid}, coherence of each mode with mode {k} at the same point, {w.starts.size} windows, by the magnitude of the weaker oscillation as a share of "
            "the largest amplitude: " + ", ".join(f"above {least:g} {off[size > least].max():.1e} ({(size > least).sum()} of {off.size})" for least in (0, 1e-6, 1e-5, 1e-4) if (size > least).any()))
        band = dict(role="reduce", op="sum", first=float(win.f[2]), last=float(win.f[4]))
        part = {**{c: v for c, v in sel.items() if c not in ("mode", "vertical_domain")}, "value": "signal", "frequency": band, "time": dict(role="fixed", index=n // 2),
                "window": n - 1 + n % 2}
        levels = get({**part, "vertical": X}).ravel()
        log(f"  {qid}, the signal of a band by mode against that of the levels: {misfit(get({**part, 'vertical_domain': 'modes', 'mode': X}).ravel(), W @ levels)}")


def refused(eng, info, log):
    """What has no vertical modes, or none of the kind asked for."""
    base = dict(vertical_domain="modes", time=dict(role="fixed", index=0), latitude=Y, longitude=X, mode=dict(role="fixed", value=1))
    q = next(q.id for q in available(info) if not no_modes(info.on(q), q)) if info.nlev and info.interfaces is not None else "zeta"
    bad = [{**base, "quantity": i} for i in ("ln_ps", "ground_temperature", "lw_up") if any(a.id == i for a in available(info))]
    bad += [{**base, "quantity": q, "mode": dict(role="reduce", op="sum")}, {**base, "quantity": q, "value": "power", "mode": dict(role="reduce", op="mean")},
            {**base, "quantity": q, "mode": dict(role="fixed", value=info.nlev)}, {**base, "quantity": q, "weighting": "surface_pressure"}]
    for sel in bad:
        try:
            eng.evaluate(sel, dict(latitude=LAT, longitude=LAT))
        except SelectionError as err:
            log(f"  refused: {err}")
        else:
            raise AssertionError(f"refusal expected: {sel}")


def run(infos, log=print):
    for info in infos:
        check(info, log)
