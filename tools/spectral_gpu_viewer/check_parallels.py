"""Check the waves round each parallel (latitude by order m) against double precision on the host.

    tools/spectral_gpu_viewer/run.sh parallels --archive RUN.trop

Three references. The first is independent of the engine: the field synthesised on the host in double precision, on equally
spaced longitudes, and NumPy's Fourier transform along them. The second and third are identities between what the viewer
computes in different ways: the powers of a parallel add up to the mean of the square round it, which the grid's own reduction
gives, and their Gauss-weighted mean over latitude is the power of the spherical-harmonic coefficients of that order, summed over
degree. Oscillations are compared with the windows' rows (periods.py) times the host's Fourier coefficients of every saved state.
Differences are printed as shares of the largest value; no threshold decides. Frame times follow.
"""
from __future__ import annotations

import time

import cupy as cp
import numpy as np
from check_fields import frame

from tropoi.representation.visual.gpu_viewer import periods
from tropoi.representation.visual.gpu_viewer.archive import GpuArchive, gauss_nodes
from tropoi.representation.visual.gpu_viewer.catalog import QUANTITIES, SPECTRA, SelectionError, available, has_vertical, round_parallels
from tropoi.representation.visual.gpu_viewer.engine import Engine
from tropoi.spatial.transforms.host_synthesis import synthesize_latlon, synthesize_wind_latlon

LAT = np.linspace(-88.0, 88.0, 45)
SUM, X, Y = dict(role="reduce", op="sum"), dict(role="x"), dict(role="y")


def misfit(got, want) -> str:
    """The largest difference as a share of the largest value."""
    return f"{np.nanmax(np.abs(np.asarray(got, np.result_type(got, np.float64)) - want)) / np.nanmax(np.abs(want)):.1e}"


class Host:
    """Fourier coefficients along longitude, in double precision, of the fields of one level."""

    def __init__(self, arch, level):
        self.arch, self.info, self.level = arch, arch.info, level
        self.lon = np.arange(2 * arch.L + 4) * 360.0 / (2 * arch.L + 4)

    def rows(self, name, state):
        a = frame(self.arch, name, state)
        return a[self.level if self.info.fields[name]["levels"] else 0]

    def fields(self, qid, state, LAT=LAT):
        """The fields whose waves ``qid`` has: itself, or the two components of the wind for its energy."""
        info = self.info
        if QUANTITIES[qid].wind:
            zeta = self.rows("zeta", state)
            delta = self.rows("delta", state) if "delta" in info.fields else np.zeros_like(zeta)
            u, v = synthesize_wind_latlon(zeta, delta, info.radius, LAT, self.lon)
            return dict(u=[u], v=[v], kinetic_energy=[u / np.sqrt(2), v / np.sqrt(2)])[qid]
        if qid == "layer_depth":
            return [info.mean_depth + synthesize_latlon(self.rows("phi", state), LAT, self.lon) / info.gravity]
        return [synthesize_latlon(self.rows(qid, state), LAT, self.lon)]

    def waves(self, qid, state, LAT=LAT):
        """(field, latitude, order): complex amplitudes whose squared magnitudes are the shares of the mean square."""
        L = self.arch.L
        w = np.sqrt(np.where(np.arange(L + 1) == 0, 1.0, 2.0))
        return np.stack([np.fft.rfft(f, axis=-1)[:, :L + 1] / self.lon.size * w for f in self.fields(qid, state, LAT)])


def check(info, log):
    arch = GpuArchive(info, log=lambda *_: None)
    eng, S, k = Engine(arch), info.times.size, max(info.nlev // 2 - 1, 0)
    host, points = Host(arch, k), dict(latitude=LAT)
    log(f"{info.run_id}: {S} saved states, L = {arch.L}, {info.nlev} levels")

    def vertical(qid):
        return dict(role="fixed", level=k) if has_vertical(info, QUANTITIES[qid]) else dict(role="none")

    def get(sel, at=points):
        return eng.fetch(eng.evaluate(sel, at)[0]).astype(np.float64)

    def waves(qid, **more):
        return {**dict(domain="parallels", quantity=qid, scale="linear", value="power", time=dict(role="fixed", index=S - 1), vertical=vertical(qid),
                       latitude=Y, order=X), **more}

    here = [q.id for q in available(info) if not round_parallels(q.id)]
    log("  offered: " + ", ".join(here))
    log("power, magnitude and phase by latitude and order, against the host:")
    for qid in here:
        ke = qid == "kinetic_energy"
        if qid in ("geopotential", "free_surface_geopotential", "terrain"):
            continue
        Z = host.waves(qid, S - 1)
        want, said = (np.abs(Z) ** 2).sum(axis=0), [f"power {misfit(got := get(waves(qid)), (np.abs(Z) ** 2).sum(axis=0))}"]
        moving = slice(1, None)
        said.append(f"of the waves m > 0 alone {misfit(got[:, moving], want[:, moving])}")
        masked = np.isnan(got).all(axis=0)
        assert not np.isnan(got[:, ~masked]).any() and np.abs(want[:, masked]).max(initial=0) <= 1e-20 * want.max(), "only orders without data are masked"
        if not ke:
            m, a = get(waves(qid, value="amplitude"))
            strong = np.abs(Z[0]) > 1e-3 * np.abs(Z[0][:, 1:]).max()
            said.append(f"magnitude {misfit(m, np.abs(Z[0]))}, phase {np.abs((a - np.degrees(np.angle(Z[0])) + 180) % 360 - 180)[strong].max():.1e}° at most")
        log(f"  {qid}: " + "; ".join(said))

    log("the powers of a parallel, summed over order, against the zonal mean of the square; the means over latitude against the coefficients:")
    lon = np.arange(2 * arch.L + 4) * 360.0 / (2 * arch.L + 4)
    for qid in here:
        f = get(dict(quantity=qid, time=dict(role="fixed", index=S - 1), vertical=vertical(qid), latitude=Y, longitude=X), dict(latitude=LAT, longitude=lon))
        if not f.any():                       # a planet without mountains
            continue
        square = f.mean(axis=1) if qid == "kinetic_energy" else (f * f).mean(axis=1)
        total = get(waves(qid, latitude=X, order=SUM)).ravel()
        said = f"sum {misfit(total, square)}"
        if info.quadrature and qid in SPECTRA:
            part = get(waves(qid, latitude=dict(role="reduce", op="mean")))
            of = get(dict(domain="spectral", quantity=qid, scale="linear", value="power", time=dict(role="fixed", index=S - 1), vertical=vertical(qid), degree=SUM, order=X))
            some = of.ravel() > 0
            said += f"; mean over latitude by order {np.max(np.abs(part.ravel() - of.ravel())[some] / of.ravel()[some]):.1e} of each order"
        log(f"  {qid}: {said}")

    qid = next(q for q in ("temperature", "zeta") if q in here)
    L = arch.L
    band = dict(degree=[2, L // 2], order=[1, 5])
    got = get(waves(qid, band=band))
    assert np.array_equal(np.isnan(got).all(axis=0), (np.arange(L + 1) < 1) | (np.arange(L + 1) > 5)) and not np.isnan(got[:, 1:6]).any()
    kept = frame(arch, qid, S - 1)[k if info.fields[qid]["levels"] else 0]
    kept[:2], kept[L // 2 + 1:] = 0, 0
    Z = np.fft.rfft(synthesize_latlon(kept, LAT, lon), axis=-1)[:, 1:6] / lon.size * np.sqrt(2)
    log(f"a band of degrees 2 to {L // 2} and orders 1 to 5, {qid}: {misfit(got[:, 1:6], np.abs(Z) ** 2)}; other orders are masked")
    if info.nlev and has_vertical(info, QUANTITIES[qid]) and info.interfaces is not None:
        dsig = np.diff(info.interfaces)
        each = [get(waves(qid, vertical=dict(role="fixed", level=j))) for j in range(info.nlev)]
        log(f"mean over σ of the power against its levels: {misfit(get(waves(qid, vertical=dict(role='reduce', op='mean'))), np.tensordot(dsig / dsig.sum(), each, 1))}")
        below = get(waves(qid, vertical=dict(role="fixed", sigma=1.0)))
        assert np.isnan(below).all(), "below the lowest full level there is no value"

    if info.quadrature:
        reductions(host, info, here, get, waves, S, log)
    oscillations(eng, host, info, here, vertical, get, log)
    refused(eng, here, waves, log)
    log("frame times (ms), each time or latitude new; median of 40:")
    fine = np.linspace(-90, 90, 474)
    for name, q, more in (("latitude x order", qid, {}), ("the same of the energy", "kinetic_energy", {}), ("magnitude and phase of u", "u", dict(value="amplitude")),
                          ("order x σ at a latitude", qid, dict(vertical=Y, latitude=dict(role="fixed", value=40.0))),
                          ("order x time at a latitude", qid, dict(time=dict(role="y", first=0, last=S - 1), latitude=dict(role="fixed", value=40.0)))):
        if q not in here or "vertical" in more and vertical(q)["role"] == "none":
            continue
        took = []
        for j in range(40):
            sel = waves(q, **more)
            if sel["time"]["role"] == "fixed":
                sel["time"] = dict(role="fixed", index=(j * 7) % S)
            else:
                sel["latitude"] = dict(role="fixed", value=-40.0 + j)
            t0 = time.perf_counter()
            eng.evaluate(sel, dict(latitude=fine))
            eng.stream.synchronize()
            took.append((time.perf_counter() - t0) * 1e3)
        log(f"  {name}: {np.median(took[2:]):.1f}")
    del eng
    arch.free()
    cp.get_default_memory_pool().free_all_blocks()


def reductions(host, info, here, get, waves, S, log):
    """Means, minima and maxima over latitude, all of it and a part: over the native latitudes, with the weights of Gauss."""
    log("reductions over latitude against the same latitudes on the host; a mean of the complex value by its magnitude and phase:")
    lat, weights = (np.asarray(a, np.float64) for a in gauss_nodes(info.nlat, info.nlon)[:2])
    for qid in [q for q in ("temperature", "zeta", "u", "kinetic_energy", "layer_depth") if q in here]:
        Z, said = host.waves(qid, S - 1, lat), []
        P = (np.abs(Z) ** 2).sum(axis=0)
        for name, ends in (("whole", {}), ("30°S to 30°N", dict(first=-30.0, last=30.0)), ("40°N to 90°N", dict(first=40.0, last=90.0))):
            on = np.ones(lat.size, bool) if not ends else (lat >= ends["first"]) & (lat <= ends["last"])
            w = weights[on] / weights[on].sum()
            for op, want in (("mean", w @ P[on]), ("min", P[on].min(axis=0)), ("max", P[on].max(axis=0))):
                got = get(waves(qid, latitude=dict(role="reduce", op=op, **ends))).ravel()
                said.append(f"{name} {op} {misfit(got, want)}")
            if qid != "kinetic_energy":
                want = w @ Z[0][on]
                m, a = (x.ravel() for x in get(waves(qid, value="amplitude", latitude=dict(role="reduce", op="mean", **ends))))
                said.append(f"{name} complex mean {misfit(m * np.exp(1j * np.radians(a)), want)}")
        log(f"  {qid}: " + "; ".join(said))


def oscillations(eng, host, info, here, vertical, get, log):
    """Orders by frequency, in their two senses."""
    log("oscillations by order, each frequency in both senses:")
    S = info.times.size
    n = min(S, 96)
    every = dict(role="reduce", op="mean", first=0, last=n - 1)
    lat = LAT[::11]
    share = {}
    for qid in [q for q in ("temperature", "zeta", "u", "kinetic_energy", "layer_depth") if q in here]:
        sel = dict(domain="parallels", quantity=qid, scale="linear", value="power", time=every, vertical=vertical(qid), frequency=Y,
                   latitude=dict(role="fixed", value=float(lat[1])), order=X)
        try:
            w = periods.windows(info.times, sel)
        except SelectionError as err:
            log(f"  {qid}: {err}")
            return
        G = np.stack([host.waves(qid, t)[:, ::11][:, 1] for t in range(n)])        # state, field, order
        for value in ("power", "amplitude")[:1 + (qid != "kinetic_energy")]:
            B = w.rows(value)
            CS = np.tensordot(B, G, axes=(2, 0))
            Z = CS[:, 0] + 1j * np.sign(w.f)[:, None, None] * CS[:, 1]
            got, still = get({**sel, "value": value}), w.f == 0
            if value == "power":
                want = (np.abs(Z) ** 2).sum(axis=1) * w.scale(value)[:, None]
            else:
                want, got = np.abs(Z[:, 0]) * w.scale(value)[:, None], got[0]
            log(f"  {qid}, {value} at {lat[1]:g}°: {misfit(got[~still], want[~still])}; of the mean {misfit(got[still], want[still])}")
        if qid in SPECTRA and info.quadrature:
            total = get({**sel, "latitude": dict(role="reduce", op="mean")})
            of = get(dict(domain="spectral", quantity=qid, scale="linear", value="power", time=every, vertical=vertical(qid), frequency=Y, degree=SUM, order=X))
            share[qid] = misfit(total[~still], of[~still])
    log("  mean over latitude against the coefficients, by order and frequency with its sense: " + ", ".join(f"{q} {v}" for q, v in share.items()))


def refused(eng, here, waves, log):
    """What has no waves round a parallel, or none of the kind asked for."""
    bad = [waves("wind_speed"), waves("zeta", vertical=dict(role="fixed", pressure=5e4)), waves("zeta", weighting="surface_pressure"),
           waves("zeta", value="amplitude", order=SUM), waves("zeta", value="amplitude", latitude=dict(role="reduce", op="max")),
           waves("kinetic_energy", value="amplitude"), waves("zeta", value="signal", frequency=SUM)]
    for sel in bad:
        try:
            eng.evaluate(sel, dict(latitude=LAT))
        except SelectionError as err:
            log(f"  refused: {err}")
        else:
            raise AssertionError(f"refusal expected: {sel}")


def run(infos, log=print):
    for info in infos:
        check(info, log)
