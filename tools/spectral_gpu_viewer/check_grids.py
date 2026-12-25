"""Checks of ``.trop`` capsules in the viewer: the loaded arrays and the gridded quantities
(ground, surface, radiative fluxes) against the same reductions done by NumPy on the
capsule's own arrays, and the window's handlers on them. Needs the GPU and a display:

    tools/spectral_gpu_viewer/run.sh grids --archive RUN.trop

Differences are printed; the assertions concern exact copies, bookkeeping and refusals.
"""
from __future__ import annotations

import json
import zipfile

import cupy as cp
import numpy as np

from check_window import Drive
from tropoi.representation.visual.gpu_viewer import display, window
from tropoi.representation.visual.gpu_viewer.archive import GpuArchive, gauss_nodes, triangle
from tropoi.representation.visual.gpu_viewer.catalog import (QUANTITIES, SelectionError, available, in_range,
                                                             layer_weights)
from tropoi.representation.visual.gpu_viewer.engine import Engine, native_nodes


def check_arrays(arch, info, log):
    """The packed device state is the saved coefficients rounded once to complex64."""
    _, tl, tm = triangle(info.l_max)
    with np.load(info.root) as z:
        a = z["atmosphere"][..., tl, tm]
        packed = a.reshape(a.shape[0], -1, tl.size)
        if "ln_ps" in info.fields:
            packed = np.concatenate([packed, z["surface"][:, 0, :, tl, tm].transpose(1, 2, 0)], axis=1)
    assert np.array_equal(cp.asnumpy(arch.A), packed.astype(np.complex64)), "the packed state"
    log(f"state: {arch.A.shape} complex64, the capsule's coefficients exactly (rounded once)")


def reference(info, q):
    """float64 (time, level, latitude, longitude) of a gridded quantity, straight from the file."""
    with np.load(info.root) as z, zipfile.ZipFile(info.root) as archive:
        meta = json.loads(archive.read("trop.json"))["arrays"]
        array = dict(surface_temperature="surface", ground_temperature="substrate").get(q, "radiation")
        names = [v["name"] for v in meta[array]["variables"]]

        def plane(name):
            i = 0 if array == "substrate" else names.index(name)
            v = z[array][:, i, :, :info.nlat, :info.nlon].real
            return v + meta[array]["variables"][i]["offset"]
        if q == "net_down":
            return plane("lw_down") - plane("lw_up") + plane("sw_down") - plane("sw_up")
        return plane(q)


def cell_weights(t):
    """The viewer's rule for a time mean: half the gap to each neighbour, and at the two ends
    the whole gap to the only one."""
    if t.size < 3:
        return np.full(t.size, 1.0 / t.size)
    gap = np.diff(t)
    w = np.concatenate([gap[:1], (gap[1:] + gap[:-1]) / 2, gap[-1:]])
    return w / w.sum()


def check_values(eng, archive, log):
    lat, w_lat, lon = gauss_nodes(archive.nlat, archive.nlon)
    w_lat = w_lat / w_lat.sum()
    (_, south), (_, east) = native_nodes(archive)
    worst = {}
    for q in [q for q in available(archive) if q.grid]:
        info, F = archive.on(q), reference(archive, q.id)
        S, K = F.shape[:2]
        vert = info.full_levels is not None
        fixed = dict(role="fixed", level=K - 1) if vert else dict(role="none")
        last, X, Y = dict(role="fixed", index=S - 1), dict(role="x"), dict(role="y")
        TX, mean = dict(X, first=0, last=S - 1), dict(role="reduce", op="mean")
        zonal = F.mean(axis=3)
        cases = [("map", (last, fixed, Y, X), F[-1, -1][south][:, east]),
                 ("time mean", (mean, fixed, Y, X),
                  np.tensordot(cell_weights(info.times), F[:, -1], 1)[south][:, east]),
                 ("time max", (dict(role="reduce", op="max"), fixed, Y, X), F[:, -1].max(axis=0)[south][:, east]),
                 ("time-latitude", (TX, fixed, Y, mean), zonal[:, -1][:, south].T),
                 ("global mean series", (TX, fixed, mean, mean), (zonal[:, -1] @ w_lat)[None])]
        box = dict(role="reduce", op="mean", first=-35.0, last=50.0)
        inside = in_range(lat, -35.0, 50.0)
        cases.append(("latitude band", (last, fixed, box, X),
                      np.average(F[-1, -1][inside], axis=0, weights=w_lat[inside])[east][None]))
        if vert:
            cases.append(("time-level", (TX, Y, mean, mean), (zonal @ w_lat).T))
            if info.interfaces is not None:
                a, b = float(info.interfaces[0]), float(info.interfaces[1] + info.interfaces[2]) / 2
                d = layer_weights(info.interfaces, a, b)
                cases.append(("depth mean", (last, dict(mean, first=a, last=b), Y, X),
                              np.tensordot(d / d.sum(), F[-1], 1)[south][:, east]))
            else:
                try:
                    eng.evaluate(dict(quantity=q.id, time=last, vertical=mean, latitude=Y, longitude=X))
                    raise AssertionError("a vertical mean of interface fluxes was not refused")
                except SelectionError as err:
                    assert "interfaces" in str(err)
        for name, (t, v, la, lo), ref in cases:
            sel = dict(quantity=q.id, time=t, vertical=v, latitude=la, longitude=lo)
            got = eng.fetch(eng.evaluate(sel, display.build(info, sel, 640, 400)["points"])[0]).astype(np.float64)
            err = np.abs(got.reshape(ref.shape) - ref).max() / max(np.abs(ref).max(), 1e-30)
            worst[name] = max(worst.get(name, (0.0, "")), (err, q.id))
        log(f"{q.id}: {F.shape}, {F.min():.4g} to {F.max():.4g} {q.units}")
    for name, (err, q) in worst.items():
        log(f"gridded {name}: max |GPU - NumPy| / max |NumPy| {err:.2e} ({q})")


def check_against_viewer(eng, archive, log):
    """Orientation: the temperatures' maps at the native nodes against Viewer 3.1's, which places
    the saved columns with its own code. Its axes state each sample's latitude and longitude."""
    from tropoi.representation.visual.viewer_server import ViewerSession
    session = ViewerSession([str(archive.root)])
    for q in ("surface_temperature", "ground_temperature"):
        if q not in archive.grids:
            continue
        info = archive.on(QUANTITIES[q])
        S = info.times.size - 1
        Y, X = dict(role="y"), dict(role="x")
        depth = None if info.full_levels is None else float(info.full_levels[1])
        vert = dict(role="none") if depth is None else dict(role="fixed", level=1)
        got = eng.fetch(eng.evaluate(dict(quantity=q, time=dict(role="fixed", index=S), vertical=vert,
                                          latitude=Y, longitude=X))[0]).astype(np.float64)
        (lat, _), (lon, _) = native_nodes(archive)
        sel = dict(quantity=q, time=dict(role="fixed", index=S), longitude=X)
        if depth is not None:
            sel["vertical"] = dict(role="fixed", representation="depth", value=depth)
        errors, flips = [], []
        for i in (0, 1, lat.size // 3, lat.size - 1):     # rows, at the viewer's own longitudes
            data = json.loads(session.select(0, json.dumps(dict(sel, latitude=dict(
                role="fixed", value=float(lat[i])))))[0])
            x, v = np.asarray(data["x"]["values"]), np.asarray(data["values"], dtype=float).ravel()
            at = data["coordinates"]["latitude"]["value"]
            assert abs(at - lat[i]) < 1.0, (at, lat[i])

            def line(row):
                return np.interp(x, np.append(lon, lon[0] + 360.0), np.append(row, row[0]))
            errors.append(np.abs(v - line(got[i])).max())
            flips.append(np.abs(v - line(got[::-1][i])).max())
        log(f"{q} against Viewer 3.1 at latitudes near four rows: max |difference| {max(errors):.2e} K "
            f"(north and south exchanged: {max(flips):.2e} K; field range {np.ptp(got):.3g} K)")


class GridDrive(Drive):
    def checks(self, st, s, key):
        archive = s.archive
        for q in available(archive):                    # every quantity draws, in turn, on its own axes
            self.click("q:" + q.id)
            self.draw(2)
            info = s.info
            assert s.quantity == q.id and info.gridded == (q.grid is not None)
            assert s.value["time"] <= info.times.size - 1 and s.trange == [0, info.times.size - 1], q.id
            assert st["lay"]["kind"] == "field", (q.id, st["msg"])
            if q.id == "terrain" and archive.terrain.flat:   # 0 m everywhere: one colour is right
                continue
            if q.grid is None or np.ptp(reference(archive, q.id)[int(s.value["time"])]) > 0:
                assert len(np.unique(self.frame())) > 1, f"{q.id} drew one flat colour"
            if q.id in ("ground_temperature", "surface_temperature", "net_down", "lw_up"):
                self.shot(q.id)
        self.log(f"window: {', '.join(q.id for q in available(archive))}: each drawn")
        gridded = [q for q in available(archive) if q.grid and archive.on(q).full_levels is not None]
        for q in gridded:                               # time against level, then playback of time
            self.click("q:" + q.id)
            self.click("r:latitude:mean")
            self.click("r:longitude:mean")
            self.click("r:vertical:y")
            self.click("r:time:x")
            self.draw(3)
            lay = st["lay"]
            assert lay["kind"] == "field" and lay["y"]["coordinate"] == "vertical", (q.id, st["msg"])
            if q.id in ("ground_temperature", "net_down"):
                self.shot(q.id + "-section")
            self.click("r:latitude:y")
            self.click("r:longitude:x")
            self.click("r:vertical:slice")
            self.click("r:time:slice")
            self.click("play:time")
            self.draw(1)
        # one instant stays chosen across cadences
        first = next(q for q in available(archive) if q.grid is None)
        self.click("q:" + first.id)
        s.value["time"], s._tpos = float(archive.times.size // 2), None
        want = archive.times[archive.times.size // 2]
        for q in gridded:
            self.click("q:" + first.id)
            s.value["time"], s._tpos = float(archive.times.size // 2), None
            self.click("q:" + q.id)
            times = s.info.times
            assert abs(times[int(s.value["time"])] - want) == np.abs(times - want).min(), q.id
        self.log("window: sections, playback and the change of time axis between quantities")


def run(info, options, shots=None, log=print):
    if not info.root.is_file() or not info.grids:
        raise SystemExit("grids needs a .trop capsule with gridded arrays")
    arch = GpuArchive(info, log=log)
    eng = Engine(arch)
    check_arrays(arch, info, log)
    check_values(eng, info, log)
    check_against_viewer(eng, info, log)
    del eng
    arch.free()
    cp.get_default_memory_pool().free_all_blocks()
    window.run([info], options, drive=GridDrive(log, shots))
    log("all capsule checks passed")
