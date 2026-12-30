"""Benchmarks: per-perspective frame costs, and rearranging arrays versus strided access.

1. Perspectives (spectral path, what the viewer runs). For each role
   assignment: the cost of the first frame after the perspective changes
   (no reusable stages; for the rearranged layout, also the copy) and the cost
   per frame while one fixed coordinate is scrubbed (stages that do not depend
   on it are reused). Each frame is evaluate + colour map + copy of the RGBA
   image to pinned host memory, synchronized. Both layouts of the resident
   coefficients are measured:
     strided     A[state, row, (l,m)] as loaded, read in place;
     rearranged  the rows the quantity reads copied to Q[row, state, (l,m)]
                 on perspective change.
2. Grid cube. The same archive's temperature synthesized once on the native
   Gaussian grid, cube[time, level, lat, lon] float32, then each perspective
   extracted per frame either through a strided view of the canonical cube or
   from a copy transposed on perspective change so that the plotted axes are
   innermost (contiguous) and the scrubbed coordinate outermost.

3. Display stage: colour map, contours and line plots of an evaluated result.

4. Options (``--options-only``): delta-sigma vertical means, surface-pressure weights, a band of
   coefficients and spectra, as evaluations (no display), each with one coordinate scrubbed
   through distinct values so that no stage is reused; next to the unweighted, unfiltered grid
   selection it extends.

CUDA events time device work; the first call of every kernel is excluded.
"""
from __future__ import annotations

import time

import cupy as cp
import numpy as np

from tropoi.representation.visual.gpu_viewer.archive import GpuArchive, gauss_nodes
from tropoi.representation.visual.gpu_viewer.display import build
from tropoi.representation.visual.gpu_viewer.catalog import available
from tropoi.representation.visual.gpu_viewer.engine import Engine
from tropoi.representation.visual.gpu_viewer.frames import colours
from tropoi.representation.visual.gpu_viewer.measure import _stats
from tropoi.representation.visual.gpu_viewer.theme import colour_map

PW, PH = 948, 474


def perspectives(info):
    S = info.times.size
    L = S - 1
    nl = info.nlev
    mid = float(info.full_levels[nl // 2]) if nl else None
    rng = np.random.default_rng(0)
    sig = lambda: float(np.exp(rng.uniform(np.log(info.full_levels[0]), np.log(info.full_levels[-1]))))  # noqa: E731
    full_t = dict(first=0, last=L)
    P = []

    def add(name, q, roles, scrub, values):
        P.append(dict(name=name, sel=dict(quantity=q, **roles), scrub=scrub, values=values))

    n = 400
    tseq = [{"index": i % S} for i in range(n)]
    add("map: scrub time", "temperature",
        dict(longitude={"role": "x"}, latitude={"role": "y"}, vertical={"role": "fixed", "sigma": mid},
             time={"role": "fixed", "index": L}), "time", tseq)
    add("map: scrub sigma", "temperature",
        dict(longitude={"role": "x"}, latitude={"role": "y"}, vertical={"role": "fixed", "sigma": mid},
             time={"role": "fixed", "index": L}), "vertical", [{"sigma": sig()} for _ in range(n)])
    add("zonal section (lon x sigma): scrub latitude", "temperature",
        dict(longitude={"role": "x"}, latitude={"role": "fixed", "value": 0.0}, vertical={"role": "y"},
             time={"role": "fixed", "index": L}), "latitude",
        [{"value": float(v)} for v in rng.uniform(-89, 89, n)])
    add("meridional section (lat x sigma): scrub longitude", "u",
        dict(longitude={"role": "fixed", "value": 0.0}, latitude={"role": "x"}, vertical={"role": "y"},
             time={"role": "fixed", "index": L}), "longitude",
        [{"value": float(v)} for v in rng.uniform(-180, 180, n)])
    add("zonal mean u (lat x sigma): scrub time", "u",
        dict(longitude={"role": "reduce", "op": "mean"}, latitude={"role": "x"}, vertical={"role": "y"},
             time={"role": "fixed", "index": L}), "time", tseq)
    add("zonal max wind speed (lat x sigma): scrub time", "wind_speed",
        dict(longitude={"role": "reduce", "op": "max"}, latitude={"role": "x"}, vertical={"role": "y"},
             time={"role": "fixed", "index": L}), "time", tseq)
    add("time-height at a point (all states): scrub longitude", "temperature",
        dict(longitude={"role": "fixed", "value": 0.0}, latitude={"role": "fixed", "value": 0.0},
             vertical={"role": "y"}, time={"role": "x", **full_t}), "longitude",
        [{"value": float(v)} for v in rng.uniform(-180, 180, n)])
    add("time-height wind speed at a point: scrub latitude", "wind_speed",
        dict(longitude={"role": "fixed", "value": 0.0}, latitude={"role": "fixed", "value": 0.0},
             vertical={"role": "y"}, time={"role": "x", **full_t}), "latitude",
        [{"value": float(v)} for v in rng.uniform(-89, 89, n)])
    add("time-height, area mean (lat+lon mean): scrub time window end", "temperature",
        dict(longitude={"role": "reduce", "op": "mean"}, latitude={"role": "reduce", "op": "mean"},
             vertical={"role": "y"}, time={"role": "x", **full_t}), "time_last",
        [{"last": int(v)} for v in rng.integers(L // 2, L + 1, n)])
    add("Hovmoeller (lon x time): scrub latitude", "temperature",
        dict(longitude={"role": "x"}, latitude={"role": "fixed", "value": 0.0},
             vertical={"role": "fixed", "sigma": mid}, time={"role": "y", **full_t}), "latitude",
        [{"value": float(v)} for v in rng.uniform(-89, 89, n)])
    add("time x lat, zonal mean: scrub sigma", "temperature",
        dict(longitude={"role": "reduce", "op": "mean"}, latitude={"role": "y"},
             vertical={"role": "fixed", "sigma": mid}, time={"role": "x", **full_t}), "vertical",
        [{"sigma": sig()} for _ in range(n)])
    add("time-mean map, all states (folded): scrub sigma", "temperature",
        dict(longitude={"role": "x"}, latitude={"role": "y"}, vertical={"role": "fixed", "sigma": mid},
             time={"role": "reduce", "op": "mean", **full_t}), "vertical", [{"sigma": sig()} for _ in range(n)])
    add("time-mean wind speed map, all states (expanded): scrub sigma", "wind_speed",
        dict(longitude={"role": "x"}, latitude={"role": "y"}, vertical={"role": "fixed", "sigma": mid},
             time={"role": "reduce", "op": "mean", **full_t}), "vertical", [{"sigma": sig()} for _ in range(n)])
    add("vertical max map: scrub time", "temperature",
        dict(longitude={"role": "x"}, latitude={"role": "y"}, vertical={"role": "reduce", "op": "max"},
             time={"role": "fixed", "index": L}), "time", tseq)
    return P


def _apply(sel, scrub, value):
    sel = {k: (dict(v) if isinstance(v, dict) else v) for k, v in sel.items()}
    if scrub == "time_last":
        sel["time"]["last"] = value["last"]
    else:
        sel[scrub].update(value)
    return sel


class FrameRunner:
    """evaluate -> present -> RGBA to pinned host memory, all on the engine's stream."""

    def __init__(self, eng):
        self.eng = eng
        self.rgba = cp.empty((PH, PW), dtype=cp.uint32)
        self.pinned = cp.cuda.alloc_pinned_memory(PH * PW * 4)
        self.host = np.frombuffer(self.pinned, np.uint32, PH * PW).reshape(PH, PW)
        self.layout_cache = {}

    def frame(self, sel):
        info = self.eng.info
        key = (sel["quantity"], tuple(sorted((c, (sel[c] or {}).get("role"), (sel[c] or {}).get("first"),
                                               (sel[c] or {}).get("last"), (sel[c] or {}).get("op"))
                                              for c in ("time", "vertical", "latitude", "longitude"))))
        lay = self.layout_cache.get(key)
        if lay is None:
            lay = build(info, sel, PW, PH)
            lay["ix_d"], lay["iy_d"] = cp.asarray(lay["ix"]), cp.asarray(lay["iy"])
            self.layout_cache = {key: lay}
        vals, plan = self.eng.evaluate(sel, lay["points"])
        q = plan.q
        self.eng.present(vals, lay["ix_d"], lay["iy_d"], self.rgba,
                         lut=cp.asarray(colour_map(colours(q.id, q.signed))), signed=q.signed)
        self.rgba.get(stream=self.eng.stream, out=self.host, blocking=False)
        self.eng.stream.synchronize()
        return lay


def bench_perspectives(arch, frames=120, log=print):
    info = arch.info
    out = []
    names = {q.id for q in available(info)}
    eng = Engine(arch, layout="strided")
    fr = FrameRunner(eng)
    from tropoi.representation.visual.gpu_viewer.engine import QUANTITIES
    # Layouts alternate inside each perspective (strided, rearranged, rearranged, strided)
    # so slow drift of the GPU clock over the run affects both equally.
    for p in perspectives(info):
        if p["sel"]["quantity"] not in names:
            continue
        sel0 = p["sel"]
        q = QUANTITIES[sel0["quantity"]]
        acc = {lay: dict(change=[], copy=[], wall=[]) for lay in ("strided", "rearranged")}
        for layout in ("strided", "rearranged", "rearranged", "strided"):
            eng.set_layout(layout)
            fr.frame(sel0)                     # compile / warm kernels for this shape
            a_ = acc[layout]
            # --- perspective change: no reusable stages (and a fresh copy if rearranged)
            for _ in range(2):
                eng.memo.clear()
                eng.Q, eng.Q_rows = None, None
                fr.layout_cache = {}
                cp.cuda.Device().synchronize()
                t0 = time.perf_counter()
                if layout == "rearranged":
                    a_["copy"].append(eng.rearrange(q))
                lay = fr.frame(sel0)
                a_["change"].append((time.perf_counter() - t0) * 1e3)
            # --- scrubbing one fixed coordinate
            for i in range(frames // 2):
                sel = _apply(sel0, p["scrub"], p["values"][i % len(p["values"])])
                t0 = time.perf_counter()
                fr.frame(sel)
                a_["wall"].append((time.perf_counter() - t0) * 1e3)
        for layout in ("strided", "rearranged"):
            eng.set_layout(layout, q if layout == "rearranged" else None)
            eng.memo.clear()                   # stage split of one cold frame
            eng.evaluate(_apply(sel0, p["scrub"], p["values"][0]), lay["points"], timing=True)
            a_ = acc[layout]
            row = dict(perspective=p["name"], quantity=sel0["quantity"], layout=layout,
                       samples=dict(x=int(lay["x"]["positions"].size), y=int(lay["y"]["positions"].size)),
                       change_frame_ms=_stats(a_["change"]), scrub_frame_ms=_stats(a_["wall"]),
                       cold_stages_ms={k: round(v, 3) for k, v in eng.timing.items()},
                       rearrange_copy_ms=(float(np.median(a_["copy"])) * 1e3 if a_["copy"] else None),
                       rearranged_bytes=(int(eng.Q.nbytes) if eng.Q is not None else 0))
            out.append(row)
            log(f"{layout:10s} {p['name'][:60]:60s} change {row['change_frame_ms']['median']:7.2f} ms  "
                f"scrub median {row['scrub_frame_ms']['median']:6.2f} p99 {row['scrub_frame_ms']['p99']:6.2f} ms"
                + (f"  copy {row['rearrange_copy_ms']:.1f} ms" if row["rearrange_copy_ms"] else ""))
    del fr, eng
    cp.get_default_memory_pool().free_all_blocks()
    return out


# ----------------------------------------------------------------------------
# Grid cube: rearrange (transpose on perspective change) versus strided views
# ----------------------------------------------------------------------------

def grid_cube(arch, field="temperature"):
    """cube[time, level, lat, lon] float32 on the native Gaussian grid (complex GEMM)."""
    info = arch.info
    lat, _, lon = gauss_nodes(info.nlat, info.nlon)
    eng = Engine(arch)
    with eng.stream:                               # the engine uploads on its own stream
        P = eng.legendre_rows(np.sin(np.radians(lat)), np.ones_like(lat))   # (nlat, nk), L packing
    eng.stream.synchronize()
    w = np.where(arch.tri_m == 0, 1.0, 2.0)
    ph = np.exp(1j * np.radians(lon)[:, None] * arch.tri_m[None, :]) * w   # (nlon, nk)
    B = (P[:, None, :].astype(cp.complex64) * cp.asarray(ph, dtype=cp.complex64)[None]).reshape(-1, arch.nk)
    B = cp.ascontiguousarray(B.T)                  # (nk, nlat*nlon)
    f = info.fields[field]
    S, K = info.times.size, f["count"]
    cube = cp.empty((S, K, info.nlat, info.nlon), dtype=cp.float32)
    step = max(1, 4096 // K)
    for a in range(0, S, step):
        blk = arch.A[a:a + step, f["row0"]:f["row0"] + K].reshape(-1, arch.nk)
        cube[a:a + step] = cp.real(blk @ B).reshape(-1, K, info.nlat, info.nlon)
    cp.cuda.Device().synchronize()
    return cube


def bench_display(arch, frames=60, log=print):
    """Cost of the display stage alone, on one already evaluated result per case: the colour map,
    the contours without and with label anchors, and the line plots. Device time by CUDA events,
    cases alternating; host_stamp_ms is the CPU time of writing the labels into the frame."""
    from tropoi.representation.visual.gpu_viewer import contours
    info = arch.info
    eng = Engine(arch)
    S = info.times.size
    mid = dict(role="fixed", sigma=float(info.full_levels[info.nlev // 2]))
    now, lon0, lat0 = dict(role="fixed", index=S - 1), dict(role="fixed", value=0.0), dict(role="fixed", value=0.0)
    sels = {
        "map": dict(quantity="temperature", time=now, vertical=mid, latitude={"role": "y"}, longitude={"role": "x"}),
        "zonal-mean section": dict(quantity="u", time=now, vertical={"role": "y"}, latitude={"role": "x"},
                                   longitude=dict(role="reduce", op="mean")),
        "time-height": dict(quantity="temperature", time=dict(role="x", first=0, last=S - 1),
                            vertical={"role": "y"}, latitude=lat0, longitude=lon0),
        "profile": dict(quantity="temperature", time=now, vertical={"role": "y"}, latitude=lat0, longitude=lon0),
        "time series": dict(quantity="temperature", time=dict(role="x", first=0, last=S - 1), vertical=mid,
                            latitude=lat0, longitude=lon0),
    }
    rgba = cp.empty((PH, PW), dtype=cp.uint32)
    sheet = cp.empty(contours.sheet_shape(PW, PH), dtype=cp.int32)
    rows = []
    for name, sel in sels.items():
        lay = build(info, sel, PW, PH)
        d = {k: [cp.asarray(a) for a in lay[k]] for k in ("bx", "by", "line") if k in lay}
        vals, plan = eng.evaluate(sel, lay["points"])
        signed = plan.q.signed
        lut = cp.asarray(colour_map(colours(plan.q.id, signed)))
        if lay["kind"] == "field":
            ix, iy = cp.asarray(lay["ix"]), cp.asarray(lay["iy"])
            cases = {"colour map": lambda: eng.present(vals, ix, iy, rgba, lut, signed=signed),
                     "contours, no labels": lambda: eng.present_contours(vals, d["bx"], d["by"], rgba, None, lut, signed=signed),
                     "contours": lambda: eng.present_contours(vals, d["bx"], d["by"], rgba, sheet, lut, signed=signed)}
        else:
            cases = {"line": lambda: eng.present_line(vals, d["line"], rgba, profile=lay["y"] is not None,
                                                      dots=lay["dots"], signed=signed)}
        ms = {c: [] for c in cases}
        stamp, n = [], 0
        for i in range(frames + 5):
            for c, fn in cases.items():
                a = eng.stream.record()
                fn()
                b = eng.stream.record()
                eng.stream.synchronize()
                if i >= 5:                      # kernel loading and warm-up
                    ms[c].append(cp.cuda.get_elapsed_time(a, b))
            if "contours" in cases:
                host, labels, lims = eng.fetch(rgba), eng.fetch(sheet), eng.fetch(eng.lim)
                t0 = time.perf_counter()
                n = contours.stamp(host, labels, lims[2])
                stamp.append((time.perf_counter() - t0) * 1e3)
        for c in cases:
            row = dict(result=name, display=c, samples=[int(v) for v in vals.shape], device_ms=_stats(ms[c]))
            if c == "contours":
                row.update(labels=n, host_stamp_ms=_stats(stamp[5:]))
            rows.append(row)
            log(f"display {name:20s} {c:20s} {row['device_ms']['median']:.2f} ms (p99 {row['device_ms']['p99']:.2f})"
                + (f"  host labels {row['host_stamp_ms']['median']:.2f} ms ({n})" if c == "contours" else ""))
    return rows


def _timed(fn, n):
    st = cp.cuda.get_current_stream()
    fn(0)
    st.synchronize()
    e0, e1 = cp.cuda.Event(), cp.cuda.Event()
    e0.record()
    for i in range(n):
        fn(i)
    e1.record()
    e1.synchronize()
    return cp.cuda.get_elapsed_time(e0, e1) / n


def bench_cube(arch, frames=200, log=print):
    info = arch.info
    t0 = time.perf_counter()
    cube = grid_cube(arch)
    build_s = time.perf_counter() - t0
    S, K, NY, NX = cube.shape
    rng = np.random.default_rng(1)
    ti = rng.integers(0, S, frames)
    ki = rng.integers(0, K, frames)
    yi = rng.integers(0, NY, frames)
    xi = rng.integers(0, NX, frames)
    # name: (strided frame fn(i) on cube, permutation that puts the scrubbed
    #        coordinate first and the plotted axes last, frame fn on the copy)
    # Each frame materializes the plotted slice as a new contiguous array (what a
    # renderer reads); .copy() forces the read even when the slice is already contiguous.
    cases = {
        "map (lat x lon), scrub time": (lambda i: cube[ti[i], K // 2].copy(),
                                        (0, 1, 2, 3), lambda c, i: c[ti[i], K // 2].copy()),
        "zonal section (level x lon), scrub latitude": (
            lambda i: cube[S - 1, :, yi[i], :].copy(),
            (2, 0, 1, 3), lambda c, i: c[yi[i], S - 1].copy()),
        "meridional section (level x lat), scrub longitude": (
            lambda i: cube[S - 1, :, :, xi[i]].copy(),
            (3, 0, 1, 2), lambda c, i: c[xi[i], S - 1].copy()),
        "time-height at a point (time x level), scrub longitude": (
            lambda i: cube[:, :, NY // 2, xi[i]].copy(),
            (3, 2, 0, 1), lambda c, i: c[xi[i], NY // 2].copy()),
        "Hovmoeller (time x lon), scrub latitude": (
            lambda i: cube[:, K // 2, yi[i], :].copy(),
            (2, 1, 0, 3), lambda c, i: c[yi[i], K // 2].copy()),
        "time x lat zonal mean, scrub level": (
            lambda i: cube[:, ki[i], :, :].mean(axis=-1),
            (1, 0, 2, 3), lambda c, i: c[ki[i]].mean(axis=-1)),
        "time-height area mean (lat, lon mean), no scrub": (
            lambda i: cube.mean(axis=(2, 3)),
            (0, 1, 2, 3), lambda c, i: c.mean(axis=(2, 3))),
    }
    rows = []
    for name, (strided, perm, contiguous) in cases.items():
        s_ms = _timed(strided, frames)
        if perm != (0, 1, 2, 3):              # warm-up (kernel load), then the timed copy
            cp.ascontiguousarray(cube[:2].transpose(perm))
        e0, e1 = cp.cuda.Event(), cp.cuda.Event()
        cp.cuda.Device().synchronize()
        e0.record()
        moved = cp.ascontiguousarray(cube.transpose(perm)) if perm != (0, 1, 2, 3) else cube
        e1.record()
        e1.synchronize()
        tr_ms = cp.cuda.get_elapsed_time(e0, e1) if perm != (0, 1, 2, 3) else 0.0
        c_ms = _timed(lambda i: contiguous(moved, i), frames)
        gain = s_ms - c_ms
        rows.append(dict(perspective=name, permutation=list(perm), strided_frame_ms=s_ms,
                         transpose_ms=tr_ms, contiguous_frame_ms=c_ms,
                         break_even_frames=(tr_ms / gain if gain > 0 and tr_ms > 0 else None),
                         extra_bytes=int(cube.nbytes) if perm != (0, 1, 2, 3) else 0))
        log(f"cube  {name:55s} strided {s_ms:7.3f} ms   transpose {tr_ms:7.1f} ms   contiguous {c_ms:7.3f} ms")
        del moved
        cp.get_default_memory_pool().free_all_blocks()
    res = dict(cube_shape=list(cube.shape), cube_bytes=int(cube.nbytes), cube_build_s=build_s, cases=rows)
    del cube
    cp.get_default_memory_pool().free_all_blocks()
    return res


def options(info):
    """(name, selection(i), points) of the extensions, i the scrubbed step."""
    S, nl, L = info.times.size, info.nlev, info.l_max
    lat = -90 + (np.arange(PH) + 0.5) * 180 / PH
    lon = -180 + (np.arange(PW) + 0.5) * 360 / PW
    T = lambda i: dict(role="fixed", index=(i * 7) % S)          # noqa: E731
    mid = dict(role="fixed", sigma=float(info.full_levels[nl // 2]))
    grid = dict(latitude=dict(role="y"), longitude=dict(role="x"))
    zonal = dict(latitude=dict(role="x"), longitude=dict(role="reduce", op="mean"), vertical=dict(role="y"))
    night = dict(zonal, longitude=dict(role="reduce", op="mean", first=90.0, last=-90.0))
    vmean = dict(role="reduce", op="mean")
    full_t = dict(role="reduce", op="mean", first=0, last=S - 1)
    sp = lambda q, deg, order, i, **kw: dict(domain="spectral", quantity=q, time=T(i), vertical=dict(  # noqa: E731
        role="fixed", level=nl // 2), degree=deg, order=order, **kw)
    SUM, X, Y = dict(role="reduce", op="sum"), dict(role="x"), dict(role="y")
    out = [
        ("map T, fixed sigma (reference)", lambda i: dict(quantity="temperature", time=T(i), vertical=mid, **grid), dict(latitude=lat, longitude=lon)),
        ("map T, column mean (folded)", lambda i: dict(quantity="temperature", time=T(i), vertical=vmean, **grid), dict(latitude=lat, longitude=lon)),
        ("map T, mean over sigma 0.2-0.55 (folded)", lambda i: dict(quantity="temperature", time=T(i), vertical=dict(vmean, first=0.2, last=0.55), **grid), dict(latitude=lat, longitude=lon)),
        ("map wind speed, vertical max (reference)", lambda i: dict(quantity="wind_speed", time=T(i), vertical=dict(role="reduce", op="max"), **grid), dict(latitude=lat, longitude=lon)),
        ("map wind speed, column mean (expanded)", lambda i: dict(quantity="wind_speed", time=T(i), vertical=vmean, **grid), dict(latitude=lat, longitude=lon)),
        ("zonal-mean u (reference)", lambda i: dict(quantity="u", time=T(i), **zonal), dict(latitude=lat)),
        ("zonal-mean u, p_s weights", lambda i: dict(quantity="u", time=T(i), weighting="surface_pressure", **zonal), dict(latitude=lat)),
        ("night-mean T (reference)", lambda i: dict(quantity="temperature", time=T(i), **night), dict(latitude=lat)),
        ("night-mean T, p_s weights", lambda i: dict(quantity="temperature", time=T(i), weighting="surface_pressure", **night), dict(latitude=lat)),
        ("map T, band n 0-6", lambda i: dict(quantity="temperature", time=T(i), vertical=mid, band=dict(degree=[0, 6], order=[0, L]), **grid), dict(latitude=lat, longitude=lon)),
        ("spectrum T: power vs n", lambda i: sp("temperature", X, SUM, i), {}),
        ("spectrum T: power, n x m", lambda i: sp("temperature", X, Y, i), {}),
        ("spectrum T: magnitude and phase, n x m", lambda i: sp("temperature", X, Y, i, value="amplitude"), {}),
        ("spectrum K: n x time, all states", lambda i: dict(domain="spectral", quantity="kinetic_energy",
                                                           time=dict(role="x", first=0, last=S - 1),
                                                           vertical=dict(role="fixed", level=i % nl), degree=Y, order=SUM), {}),
        ("spectrum K: n x sigma", lambda i: dict(sp("kinetic_energy", X, SUM, i), vertical=Y), {}),
        ("spectrum K: time mean (all states) of the column mean", lambda i: dict(domain="spectral", quantity="kinetic_energy",
                                                                                time=full_t, vertical=dict(vmean, first=0.0, last=1.0 - 1e-3 * (i % 5)),
                                                                                degree=X, order=SUM), {}),
        ("zonal-mean T, all-state time mean (reference)", lambda i: dict(quantity="temperature", time=dict(full_t, first=i % 3), **zonal), dict(latitude=lat)),
        ("zonal-mean T, all-state time mean, p_s weights", lambda i: dict(quantity="temperature", time=dict(full_t, first=i % 3),
                                                                         weighting="surface_pressure", **zonal), dict(latitude=lat)),
    ]
    return out


def bench_options(arch, frames=40, log=print):
    """Wall time of each evaluation (synchronized; the first two calls excluded)."""
    eng = Engine(arch)
    res = []
    for name, mk, pts in options(arch.info):
        slow = "all-state time mean" in name or "time mean (all states)" in name
        n = 6 if slow else frames
        wall = []
        for i in range(n + 2):
            eng.memo.clear() if slow else None
            t0 = time.perf_counter()
            v, _ = eng.evaluate(mk(i), pts)
            eng.fetch(v)
            if i >= 2:
                wall.append((time.perf_counter() - t0) * 1e3)
        r = dict(name=name, frame_ms=_stats(wall))
        res.append(r)
        log(f"{name:58s} median {r['frame_ms']['median']:8.2f} ms  p90 {r['frame_ms']['p90']:8.2f} ms")
    return res


def run(infos, frames=120, layout_only=False, display_only=False, options_only=False, log=print):
    if len(infos) != 1:
        raise SystemExit(f"bench measures one archive at a time; {len(infos)} given (use --archive once)")
    info = infos[0]
    dev = cp.cuda.runtime.getDeviceProperties(0)
    arch = GpuArchive(info, log=log)
    res = dict(device=dev["name"].decode(), cupy=cp.__version__, archive=info.label,
               states=int(info.times.size), rows=info.rows, l_max=info.l_max, nlev=info.nlev,
               device_bytes=int(arch.A.nbytes), load_seconds=arch.load_seconds, plot=[PW, PH])
    if options_only:
        res["options"] = bench_options(arch, log=log)
        return res
    if info.solver == "pe" and "temperature" in info.fields and info.quadrature:
        res["display"] = bench_display(arch, log=log)
    if display_only:
        return res
    if not layout_only:
        res["perspectives"] = bench_perspectives(arch, frames, log)
    if info.quadrature and "temperature" in info.fields:
        res["grid_cube"] = bench_cube(arch, log=log)
    return res
