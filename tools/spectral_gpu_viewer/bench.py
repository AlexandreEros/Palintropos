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

CUDA events time device work; the first call of every kernel is excluded.
"""
from __future__ import annotations

import time

import cupy as cp
import numpy as np

from archive import GpuArchive, gauss_nodes
from display import build
from engine import Engine, available

PW, PH = 860, 560


def _stats(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return None
    return dict(median=float(np.median(x)), p90=float(np.percentile(x, 90)),
                p99=float(np.percentile(x, 99)), max=float(x.max()), n=int(x.size))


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
                         lut="signed" if q.signed else "sequential", signed=q.signed)
        self.rgba.get(stream=self.eng.stream, out=self.host, blocking=False)
        self.eng.stream.synchronize()
        return lay


def bench_perspectives(arch, frames=120, log=print):
    info = arch.info
    out = []
    names = {q.id for q in available(info)}
    eng = Engine(arch, layout="strided")
    fr = FrameRunner(eng)
    from engine import QUANTITIES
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


def run(infos, frames=120, layout_only=False, log=print):
    if len(infos) != 1:
        raise SystemExit(f"bench measures one archive at a time; {len(infos)} given (use --archive once)")
    info = infos[0]
    dev = cp.cuda.runtime.getDeviceProperties(0)
    arch = GpuArchive(info, log=log)
    res = dict(device=dev["name"].decode(), cupy=cp.__version__, archive=info.label,
               states=int(info.times.size), rows=info.rows, l_max=info.l_max, nlev=info.nlev,
               device_bytes=int(arch.A.nbytes), load_seconds=arch.load_seconds, plot=[PW, PH])
    if not layout_only:
        res["perspectives"] = bench_perspectives(arch, frames, log)
    if info.quadrature and "temperature" in info.fields:
        res["grid_cube"] = bench_cube(arch, log=log)
    return res
