"""Check what the GPU viewer draws over a map: every arrow against the host's own wind.

The strokes the kernels produce are read back and compared with the double-precision synthesis of
the same saved coefficients: an arrow on a ψ contour with the rotational wind at its foot, one on a
χ contour with the divergent wind, each through the map's projection. The foot itself must lie on
its contour. The numbers are diagnostics.
"""
from __future__ import annotations

import cupy as cp
import numpy as np

from check_fields import frame
from tropoi.representation.visual.gpu_viewer import contours, display, overlays
from tropoi.representation.visual.gpu_viewer.archive import GpuArchive
from tropoi.representation.visual.gpu_viewer.engine import Engine, unavailable
from tropoi.representation.visual.gpu_viewer.strokes import Overlays
from tropoi.representation.visual.gpu_viewer.window import overlay_layout, overlay_range, overlay_selection
from tropoi.spatial.laplacian import laplacian_eigenvalues
from tropoi.spatial.transforms.host_synthesis import synthesize_latlon, synthesize_wind_latlon

PW, PH = 862, 558


def points_of(px, py, lon_on_x):
    """(latitude, longitude) of pixel positions."""
    a, b = (px, py) if lon_on_x else (py, px)
    n, m = (PW, PH) if lon_on_x else (PH, PW)
    return b / m * 180.0 - 90.0, a / n * 360.0 - 180.0


def at_points(synth, lat, lon):
    return np.array([np.array(synth([a], [b])).reshape(-1) for a, b in zip(lat, lon)])


def on_map(u, v, lat, lon_on_x):
    """Unit pixel direction of the wind (u, v): the projection written out independently."""
    e = u / np.cos(np.radians(lat)) * (PW if lon_on_x else PH) / 360.0
    n = v * (PH if lon_on_x else PW) / 180.0
    d = np.stack([e, n] if lon_on_x else [n, e], -1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def angle(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def map_sel(info, qid, index, lon_on_x=True):
    levels = info.solver == "pe"
    return dict(quantity=qid, time=dict(role="fixed", index=index),
                vertical=dict(role="fixed", level=info.nlev // 3) if levels else dict(role="none"),
                latitude=dict(role="y" if lon_on_x else "x"), longitude=dict(role="x" if lon_on_x else "y"))


def check_contours(info, eng, arch, log):
    over = Overlays(eng, PW, PH)
    S = info.times.size - 1
    k = info.nlev // 3 if info.solver == "pe" else 0
    inv = np.zeros(arch.L + 1)
    inv[1:] = 1.0 / laplacian_eigenvalues(arch.L, info.radius)[1:]
    for oid, source in (("psi", "zeta"), ("chi", "delta")):
        if unavailable(info, oid):
            log(f"{oid}: {unavailable(info, oid)}")
            continue
        lm = frame(arch, source, S)[k]
        zero = np.zeros_like(lm)
        potential = lm * inv[:, None]
        wind = (lm, zero) if oid == "psi" else (zero, lm)
        for lon_on_x in (True, False):
            sel = map_sel(info, "zeta", S, lon_on_x)
            lay = display.build(info, sel, PW, PH)
            osel = overlay_selection(info, sel, oid)
            pts, br = overlay_layout(info, sel, PW, PH)
            lo, hi = overlay_range(eng, osel)
            step = overlays.interval(lo * 1e-6, hi * 1e-6)
            rgba, tiles = cp.zeros((PH, PW), cp.uint32), cp.empty(contours.tiles_for(PW, PH) + (3,), cp.int32)
            over.contours(eng.evaluate(osel, pts)[0], 1e-6, step, br, lay, rgba, tiles, overlays.CONTOURS[oid].arrows)
            s = eng.fetch(over.arrows).astype(np.float64).reshape(-1, 2, 8)
            s = s[s[:, 0, 6] > 0]
            a, b = s[:, 0, :2], s[:, 0, 2:4]
            foot = (a + b) / 2 if oid == "psi" else a
            d = (b - a) / np.linalg.norm(b - a, axis=-1, keepdims=True)
            lat, lon = points_of(foot[:, 0], foot[:, 1], lon_on_x)
            uv = at_points(lambda y, x: synthesize_wind_latlon(*wind, info.radius, y, x), lat, lon)
            err = angle(d, on_map(uv[:, 0], uv[:, 1], lat, lon_on_x))
            q = at_points(lambda y, x: synthesize_latlon(potential, y, x), lat, lon)[:, 0] * 1e-6 / step
            # distance from the contour in pixels: levels off / levels per pixel (|grad| from the wind)
            e = np.hypot(uv[:, 0], uv[:, 1])
            axis = "longitude on x" if lon_on_x else "latitude on x"
            log(f"{info.run_id[:28]} {oid} contours ({axis}), every {step:g} × 10⁶ m² s⁻¹: {len(err)} arrows against the host's "
                f"{'rotational' if oid == 'psi' else 'divergent'} wind (at {e.min():.3g} to {e.max():.3g} m/s): "
                f"angle median {np.median(err):.3f}°, max {err.max():.2f}°; "
                f"their feet are at most {np.abs(q - np.rint(q)).max():.3f} of an interval from a contour")


def run(infos, options=None, shots=None, log=print):
    for info in infos:
        arch = GpuArchive(info, log=lambda *_: None)
        eng = Engine(arch)
        check_contours(info, eng, arch, log)
        del eng
        arch.free()
        cp.get_default_memory_pool().free_all_blocks()
