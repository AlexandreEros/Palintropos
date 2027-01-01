"""Check the lines the GPU viewer draws over a map against the host's double-precision synthesis.

What the kernels produced is read back: every arrow on a ψ contour is compared with the rotational
wind at its foot, every segment of a streamline with the wind it claims to follow (full, or
conservative) at its middle, through the map's projection written out again here, and every contour
label with the field at its anchor. Some streamlines are also traced by the globe's integrator
(PR #91) from the same seeds. The numbers are diagnostics.
"""
from __future__ import annotations

import cupy as cp
import numpy as np

from check_fields import frame
from tropoi.representation.visual.gpu_viewer import contours, display, overlays
from tropoi.representation.visual.gpu_viewer.archive import GpuArchive
from tropoi.representation.visual.gpu_viewer.catalog import QUANTITIES, unavailable
from tropoi.representation.visual.gpu_viewer.engine import Engine
from tropoi.representation.visual.gpu_viewer.strokes import MESH, LineLayer
from tropoi.representation.visual.sphere_streamlines import integrate_streamlines
from tropoi.spatial.transforms.host_synthesis import synthesize_latlon, synthesize_wind_latlon

PW, PH = 948, 474


def points_of(x, y, lon_on_x):
    """(latitude, longitude) of pixel positions."""
    a, b = (x, y) if lon_on_x else (y, x)
    n, m = (PW, PH) if lon_on_x else (PH, PW)
    return b / m * 180.0 - 90.0, a / n * 360.0 - 180.0


def host_wind(zeta, delta, radius, lat, lon):
    """(u, v) at scattered points, synthesised one latitude at a time."""
    return np.array([np.array(synthesize_wind_latlon(zeta, delta, radius, [a], [b])).reshape(-1)
                     for a, b in zip(lat, lon)])


def angles(d, uv, lat, lon_on_x):
    """Degrees between pixel directions ``d`` and the image of the wind on the map."""
    e = uv[:, 0] / np.cos(np.radians(lat)) * (PW if lon_on_x else PH) / 360.0
    n = uv[:, 1] * (PH if lon_on_x else PW) / 180.0
    w = np.stack([e, n] if lon_on_x else [n, e], -1)
    c = (d * w).sum(-1) / np.linalg.norm(d, axis=-1) / np.linalg.norm(w, axis=-1)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def spread(x):
    return f"median {np.median(x):.3g}, 99 % below {np.percentile(x, 99):.3g}, max {x.max():.3g}"


def check_archive(info, arch, log):
    eng = Engine(arch)
    layer = LineLayer(eng, PW, PH)
    S, k, a = info.times.size - 1, info.nlev // 3 if info.solver == "pe" else 0, info.radius
    zeta = frame(arch, "zeta", S)[k]
    delta = frame(arch, "delta", S)[k] if "delta" in info.fields else np.zeros_like(zeta)
    none = np.zeros_like(zeta)
    log(f"{info.run_id[:40]}, last state" + (f", level {k}" if info.solver == "pe" else ""))
    for q, line in overlays.LINES.items():
        if unavailable(info, q) or QUANTITIES[q].formed or q in ("u", "v"):      # sections: check_circulation; u and v: the lines of wind_speed
            continue
        for lon_on_x in (True, False):
            pe = info.solver == "pe" and q != "ln_ps"
            sel = dict(quantity=q, time=dict(role="fixed", index=S), vertical=dict(role="fixed", level=k) if pe else dict(role="none"),
                       latitude=dict(role="y" if lon_on_x else "x"), longitude=dict(role="x" if lon_on_x else "y"))
            lay = display.build(info, sel, PW, PH)
            rgba, sheet = cp.zeros((PH, PW), cp.uint32), cp.empty(contours.sheet_shape(PW, PH), cp.int32)
            values, _ = eng.evaluate(sel, lay["points"])
            legend, step = layer.draw(sel, lay, values, rgba, sheet)
            log(f" {q}, {'longitude' if lon_on_x else 'latitude'} on x: \"{legend}\"")
            if step:                                # contours: the labels against the host's field
                t = eng.fetch(sheet)[..., :3].reshape(-1, 3)
                t = t[t[:, 0] >= 0]
                lat, lon = points_of(t[:, 0] + 0.5, t[:, 1] + 0.5, lon_on_x)
                host = scalar(info, arch, q, S, k, lat, lon)
                off = np.abs(host - t[:, 2] * step) / step
                log(f"  {len(t)} labels against the host's value there: {spread(off)} of an interval")
            if q == "zeta":
                s = eng.fetch(layer.strokes).astype(np.float64)
                s = s[s[:, 6] > 0]
                x, d = (s[:, :2] + s[:, 2:4]) / 2, s[:, 2:4] - s[:, :2]
                lat, lon = points_of(x[:, 0], x[:, 1], lon_on_x)
                log(f"  {len(s)} arrows against the host's rotational wind: "
                    f"{spread(angles(d, host_wind(zeta, none, a, lat, lon), lat, lon_on_x))} degrees")
            if line.kind == overlays.STREAMLINES:
                n = overlays.SEEDS
                s = eng.fetch(layer.strokes).astype(np.float64).reshape(n, -1, 8)[:, :-1]
                live = s[..., 6] > 0
                pick = np.random.default_rng(0).permutation(np.flatnonzero(live))[:500]
                g = s.reshape(-1, 8)[pick]
                x, d = (g[:, :2] + g[:, 2:4]) / 2, g[:, 2:4] - g[:, :2]
                lat, lon = points_of(x[:, 0], x[:, 1], lon_on_x)
                wind = (none if q == "delta" else zeta, delta)
                uv = host_wind(*wind, a, lat, lon)
                off, speed = angles(d, uv, lat, lon_on_x), np.hypot(*uv.T)
                wide = speed[off > 5] / np.median(speed)
                log(f"  {int(live.any(1).sum())} streamlines; {len(g)} of {int(live.sum())} segments against the host's "
                    f"{'conservative' if q == 'delta' else 'full'} wind: {spread(off)} degrees; {wide.size} above 5"
                    + (f", where the wind is at most {wide.max():.2g} of its median speed" if wide.size else ""))
                if lon_on_x:
                    compare_globe(info, wind, s, live, log)
    del eng, layer


def scalar(info, arch, q, S, k, lat, lon):
    """The labelled field at scattered points, in the labels' unit, from the saved coefficients."""
    at = lambda lm: np.array([float(np.squeeze(synthesize_latlon(lm, [y], [x]))) for y, x in zip(lat, lon)])  # noqa: E731
    if q == "zeta":
        ell = np.arange(arch.L + 1.0)
        inv = np.zeros_like(ell)
        inv[1:] = -info.radius ** 2 / (ell[1:] * (ell[1:] + 1))
        return at(frame(arch, "zeta", S)[k] * inv[:, None]) * 1e-6
    if q in ("ln_ps", "pressure"):
        p = np.exp(at(frame(arch, "ln_ps", S)[0])) * (info.full_levels[k] if q == "pressure" else 1.0)
        return p * 1e-2
    g, hs = float(info.gravity), at(info.terrain.coefficients(arch.L))
    if q == "free_surface_geopotential":
        return (hs + float(info.mean_depth) + at(frame(arch, "phi", S)[0]) / g) * 1e-3
    from tropoi.representation.visual.gpu_viewer.terrain import hydrostatic_weights
    T = np.tensordot(hydrostatic_weights(info.interfaces)[k], frame(arch, "temperature", S), 1)
    return (hs + float(info.gas_constant) / g * at(T)) * 1e-3


def compare_globe(info, wind, s, live, log):
    """Where the globe's integrator (RK4 on the sphere) passes, seen from the ends of the same lines."""
    lat, lon = MESH["latitude"], np.arange(-180.0, 181.0)
    u, v = synthesize_wind_latlon(*wind, info.radius, lat, lon)
    seeds, gaps = overlays.seeds(), []
    for i in range(5, overlays.SEEDS, 25):
        if not live[i].all() or abs(seeds[i, 1]) > 60:
            continue
        ref = integrate_streamlines(u, v, lat, lon, seeds=(seeds[i:i + 1, 1], seeds[i:i + 1, 0]), step_deg=0.1,
                                    max_steps=300, min_speed=0.0, relative_min_speed=0.0)
        if not ref:
            continue
        la, lo = points_of(np.array([s[i, 0, 0], s[i, -1, 2]]), np.array([s[i, 0, 1], s[i, -1, 3]]), True)
        p, r = unit(la, lo), unit(*ref[0])
        gaps.append(np.degrees(np.arccos(np.clip(p @ r.T, -1, 1))).min(1).max())
    log(f"  ends of {len(gaps)} lines against the globe's integrator from the same seeds: {spread(np.array(gaps))} degrees of arc apart")


def unit(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def run(infos, log=print):
    for info in infos:
        arch = GpuArchive(info, log=lambda *_: None)
        check_archive(info, arch, log)
        arch.free()
        cp.get_default_memory_pool().free_all_blocks()
