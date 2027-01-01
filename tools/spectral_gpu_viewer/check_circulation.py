"""Check the vertical motion and the streamfunctions of the GPU viewer against the host, in double precision.

σ̇ against ``pe_continuity`` at the interfaces, at a σ between them and on surfaces of pressure and height; ω and w against the
same equations written with the host's synthesis, and the part of w that needs one state against the height gained by parcels
moved a short way with (u, v, σ̇), which uses no gradient; Ψ against ``pe_structure``, for one state and for a mean over time.
The differences are printed as diagnostics; no threshold decides.
"""
from __future__ import annotations

import math
import os
import time
from contextlib import contextmanager
from types import SimpleNamespace

import cupy as cp
import numpy as np
from check_fields import compare, frame

from tropoi.representation.diagnostics.pe_continuity import continuity_surface, reconstruct_continuity
from tropoi.representation.diagnostics.pe_levels import reconstruct_levels
from tropoi.representation.diagnostics.pe_structure import ZonalMeanAccumulator, mass_streamfunction
from tropoi.representation.visual.gpu_viewer import columns, contours, display, helmholtz, planes
from tropoi.representation.visual.gpu_viewer.archive import GpuArchive, native_nodes
from tropoi.representation.visual.gpu_viewer.catalog import unavailable
from tropoi.representation.visual.gpu_viewer.engine import Engine, time_cell_weights
from tropoi.representation.visual.gpu_viewer.figures import surface_unit
from tropoi.representation.visual.gpu_viewer.state import State
from tropoi.representation.visual.gpu_viewer.strokes import LineLayer
from tropoi.spatial.sigma_coordinate import SigmaGrid
from tropoi.spatial.transforms.host_synthesis import synthesize_gradient_latlon, synthesize_latlon, synthesize_wind_latlon

LAT, LON = np.linspace(-87.0, 87.0, 30), np.arange(-180.0, 180.0, 9.0)
X, Y, FIXED, MEAN = dict(role="x"), dict(role="y"), "fixed", dict(role="reduce", op="mean")


def context(info, arch):
    """What the CPU diagnostics ask of a run."""
    hs, sigma = info.terrain.coefficients(arch.L), SigmaGrid(tuple(float(s) for s in info.interfaces))
    return SimpleNamespace(nlev=info.nlev, l_max=arch.L, radius_m=info.radius, gravity=float(info.gravity), r_dry=float(info.gas_constant), sigma=sigma,
                           sigma_interfaces=sigma.interfaces, full_levels=sigma.full_levels, surface_geopotential_lm=lambda: hs * float(info.gravity),
                           surface_elevation_lm=hs, is_flat=info.terrain.flat)


def state(arch, index):
    return np.concatenate([frame(arch, n, index) for n in ("zeta", "delta", "temperature", "ln_ps")])


def at(index, vertical, **more):
    return dict(time=dict(role=FIXED, index=index), vertical=vertical, latitude=Y, longitude=X, **more)


def check_columns(info, arch, eng, ctx, log):
    S = info.times.size // 2
    points, f = dict(latitude=LAT, longitude=LON), state(arch, S)

    def got(quantity, vertical, **more):
        return eng.fetch(eng.evaluate(dict(at(S, vertical, **more), quantity=quantity), points)[0])

    dot, ps = reconstruct_continuity(f, ctx, LAT, LON, "sigma_dot")
    K = info.nlev
    for j in (0, 1, K // 2, K - 1, K):
        compare(log, f"σ̇ at interface {j}", got("sigma_dot", dict(role=FIXED, level=j)), dot[j], "s⁻¹")
    s = 0.37 * info.interfaces[K // 2] + 0.63 * info.interfaces[K // 2 + 1]
    compare(log, f"σ̇ at σ = {s:.4g}", got("sigma_dot", dict(role=FIXED, sigma=s)), continuity_surface(f, ctx, LAT, LON, "sigma_dot", "sigma", s)[0], "s⁻¹")
    z = [float(v) for v in (500.0, 5000.0, 12000.0)]
    for kind, rep, values in (("pressure", "pressure", [float(ps.max() * r) for r in (0.99, 0.6, 0.05)]), ("height", "geopotential_height", z)):
        for v in values:
            ref, mask, _ = continuity_surface(f, ctx, LAT, LON, "sigma_dot", rep, v)
            a = got("sigma_dot", {"role": FIXED, kind: v})
            log(f"  {kind} {v:.5g}: {int((mask > 0).sum())} of {mask.size} samples below the ground on the host, {int(np.isnan(a).sum())} without a value here, "
                f"{int(((mask > 0) != np.isnan(a)).sum())} differ")
            both = (mask == 0) & ~np.isnan(a)
            if both.any():
                compare(log, f"σ̇ at {kind} {v:.5g}", a[both], ref[both], "s⁻¹")
    check_motion(info, arch, eng, ctx, S, f, got, log)


def check_motion(info, arch, eng, ctx, S, f, got, log):
    K, a, g, R = info.nlev, info.radius, ctx.gravity, ctx.r_dry
    lv = reconstruct_levels(f, ctx, LAT, LON)
    ps, u, v, T = lv.surface_pressure, lv["u"], lv["v"], lv["temperature"]
    ex, ey = synthesize_gradient_latlon(f[-1], a, LAT, LON)
    adv = u * ex + v * ey
    G, faces, full = lv["delta"] + adv, np.asarray(info.interfaces), np.asarray(ctx.full_levels)
    place = np.asarray(ctx.sigma.hydrostatic_full_levels)

    def dot(s):
        return np.stack([np.tensordot(columns.upward(faces, x)[0], G, 1) for x in s])
    omega = ps * (dot(full) + full[:, None, None] * (adv - np.tensordot(np.diff(faces), G, 1)))
    phi = [np.stack([synthesize_latlon(lm, LAT, LON) for lm in geopotential(arch, info, ctx, i)]) for i in range(max(S - 1, 0), min(S + 2, info.times.size))]
    near = info.times[max(S - 1, 0):min(S + 2, info.times.size)]
    D = columns.derivative(near)[1][min(S, 1)]
    terms = dict(tendency=sum(w * p for w, p in zip(D, phi)) / g, sigma=-R * T * dot(place) / place[:, None, None] / g)
    slopes = [synthesize_gradient_latlon(lm, a, LAT, LON) for lm in geopotential(arch, info, ctx, S)]
    terms["slope"] = np.stack([u[k] * x + v[k] * y for k, (x, y) in enumerate(slopes)]) / g
    points = dict(latitude=LAT, longitude=LON)
    for k in sorted({0, K // 2, K - 1}):
        level = dict(role=FIXED, level=k)
        compare(log, f"ω, level {k + 1}", got("omega", level), omega[k], "Pa s⁻¹")
        for name, ref in terms.items():
            plan = columns.make_plan(info, dict(at(S, level), quantity="vertical_velocity"), points, terms=(name,))
            compare(log, f"w, level {k + 1}, the term {name}", eng.fetch(eng.evaluate(dict(at(S, level), quantity="vertical_velocity"), points, plan=plan)[0]), ref[k], "m s⁻¹")
        total = terms["slope"][k] + terms["sigma"][k]
        q, plan = eng.evaluate(dict(at(S, level), quantity="vertical_velocity"), points)
        if "thickness" in plan.column.parts:
            total = total + terms["tendency"][k]
        compare(log, f"w, level {k + 1}", eng.fetch(q), total, "m s⁻¹")
    log("  " + "; ".join(plan.column.notes))
    check_parcels(info, f, ctx, dot, u, v, terms, log)


def geopotential(arch, info, ctx, index):
    from tropoi.representation.diagnostics.pe_levels import level_geopotential_coefficients
    return level_geopotential_coefficients(state(arch, index), ctx)


def check_parcels(info, f, ctx, dot, u, v, terms, log):
    """The height gained by parcels that go with (u, v, σ̇) for ± dt through the state held still."""
    K, a, place = info.nlev, info.radius, np.asarray(ctx.sigma.hydrostatic_full_levels)
    faces, rate, dt, rows = np.asarray(info.interfaces), dot(place), 5.0, []
    rng = np.random.default_rng(3)
    for _ in range(12):
        k, j, i = rng.integers(1, K), rng.integers(3, LAT.size - 3), rng.integers(LON.size)
        z = []
        for step in (-dt, dt):
            lat = LAT[j] + math.degrees(v[k, j, i] * step / a)
            lon = LON[i] + math.degrees(u[k, j, i] * step / a / math.cos(math.radians(LAT[j])))
            lv = reconstruct_levels(f, ctx, [lat], [lon], winds=False, vorticity_divergence=False)
            T, s = lv["temperature"][:, 0, 0], place[k] + rate[k, j, i] * step
            ground = lv.surface_geopotential[0, 0]
            below = ground + ctx.r_dry * (columns.below_weights(faces) @ T)
            layer = int(np.clip(np.searchsorted(faces, s) - 1, 0, K - 1))
            z.append((below[layer] + ctx.r_dry * T[layer] * math.log(faces[layer + 1] / s)) / ctx.gravity)
        rows.append(((z[1] - z[0]) / (2 * dt), terms["slope"][k, j, i] + terms["sigma"][k, j, i]))
    got, ref = np.array(rows).T
    log(f"  parcels: height gained against V · ∇z − (RT/g) σ̇/σ, {len(rows)} points: max |difference| {np.abs(got - ref).max():.3g} m s⁻¹, "
        f"values {ref.min():.3g} to {ref.max():.3g}")


def check_tendency(info, eng, log):
    """What w loses where states are far apart: ∂z/∂t by the viewer's rule from every n-th saved state, against the change over the two
    nearest ones, in a run saved often enough to tell a day."""
    day, dt = columns.solar_day(info.sky), float(np.diff(info.times).max())
    if day is None or day / dt < 50 or info.times.size * dt < day / 2:
        log("∂z/∂t against closer states: not evaluated (the run has no day, or fewer than 50 states in one)")
        return
    lat, lon, g = np.linspace(-80.0, 80.0, 9), np.arange(-180.0, 180.0, 30.0), float(info.gravity)
    S = info.times.size
    for k in (info.nlev // 3, info.nlev - 1):
        z = np.empty((S, lat.size, lon.size))
        for i in range(S):
            z[i] = eng.fetch(eng.evaluate(dict(at(i, dict(role=FIXED, level=k)), quantity="geopotential"), dict(latitude=lat, longitude=lon))[0]) / g
        w = np.stack([eng.fetch(eng.evaluate(dict(at(i, dict(role=FIXED, level=k)), quantity="vertical_velocity"), dict(latitude=lat, longitude=lon))[0])
                      for i in range(0, S, 10)])
        said = []
        for each in (4, 6, 8, 12, 24):
            n = max(round(day / dt / each), 1)
            i = np.arange(n, S - n)
            if i.size == 0:                    # the run is shorter than the two states are apart
                said.append(f"{day / dt / n:.3g} a day not evaluated, the run is too short")
                continue
            true, far = (z[i + 1] - z[i - 1]) / (2 * dt), (z[i + n] - z[i - n]) / (2 * n * dt)
            x = 2 * math.pi * n * dt / day
            said.append(f"{day / dt / n:.3g} a day {np.sqrt(((far - true) ** 2).mean()) / np.sqrt((true ** 2).mean()):.2g} ({1 - math.sin(x) / x:.2g} for a pure daily wave)")
        log(f"∂z/∂t, level {k + 1}: rms {np.sqrt((true ** 2).mean()):.3g} of w's {np.sqrt((w ** 2).mean()):.3g} m s⁻¹; its error, relative, with states: {'; '.join(said)}")


def check_times(info, eng, log):
    """A mean over time of w against that of its states, one by one; ψ between two saved states; ∂/∂t of a long run."""
    points, last = dict(latitude=LAT, longitude=LON), info.times.size - 1
    first = max(last - 20, 0)
    w = time_cell_weights(info.times[first:last + 1])
    w = np.full(last - first + 1, 1.0) if w is None else w
    s = State(info)
    for kind in ("pressure", "height"):
        s.learn(kind, eng)
    up = dict(pressure=0.6 * s.ps[2], height=1.5 * float(info.gas_constant) * 200.0 / float(info.gravity))
    for kind, v in up.items():
        sel = dict(quantity="vertical_velocity", vertical={"role": FIXED, kind: v}, latitude=Y, longitude=X)
        x = np.stack([eng.fetch(eng.evaluate(dict(sel, time=dict(role=FIXED, index=i)), points)[0]) for i in range(first, last + 1)]).astype(np.float64)
        ref = np.tensordot(w / w.sum(), x, axes=1)               # where every state has a value
        got, plan = eng.evaluate(dict(sel, time=dict(MEAN, first=first, last=last)), points)
        got, seen = eng.fetch(got).astype(np.float64), np.isfinite(x).all(axis=0)
        compare(log, f"w at {kind} {v:.4g}, mean of {last - first + 1} states against each of them ({'; '.join(plan.notes[-1:])})",
                got[seen], ref[seen], "m s⁻¹")
    for kind in up:
        lo, hi = (0.2 * s.ps[2], 0.9 * s.ps[2]) if kind == "pressure" else (0.3 * up[kind], 2 * up[kind])
        sel = dict(quantity="wind_streamfunction", vertical=dict(role="y", along=kind), latitude=X, longitude=dict(role=FIXED, value=30.0))
        at_ = dict(latitude=np.linspace(-80, 80, 33), vertical=np.linspace(lo, hi, 20))

        def psi(i):
            eng.formed.clear()
            return eng.fetch(eng.evaluate(dict(sel, time=dict(role=FIXED, index=i)), at_, interpolate_time=True)[0]).astype(np.float64)
        a, b, c, d = (psi(last - 1 + f) for f in (0.0, 0.499, 0.501, 1.0))
        log(f"ψ on {kind} halfway between two states: changes by {np.nanmax(np.abs(c - b)):.3g} over 0.002 of the interval, "
            f"{0.002 * np.nanmax(np.abs(d - a)):.3g} at a steady rate")
    t = np.cumsum(np.random.default_rng(0).uniform(0.5, 1.5, 20000))
    near, D = columns.derivative(t)
    log(f"∂/∂t of t² at 20000 uneven times: off by {np.abs(((t[near] ** 2) * D).sum(axis=1) / (2 * t) - 1).max():.2g} of it, {(near.nbytes + D.nbytes) >> 10} KiB")


def check_mass(info, arch, eng, ctx, log):
    """Ψ of one state and of a mean, on the interfaces and the native rows."""
    lat = native_nodes(info)[0][0]
    for first, last in ((info.times.size - 1,) * 2, (max(info.times.size - 12, 0), info.times.size - 1)):
        acc = ZonalMeanAccumulator(ctx, info.nlat, info.nlon)
        for i in range(first, last + 1):
            acc.add(state(arch, i))
        order = np.argsort(acc.lat_deg)
        ref = mass_streamfunction(acc.means()["ps_v"], ctx.sigma_interfaces, acc.lat_deg, ctx.radius_m, ctx.gravity)[:, order]
        t = dict(role=FIXED, index=first) if first == last else dict(MEAN, first=first, last=last)
        t0 = time.perf_counter()
        got = eng.fetch(eng.evaluate(dict(quantity="mass_streamfunction", time=t, vertical=Y, latitude=X, longitude=MEAN), dict(latitude=np.sort(lat)))[0])
        if first == last or time_cell_weights(info.times[first:last + 1]) is None:
            compare(log, f"Ψ of {last - first + 1} state(s), {1e3 * (time.perf_counter() - t0):.0f} ms", got, ref, "kg s⁻¹")
        log(f"  residual at σ = 1: host {np.abs(ref[-1]).max():.3g}, here {np.abs(got[-1]).max():.3g} kg s⁻¹")


def plane(eng, sel, points, **more):
    """(ψ on the host, plan) of the engine's evaluation."""
    eng.formed.clear()                         # the finished values it keeps: a check asks for new ones
    v, p = eng.evaluate(dict(sel, **more), points)
    return eng.fetch(v).astype(np.float64), p


def check_planes(info, arch, eng, ctx, log):
    S, K = info.times.size - 1, info.nlev
    now, lat, lon = dict(role=FIXED, index=S), np.linspace(-89.0, 89.0, 90), np.arange(-179.0, 180.0, 4.0)
    # the whole sphere on one level: ψ of the vorticity, which no grid is needed for
    for k in (K // 3, K - 1):
        sel = dict(quantity="wind_streamfunction", time=now, vertical=dict(role=FIXED, level=k), latitude=Y, longitude=X)
        ref = eng.fetch(eng.evaluate(dict(sel, quantity="psi"), dict(latitude=lat, longitude=lon))[0]).astype(np.float64)
        for per in (planes.PER_WAVE // 2, planes.PER_WAVE):
            with setting(planes, "PER_WAVE", per):
                got, _ = plane(eng, sel, dict(latitude=lat, longitude=lon))
            d = got - ref
            log(f"ψ of the wind, whole sphere, level {k + 1}, {per} edges to the shortest wave: against the spectral ψ max |difference| "
                f"{np.abs(d - d.mean()).max():.3g} m² s⁻¹ (constant {d.mean():.2g}); field {ref.min():.4g} to {ref.max():.4g}")
    # latitude by σ, whole circle: what enters each cell against the change of its mass, and Ψ
    circle = dict(quantity="flux_streamfunction", time=now, vertical=Y, latitude=X, longitude=MEAN)
    psi, p = plane(eng, circle, dict(latitude=lat))
    one, two = (eng.fetch(a).astype(np.float64) for a in p.along)
    gain = -(np.diff(one, axis=0) + np.diff(two, axis=1))
    x, rows = p.grid.corners[0], native_nodes(info)[1][0]
    mid = (x[1:] + x[:-1]) / 2
    rate, _ = reconstruct_continuity(state(arch, S), ctx, mid, rows, "surface_pressure_tendency")
    area = 2 * math.pi * info.radius ** 2 * np.diff(np.sin(np.radians(x)))
    ref = (rate.reshape(-1, mid.size, rows.size)[0].mean(axis=1) * area / ctx.gravity)[:, None] * np.diff(info.interfaces)
    log(f"mass that enters the {gain.size} cells of latitude × σ against pₛ's tendency on the host: max |difference| {np.abs(gain - ref).max():.3g} kg s⁻¹; "
        f"tendency up to {np.abs(ref).max():.3g}, transports up to {np.abs(one).max():.3g} and {np.abs(two).max():.3g}")
    for name, t in (("the last state", now), (f"the mean of {min(S + 1, 200)} states", dict(MEAN, first=max(S - 199, 0), last=S))):
        t0 = time.perf_counter()
        psi, p = plane(eng, circle, dict(latitude=lat), time=t)
        ms = 1e3 * (time.perf_counter() - t0)
        big, _ = plane(eng, circle, dict(latitude=lat), time=t, quantity="mass_streamfunction")
        log(f"ψ in latitude × σ against Ψ, {name}: max |difference| {np.abs(psi - big).max():.3g} kg s⁻¹, Ψ at σ = 1 up to {np.abs(big[-1]).max():.3g}; "
            f"Ψ {big.min():.4g} to {big.max():.4g}; {ms:.0f} ms")
    # slices and ranges, with convergence of the grid and the part of the flow that is solenoidal
    cases = dict(slice_of_longitude=dict(circle, longitude=dict(role=FIXED, value=30.0)),
                 slice_of_latitude=dict(circle, latitude=dict(role=FIXED, value=20.0), longitude=X),
                 range_of_longitude=dict(circle, longitude=dict(MEAN, first=10.0, last=70.0)),
                 cut_plane=dict(circle, latitude=dict(role=FIXED, value=20.0), longitude=dict(X, first=-60.0, last=60.0), vertical=dict(Y, first=0.3, last=1.0)),
                 range_of_levels=dict(circle, longitude=X, latitude=Y, vertical=dict(MEAN, first=0.2, last=0.6)))
    for name, sel in cases.items():
        points = dict(latitude=lat, longitude=lon if name != "cut_plane" else np.linspace(-59.0, 59.0, 60))
        for quantity in ("flux_streamfunction", "wind_streamfunction"):
            fine, coarse = [], []
            for per, into in ((2 * planes.PER_WAVE, fine), (planes.PER_WAVE, coarse)):
                with setting(planes, "PER_WAVE", per), setting(planes, "MOST", 1024):
                    into += plane(eng, sel, points, quantity=quantity)
            psi, p = coarse
            log(f"{quantity}, {name.replace('_', ' ')}: {psi.min():.4g} to {psi.max():.4g} {p.q.units}; twice as fine changes it by at most "
                f"{np.abs(fine[0] - psi).max():.3g}; solenoidal share {share(eng, p):.4f}; {'; '.join(p.details[:2])}")


def check_placed(info, eng, log):
    """ψ on a pressure or a height, against that of the σ there: np.interp down each column, through the pₛ and temperature of the engine."""
    S, faces = info.times.size - 1, info.interfaces
    lon = np.arange(-180.0, 180.0, 5.0)
    sel = dict(quantity="flux_streamfunction", time=dict(role=FIXED, index=S), latitude=dict(role=FIXED, value=18.65), longitude=X, vertical=Y)
    on_sigma, _ = plane(eng, sel, dict(longitude=lon))
    ps = plane(eng, dict(sel, quantity="surface_pressure", vertical=dict(role="none")), dict(longitude=lon))[0].ravel()
    z = plane(eng, dict(sel, quantity="geopotential"), dict(longitude=lon))[0] / float(info.gravity)         # of the full levels
    full = info.full_levels
    for kind, at in (("pressure", np.geomspace(1.2 * full[0] * ps.min(), ps.max(), 40)), ("height", np.linspace(z.min(), z[0].min(), 40))):
        got, _ = plane(eng, dict(sel, vertical=dict(role="y", along=kind)), dict(longitude=lon, vertical=at))
        ref = np.full_like(got, np.nan)
        for i in range(lon.size):
            s = at / ps[i] if kind == "pressure" else np.exp(np.interp(at, z[::-1, i], np.log(full[::-1]), left=np.nan))
            ref[:, i] = np.interp(np.where(s <= 1, s, np.nan), faces, on_sigma[:, i])
        both = np.isfinite(got) & np.isfinite(ref)
        log(f"ψ on {kind}, along 18.65°N: against ψ on σ where the surface lies {np.abs(got - ref)[both].max():.3g} kg s⁻¹ at most in {both.sum()} of {got.size} "
            f"samples" + (" (between levels the height is linear in ln σ here, hydrostatic there)" if kind == "height" else "") + f"; ψ up to {np.nanmax(np.abs(got)):.3g}")


def pixel(lay, a, value, n):
    """Where ``value`` of the coordinate of the axis lies, in pixels: the axis's own drawing rule, written again."""
    spec = lay[a]
    d0, d1 = spec["range"]
    if spec["coordinate"] == "longitude":
        value = d0 + (value - d0) % 360.0
    elif spec["coordinate"] == "vertical":
        if spec.get("along"):
            value = value * surface_unit(spec["along"], spec["top"])[0]
        if spec["scale"] == "log":
            value = np.log(value)
    return (value - d0) / (d1 - d0) * n


def check_lines(info, eng, log, pw=640, ph=400):
    """Streamlines and arrows on sections in every arrangement of the axes: the flow in pixels against the displacement of a parcel, the
    segments against that flow, and the arrows on the contours of ψ against the flow ψ stands for."""
    s, layer, S, a = State(info), LineLayer(eng, pw, ph), info.times.size - 1, info.radius
    for kind in ("pressure", "height"):
        s.learn(kind, eng)
    other = dict(latitude="longitude", longitude="latitude")
    slices = dict(latitude=dict(role=FIXED, value=18.65), longitude=dict(role=FIXED, value=30.0))
    for across in ("latitude", "longitude"):
        for up in (True, False):
            for kind, scale in ((None, "linear"), (None, "log"), ("pressure", "linear"), ("pressure", "log"), ("height", "linear")):
                rx, ry = ("x", "y") if up else ("y", "x")
                sel = {"quantity": "u", "time": dict(role=FIXED, index=S), across: dict(role=rx), other[across]: slices[other[across]],
                       "vertical": dict(role=ry, **({"along": kind} if kind else {}))}
                s.set_vertical(kind or "σ")
                lay = display.build(s.info, sel, pw, ph, sigma_scale=scale)
                values, rgba, sheet = eng.evaluate(sel, lay["points"])[0], cp.zeros((ph, pw), cp.uint32), cp.empty(contours.sheet_shape(pw, ph), cp.int32)
                layer.draw(sel, lay, values, rgba, sheet, which="flow")
                W, seg = eng.fetch(layer.flow).astype(np.float64), eng.fetch(layer.strokes).astype(np.float64)
                ax, az = ("x", "y") if up else ("y", "x")
                nx, nz = (pw, ph) if up else (ph, pw)
                # parcels at pixels, moved for a second by the engine's own components
                rng = np.random.default_rng(1)
                n = 60 if kind else 16
                i, k = rng.integers(20, nx - 20, n), rng.integers(20, nz - 20, n)
                (h0, h1), (d0, d1), spec = lay[ax]["range"], lay[az]["range"], lay[az]
                deg, z = h0 + (i + 0.5) / nx * (h1 - h0), d0 + (k + 0.5) / nz * (d1 - d0)
                z = np.exp(z) if scale == "log" else z
                z = z / surface_unit(kind, spec["top"])[0] if kind else z
                moves = "vertical_velocity" if kind == "height" else "omega" if kind else "sigma_dot"
                want = np.empty((n, 2))
                lat = 18.65 if across == "longitude" else deg
                for which, q in enumerate(("v" if across == "latitude" else "u", moves)):
                    one = {**sel, "quantity": q, across: X}
                    if kind:                    # every pair of the two, the parcels on the diagonal
                        up_, back = np.unique(z, return_inverse=True)
                        got = eng.fetch(eng.evaluate({**one, "vertical": dict(role="y", along=kind)}, {across: deg, "vertical": up_})[0])
                        want[:, which] = got[back, np.arange(n)]
                    else:
                        want[:, which] = [eng.fetch(eng.evaluate({**one, "vertical": dict(role=FIXED, sigma=float(b))}, {across: np.array([d])})[0]).ravel()[0]
                                          for d, b in zip(deg, z)]
                dt = 1.0
                moved = np.degrees(want[:, 0] * dt / (a * (np.cos(np.radians(lat)) if across == "longitude" else 1.0)))
                ref = np.stack([pixel(lay, ax, deg + moved, nx) - pixel(lay, ax, deg, nx), pixel(lay, az, z + want[:, 1] * dt, nz) - pixel(lay, az, z, nz)], -1)
                have = W[k, i] if up else W[i, k][:, ::-1]
                ok = np.isfinite(ref).all(1) & np.isfinite(have).all(1)
                rms = np.sqrt((ref[ok] ** 2).mean(0))
                off = np.sqrt(((have - ref)[ok] ** 2).mean(0)) / rms
                live = seg[(seg[:, 6] > 0) & (seg[:, 7] == 0)]
                mid, step = (live[:, :2] + live[:, 2:4]) / 2, live[:, 2:4] - live[:, :2]
                w = W[np.clip(mid[:, 1].astype(int), 0, ph - 1), np.clip(mid[:, 0].astype(int), 0, pw - 1)]
                with np.errstate(invalid="ignore"):
                    cos = (w * step).sum(1) / np.linalg.norm(w, axis=1) / np.linalg.norm(step, axis=1)
                # arrows of ψ: against the gradient of the ψ drawn, whose flow is (∂ψ/∂σ, −∂ψ/∂x)
                layer.draw(sel, lay, values, rgba, sheet, which="mass")
                f, arrows = eng.fetch(layer.field).astype(np.float64), eng.fetch(layer.strokes).astype(np.float64)
                arrows = arrows[arrows[:, 6] > 0]
                m, d = ((arrows[:, :2] + arrows[:, 2:4]) / 2).astype(int), arrows[:, 2:4] - arrows[:, :2]
                gy, gx = np.gradient(f)
                g = np.stack([gx, gy], -1)[np.clip(m[:, 1], 0, ph - 1), np.clip(m[:, 0], 0, pw - 1)]
                along, down = g[:, "xy".index(ax)], g[:, "xy".index(az)]
                sx, ss = np.sign(h1 - h0), np.sign(d1 - d0) * (-1 if kind == "height" else 1)
                flow = np.empty_like(g)                     # to pixels: ψ's slope down σ is its slope along the axis times ss
                flow[:, "xy".index(ax)], flow[:, "xy".index(az)] = sx * down * ss, -ss * along * sx
                c = (flow * d).sum(1) / np.linalg.norm(flow, axis=1) / np.linalg.norm(d, axis=1)
                c = c[np.isfinite(c)]
                log(f"{across} on {ax}, {kind or 'σ'} {scale}: flow in pixels off by {off[0]:.2g} and {off[1]:.2g} of its rms at {ok.sum()} parcels; "
                    f"{len(live)} segments, {np.mean(cos > 0.9):.1%} within 26° of it, {np.mean(cos < 0):.2%} against; "
                    f"{c.size} arrows of ψ, {np.mean(c > 0.8):.1%} within 37°, {(c < 0).sum()} against")


def check_sense(info, eng, log, pw=640, ph=400):
    """The arrows of Ψ against the mean wind itself, not against ψ: the sense of rotation has no convention left in it."""
    s, layer = State(info), LineLayer(eng, pw, ph)
    s.learn("height", eng)
    for kind in (None, "height"):
        for up in (True, False):
            sel = dict(quantity="v", time=dict(MEAN, first=0, last=info.times.size - 1), longitude=MEAN, latitude=X if up else Y,
                       vertical=dict(role="y" if up else "x", **({"along": kind} if kind else {})))
            s.set_vertical(kind or "σ")
            lay = display.build(s.info, sel, pw, ph)
            values, rgba, sheet = eng.evaluate(sel, lay["points"])[0], cp.zeros((ph, pw), cp.uint32), cp.empty(contours.sheet_shape(pw, ph), cp.int32)
            for which in ("overturning", "mass"):
                layer.draw(sel, lay, values, rgba, sheet, which="flow")
                W = eng.fetch(layer.flow).astype(np.float64)
                layer.draw(sel, lay, values, rgba, sheet, which=which)
                t = eng.fetch(layer.strokes).astype(np.float64)
                t = t[t[:, 6] > 0]
                m, d = ((t[:, :2] + t[:, 2:4]) / 2).astype(int), t[:, 2:4] - t[:, :2]
                w = W[np.clip(m[:, 1], 0, ph - 1), np.clip(m[:, 0], 0, pw - 1)]
                speed = np.linalg.norm(w, axis=1)
                c, ok = (w * d).sum(1) / speed / np.linalg.norm(d, axis=1), speed > 0.25 * np.sqrt(np.nanmean(W ** 2) * 2)
                log(f"{which}, mean over the run, {kind or 'σ'} on {'y' if up else 'x'}: {ok.sum()} of {len(t)} arrows where the mean wind is above a quarter of its rms, "
                    f"{(c[ok] > 0).sum()} with it" + (f" (median {np.degrees(np.arccos(np.clip(np.median(c[ok]), -1, 1))):.0f}°)" if ok.any() else ""))


def check_cut_map(info, eng, log, pw=640, ph=400):
    """The same on a map of a part of the sphere, longitude on either axis."""
    layer, S, a = LineLayer(eng, pw, ph), info.times.size - 1, info.radius
    for up in (True, False):
        sel = dict(quantity="u", time=dict(role=FIXED, index=S), vertical=dict(role=FIXED, level=info.nlev // 2),
                   longitude=dict(role="x" if up else "y", first=150.0, last=-120.0), latitude=dict(role="y" if up else "x", first=0.0, last=60.0))
        lay = display.build(info, sel, pw, ph)
        values, rgba, sheet = eng.evaluate(sel, lay["points"])[0], cp.zeros((ph, pw), cp.uint32), cp.empty(contours.sheet_shape(pw, ph), cp.int32)
        layer.draw(sel, lay, values, rgba, sheet, which="flow")
        W = eng.fetch(layer.flow).astype(np.float64)
        W = W if up else W.transpose(1, 0, 2)[..., ::-1]                     # [latitude, longitude, (east, north)]
        nx, ny = (pw, ph) if up else (ph, pw)
        i, j = np.arange(20, nx, 60), np.arange(15, ny, 45)
        lon, lat = 150.0 + (i + 0.5) / nx * 90.0, (j + 0.5) / ny * 60.0
        flat = dict(sel, latitude=Y, longitude=X)
        u, v = (eng.fetch(eng.evaluate(dict(flat, quantity=q), dict(latitude=lat, longitude=lon))[0]).astype(np.float64) for q in ("u", "v"))
        ref = np.stack([np.degrees(u / (a * np.cos(np.radians(lat))[:, None])) * nx / 90.0, np.degrees(v / a) * ny / 60.0], -1)
        off = np.sqrt(((W[np.ix_(j, i)] - ref) ** 2).mean((0, 1)) / (ref ** 2).mean((0, 1)))
        layer.draw(sel, lay, values, rgba, sheet, which="wind")
        f, t = eng.fetch(layer.field).astype(np.float64), eng.fetch(layer.strokes).astype(np.float64)
        t = t[t[:, 6] > 0]
        m, d = ((t[:, :2] + t[:, 2:4]) / 2).astype(int), t[:, 2:4] - t[:, :2]
        gy, gx = np.gradient(f)
        g = np.stack([gx, gy], -1)[np.clip(m[:, 1], 0, ph - 1), np.clip(m[:, 0], 0, pw - 1)]
        g = g if up else g[:, ::-1]                                          # (∂ψ/∂λ, ∂ψ/∂φ) in pixels
        cosphi, px, py = np.cos(np.radians((m[:, 1 if up else 0] + 0.5) / ny * 60.0)), nx / 90.0, ny / 60.0
        east, north = -g[:, 1] * py, g[:, 0] * px / cosphi                    # u = −∂ψ/∂φ, v = ∂ψ/∂λ / cos φ, a common factor off
        flow = np.stack([east * px / cosphi, north * py], -1)
        d = d if up else d[:, ::-1]
        c = (flow * d).sum(1) / np.linalg.norm(flow, axis=1) / np.linalg.norm(d, axis=1)
        log(f"a map of 150°E to 120°W, 0 to 60°N, longitude on {'x' if up else 'y'}: flow in pixels off by {off[0]:.2g} and {off[1]:.2g} of its rms; "
            f"{c.size} arrows of ψ, {np.mean(c > 0.8):.1%} within 37°, {(c < 0).sum()} against")


def share(eng, p):
    """Of the sum the solver makes least, the part that ψ takes."""
    s1, s2 = planes._lengths(eng.info, p.grid)
    one, two = (eng.fetch(a).astype(np.float64) for a in p.along)
    psi = helmholtz.solver(s1, s2)(one, two)
    a, b = helmholtz.transports(psi, s1.periodic)
    with np.errstate(invalid="ignore"):
        r1, r2 = s1.across[:, None] / s2.edge[None, :], s2.across[None, :] / s1.edge[:, None]
        r2 = np.where(np.isfinite(r2), r2, 0.0)
    return float(((a * a * r1).sum() + (b * b * r2).sum()) / ((one ** 2 * r1).sum() + (two ** 2 * r2).sum()))


@contextmanager
def setting(module, name, value):
    kept = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, kept)


#: the parts of the check; CIRCULATION_PART=lines runs one
PARTS = ("columns", "planes", "mass", "lines", "tendency", "times")


def run(infos, log=print):
    parts = os.environ.get("CIRCULATION_PART", ",".join(PARTS)).split(",")
    for info in infos:
        if unavailable(info, "vertical_velocity"):
            log(f"{info.run_id}: {unavailable(info, 'vertical_velocity')}")
            continue
        arch = GpuArchive(info, log=lambda *_: None)
        eng, ctx = Engine(arch), context(info, arch)
        log(f"{info.run_id[:60]}: T{arch.L} L{info.nlev}, {info.times.size} states, elevation is {info.terrain.text}")
        if "columns" in parts:
            check_columns(info, arch, eng, ctx, log)
        if "planes" in parts:
            check_planes(info, arch, eng, ctx, log)
            check_placed(info, eng, log)
        if "mass" in parts:
            check_mass(info, arch, eng, ctx, log)
        if "tendency" in parts:
            check_tendency(info, eng, log)
        if "times" in parts:
            check_times(info, eng, log)
        if "lines" in parts:
            check_lines(info, eng, log)
            check_cut_map(info, eng, log)
            check_sense(info, eng, log)
        del eng
        arch.free()
        cp.get_default_memory_pool().free_all_blocks()
