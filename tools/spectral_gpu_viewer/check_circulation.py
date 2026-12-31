"""Check the vertical motion and the streamfunctions of the GPU viewer against the host, in double precision.

σ̇ against ``pe_continuity`` at the interfaces, at a σ between them and on surfaces of pressure and height; ω and w against the
same equations written with the host's synthesis, and the part of w that needs one state against the height gained by parcels
moved a short way with (u, v, σ̇), which uses no gradient; Ψ against ``pe_structure``, for one state and for a mean over time.
The differences are printed as diagnostics; no threshold decides.
"""
from __future__ import annotations

import math
import time
from contextlib import contextmanager
from types import SimpleNamespace

import cupy as cp
import numpy as np
from check_fields import compare, frame

from tropoi.representation.diagnostics.pe_continuity import continuity_surface, reconstruct_continuity
from tropoi.representation.diagnostics.pe_levels import reconstruct_levels
from tropoi.representation.diagnostics.pe_structure import ZonalMeanAccumulator, mass_streamfunction
from tropoi.representation.visual.gpu_viewer import columns, helmholtz, planes
from tropoi.representation.visual.gpu_viewer.archive import GpuArchive, native_nodes
from tropoi.representation.visual.gpu_viewer.catalog import unavailable
from tropoi.representation.visual.gpu_viewer.engine import Engine, time_cell_weights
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
    D = columns.derivative(near)[min(S, 1)]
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
                f"{np.abs(fine[0] - psi).max():.3g}; solenoidal share {share(eng, p):.4f}; {'; '.join(p.notes[:2])}")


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


def run(infos, log=print):
    for info in infos:
        if unavailable(info, "vertical_velocity"):
            log(f"{info.run_id}: {unavailable(info, 'vertical_velocity')}")
            continue
        arch = GpuArchive(info, log=lambda *_: None)
        eng, ctx = Engine(arch), context(info, arch)
        log(f"{info.run_id[:60]}: T{arch.L} L{info.nlev}, {info.times.size} states, elevation is {info.terrain.text}")
        check_columns(info, arch, eng, ctx, log)
        check_planes(info, arch, eng, ctx, log)
        check_mass(info, arch, eng, ctx, log)
        del eng
        arch.free()
        cp.get_default_memory_pool().free_all_blocks()
