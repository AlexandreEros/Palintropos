"""Check the derived fields of the GPU viewer against the CPU code they correspond to.

Elevation, geopotential, surface pressure (stored logarithm and physical value), streamfunction,
velocity potential and the wind, each evaluated by the engine and by the host's double-precision synthesis from
the same saved coefficients. The differences are printed as diagnostics; no threshold decides.

For a Williamson 5 archive it also tests the initial free surface, whose published form
eta = h0 - (C / g) sin^2(lat), C = a Omega u0 + u0^2 / 2, has a single mode besides the mean.
"""
from __future__ import annotations

import math

import cupy as cp
import numpy as np

from tropoi.representation.visual.gpu_viewer.archive import GpuArchive
from tropoi.representation.visual.gpu_viewer.catalog import SelectionError, available, unavailable
from tropoi.representation.visual.gpu_viewer.engine import Engine
from tropoi.spatial.transforms.host_synthesis import synthesize_latlon, synthesize_wind_latlon

LAT = np.linspace(-90.0, 90.0, 61)
LON = np.arange(-180.0, 180.0, 4.0)


def unpack(arch, rows):
    """Coefficients [..., l, m] in double of packed host rows."""
    out = np.zeros(rows.shape[:-1] + (arch.L + 1, arch.L + 1), dtype=np.complex128)
    out[..., arch.tri_l, arch.tri_m] = rows
    return out


def frame(arch, name, index):
    f = arch.info.fields[name]
    rows = cp.asnumpy(arch.A[index, f["row0"]:f["row0"] + f["count"]])
    return unpack(arch, rows)


def compare(log, name, got, ref, units):
    d = np.abs(got.astype(np.float64) - ref)
    log(f"{name}: max |difference| {d.max():.3g} {units}, rms {np.sqrt((d ** 2).mean()):.3g}; "
        f"field {ref.min():.6g} to {ref.max():.6g}")


def check_archive(info, log):
    arch = GpuArchive(info, log=lambda *_: None)
    eng = Engine(arch)
    S = info.times.size - 1
    points = dict(latitude=LAT, longitude=LON)
    log(f"{info.run_id}: elevation is {info.terrain.text}")
    log("  offered: " + ", ".join(q.id for q in available(info)))

    def grid(qid, vertical=None, index=S):
        sel = dict(quantity=qid, time=dict(role="fixed", index=index), latitude=dict(role="y"),
                   longitude=dict(role="x"), vertical=vertical or dict(role="none"))
        return eng.fetch(eng.evaluate(sel, points)[0])

    host = lambda lm: synthesize_latlon(lm, LAT, LON)      # noqa: E731
    hs = info.terrain.coefficients(arch.L) if info.terrain.known else None
    if hs is None:
        try:
            grid("terrain")
            assert unavailable(info, "terrain")
        except SelectionError:
            pass
    else:
        compare(log, "elevation", grid("terrain"), host(hs), "m")
    if info.solver == "swe":
        check_swe(info, arch, grid, host, hs, log)
    if info.solver == "pe":
        check_pe(info, arch, grid, host, hs, log)
    check_potentials(info, arch, grid, host, log)
    del eng
    arch.free()
    cp.get_default_memory_pool().free_all_blocks()


def check_potentials(info, arch, grid, host, log):
    from tropoi.spatial.laplacian import laplacian_eigenvalues
    lam = laplacian_eigenvalues(arch.L, info.radius)
    inv = np.where(lam != 0, 1.0 / np.where(lam != 0, lam, 1.0), 0.0)
    levels = info.nlev if info.solver == "pe" else 1
    for qid, source, symbol in (("psi", "zeta", "ψ"), ("chi", "delta", "χ")):
        if source not in info.fields:
            log(f"{symbol}: {unavailable(info, qid)}")
            continue
        k = levels // 2
        c = frame(arch, source, info.times.size - 1)[k] * inv[:, None]
        vert = dict(role="fixed", level=k) if info.solver == "pe" else None
        compare(log, f"{symbol} from the stored {source}", grid(qid, vert), host(c), "m² s⁻¹")


def check_swe(info, arch, grid, host, hs, log):
    g, L = info.gravity, arch.L
    S = info.times.size - 1
    for index in (0, S):
        phi = frame(arch, "phi", index)[0]
        compare(log, f"Φ of the free surface, state {index}", grid("free_surface_geopotential", index=index),
                g * info.mean_depth + host(phi) + g * host(hs), "m² s⁻²")
    config = info.terrain.text
    if "Williamson 5" not in config:
        return
    # the initial free surface: one zonal mode besides the mean, no trace of the mountain
    from tropoi.spatial.williamson5 import W5_U0_MS
    a, u0 = info.radius, W5_U0_MS
    free = frame(arch, "phi", 0)[0] + g * hs
    mode = abs(free[2, 0]) * math.sqrt(5.0 / math.pi) * 3.0 / 4.0      # C from phi_20 = -(4C/3) sqrt(pi/5)
    omega = (mode - 0.5 * u0 ** 2) / (a * u0)
    log(f"W5 initial free surface: its (2,0) mode gives C / g = {mode / g:.4f} m, so Ω = {omega:.6e} s⁻¹ "
        f"(published 7.292e-05); sign of the mode {'equatorial bulge' if free[2, 0].real < 0 else 'polar bulge'}")
    rest = free.copy()
    rest[0, 0] = rest[2, 0] = 0
    lat, lon = np.linspace(-90, 90, 181), np.arange(-180.0, 180.0, 2.0)
    r, cone = synthesize_latlon(rest, lat, lon) / g, synthesize_latlon(hs, lat, lon)
    depth = info.mean_depth + synthesize_latlon(frame(arch, "phi", 0)[0], lat, lon) / g
    eta = depth + cone
    log(f"W5 initial free surface: everything else is at most {np.abs(r).max():.3g} m, against a mountain of "
        f"{cone.max():.1f} m in the layer beneath it")
    j, i = np.unravel_index(np.argmax(cone), cone.shape)
    other = (i + lon.size // 2) % lon.size
    log(f"W5 at the summit ({lat[j]:g}° N, {lon[i]:g}° E) and 180° away: free surface {eta[j, i]:.3f} and "
        f"{eta[j, other]:.3f} m; layer thickness {depth[j, i]:.1f} and {depth[j, other]:.1f} m")
    log(f"W5 zonal mean of the free surface: equator {eta[90].mean():.2f} m, poles {eta[0].mean():.2f} m")


def check_pe(info, arch, grid, host, hs, log):
    from tropoi.spatial.sigma_coordinate import SigmaGrid, hydrostatic_geopotential
    S = info.times.size - 1
    none = None
    lnp = frame(arch, "ln_ps", S)[0]
    compare(log, "ln(pₛ / Pa) as stored", grid("ln_ps", none), host(lnp), "")
    compare(log, "surface pressure", grid("surface_pressure", none), np.exp(host(lnp)), "Pa")
    if unavailable(info, "geopotential"):
        log(f"geopotential: {unavailable(info, 'geopotential')}")
        return
    T = frame(arch, "temperature", S)
    full, _ = hydrostatic_geopotential(SigmaGrid(tuple(info.interfaces)), T, info.gravity * hs, info.gas_constant)
    K = info.nlev
    for k in sorted({0, K // 2, K - 1}):
        compare(log, f"Φ on native level {k + 1} (σ = {info.full_levels[k]:.4g})",
                grid("geopotential", dict(role="fixed", level=k)), host(full[k]), "m² s⁻²")
    if K > 1:                                # between levels: linear in ln σ, as Viewer 3.1
        k = K // 2
        s = math.sqrt(info.full_levels[k - 1] * info.full_levels[k])
        w = (math.log(s) - math.log(info.full_levels[k - 1])) / math.log(info.full_levels[k] / info.full_levels[k - 1])
        compare(log, f"Φ at σ = {s:.4g}, between two levels", grid("geopotential", dict(role="fixed", sigma=s)),
                host((1 - w) * full[k - 1] + w * full[k]), "m² s⁻²")


def check_wind(info, arch, log):
    """u, v, speed and kinetic energy against the host's Helmholtz synthesis. All four share their
    prepared coefficients, so one engine evaluates them in both orders, and each must agree."""
    S = info.times.size - 1
    k = info.nlev // 2 if info.solver == "pe" else 0
    zeta = frame(arch, "zeta", S)[k]
    delta = frame(arch, "delta", S)[k] if "delta" in info.fields else np.zeros_like(zeta)
    u, v = synthesize_wind_latlon(zeta, delta, info.radius, LAT, LON)
    ref = dict(u=u, v=v, wind_speed=np.hypot(u, v), kinetic_energy=0.5 * (u * u + v * v))
    names = [q for q in ref if not unavailable(info, q)]
    for order in (names, names[::-1]):
        eng = Engine(arch)
        for q in order:
            sel = dict(quantity=q, time=dict(role="fixed", index=S), latitude=dict(role="y"), longitude=dict(role="x"),
                       vertical=dict(role="fixed", level=k) if info.solver == "pe" else dict(role="none"))
            compare(log, f"{q} (order {' → '.join(order)})",
                    eng.fetch(eng.evaluate(sel, dict(latitude=LAT, longitude=LON))[0]), ref[q],
                    "J kg⁻¹" if q == "kinetic_energy" else "m/s")


def run(infos, log=print):
    for info in infos:
        check_archive(info, log)
        arch = GpuArchive(info, log=lambda *_: None)
        check_wind(info, arch, log)
        arch.free()
