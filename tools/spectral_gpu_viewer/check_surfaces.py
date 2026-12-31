"""Surfaces of constant pressure and height of the GPU viewer against ``diagnostics.pe_surfaces``.

    tools/spectral_gpu_viewer/run.sh surfaces --archive examples/THAI-Ben2-3d.trop

The reference reads the run's own files in double precision and shares nothing with the engine. The
engine works in single precision, so for every field the log puts the largest difference beside the one
to expect: the engine's largest error on the native levels, plus the steepest slope of the reference
between two levels times the engine's error in ln p_s, or in the geopotential of the levels. No tolerance
is set.
"""
from __future__ import annotations

import numpy as np

from tropoi.representation.archive.capsule import open_storage
from tropoi.representation.archive.pe_context import PEColumnContext
from tropoi.representation.diagnostics.pe_surfaces import interpolate_geopotential, interpolate_log_sigma, pressure_columns
from tropoi.representation.visual.gpu_viewer import surfaces
from tropoi.representation.visual.gpu_viewer.archive import GpuArchive, gauss_nodes
from tropoi.representation.visual.gpu_viewer.catalog import QUANTITIES
from tropoi.representation.visual.gpu_viewer.engine import Engine

LAT = np.linspace(-88.5, 88.5, 60)
LON = np.arange(-180.0, 180.0, 4.0)
FIELDS = ("temperature", "geopotential", "u", "v", "wind_speed", "kinetic_energy", "density")
ON_HEIGHTS = ("temperature", "pressure", "u", "v", "wind_speed", "kinetic_energy", "density")


def codes(values):
    """The mask codes the engine's NaN values carry (0 where there is a value)."""
    bits = values.view(np.uint32)
    return np.where(np.isnan(values), bits & 7, 0).astype(int)


def context_of(info) -> PEColumnContext:
    """The reference's constants, as the run records them (``pe_capsule_context`` refuses a run whose
    configuration does not give its radius in Earth radii). It reads whole stored frames, zeros above ``l_max`` included."""
    degree = info.l_max if info.stored is None else info.stored
    return PEColumnContext(
        label=info.run_id, kind="pe_capsule", l_max=degree, sigma_interfaces=tuple(float(s) for s in info.interfaces),
        r_dry=info.gas_constant, cp_dry=3.5 * info.gas_constant,                 # cp is not used here
        radius_m=info.radius, gravity=info.gravity, terrain_label=info.terrain.text,
        surface_elevation_lm=info.terrain.coefficients(degree) if info.terrain.known else None)


def reference(columns, p, gas):
    """{field: values}, mask of the reference at pressure ``p``: the parts interpolated, then combined."""
    parts = dict(temperature=columns.temperature, geopotential=columns.geopotential, u=columns.u, v=columns.v)
    out, mask, _ = interpolate_log_sigma(columns.level_positions, parts, p / columns.surface_pressure)
    out["wind_speed"] = np.hypot(out["u"], out["v"])
    out["kinetic_energy"] = out["wind_speed"] ** 2 / 2
    with np.errstate(divide="ignore"):
        out["density"] = p / (gas * out["temperature"])
    return out, mask


def reference_height(columns, phi, gas):
    """The same at the geopotential ``phi``, by the reference's search up each column."""
    parts = dict(temperature=columns.temperature, u=columns.u, v=columns.v)
    ground = columns.surface_geopotential()
    out, mask, _ = interpolate_geopotential(columns.level_positions, columns.geopotential, parts, phi, ground)
    out["pressure"] = columns.surface_pressure * np.exp(out["log_sigma"])
    out["wind_speed"] = np.hypot(out["u"], out["v"])
    out["kinetic_energy"] = out["wind_speed"] ** 2 / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        out["density"] = out["pressure"] / (gas * out["temperature"])
    return out, mask


def check_heights(eng, info, storage, context, index, log):
    """Surfaces of constant geopotential height of one state, as :func:`check_state` does for pressure."""
    grid, g = dict(latitude=LAT, longitude=LON), context.gravity
    columns = pressure_columns(np.asarray(storage.frame(index)), context, LAT, LON, vorticity_divergence=False)
    sel = dict(time=dict(role="fixed", index=index), latitude=dict(role="y"), longitude=dict(role="x"))

    def get(qid, vertical):
        return eng.fetch(eng.evaluate(dict(sel, quantity=qid, vertical=vertical), grid)[0])

    phi, x = columns.geopotential, np.log(columns.level_positions)
    ground = columns.surface_geopotential()
    low, high, below, above = (b[index] for b in eng.level_geopotential())
    if not ((below <= phi.min(axis=(1, 2))).all() and (phi.max(axis=(1, 2)) <= above).all()):
        raise AssertionError("the geopotential of a level leaves its bounds")
    levels = range(0, info.nlev, 3 if info.nlev > 12 else 1)
    e_phi = max(np.abs(get("geopotential", dict(role="fixed", level=k)) - phi[k]).max() for k in levels)
    e_ps = np.abs(get("ln_ps", dict(role="none")) - np.log(columns.surface_pressure)).max()
    log(f"state {index}: engine's error in the geopotential of the levels {e_phi:.2g} m² s⁻², bounds wider by at most "
        f"{max((low - below).max(), (above - high).max()):.3g}")
    expected = {}
    for qid, part in dict(temperature=columns.temperature, u=columns.u, v=columns.v).items():
        error = max(np.abs(get(qid, dict(role="fixed", level=k)) - part[k]).max() for k in levels)
        expected[qid] = error + e_phi * np.abs(np.diff(part, axis=0) / np.diff(phi, axis=0)).max()
    slope = np.abs(np.diff(x)[:, None, None] / np.diff(phi, axis=0))         # of ln p over the geopotential
    heights = np.array([phi[0].min(), (phi[0].min() + phi[0].max()) / 2, phi[3].mean(), phi[info.nlev // 2].mean(), phi[-2].mean(),
                        phi[-1].mean(), phi[-1].min(), (ground.max() + phi[-1].max()) / 2, ground.mean() - 1.0]) / g
    worst, flips, counts, at_most = dict.fromkeys(ON_HEIGHTS, 0.0), [], np.zeros(5, int), 0.0
    for z in heights:
        ref, mask = reference_height(columns, g * z, context.r_dry)
        if (mask == 0).any():
            at_most = max(at_most, float(ref["pressure"][mask == 0].max()) * (e_ps + e_phi * slope.max()))
        for qid in ON_HEIGHTS:
            v = get(qid, dict(role="fixed", height=float(z)))
            c = codes(v)
            counts += np.bincount(c.ravel(), minlength=5)
            other = c != mask
            if other.any():
                edge = np.min(np.abs(g * z - np.stack([phi[0], phi[-1], ground])), axis=0)
                flips.append((qid, int(other.sum()), edge[other].max()))
            both = (c == 0) & (mask == 0)
            if both.any():
                worst[qid] = max(worst[qid], np.abs(v - ref[qid])[both].max())
    if counts[surfaces.OUTSIDE]:
        raise AssertionError(f"{counts[surfaces.OUTSIDE]} samples fell outside the levels read")
    expected["pressure"] = at_most
    log(f"  {heights.size} heights from {heights.min():.5g} to {heights.max():.5g} m; samples with a value {counts[0]}, below the "
        f"ground {counts[1]}, above the top level {counts[2]}, below the lowest {counts[3]}")
    for qid in ON_HEIGHTS:
        log(f"  {qid}: max |difference| {worst[qid]:.3g}" + (f" (expected here up to {expected[qid]:.3g})" if qid in expected else ""))
    log("  masks: " + ("every sample as in the reference" if not flips else "; ".join(
        f"{q}: {n} differ, at most {e:.1g} m² s⁻² from a limit" for q, n, e in flips)))


def check_height_section(eng, info, storage, context, log):
    """A zonal mean over latitude and height: the mean after the interpolation, with the reference's masks."""
    lat, _, lon = gauss_nodes(info.nlat, info.nlon)
    lat, S = lat[:: max(1, lat.size // 12)], info.times.size - 1
    columns = pressure_columns(np.asarray(storage.frame(S)), context, lat, lon, vorticity_divergence=False)
    z = np.linspace(columns.surface_geopotential().min(), columns.geopotential[0].max(), 50) / context.gravity
    got = eng.fetch(eng.evaluate(dict(quantity="temperature", vertical=dict(role="y", along="height"), time=dict(role="fixed", index=S),
                                      latitude=dict(role="x"), longitude=dict(role="reduce", op="mean")),
                                 dict(latitude=lat, vertical=z))[0])
    ref = np.stack([np.where(m == 0, v["temperature"], np.nan).mean(axis=1)
                    for v, m in (reference_height(columns, context.gravity * h, context.r_dry) for h in z)])
    log(f"zonal mean of T over latitude and 50 heights: max |difference| {np.nanmax(np.abs(got - ref)):.3g} K, "
        f"{np.isnan(ref).sum()} of {ref.size} without a value, {(np.isnan(got) != np.isnan(ref)).sum()} masks differ")


def check_layouts(eng, info, log):
    """Every quantity on both kinds of surface, between two saved states, in the two layouts of GPU memory."""
    sel = dict(time=dict(role="fixed", index=min(0.5, info.times.size - 1)), latitude=dict(role="y"), longitude=dict(role="x"))
    level = np.exp(surfaces.positions(info)[info.nlev // 2] + eng.log_ps()[0].mean())
    sels = [dict(sel, quantity=q, vertical=dict(role="fixed", pressure=float(level))) for q in surfaces.PARTS["pressure"]]
    if not surfaces.refusal(info, "temperature", "height"):
        height = float(eng.level_geopotential()[0][:, info.nlev // 2].mean() / info.gravity)
        sels += [dict(sel, quantity=q, vertical=dict(role="fixed", height=height)) for q in surfaces.PARTS["height"]]
    got = []
    for layout in ("strided", "rearranged"):
        eng.set_layout(layout, QUANTITIES["temperature"])
        got.append([eng.fetch(eng.evaluate(one, dict(latitude=LAT, longitude=LON), True)[0]) for one in sels])
    if not all(np.array_equal(a, b, equal_nan=True) for a, b in zip(*got)):
        raise AssertionError("the memory layout changes a surface")
    log(f"memory layouts: the same values in both, {len(sels)} surfaces")


def chosen(x, low, high):
    """Pressures for one state: inside the column, and across each of the limits of the masks."""
    between = (low + high) / 2
    return np.exp([x[0] + between, x[0] + low, x[3] + between, x[x.size // 2] + between, x[-2] + between,
                   x[-1] + between, x[-1] + high, between, low + 0.9 * (high - low)])


def check_state(eng, info, storage, context, index, log):
    grid = dict(latitude=LAT, longitude=LON)
    columns = pressure_columns(np.asarray(storage.frame(index)), context, LAT, LON, vorticity_divergence=False)
    x = np.log(columns.level_positions)
    if not np.allclose(x, surfaces.positions(info), rtol=0, atol=1e-14):
        raise AssertionError("the levels stand at other positions than the reference's")
    sel = dict(time=dict(role="fixed", index=index), latitude=dict(role="y"), longitude=dict(role="x"))

    def get(qid, vertical):
        return eng.fetch(eng.evaluate(dict(sel, quantity=qid, vertical=vertical), grid)[0])

    ln_ps = np.log(columns.surface_pressure)
    e_ps = np.abs(get("ln_ps", dict(role="none")) - ln_ps).max()
    low, high, below, above = (b[index] for b in eng.log_ps())
    if not (below <= ln_ps.min() and ln_ps.max() <= above):
        raise AssertionError("ln pₛ leaves its bounds")
    log(f"state {index}: pₛ {np.exp(low):.6g} to {np.exp(high):.6g} Pa; bounds wider by "
        f"{above - high:.2g} in ln pₛ; engine's error in ln pₛ {e_ps:.2g}")
    level = {}
    for qid, part in dict(temperature=columns.temperature, geopotential=columns.geopotential, u=columns.u, v=columns.v).items():
        error = max(np.abs(get(qid, dict(role="fixed", level=k)) - part[k]).max() for k in range(0, info.nlev, 3 if info.nlev > 12 else 1))
        level[qid] = error, error + e_ps * np.abs(np.diff(part, axis=0) / np.diff(x)[:, None, None]).max()
    worst, flips, counts = dict.fromkeys(FIELDS, 0.0), [], np.zeros(5, int)
    pressures = chosen(x, low, high)
    for p in pressures:
        ref, mask = reference(columns, p, context.r_dry)
        s = np.log(p) - ln_ps
        for qid in FIELDS:
            v = get(qid, dict(role="fixed", pressure=float(p)))
            c = codes(v)
            counts += np.bincount(c.ravel(), minlength=5)
            other = c != mask
            if other.any():
                edge = np.min(np.abs(s[..., None] - np.array([x[0], x[-1], 0.0])), axis=-1)
                flips.append((qid, int(other.sum()), edge[other].max()))
            both = (c == 0) & (mask == 0)
            if both.any():
                worst[qid] = max(worst[qid], np.abs(v - ref[qid])[both].max())
    if counts[surfaces.OUTSIDE]:
        raise AssertionError(f"{counts[surfaces.OUTSIDE]} samples fell outside the levels read")
    log(f"  {pressures.size} pressures from {pressures.min():.4g} to {pressures.max():.6g} Pa; samples with a value "
        f"{counts[0]}, below the ground {counts[1]}, above the top level {counts[2]}, below the lowest {counts[3]}")
    for qid in FIELDS:
        text = f" (on the native levels {level[qid][0]:.3g}, expected here up to {level[qid][1]:.3g})" if qid in level else ""
        log(f"  {qid}: max |difference| {worst[qid]:.3g}{text}")
    log("  masks: " + ("every sample as in the reference" if not flips else "; ".join(
        f"{q}: {n} differ, at most {e:.1g} in ln σ from a limit" for q, n, e in flips)))


def check_means(eng, info, storage, context, log):
    """Means come after the interpolation: against the reference averaged the same way."""
    lat, _, lon = gauss_nodes(info.nlat, info.nlon)
    lat = lat[:: max(1, lat.size // 12)]
    columns = [pressure_columns(np.asarray(storage.frame(i)), context, lat, lon, vorticity_divergence=False)
               for i in range(info.times.size)]
    x = np.log(columns[0].level_positions)
    p = float(np.exp(x[info.nlev // 2] + eng.log_ps()[0].mean()))
    t = np.stack([reference(c, p, context.r_dry)[0]["temperature"] for c in columns])
    dt = np.gradient(info.times) if info.times.size > 1 else np.ones(1)
    dt[[0, -1]] = info.times[1] - info.times[0], info.times[-1] - info.times[-2]
    w = dt / dt.sum()
    S, vert = info.times.size - 1, dict(role="fixed", pressure=p)
    mean = dict(role="reduce", op="mean")
    sel = dict(quantity="temperature", vertical=vert, latitude=dict(role="y"))
    got = eng.fetch(eng.evaluate(dict(sel, time=dict(mean, first=0, last=S), longitude=dict(role="x")),
                                 dict(latitude=lat, longitude=lon))[0])
    log(f"time mean of T at {p:.6g} Pa: max |difference| {np.abs(got - np.tensordot(w, t, 1)).max():.3g} K")
    got = eng.fetch(eng.evaluate(dict(sel, time=dict(role="fixed", index=S), longitude=mean), dict(latitude=lat))[0])
    log(f"zonal mean of T at {p:.6g} Pa: max |difference| {np.abs(got - t[-1].mean(axis=1)).max():.3g} K")
    ax = np.exp(np.linspace(x[0], 0.0, 50) + eng.log_ps()[0][S])
    got = eng.fetch(eng.evaluate(dict(sel, vertical=dict(role="y", along="pressure"), time=dict(role="fixed", index=S),
                                      latitude=dict(role="x"), longitude=mean), dict(latitude=lat, vertical=ax))[0])
    ref = np.stack([np.where(m == 0, v["temperature"], np.nan).mean(axis=1)
                    for v, m in (reference(columns[-1], q, context.r_dry) for q in ax)])
    if (np.isnan(got) != np.isnan(ref)).any():
        log(f"  section: {(np.isnan(got) != np.isnan(ref)).sum()} of {got.size} masks differ")
    log(f"zonal mean of T over latitude and 50 pressures: max |difference| {np.nanmax(np.abs(got - ref)):.3g} K, "
        f"{np.isnan(ref).sum()} of {ref.size} without a value")


def run(infos, log=print):
    for info in infos:
        why = surfaces.refusal(info, "temperature")
        if why:
            log(f"{info.run_id}: {why}")
            continue
        storage = open_storage(info.root)
        context = context_of(info)
        eng = Engine(GpuArchive(info, log=lambda *_: None))
        log(info.run_id)
        for index in (0, info.times.size - 1):
            check_state(eng, info, storage, context, index, log)
        check_means(eng, info, storage, context, log)
        why = surfaces.refusal(info, "temperature", "height")
        log("surfaces of constant geopotential height" + (f": {why}" if why else ""))
        if not why:
            for index in (0, info.times.size - 1):
                check_heights(eng, info, storage, context, index, log)
            check_height_section(eng, info, storage, context, log)
        check_layouts(eng, info, log)
        eng.arch.free()
