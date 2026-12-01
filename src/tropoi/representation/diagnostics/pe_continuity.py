"""Instantaneous continuity diagnostics from a saved dry PE state."""
from __future__ import annotations

import numpy as np

from tropoi.representation.diagnostics.pe_levels import _frame_parts, reconstruct_levels
from tropoi.representation.diagnostics.pe_surfaces import (
    MASK_BELOW_SURFACE, interpolate_geopotential, interpolate_log_sigma, parse_surface)
from tropoi.spatial.sigma_coordinate import (
    column_mass_tendency, cumulative_sigma_integral, hydrostatic_geopotential, interface_sigma_dot)
from tropoi.spatial.transforms.host_synthesis import (
    synthesize_gradient_latlon, synthesize_latlon, synthesize_wind_latlon)


STAGGERING = dict(sigma_dot="interface", surface_pressure_tendency="surface",
                  mass_flux_divergence="full", cumulative_mass_flux_divergence="interface")


def reconstruct_continuity(frame, context, lat, lon, field):
    """Return one native diagnostic and pₛ, on the requested horizontal mesh.

    G is the solver's pointwise continuity integrand before spectral
    projection. On prognostic states inside the retained truncation, the
    host derivatives have the same spectral support as the solver's.
    """
    zeta, delta, _, ln_ps = _frame_parts(frame, context.nlev, context.l_max)
    radius = context.radius_m
    east, north = synthesize_gradient_latlon(ln_ps, radius, lat, lon)
    ps = np.exp(synthesize_latlon(ln_ps, lat, lon))
    integrand = []
    for z, d in zip(zeta, delta):
        u, v = synthesize_wind_latlon(z, d, radius, lat, lon)
        integrand.append(synthesize_latlon(d, lat, lon) + u * east + v * north)
    g_full = np.stack(integrand)
    grid = context.sigma
    if field == "sigma_dot":
        values = interface_sigma_dot(grid, g_full)
    elif field == "surface_pressure_tendency":
        values = ps * column_mass_tendency(grid, g_full)
    elif field == "mass_flux_divergence":
        values = (ps / context.gravity) * g_full
    elif field == "cumulative_mass_flux_divergence":
        values = (ps / context.gravity) * cumulative_sigma_integral(grid, g_full)
    else:
        raise ValueError(f"Unknown continuity field {field!r}")
    return values, ps


def interface_geometry(frame, context, lat, lon):
    """The temperature and geopotential below each layer, including terrain."""
    levels = reconstruct_levels(frame, context, lat, lon, winds=False,
                                vorticity_divergence=False, heights=False)
    temperature = levels["temperature"]
    _, below = hydrostatic_geopotential(
        context.sigma, temperature, levels.surface_geopotential, context.r_dry)
    return temperature, below


def _take(stack, indices):
    return np.take_along_axis(stack, indices[None], axis=0)[0]


def continuity_surface(frame, context, lat, lon, field, rep, value, *, geometry=False):
    """Sample a native level or a fixed surface with the standard mask codes."""
    values, ps = reconstruct_continuity(frame, context, lat, lon, field)
    mask = np.zeros(ps.shape, dtype=np.uint8)
    interface = STAGGERING[field] == "interface"
    sigma = np.asarray(context.sigma_interfaces if interface else context.full_levels)
    if rep == "native":
        k = int(value)
        if k != value or not 0 <= k < len(sigma):
            raise ValueError("Native index is outside the quantity's vertical grid")
        if not geometry or context.gravity is None:
            return values[k], mask, None
        if interface:
            t, below = interface_geometry(frame, context, lat, lon)
            # The top has no finite physical height. Use the highest full
            # level as the globe's display shell for this boundary.
            phi = below[k - 1] if k else below[0] + context.r_dry * t[0] * np.log(2)
            return values[k], mask, phi / context.gravity
        full = reconstruct_levels(frame, context, lat, lon, [k], winds=False,
                                  vorticity_divergence=False)
        return values[k], mask, full["geopotential_height"][0]

    if rep == "sigma":
        if not 0 <= value <= 1:
            raise ValueError("Sigma must be in [0, 1]")
        target = np.full_like(ps, value)
    elif rep == "pressure":
        if not (interface and value == 0):
            parse_surface((rep, value))
        target = value / ps
    else:
        target = None

    if interface:
        return _interface_surface(frame, context, lat, lon, sigma, values, rep, value,
                                  ps, target, mask, geometry)

    if rep != "sigma":
        sigma = np.asarray(context.sigma.hydrostatic_full_levels)
    heights = target is None or (geometry and context.gravity is not None)
    stacks = {"value": values}
    if heights:
        full = reconstruct_levels(frame, context, lat, lon, winds=False,
                                  vorticity_divergence=False)
        stacks["geopotential"] = full["geopotential"]
    if target is None:
        surface = parse_surface((rep, value))
        phi = np.full_like(ps, context.gravity * surface.height_m)
        if rep == "height_above_surface":
            phi += full.surface_geopotential
        sampled, mask, _ = interpolate_geopotential(
            sigma, full["geopotential"], stacks, phi, full.surface_geopotential)
        return sampled["value"], mask, phi / context.gravity
    sampled, mask, _ = interpolate_log_sigma(sigma, stacks, target)
    height = sampled["geopotential"] / context.gravity if heights else None
    return sampled["value"], mask, height


def _interface_surface(frame, context, lat, lon, sigma, values, rep, value,
                       ps, target, mask, geometry):
    """Piecewise-linear interface fields in σ, with hydrostatic geometry."""
    height = None
    if target is None or (geometry and context.gravity is not None):
        t, below = interface_geometry(frame, context, lat, lon)
        if not np.all(t > 0):
            raise ValueError("Interface height requires positive layer temperatures")
        r_t = context.r_dry * t
        if target is None:
            surface = parse_surface((rep, value))
            phi = np.full_like(ps, context.gravity * surface.height_m)
            if rep == "height_above_surface":
                phi += below[-1]
            mask[phi < below[-1]] = MASK_BELOW_SURFACE
            k = np.minimum(np.sum(phi[None] < below, axis=0), context.nlev - 1)
            target = sigma[k + 1] * np.exp(
                np.minimum(0, (_take(below, k) - phi) / _take(r_t, k)))
            height = phi / context.gravity
        else:
            k = np.clip(np.searchsorted(sigma, target, side="right") - 1, 0, context.nlev - 1)
            # At σ = 0 only the globe needs a finite display radius.
            safe = np.where(target == 0, context.full_levels[0], np.minimum(target, 1))
            height = (_take(below, k) + _take(r_t, k) * np.log(sigma[k + 1] / safe)) / context.gravity
    mask[target > 1] = MASK_BELOW_SURFACE
    k = np.clip(np.searchsorted(sigma, target, side="right") - 1, 0, context.nlev - 1)
    weight = np.clip((target - sigma[k]) / (sigma[k + 1] - sigma[k]), 0, 1)
    upper, lower = _take(values, k), _take(values, k + 1)
    sampled = np.where(weight == 1, lower, upper + weight * (lower - upper))
    return np.where(mask == 0, sampled, 0.0), mask, height
