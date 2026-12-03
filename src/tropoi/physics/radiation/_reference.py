"""The Python radiative transfer: the migration reference of the native
implementation (radiation stage R2), removed after its gates (stage R3).

Not used by any model. ``reference_fluxes`` is ``Radiation.fluxes`` as it
was before the migration: the spectral points in chunks of 16, each solved by
``twostream`` with the providers' optics and Planck sources, the chunk sums
added in order. On the GPU the native implementation reproduces it bit for
bit, per spectral point and in every output (tests/test_radiation_native.py,
docs/validation/radiation-native/); on the CPU it differs by the
characterized amount of owner decision A.

``record``, if given, receives each chunk's per-point fluxes: ("stellar",
(up, down, direct)) and ("thermal", (up, down)), each (K + 1, ncol, width).
"""
from __future__ import annotations

from tropoi.physics.radiation import twostream
from tropoi.physics.radiation.scheme import (RadiativeFluxes, _points, _xp, heating_rate,
                                             interface_temperature)

__all__ = ["CHUNK", "reference_fluxes"]

#: spectral points per chunk: the reference's sum order is CuPy's (or
#: NumPy's) reduction of each chunk, then the chunks in order
CHUNK = 16


def _stellar(radiation, column, boundary, toa_flux, mu0, record):
    xp = _xp(column.temperature)
    zeros = xp.zeros_like(column.pressure_interfaces)
    sw = radiation.shortwave
    if sw is None or toa_flux is None:
        return zeros, zeros.copy(), zeros.copy()
    albedo = 0.0 if boundary.kind == "closed" else boundary.albedo
    analytic = getattr(sw, "analytic_fluxes", None)
    if analytic is not None:
        return analytic(column, toa_flux, mu0, albedo)
    up, down, direct = zeros.copy(), zeros.copy(), zeros.copy()
    weights = sw.stellar_fractions()
    for start in range(0, sw.n_points, CHUNK):
        pts = slice(start, min(start + CHUNK, sw.n_points))
        tau, ssa, asym = sw.optical_properties(column, pts)
        w = xp.asarray(weights[pts])
        flux = toa_flux[:, None] * w[None, :]
        mu = None if mu0 is None else mu0[:, None]
        u, d, dd = twostream.stellar_fluxes(
            tau, ssa, asym, mu, flux, surface_albedo=_points(albedo, xp),
            closure=sw.closure, scale=sw.delta_scale,
            diffuse_incidence=sw.diffuse_incidence)
        if record is not None:
            record.append(("stellar", (u, d, dd)))
        up += u.sum(axis=-1)
        down += d.sum(axis=-1)
        direct += dd.sum(axis=-1)
    return up, down, direct


def _thermal(radiation, column, boundary, bottom_absorbed_stellar, record):
    xp = _xp(column.temperature)
    zeros = xp.zeros_like(column.pressure_interfaces)
    lw = radiation.longwave
    if lw is None:
        return zeros, zeros.copy()
    up, down = zeros.copy(), zeros.copy()
    t_lay = column.temperature
    t_int = None if radiation.source == "isothermal" else interface_temperature(column)
    closed = boundary.kind == "closed"
    if closed:
        # The absorbed stellar flux is re-emitted with the spectral
        # shape of the lowest layer's Planck function.
        ref = lw.planck(t_lay[-1], slice(0, lw.n_points))
        share_total = ref.sum(axis=-1)
    for start in range(0, lw.n_points, CHUNK):
        pts = slice(start, min(start + CHUNK, lw.n_points))
        tau, ssa, asym = lw.optical_properties(column, pts)
        if t_int is None:
            p_top = p_bot = lw.planck(t_lay, pts)
        else:
            p_all = lw.planck(t_int, pts)
            p_top, p_bot = p_all[:-1], p_all[1:]
            if radiation.source == "layer-linear":
                p_center = lw.planck(t_lay, pts)
                # Two interpolated faces can miss the layer's own temperature
                # on an alternating profile. Retain the inferred slope while
                # tying the optical-depth mean to the layer Planck flux.
                # Keep both endpoints nonnegative for large face contrasts.
                half_slope = xp.clip(0.5 * (p_bot - p_top), -p_center, p_center)
                p_top, p_bot = p_center - half_slope, p_center + half_slope
        if closed:
            share = lw.planck(t_lay[-1], pts) / share_total[:, None]
            source = bottom_absorbed_stellar[:, None] * share
            albedo = 1.0
        else:
            source = boundary.emissivity * lw.planck(boundary.temperature, pts)
            albedo = 1.0 - boundary.emissivity
        u, d = twostream.thermal_fluxes(
            tau, p_top, p_bot, surface_source=source, surface_albedo=albedo,
            ssa=ssa, asym=asym, diffusivity=lw.diffusivity)
        if record is not None:
            record.append(("thermal", (u, d)))
        up += u.sum(axis=-1)
        down += d.sum(axis=-1)
    return up, down


def reference_fluxes(radiation, column, boundary, *, toa_flux=None, mu0=None,
                     record=None) -> RadiativeFluxes:
    """``radiation.fluxes`` by the Python transfer (see the module docstring)."""
    sw_up, sw_down, sw_direct = _stellar(radiation, column, boundary, toa_flux, mu0, record)
    absorbed_bottom = sw_down[-1] - sw_up[-1]
    lw_up, lw_down = _thermal(radiation, column, boundary, absorbed_bottom, record)
    net = lw_down - lw_up + sw_down - sw_up
    heating = heating_rate(net, column.pressure_interfaces, column.gravity, column.cp)
    return RadiativeFluxes(lw_up=lw_up, lw_down=lw_down, sw_up=sw_up, sw_down=sw_down,
                           heating=heating, sw_down_direct=sw_direct)
