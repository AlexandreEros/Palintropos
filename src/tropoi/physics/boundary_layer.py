"""Dry boundary layer: depth, K profile and implicit column diffusion.

The dry K-profile boundary layer of Frierson, Held & Zurita-Gotor (2006,
J. Atmos. Sci. 63, 2548; FHZ06), section 2c-d, without entrainment or
free-atmosphere diffusion. Experimental and opt-in: the scheme and its
constants were derived for Earth, no experiment on another planet needs it,
and a run without ``boundary_layer`` has none of it. Rayleigh drag
(``drag``) with dry adjustment is a cheap alternative.

The default surface layer (``scheme = "fhz06"``) takes their simplified exchange
coefficient (:func:`tropoi.physics.surface.drag_coefficient`) and neutral
similarity in the K profile on both sides of neutral, where their eq. 20
reduces K in stable conditions. :mod:`tropoi.physics.monin_obukhov` provides the
full similarity functions as an opt-in alternative
(``scheme = "monin_obukhov"``).

The defaults ``frac_inner`` = 0.1 (their f_b) and the critical Richardson
number 1 (their Ri_c) are the control values of FHZ06 Table 1.

Pieces, all column-wise over (nlev, npts) arrays ordered top to bottom:

* :func:`exchange_coefficient` - the surface exchange coefficient from
  the lowest-level state, the same arithmetic as the bulk sensible flux.
* :func:`boundary_layer_depth` - the lowest height where the bulk
  Richardson number of the dry static energy exceeds a critical value
  (FHZ06 eq. 16), with Ri linear between full levels.
* :func:`diffusivity_profile` - K = k u* z below ``frac_inner`` h, the
  FHZ06 cubic taper (their eqs. 17-18) K = k u* z (1 - (z - fb h)/((1 - fb) h))^2 up to h,
  zero above.
* :func:`monin_obukhov_diffusivity_profile` - the same structure with
  the Monin-Obukhov stability functions, returning distinct K_m and K_h; it reduces
  exactly to the previous function in the neutral limit.
* :func:`implicit_column_diffusion` - one backward-Euler tridiagonal
  solve per column (the canonical native ``pt::thomas``, through
  :mod:`tropoi.physics.column_diffusion`), unconditionally stable, exactly
  conservative under zero-flux boundaries; an optional bottom
  conductance is the implicit bulk surface stress (the diffused quantity
  relaxes toward a zero surface value through it).

NumPy only at import; arrays may be NumPy or CuPy.
"""
from __future__ import annotations

import numpy as np

from tropoi.physics.column_diffusion import solve as _solve_native
from tropoi.physics.surface import VON_KARMAN, drag_coefficient

__all__ = ["exchange_coefficient", "boundary_layer_depth", "diffusivity_profile",
           "monin_obukhov_diffusivity_profile", "implicit_column_diffusion"]


def _xp(*arrays):
    for a in arrays:
        if type(a).__module__.split(".")[0] == "cupy":
            import cupy  # noqa: WPS433
            return cupy
    return np


def exchange_coefficient(surface_temperature, air_temperature, air_height, speed,
                         cp: float, gravity: float, *, roughness_length: float,
                         critical_richardson: float = 1.0):
    """The FHZ06 exchange coefficient from the lowest-level state: the
    same Richardson number and :func:`~tropoi.physics.surface.
    drag_coefficient` the bulk sensible flux uses, without the flux.
    ``speed`` already includes any gustiness."""
    xp = _xp(surface_temperature, air_temperature)
    dse_air = cp * air_temperature + gravity * air_height
    dse_sfc = cp * surface_temperature
    richardson = (gravity * air_height * (dse_air - dse_sfc) / dse_sfc
                  / xp.maximum(speed * speed, 1e-12))
    return drag_coefficient(air_height, roughness_length, richardson, critical_richardson)


def boundary_layer_depth(z_full, dry_static_energy, wind_speed_sq, gravity: float,
                         *, critical_richardson: float = 1.0,
                         wind_floor: float = 1e-12, wind_offset: float = 0.0):
    """Boundary-layer depth h (npts,) above the surface (FHZ06 eq. 16).

    FHZ06 set h "to the height where another bulk Richardson number", taken
    against the lowest level a,

        Ri(z) = g z [s(z) - s_a] / s_a / |v(z)|^2,

    "exceeds Ri_c", with the dry static energy s in place of the potential
    temperature as in their eq. 15. ``z_full`` and ``dry_static_energy`` are
    (nlev, npts) full-level height above the surface (m) and s (J/kg), top to
    bottom; ``wind_speed_sq`` is |v|^2 (m^2/s^2).

    The paper does not say how to place h between levels. Here Ri(z) is the
    piecewise linear function through the full levels, and h is the height at
    which that function first passes ``critical_richardson`` going up: the
    lowest level above the critical value closes the interval, and h is the
    root of the linear function in it. A column that never passes it has
    h = z_a.

    The denominator vanishes in a calm column, and there are two ways to
    avoid it, used by the two surface-layer schemes. ``wind_floor`` (the
    default, 1e-12 m^2/s^2) is a lower bound on |v|^2. ``wind_offset``, when
    non-zero, is added instead; the Monin-Obukhov scheme passes the constant
    of its own Richardson number
    (:data:`tropoi.physics.monin_obukhov.SMALL`), so that the depth and the
    surface exchange treat a calm column alike. With the floor, Ri grows to
    ~1e12 at vanishing wind and the layer is one level deep; with the offset
    Ri stays small and the crossing is found higher up. Asking for both is an
    error; pass ``wind_floor=0.0`` alongside a ``wind_offset``."""
    xp = _xp(z_full, dry_static_energy)
    if wind_offset > 0.0 and wind_floor > 0.0:
        raise ValueError("give either wind_floor or wind_offset, not both "
                         "(pass wind_floor=0.0 with a wind_offset)")
    s_a = dry_static_energy[-1]
    speed_sq = (wind_speed_sq + wind_offset if wind_offset
                else xp.maximum(wind_speed_sq, wind_floor))
    ri = gravity * z_full * (dry_static_energy - s_a) / s_a / speed_sq
    # Levels above the lowest one, bottom up: argmax of a boolean array is the
    # index of its first True.
    supercritical = ri[-2::-1] > critical_richardson
    upper = z_full.shape[0] - 2 - xp.argmax(supercritical, axis=0)[None]

    def at(field, level):
        return xp.take_along_axis(field, level, axis=0)[0]

    z_up, z_low = at(z_full, upper), at(z_full, upper + 1)
    ri_up, ri_low = at(ri, upper), at(ri, upper + 1)
    crossed = supercritical.any(axis=0)
    rise = xp.where(crossed, ri_up - ri_low, 1.0)
    return xp.where(crossed,
                    z_up + (z_low - z_up) * (ri_up - critical_richardson) / rise,
                    z_full[-1])


def diffusivity_profile(z, u_star, h, *, frac_inner: float = 0.1,
                        von_karman: float = VON_KARMAN):
    """K (same shape as ``z``) at heights ``z`` above the surface.

    ``z`` is (m, npts) (any set of heights, normally the interior
    interfaces), ``u_star`` and ``h`` (npts,). Neutral FHZ06 profile:
    K = k u* z below ``frac_inner`` h, the cubic taper
    K = k u* z (1 - (z - fb h)/((1 - fb) h))^2 between, zero at and
    above h."""
    xp = _xp(z, u_star)
    h_inner = frac_inner * h
    span = xp.maximum(h - h_inner, 1e-30)
    taper = xp.where(z < h_inner, 1.0,
                     xp.clip(1.0 - (z - h_inner) / span, 0.0, 1.0) ** 2)
    return von_karman * u_star * z * taper


def monin_obukhov_diffusivity_profile(z, u_star, b_star, h, *,
                                      frac_inner: float = 0.1,
                                      options=None):
    """Stability-dependent ``(K_m, K_h)`` at heights ``z`` above the
    surface: FHZ06 eqs. 17-18 with the surface-layer diffusivity K_b of the full
    similarity functions.

    ``z`` is (m, npts), ``u_star``, ``b_star`` and ``h`` are (npts,).
    ``options`` is a
    :class:`~tropoi.physics.monin_obukhov.MoninObukhovOptions` (its
    defaults, i.e. those of FMS, when None).

    Three regions, with ``h_i = frac_inner h``:

    * ``z < h_i`` - the surface layer proper, ``K = k u* z / phi(zeta(z))``
      with ``zeta(z) = -k b* z / u*^2``: the full Monin-Obukhov profile,
      evaluated at the height in question.
    * ``h_i <= z < h`` - the outer layer. Eq. 18 does *not* continue to
      evaluate ``K_b``, and so ``phi``, here. It takes ``K_b(h_i)`` and scales
      it::

          K = K(h_i) (z / h_i) (1 - (z - h_i)/(h - h_i))^2

      so the stability function is frozen at its ``h_i`` value while the
      linear growth continues and the parabola closes the profile at
      ``z = h``. Because ``K(h_i) z / h_i = k u* z / phi(zeta(h_i))``,
      this is neutral-shaped growth times a frozen stability factor.
    * ``z >= h`` - zero.

    In the neutral limit (``phi = 1``) this collapses onto
    :func:`diffusivity_profile`, the FHZ06 form: there
    ``K(h_i) z / h_i = k u* z``, so the two differ only by the stability
    factor. The agreement is to rounding, not bit for bit, because this
    route multiplies and divides by ``h_i`` where the FHZ06 one does not;
    it is checked in the tests at ~1e-15 relative.
    """
    from tropoi.physics.monin_obukhov import MoninObukhovOptions, diffusivities
    xp = _xp(z, u_star)
    opts = MoninObukhovOptions() if options is None else options
    h_inner = frac_inner * h
    span = xp.maximum(h - h_inner, 1e-30)
    inner_m, inner_h = diffusivities(z, u_star, b_star, opts)
    ref_m, ref_h = diffusivities(h_inner, u_star, b_star, opts)
    # the outer-layer shape; h_inner > 0 wherever h > 0, and a zero-depth
    # column is caught by the z >= h branch below
    safe_inner = xp.maximum(h_inner, 1e-30)
    factor = (z / safe_inner) * xp.clip(1.0 - (z - h_inner) / span, 0.0, 1.0) ** 2
    below = z < h_inner
    above = z >= h
    k_m = xp.where(above, 0.0, xp.where(below, inner_m, ref_m * factor))
    k_h = xp.where(above, 0.0, xp.where(below, inner_h, ref_h * factor))
    return k_m, k_h


def implicit_column_diffusion(q, layer_mass, conductance, window: float, *,
                              bottom_conductance=None):
    """Backward-Euler vertical diffusion of ``q`` over ``window`` seconds.

    ``q`` and ``layer_mass`` are (nlev, npts) top to bottom (mass in
    kg/m^2); ``conductance[i]`` (nlev-1, npts), in kg m^-2 s^-1, couples
    layers i and i+1 through the interface between them (rho K / dz
    there). ``bottom_conductance`` (npts,), when given, couples the
    lowest layer to a surface value of zero - the implicit bulk stress
    rho C |v| for momentum. The discrete system

        m_k (q'_k - q_k) = w [ g_{k-1} (q'_{k-1} - q'_k)
                             + g_k (q'_{k+1} - q'_k) ]  (- w g_b q'_bot)

    is a symmetric, strictly diagonally dominant M-matrix system. It is
    solved by the canonical native elimination
    (:mod:`tropoi.physics.column_diffusion`: ``pt::thomas`` on the GPU for
    CuPy inputs, the CPU library for NumPy inputs). With zero-flux
    boundaries the mass-weighted column integral of q is conserved to
    round-off; every solution is free of over- and undershoots.

    ``q`` may also be (R, nlev, npts): R right-hand sides sharing one
    matrix (u and v share their conductances), assembled once.
    Returns the new ``q'``."""
    return _solve_native(q, layer_mass, conductance, window, bottom_conductance)
