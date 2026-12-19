# SPDX-License-Identifier: Apache-2.0
#
# This file is a derivative work of the GFDL Flexible Modeling System (FMS),
# https://github.com/NOAA-GFDL/FMS, commit
# 370bbf662409ade0e34ee2ae538d14c489ea108c:
#
#     monin_obukhov/include/monin_obukhov_inter.inc
#     monin_obukhov/include/monin_obukhov.inc
#     monin_obukhov/monin_obukhov.F90
#
# Notice carried by those files:
#
#     Apache License 2.0
#
#     This file is part of the GFDL Flexible Modeling System (FMS).
#
#     Licensed under the Apache License, Version 2.0 (the "License");
#     you may not use this file except in compliance with the License.
#     You may obtain a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
#     FMS is distributed in the hope that it will be useful, but WITHOUT
#     WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied;
#     without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
#     PARTICULAR PURPOSE. See the License for the specific language
#     governing permissions and limitations under the License.
#
# CHANGED from the original by the Palintropos project: translated from Fortran
# to array Python (NumPy or CuPy) and reorganized; the list of changes is in
# the module docstring. This file, changes included, is under Apache-2.0, not
# under the 0BSD license of the rest of Palintropos. License text:
# LICENSES/Apache-2.0.txt.
"""Monin-Obukhov similarity: surface exchange coefficients and stability
dependent vertical diffusivities, ported from NOAA-GFDL FMS.

What the scheme is
------------------
The dimensionless wind and buoyancy gradients in the surface layer are taken
to be universal functions ``phi_m(zeta)``, ``phi_t(zeta)`` of
``zeta = z / L``, with ``L`` the Obukhov length. Integrated from the
roughness heights to the lowest model level they give the profile functions
``f_m``, ``f_t``, ``f_q`` and, with ``k`` the von Karman constant,

    C_m = (k / f_m)^2,    C_t = (k / f_m)(k / f_t),    C_q = (k / f_m)(k / f_q).

``zeta`` depends on the fluxes and so on the coefficients. It is found from
the bulk Richardson number of the lowest level by Newton iteration on

    Ri(zeta) = zeta f_t(zeta) / f_m(zeta)^2          (:func:`solve_zeta`).

The FHZ06 scheme (:func:`tropoi.physics.surface.drag_coefficient`) instead
reduces the neutral coefficient by an algebraic factor and never iterates.

Unstable (``zeta < 0``) the functions are the Businger-Dyer forms
``phi_t = (1 - 16 zeta)^(-1/2)``, ``phi_m = (1 - 16 zeta)^(-1/4)``. Stable,
heat and momentum share one function, in two options:

* ``stable_option = 1`` (default): ``1 + zeta (5 + b zeta) / (1 + zeta)`` with
  ``b = 1 / rich_crit``, which tends to ``b zeta`` so mixing never vanishes;
* ``stable_option = 2``: ``1 + 5 zeta`` below ``zeta_trans``, joined
  continuously to ``lambda + b zeta`` above it.

Where each part comes from
--------------------------
==============================  =============================================
here                            FMS (``monin_obukhov_inter.inc``)
==============================  =============================================
:func:`stability_derivative_m`  ``monin_obukhov_derivative_m``
:func:`stability_derivative_t`  ``monin_obukhov_derivative_t``
:func:`stability_integral_m`    ``monin_obukhov_integral_m``
:func:`stability_integral_t`    ``monin_obukhov_integral_tq``
:func:`solve_zeta`              ``monin_obukhov_solve_zeta``
:func:`surface_drag`            ``monin_obukhov_drag_1d``
:func:`diffusivities`           ``monin_obukhov_diff``
:func:`stable_mix`              ``monin_obukhov_stable_mix``
:class:`MoninObukhovOptions`    namelist defaults, ``monin_obukhov.F90``
iteration constants             ``monin_obukhov.F90``, ``monin_obukhov.inc``
==============================  =============================================

Changes from FMS
----------------
* Masked Fortran array assignments became branch-free array expressions that
  run on NumPy and CuPy, and the stable branch, which FMS repeats in each
  routine, is written once.
* Convergence is tracked per column. FMS ends on ``maxval(corr)`` and returns
  one ``ier`` for the whole array; ``corr`` keeps the last value of a column
  that left through the ``zeta_min`` test, so ``ier`` can report a failure
  when every column has converged. No column's result depends on this.
* A failed iteration can be raised (:exc:`MoninObukhovConvergenceError`), and
  the results carry the Richardson number, ``zeta`` and the capped columns.
* The three floors ``drag_min_mom``, ``drag_min_heat`` and ``drag_min_moist``
  are one ``drag_min``; FMS gives all three the same default.
* Not ported: ``new_mo_option`` (an alternative unstable ``phi_t``, off by
  default in FMS), ``monin_obukhov_profile_1d``, the ``neutral`` branch of
  ``drag_1d`` and the availability mask.

Agreement with FMS's published answers and with an independent solution of
the same equations is recorded in ``docs/radiation/MONIN_OBUKHOV.md``.

``rich_crit`` here (2.0, the surface layer) is not ``rich_crit_pbl`` (1.0, the
depth diagnosis in :mod:`tropoi.physics.boundary_layer`), nor the critical
Richardson number of the FHZ06 scheme (1.0).

Import-light: NumPy only; arrays may be NumPy or CuPy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

__all__ = ["MoninObukhovOptions", "MoninObukhovConvergenceError", "SurfaceExchange",
           "MAX_ITER", "TOLERANCE", "ZETA_MIN", "SMALL", "USTAR_MIN", "VON_KARMAN",
           "stability_derivative_m", "stability_derivative_t", "stability_integral_m",
           "stability_integral_t", "solve_zeta", "surface_drag", "diffusivities",
           "stable_mix"]

# FMS parameters that are not namelist entries.
MAX_ITER = 20           # max_iter
TOLERANCE = 1.0e-4      # error: bound on the last Newton correction
ZETA_MIN = 1.0e-6       # zeta_min: |zeta| below this is taken as neutral
SMALL = 1.0e-4          # small (m^2/s^2): added to the squared wind in Ri
USTAR_MIN = 1.0e-10     # ustar_min (m/s)

VON_KARMAN = 0.4


def _xp(*arrays):
    for a in arrays:
        if type(a).__module__.split(".")[0] == "cupy":
            import cupy  # noqa: WPS433
            return cupy
    return np


class MoninObukhovConvergenceError(RuntimeError):
    """The ``zeta`` iteration did not converge somewhere. Carries the number
    of offending columns and the range of their Richardson numbers."""

    def __init__(self, count: int, total: int, detail: str = ""):
        self.count = int(count)
        self.total = int(total)
        message = (f"Monin-Obukhov zeta iteration did not converge in "
                   f"{MAX_ITER} iterations for {count} of {total} columns")
        if detail:
            message += f"; {detail}"
        super().__init__(message)


@dataclass(frozen=True)
class MoninObukhovOptions:
    """The scheme's parameters, with the defaults of FMS
    ``monin_obukhov_nml``."""

    rich_crit: float = 2.0
    drag_min: float = 1.0e-5
    neutral: bool = False
    stable_option: int = 1
    zeta_trans: float = 0.5

    def __post_init__(self):
        if self.stable_option not in (1, 2):
            raise ValueError("stable_option must be 1 or 2")
        if not self.rich_crit > 0.0:
            raise ValueError("rich_crit must be > 0")
        if self.drag_min < 0.0:
            raise ValueError("drag_min must be >= 0")
        if self.stable_option == 2 and not self.zeta_trans > 0.0:
            raise ValueError("zeta_trans must be > 0 for stable_option 2")

    @property
    def b_stab(self) -> float:
        return 1.0 / self.rich_crit

    @property
    def lambda_stab(self) -> float:
        """The constant that joins ``stable_option = 2`` at ``zeta_trans``."""
        return 1.0 + (5.0 - self.b_stab) * self.zeta_trans

    def signature(self) -> dict:
        return {"rich_crit": self.rich_crit, "drag_min": self.drag_min,
                "neutral": self.neutral, "stable_option": self.stable_option,
                "zeta_trans": self.zeta_trans}


@dataclass
class SurfaceExchange:
    """One surface-layer solve, one value per column.

    A capped column (``Ri >= 0.95 rich_crit``) is assigned ``drag_min``
    without iterating: its ``zeta`` is 0 and ``converged`` is True, so it is
    identified by ``capped``. ``converged`` is False only where the iteration
    ran and failed.
    """

    drag_m: Any           # exchange coefficients, before multiplying by the wind
    drag_t: Any
    drag_q: Any
    u_star: Any           # friction velocity, m/s
    b_star: Any           # buoyancy scale, m/s^2
    richardson: Any       # bulk Richardson number of the lowest level
    zeta: Any             # z / L
    converged: Any
    capped: Any

    def require_convergence(self) -> "SurfaceExchange":
        """Raise :exc:`MoninObukhovConvergenceError` if any column failed."""
        bad = ~self.converged & ~self.capped
        count = int(bad.sum())
        if count:
            failing = self.richardson[bad]
            raise MoninObukhovConvergenceError(
                count, int(self.converged.size),
                "bulk Richardson number of the failing columns in "
                f"[{float(failing.min()):.6g}, {float(failing.max()):.6g}]")
        return self


# ---------------------------------------------------------------------------
# similarity functions
# ---------------------------------------------------------------------------
# Both branches are evaluated on the whole array, each on an argument clamped
# to its own side, and selected with `where`: no boolean indexing, no NaN and
# no host synchronization on a GPU.

def _phi_stable(zeta, opts, xp):
    if opts.stable_option == 1:
        return 1.0 + zeta * (5.0 + opts.b_stab * zeta) / (1.0 + zeta)
    return xp.where(zeta < opts.zeta_trans, 1.0 + 5.0 * zeta,
                    opts.lambda_stab + opts.b_stab * zeta)


def _integral_stable(zeta, zeta_r, ln_z_zr, opts, xp):
    """Integral of ``phi / zeta`` from ``zeta_r`` (the roughness height) to
    ``zeta``."""
    b = opts.b_stab
    if opts.stable_option == 1:
        return (ln_z_zr + (5.0 - b) * xp.log((1.0 + zeta) / (1.0 + zeta_r))
                + b * (zeta - zeta_r))
    join, lam = opts.zeta_trans, opts.lambda_stab
    beyond = ((lam - 1.0) * xp.log(xp.maximum(zeta, join) / join)
              + b * (zeta - join))
    strong = xp.where(zeta_r <= join,
                      ln_z_zr + beyond + 5.0 * (join - zeta_r),
                      lam * ln_z_zr + b * (zeta - zeta_r))
    return xp.where(zeta <= join, ln_z_zr + 5.0 * (zeta - zeta_r), strong)


def stability_derivative_m(zeta, opts: Optional[MoninObukhovOptions] = None):
    """``phi_m(zeta)``, the differential similarity function for momentum."""
    xp = _xp(zeta)
    opts = opts or MoninObukhovOptions()
    # the square root of the -1/2 power, as in FMS, for the same rounding
    unstable = xp.sqrt((1.0 - 16.0 * xp.minimum(zeta, 0.0)) ** (-0.5))
    return xp.where(zeta < 0.0, unstable,
                    _phi_stable(xp.maximum(zeta, 0.0), opts, xp))


def stability_derivative_t(zeta, opts: Optional[MoninObukhovOptions] = None):
    """``phi_t(zeta)``, the same for buoyancy and tracers."""
    xp = _xp(zeta)
    opts = opts or MoninObukhovOptions()
    unstable = (1.0 - 16.0 * xp.minimum(zeta, 0.0)) ** (-0.5)
    return xp.where(zeta < 0.0, unstable,
                    _phi_stable(xp.maximum(zeta, 0.0), opts, xp))


def stability_integral_m(zeta, zeta_0, ln_z_z0,
                         opts: Optional[MoninObukhovOptions] = None):
    """``f_m``, the integral similarity function for momentum: ``ln(z/z0)``
    plus the stability correction between ``zeta_0`` and ``zeta``."""
    xp = _xp(zeta)
    opts = opts or MoninObukhovOptions()

    def root_and_product(value):
        x = xp.sqrt(xp.sqrt(1.0 - 16.0 * xp.minimum(value, 0.0)))
        return x, (1.0 + x) * (1.0 + x) * (1.0 + x * x)

    x, top = root_and_product(zeta)
    x_0, bottom = root_and_product(zeta_0)
    unstable = (ln_z_z0 - xp.log(top / bottom)
                + 2.0 * (xp.arctan(x) - xp.arctan(x_0)))
    stable = _integral_stable(xp.maximum(zeta, 0.0), xp.maximum(zeta_0, 0.0),
                              ln_z_z0, opts, xp)
    return xp.where(zeta < 0.0, unstable, stable)


def stability_integral_t(zeta, zeta_t, ln_z_zt,
                         opts: Optional[MoninObukhovOptions] = None):
    """``f_t``, the same for heat; with the moisture roughness it is
    ``f_q``."""
    xp = _xp(zeta)
    opts = opts or MoninObukhovOptions()
    x = xp.sqrt(1.0 - 16.0 * xp.minimum(zeta, 0.0))
    x_t = xp.sqrt(1.0 - 16.0 * xp.minimum(zeta_t, 0.0))
    unstable = ln_z_zt - 2.0 * xp.log((1.0 + x) / (1.0 + x_t))
    stable = _integral_stable(xp.maximum(zeta, 0.0), xp.maximum(zeta_t, 0.0),
                              ln_z_zt, opts, xp)
    return xp.where(zeta < 0.0, unstable, stable)


# ---------------------------------------------------------------------------
# the nonlinear solve
# ---------------------------------------------------------------------------
def solve_zeta(richardson, z, z0, zt, zq, mask,
               opts: Optional[MoninObukhovOptions] = None, *,
               max_iter: int = MAX_ITER, tolerance: float = TOLERANCE,
               zeta_min: float = ZETA_MIN):
    """Invert ``Ri(zeta) = zeta f_t / f_m^2`` by Newton iteration.

    All arrays are (npts,); ``mask`` selects the columns to solve. Returns
    ``(f_m, f_t, f_q, zeta, converged)``, zero outside ``mask`` (where
    ``converged`` is True). A column with ``|zeta| < zeta_min`` is neutral.

    A column stops when its own correction passes the tolerance, and keeps
    the ``zeta`` at which its profile functions were evaluated. So no column
    depends on another, which is what allows the one-thread-per-column kernel
    in :mod:`tropoi.physics.monin_obukhov_cuda`.

    The tolerance applies to the smaller of the absolute and the relative
    correction. For ``|zeta| < 1`` that is the absolute one, so ``zeta`` may
    be a per cent or two off near neutral, where ``f_m`` hardly depends on it
    (``docs/radiation/MONIN_OBUKHOV.md`` has the measurements).
    """
    xp = _xp(richardson, z)
    opts = opts or MoninObukhovOptions()
    z_z0, z_zt, z_zq = z / z0, z / zt, z / zq
    ln_z_z0, ln_z_zt, ln_z_zq = xp.log(z_z0), xp.log(z_zt), xp.log(z_zq)

    # first guess: the neutral inversion, divided by 1 - Ri/Ri_c when stable
    zeta = xp.where(mask, richardson * ln_z_z0 * ln_z_z0 / ln_z_zt, 0.0)
    zeta = xp.where(mask & (richardson >= 0.0),
                    zeta / (1.0 - richardson / opts.rich_crit), zeta)

    f_m, f_t, f_q = (xp.zeros_like(richardson) for _ in range(3))
    active = mask.copy()
    converged = ~mask

    for _ in range(int(max_iter)):
        neutral = active & (xp.abs(zeta) < zeta_min)
        zeta = xp.where(neutral, 0.0, zeta)
        f_m = xp.where(neutral, ln_z_z0, f_m)
        f_t = xp.where(neutral, ln_z_zt, f_t)
        f_q = xp.where(neutral, ln_z_zq, f_q)
        converged = converged | neutral
        active = active & ~neutral

        at = xp.where(active, zeta, 1.0)       # 1 keeps idle columns finite
        rzeta = 1.0 / at
        zeta_0, zeta_t, zeta_q = at / z_z0, at / z_zt, at / z_zq

        f_m = xp.where(active, stability_integral_m(at, zeta_0, ln_z_z0, opts), f_m)
        f_t = xp.where(active, stability_integral_t(at, zeta_t, ln_z_zt, opts), f_t)
        f_q = xp.where(active, stability_integral_t(at, zeta_q, ln_z_zq, opts), f_q)
        g_m = xp.where(active, f_m, 1.0)
        g_t = xp.where(active, f_t, 1.0)

        # dRi/dzeta through the logarithmic derivatives of f_m and f_t
        df_m = (stability_derivative_m(at, opts)
                - stability_derivative_m(zeta_0, opts)) * rzeta
        df_t = (stability_derivative_t(at, opts)
                - stability_derivative_t(zeta_t, opts)) * rzeta
        rich_1 = at * g_t / (g_m * g_m)
        d_rich = rich_1 * (rzeta + df_t / g_t - 2.0 * df_m / g_m)
        correction = (richardson - rich_1) / d_rich
        size = xp.minimum(xp.abs(correction), xp.abs(correction / at))

        passed = active & (size <= tolerance)
        converged = converged | passed
        active = active & ~passed
        if not bool(active.any()):
            break
        zeta = xp.where(active, zeta + correction, zeta)

    return f_m, f_t, f_q, zeta, converged


def surface_drag(potential_temperature, surface_temperature, height, speed, *,
                 gravity: float, roughness_momentum, roughness_heat,
                 roughness_moisture=None,
                 opts: Optional[MoninObukhovOptions] = None,
                 small: float = SMALL) -> SurfaceExchange:
    """Monin-Obukhov surface exchange coefficients, one column per element.

    ``potential_temperature`` is the lowest level's, referenced to the surface
    pressure; ``height`` is that level's height above the surface and
    ``speed`` the wind magnitude including any gustiness.
    ``roughness_moisture`` defaults to ``roughness_heat``; it enters nothing
    but ``drag_q``, which a dry model does not use.

    * ``small`` is added to the squared wind, so a calm column has a large but
      finite Richardson number.
    * The profile height is ``max(z, z0, zt, zq)``, so no logarithm is
      negative. It can be zero, for a level at or below its roughness height,
      and the logarithmic law is singular there, as it is in FMS.
    * Columns with ``Ri >= 0.95 rich_crit`` take ``drag_min`` without
      iterating, because convergence slows near ``rich_crit``; every
      coefficient is floored at ``drag_min``.
    """
    xp = _xp(potential_temperature, surface_temperature)
    opts = opts or MoninObukhovOptions()
    theta = potential_temperature

    def field(value):
        return xp.broadcast_to(xp.asarray(value, dtype=theta.dtype), theta.shape)

    z0, zt = field(roughness_momentum), field(roughness_heat)
    zq = zt if roughness_moisture is None else field(roughness_moisture)

    delta_b = gravity * (surface_temperature - theta) / surface_temperature
    richardson = -height * delta_b / (speed * speed + small)
    top = xp.maximum(xp.maximum(height, z0), xp.maximum(zt, zq))

    capped = richardson >= 0.95 * opts.rich_crit
    f_m, f_t, f_q, zeta, converged = solve_zeta(richardson, top, z0, zt, zq,
                                                ~capped, opts)

    floor = float(np.sqrt(opts.drag_min))

    def scale(f):
        """``k / f`` floored; the floor itself where nothing was solved."""
        return xp.where(capped, floor,
                        xp.maximum(VON_KARMAN / xp.where(capped, 1.0, f), floor))

    us, bs, qs = scale(f_m), scale(f_t), scale(f_q)
    return SurfaceExchange(
        drag_m=xp.where(capped, opts.drag_min, us * us),
        drag_t=xp.where(capped, opts.drag_min, us * bs),
        drag_q=xp.where(capped, opts.drag_min, us * qs),
        u_star=us * speed, b_star=bs * delta_b, richardson=richardson,
        zeta=zeta, converged=converged, capped=capped)


# ---------------------------------------------------------------------------
# diffusivity
# ---------------------------------------------------------------------------
def diffusivities(z, u_star, b_star, opts: Optional[MoninObukhovOptions] = None, *,
                  von_karman: float = VON_KARMAN, ustar_min: float = USTAR_MIN):
    """``(K_m, K_h)`` at heights ``z`` above the surface:

        K = k u z / phi(zeta),   zeta = -k b_star z / u^2,   u = max(u_star, ustar_min).

    ``z`` may carry a leading level axis, ``(m, npts)`` against ``(npts,)``.
    ``b_star > 0`` is an upward buoyancy flux, so ``zeta < 0`` there and the
    diffusivities exceed their neutral value. ``opts.neutral`` sets
    ``phi = 1``.
    """
    xp = _xp(z, u_star)
    opts = opts or MoninObukhovOptions()
    u = xp.maximum(u_star, ustar_min)
    neutral = von_karman * u * z
    if opts.neutral:
        return neutral, neutral.copy()
    zeta = -von_karman * b_star * z / (u * u)
    return (neutral / stability_derivative_m(zeta, opts),
            neutral / stability_derivative_t(zeta, opts))


def stable_mix(richardson, opts: Optional[MoninObukhovOptions] = None):
    """The stable mixing factor ``1 / phi^2`` at a local Richardson number,
    zero outside ``0 < Ri < rich_crit``.

    Locally ``Ri = zeta phi / phi^2 = zeta / phi(zeta)``, which both stable
    options invert in closed form: the root of a quadratic for option 1, a
    linear relation on each side of the join for option 2. FMS uses the factor
    in the free atmosphere; no Palintropos configuration does.
    """
    xp = _xp(richardson)
    opts = opts or MoninObukhovOptions()
    b = opts.b_stab
    inside = (richardson > 0.0) & (richardson < opts.rich_crit)
    if opts.stable_option == 1:
        r = 1.0 / xp.where(inside, richardson, 0.5 * opts.rich_crit)
        # (r - b) zeta^2 + (r - 6) zeta - 1 = 0
        quadratic, linear = r - b, r - 6.0
        zeta = ((-linear + xp.sqrt(linear * linear + 4.0 * quadratic))
                / (2.0 * quadratic))
        phi = 1.0 + b * zeta + (5.0 - b) * zeta / (1.0 + zeta)
        mix = 1.0 / (phi * phi)
    else:
        join = opts.zeta_trans / (1.0 + 5.0 * opts.zeta_trans)
        mix = xp.where(richardson <= join, (1.0 - 5.0 * richardson) ** 2,
                       ((1.0 - b * richardson) / opts.lambda_stab) ** 2)
    return xp.where(inside, mix, 0.0)
