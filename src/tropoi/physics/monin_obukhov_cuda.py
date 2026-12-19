# SPDX-License-Identifier: Apache-2.0
#
# This file is a derivative work of the GFDL Flexible Modeling System (FMS),
# https://github.com/NOAA-GFDL/FMS, commit
# 370bbf662409ade0e34ee2ae538d14c489ea108c:
#
#     monin_obukhov/include/monin_obukhov_inter.inc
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
# to a CUDA kernel with one thread per column, and reorganized; the list of
# changes is in the docstring of monin_obukhov.py. This file, changes included, is under Apache-2.0, not
# under the 0BSD license of the rest of Palintropos. License text:
# LICENSES/Apache-2.0.txt.
"""A fused CUDA kernel for the Monin-Obukhov surface-layer solve.

:func:`tropoi.physics.monin_obukhov.surface_drag` runs unchanged on CuPy, but
each Newton pass launches about twenty-five elementwise kernels and reads its
exit test (``active.any()``) back on the host. With a few thousand columns the
time is launch overhead and synchronization, not arithmetic. This kernel does
the whole solve in one launch with one thread per column.

That is correct because the columns do not interact: a column leaves the
iteration when its own correction passes the tolerance and its ``zeta`` is
frozen from then on.

It is not bit-identical to the NumPy path in general. ``log``, ``atan`` and
``pow`` on the device and the host need not round alike, and the 1e-4 stopping
rule could in principle leave a column one iteration apart. The measured
agreement is in ``docs/radiation/MONIN_OBUKHOV.md`` and the tests assert it.
The path is therefore **opt-in** and records itself in the run signature, so
two runs are never silently compared across the two implementations.

Requires CuPy and a CUDA device; importing this module does not.
"""
from __future__ import annotations

from typing import Optional

from tropoi.physics.monin_obukhov import (MAX_ITER, SMALL, TOLERANCE, VON_KARMAN,
                                          ZETA_MIN, MoninObukhovOptions,
                                          SurfaceExchange)

__all__ = ["surface_drag_fused", "kernel_available", "clear_cache"]

_KERNEL_SOURCE = r"""
/* SPDX-License-Identifier: Apache-2.0
   Derived from NOAA-GFDL FMS, monin_obukhov_inter.inc, and changed: see the
   notice at the top of monin_obukhov_cuda.py. */
extern "C" {

/* the stable similarity function, shared by heat and momentum */
struct Stable { int option; double b, join, lambda; };

__device__ __forceinline__ double phi_stable(double zeta, const Stable& s)
{
    if (s.option == 1) return 1.0 + zeta * (5.0 + s.b * zeta) / (1.0 + zeta);
    return zeta < s.join ? 1.0 + 5.0 * zeta : s.lambda + s.b * zeta;
}

/* integral of phi/zeta from the roughness height (zeta_r) to zeta */
__device__ __forceinline__ double integral_stable(double zeta, double zeta_r,
                                                  double ln_ratio, const Stable& s)
{
    if (s.option == 1)
        return ln_ratio + (5.0 - s.b) * log((1.0 + zeta) / (1.0 + zeta_r))
               + s.b * (zeta - zeta_r);
    if (zeta <= s.join) return ln_ratio + 5.0 * (zeta - zeta_r);
    if (zeta_r > s.join) return s.lambda * ln_ratio + s.b * (zeta - zeta_r);
    const double beyond = (s.lambda - 1.0) * log(zeta / s.join)
                          + s.b * (zeta - s.join);
    return ln_ratio + beyond + 5.0 * (s.join - zeta_r);
}

__device__ __forceinline__ double phi_t(double zeta, const Stable& s)
{
    return zeta < 0.0 ? pow(1.0 - 16.0 * zeta, -0.5) : phi_stable(zeta, s);
}

__device__ __forceinline__ double phi_m(double zeta, const Stable& s)
{
    return zeta < 0.0 ? sqrt(pow(1.0 - 16.0 * zeta, -0.5)) : phi_stable(zeta, s);
}

__device__ __forceinline__ double integral_m(double zeta, double zeta_0,
                                             double ln_ratio, const Stable& s)
{
    if (zeta >= 0.0) return integral_stable(zeta, zeta_0, ln_ratio, s);
    const double x   = sqrt(sqrt(1.0 - 16.0 * zeta));
    const double x_0 = sqrt(sqrt(1.0 - 16.0 * zeta_0));
    const double top    = (1.0 + x) * (1.0 + x) * (1.0 + x * x);
    const double bottom = (1.0 + x_0) * (1.0 + x_0) * (1.0 + x_0 * x_0);
    return ln_ratio - log(top / bottom) + 2.0 * (atan(x) - atan(x_0));
}

__device__ __forceinline__ double integral_t(double zeta, double zeta_t,
                                             double ln_ratio, const Stable& s)
{
    if (zeta >= 0.0) return integral_stable(zeta, zeta_t, ln_ratio, s);
    const double x   = sqrt(1.0 - 16.0 * zeta);
    const double x_t = sqrt(1.0 - 16.0 * zeta_t);
    return ln_ratio - 2.0 * log((1.0 + x) / (1.0 + x_t));
}

__global__ void monin_obukhov_drag(
    const double* __restrict__ theta,  const double* __restrict__ surface,
    const double* __restrict__ height, const double* __restrict__ z0,
    const double* __restrict__ zt,     const double* __restrict__ zq,
    const double* __restrict__ speed,
    const double gravity,   const double von_karman,
    const double rich_crit, const double drag_min,
    const double zeta_trans, const int stable_option,
    const double tolerance, const double zeta_min, const int max_iter,
    const double small_,    const int n,
    double* __restrict__ drag_m, double* __restrict__ drag_t,
    double* __restrict__ drag_q, double* __restrict__ u_star,
    double* __restrict__ b_star, double* __restrict__ richardson,
    double* __restrict__ zeta_out,
    signed char* __restrict__ converged, signed char* __restrict__ capped)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    Stable s;
    s.option = stable_option;
    s.b = 1.0 / rich_crit;
    s.join = zeta_trans;
    s.lambda = 1.0 + (5.0 - s.b) * zeta_trans;
    const double floor_ = sqrt(drag_min);

    const double wind = speed[i];
    const double delta_b = gravity * (surface[i] - theta[i]) / surface[i];
    const double rich = -height[i] * delta_b / (wind * wind + small_);
    richardson[i] = rich;

    if (rich >= 0.95 * rich_crit) {            /* capped: not iterated */
        drag_m[i] = drag_t[i] = drag_q[i] = drag_min;
        u_star[i] = floor_ * wind;
        b_star[i] = floor_ * delta_b;
        zeta_out[i] = 0.0;
        converged[i] = 1;
        capped[i] = 1;
        return;
    }
    capped[i] = 0;

    const double top = fmax(fmax(height[i], z0[i]), fmax(zt[i], zq[i]));
    const double z_z0 = top / z0[i], z_zt = top / zt[i], z_zq = top / zq[i];
    const double ln_z_z0 = log(z_z0), ln_z_zt = log(z_zt), ln_z_zq = log(z_zq);

    double zeta = rich * ln_z_z0 * ln_z_z0 / ln_z_zt;
    if (rich >= 0.0) zeta = zeta / (1.0 - rich / rich_crit);

    double f_m = ln_z_z0, f_t = ln_z_zt, f_q = ln_z_zq;
    int done = 0;
    for (int pass = 0; pass < max_iter && !done; ++pass) {
        if (fabs(zeta) < zeta_min) {           /* neutral */
            zeta = 0.0;
            f_m = ln_z_z0; f_t = ln_z_zt; f_q = ln_z_zq;
            done = 1;
            break;
        }
        const double rzeta = 1.0 / zeta;
        const double zeta_0 = zeta / z_z0, zeta_t = zeta / z_zt;

        f_m = integral_m(zeta, zeta_0, ln_z_z0, s);
        f_t = integral_t(zeta, zeta_t, ln_z_zt, s);
        f_q = integral_t(zeta, zeta / z_zq, ln_z_zq, s);

        const double df_m = (phi_m(zeta, s) - phi_m(zeta_0, s)) * rzeta;
        const double df_t = (phi_t(zeta, s) - phi_t(zeta_t, s)) * rzeta;
        const double rich_1 = zeta * f_t / (f_m * f_m);
        const double d_rich = rich_1 * (rzeta + df_t / f_t - 2.0 * df_m / f_m);
        const double correction = (rich - rich_1) / d_rich;
        if (fmin(fabs(correction), fabs(correction / zeta)) <= tolerance) done = 1;
        else zeta = zeta + correction;
    }
    converged[i] = (signed char) done;
    zeta_out[i] = zeta;

    const double us = fmax(von_karman / f_m, floor_);
    const double bs = fmax(von_karman / f_t, floor_);
    const double qs = fmax(von_karman / f_q, floor_);
    drag_m[i] = us * us;
    drag_t[i] = us * bs;
    drag_q[i] = us * qs;
    u_star[i] = us * wind;
    b_star[i] = bs * delta_b;
}

}  /* extern "C" */
"""

_cache: dict = {}


def kernel_available() -> bool:
    """True when CuPy and a CUDA device are present and the kernel compiles."""
    try:
        _compiled()
        return True
    except Exception:
        return False


def clear_cache() -> None:
    _cache.clear()


def _compiled():
    kernel = _cache.get("kernel")
    if kernel is None:
        import cupy
        # No --use_fast_math: it is off by default and must stay off. It
        # would swap log/atan/pow and the divisions for fast approximations,
        # which is exactly the agreement this path has to keep.
        #
        # --fmad, by contrast, is left at its default (on). It is the one
        # measured departure from the NumPy path on FMS's reference case:
        # `s*s + small` contracts to fma(s, s, small), rounding the
        # Richardson denominator once instead of twice, worth 2 ulp in that
        # diagnostic and nothing in the coefficients. Disabling it would
        # spend accuracy in the iteration to buy agreement in a diagnostic.
        # tests/test_monin_obukhov.py asserts that contraction exactly.
        kernel = cupy.RawKernel(_KERNEL_SOURCE, "monin_obukhov_drag")
        _cache["kernel"] = kernel
    return kernel


def surface_drag_fused(potential_temperature, surface_temperature, height, speed, *,
                       gravity: float, roughness_momentum, roughness_heat,
                       roughness_moisture=None,
                       opts: Optional[MoninObukhovOptions] = None,
                       small: float = SMALL,
                       max_iter: int = MAX_ITER,
                       tolerance: float = TOLERANCE,
                       zeta_min: float = ZETA_MIN,
                       block: int = 128) -> SurfaceExchange:
    """One fused CUDA launch for the whole Monin-Obukhov surface solve.

    Same arguments and same return type as
    :func:`tropoi.physics.monin_obukhov.surface_drag`, for CuPy arrays.
    ``opts.neutral`` is not handled here, because the neutral branch needs
    no iteration and the vectorized path costs nothing for it.
    """
    import cupy

    opts = MoninObukhovOptions() if opts is None else opts
    if opts.neutral:
        raise ValueError("the fused kernel is for the iterated solve; the neutral "
                         "branch has no iteration, so use the vectorized path")
    pt = cupy.ascontiguousarray(potential_temperature, dtype=cupy.float64).ravel()
    n = pt.size
    pt0 = cupy.ascontiguousarray(cupy.broadcast_to(
        cupy.asarray(surface_temperature, dtype=cupy.float64), pt.shape)).ravel()
    z = cupy.ascontiguousarray(cupy.broadcast_to(
        cupy.asarray(height, dtype=cupy.float64), pt.shape)).ravel()
    spd = cupy.ascontiguousarray(cupy.broadcast_to(
        cupy.asarray(speed, dtype=cupy.float64), pt.shape)).ravel()

    def _as_field(value):
        return cupy.ascontiguousarray(cupy.broadcast_to(
            cupy.asarray(value, dtype=cupy.float64), pt.shape)).ravel()

    z0 = _as_field(roughness_momentum)
    zt = _as_field(roughness_heat)
    zq = zt if roughness_moisture is None else _as_field(roughness_moisture)

    out = [cupy.empty(n, dtype=cupy.float64) for _ in range(7)]
    drag_m, drag_t, drag_q, u_star, b_star, richardson, zeta = out
    converged = cupy.zeros(n, dtype=cupy.int8)
    capped = cupy.zeros(n, dtype=cupy.int8)

    grid = (n + block - 1) // block
    _compiled()((grid,), (block,), (
        pt, pt0, z, z0, zt, zq, spd,
        cupy.float64(gravity), cupy.float64(VON_KARMAN),
        cupy.float64(opts.rich_crit), cupy.float64(opts.drag_min),
        cupy.float64(opts.zeta_trans), cupy.int32(opts.stable_option),
        cupy.float64(tolerance), cupy.float64(zeta_min), cupy.int32(max_iter),
        cupy.float64(small), cupy.int32(n),
        drag_m, drag_t, drag_q, u_star, b_star, richardson, zeta, converged, capped))

    shape = potential_temperature.shape
    return SurfaceExchange(
        drag_m=drag_m.reshape(shape), drag_t=drag_t.reshape(shape),
        drag_q=drag_q.reshape(shape), u_star=u_star.reshape(shape),
        b_star=b_star.reshape(shape), richardson=richardson.reshape(shape),
        zeta=zeta.reshape(shape),
        converged=converged.reshape(shape).astype(bool),
        capped=capped.reshape(shape).astype(bool))
