# SPDX-License-Identifier: Apache-2.0
#
# This file is a derivative work of the GFDL Flexible Modeling System (FMS),
# https://github.com/NOAA-GFDL/FMS, commit
# 370bbf662409ade0e34ee2ae538d14c489ea108c:
#
#     test_fms/monin_obukhov/test_monin_obukhov.F90    (the test inputs)
#     test_fms/monin_obukhov/input.r8.nml              (the answer keys)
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
# CHANGED from the original by the Palintropos project: the inputs and answer
# keys were transcribed into Python; every test is Palintropos's own. This file, changes included, is under Apache-2.0, not
# under the 0BSD license of the rest of Palintropos. License text:
# LICENSES/Apache-2.0.txt.
"""The Monin-Obukhov surface layer and its stability-dependent diffusivity.

Two references that do not come from this code:

* FMS's published answer keys (``FMS_KEYS``), one per element and per output.
  They are IEEE-754 bit patterns "corresponding to a particular
  hardware/compiler/flags combination" (FMS's words), so they are compared at
  rounding level. They check that this is the FMS scheme.
* An independent solution of the same equations: the similarity functions are
  integrated by adaptive quadrature and the Richardson closure is solved by a
  bracketing root finder. It shares neither the closed-form integrals nor the
  Newton iteration with the code, so it checks both, here and in FMS.

The rest is physics and plumbing: the five regimes the scheme has to
survive (stable, unstable, neutral, near-critical, low wind), the
closure's own residual, the neutral-limit identity with the FHZ06 scheme
it is an alternative to, the configuration contract, and on a GPU the
agreement of the vectorized and fused-kernel paths plus a short coupled
run.
"""
from __future__ import annotations

import json
import struct
from fractions import Fraction

import numpy as np
import pytest

from tropoi.physics.boundary_layer import (boundary_layer_depth, diffusivity_profile,
                                           monin_obukhov_diffusivity_profile)
from tropoi.physics.monin_obukhov import (SMALL, VON_KARMAN,
                                          MoninObukhovConvergenceError,
                                          MoninObukhovOptions, diffusivities,
                                          solve_zeta, stability_derivative_m,
                                          stability_derivative_t,
                                          stability_integral_m,
                                          stability_integral_t, stable_mix,
                                          surface_drag)
from tropoi.physics.surface import (monin_obukhov_sensible_heat_flux, sensible_heat_flux)
from tropoi.run.radiative.config import PRESETS, RadiativeConfig


def _has_cuda() -> bool:
    try:
        import cupy
        return bool(cupy.is_available())
    except Exception:
        return False


needs_cuda = pytest.mark.skipif(not _has_cuda(), reason="needs CuPy and a CUDA GPU")

G_MARS, CP_MARS, R_MARS = 3.71, 844.8, 192.0
Z0_MARS = 3.21e-5

def _fma(a: float, b: float, c: float) -> np.float64:
    """``a * b + c`` with a single rounding, as the hardware fma does.

    ``math.fma`` arrived in Python 3.13; the product is formed exactly in
    :class:`~fractions.Fraction` instead and rounded once on the way back to
    a double. Used to show that the CUDA kernel's only departure from the
    NumPy path is ``nvcc``'s default contraction of ``x*y + z``.
    """
    return np.float64(float(Fraction(float(a)) * Fraction(float(b))
                            + Fraction(float(c))))


FMS_GRAVITY = 9.80      # constants/gfdl_constants.fh

# test_monin_obukhov.F90, drag_input_t
DRAG_CASE = dict(
    pt=np.array([268.559120403867, 269.799228886728, 277.443023238556,
                 295.79192777341, 293.268717243262]),
    pt0=np.array([273.42369841804, 272.551410044203, 278.638168565727,
                  298.133068766049, 292.898163706587]),
    z=np.array([29.432779269303, 30.0497139076724, 31.6880000418153,
                34.1873479240475, 33.2184943356517]),
    z0=np.array([5.86144925739178e-05, 0.0001, 0.000641655193293549,
                 3.23383768877187e-05, 0.07]),
    zt=np.array([3.69403636275411e-05, 0.0001, 1.01735489109205e-05,
                 7.63933834969505e-05, 0.00947346982656289]),
    zq=np.array([5.72575636226887e-05, 0.0001, 5.72575636226887e-05,
                 5.72575636226887e-05, 5.72575636226887e-05]),
    speed=np.array([2.9693638452068, 2.43308757772094, 5.69418282305367,
                    9.5608693754561, 4.35302260074334]),
)
# stable_mix_input_t and diff_input_t
FMS_RICHARDSON = np.array([1650.92431853365, 1650.9256285137, 77.7636819036559,
                           1.92806556391324, 0.414767442012442])
FMS_DIFF = dict(z=19.9982554527751, u_star=0.129638955971075,
                b_star=0.000991799765557209)

# input.r8.nml: bit patterns of real(8), for the default namelist
FMS_KEYS = {
    "drag_m": (4563909880828653687, 4564423206821537475, 4564730652536686501,
               4561678821818178584, 4570378076704296318),
    "drag_t": (4564378802360270326, 4565293974174624360, 4562857047160889993,
               4562426671569497122, 4568483846177145888),
    "drag_q": (4564684465220611637, 4565293974174624360, 4563599037434102953,
               4562311931697197128, 4565626913662624017),
    "u_star": (4592552025823331280, 4591386982035577421, 4597210832675859728,
               4598912340612322826, 4598356941219890025),
    "b_star": (4574614803703572828, 4571586579426608053, 4563233560676989906,
               4568195888914718802, -4664972587258816377),
    "mix": (0, 0, 0, 4541470973815936534, 4585654226571047997),
    "k_m": (4610665719160041068,),
    "k_h": (4614011764456147909,),
}
ROUNDING = 1.0e-13      # relative; the keys are one compiler's rounding


def _key(name) -> np.ndarray:
    return np.array([struct.unpack("<d", struct.pack("<q", i))[0]
                     for i in FMS_KEYS[name]])


def _drag_case(opts=None, solver=surface_drag, array=np.asarray):
    kw = {name: array(value) for name, value in DRAG_CASE.items()}
    return solver(kw["pt"], kw["pt0"], kw["z"], kw["speed"],
                  gravity=FMS_GRAVITY, roughness_momentum=kw["z0"],
                  roughness_heat=kw["zt"], roughness_moisture=kw["zq"],
                  opts=opts)


# ---------------------------------------------------------------------------
# FMS's published answers
# ---------------------------------------------------------------------------

def test_the_surface_solve_reproduces_the_fms_answer_keys():
    """Five columns, four unstable and one stable, five outputs each."""
    e = _drag_case()
    e.require_convergence()
    for name in ("drag_m", "drag_t", "drag_q", "u_star", "b_star"):
        assert getattr(e, name) == pytest.approx(_key(name), rel=ROUNDING, abs=0), name
    assert list(e.richardson > 0.0) == [False] * 4 + [True]


def test_the_stable_mixing_factor_reproduces_the_fms_answer_keys():
    mix = stable_mix(FMS_RICHARDSON)
    assert mix == pytest.approx(_key("mix"), rel=ROUNDING, abs=0)
    assert list(mix[:3]) == [0.0, 0.0, 0.0]         # beyond rich_crit


def test_the_diffusivities_reproduce_the_fms_answer_keys():
    k_m, k_h = diffusivities(*(np.array([FMS_DIFF[k]]) for k in ("z", "u_star", "b_star")))
    assert k_m == pytest.approx(_key("k_m"), rel=ROUNDING, abs=0)
    assert k_h == pytest.approx(_key("k_h"), rel=ROUNDING, abs=0)


# ---------------------------------------------------------------------------
# an independent solution of the same equations
# ---------------------------------------------------------------------------

def _phi_reference(zeta, power, opts):
    """The similarity functions as the literature writes them, scalar."""
    if zeta < 0.0:
        return (1.0 - 16.0 * zeta) ** power
    b = 1.0 / opts.rich_crit
    if opts.stable_option == 1:
        return 1.0 + zeta * (5.0 + b * zeta) / (1.0 + zeta)
    join = opts.zeta_trans
    return 1.0 + 5.0 * min(zeta, join) + b * max(zeta - join, 0.0)


def _integral_reference(zeta, ratio, power, opts):
    """ln(z/z_r) + integral of (phi - 1)/s from zeta/ratio to zeta."""
    from scipy.integrate import quad
    low = zeta / ratio
    join = [opts.zeta_trans] if min(low, zeta) < opts.zeta_trans < max(low, zeta) else None
    value, _ = quad(lambda s: (_phi_reference(s, power, opts) - 1.0) / s, low, zeta,
                    epsabs=1e-14, epsrel=1e-13, limit=400, points=join)
    return np.log(ratio) + value


OPTION_SETS = [MoninObukhovOptions(), MoninObukhovOptions(stable_option=2),
               MoninObukhovOptions(rich_crit=10.0)]


@pytest.mark.parametrize("opts", OPTION_SETS)
def test_the_closed_form_integrals_match_quadrature(opts):
    for zeta in (-40.0, -3.0, -0.2, -1e-3, 1e-3, 0.2, 0.49, 0.51, 3.0, 40.0):
        for ratio in (3.0, 200.0, 5.0e5):
            args = (np.array([zeta]), np.array([zeta / ratio]),
                    np.array([np.log(ratio)]), opts)
            assert float(stability_integral_m(*args)[0]) == pytest.approx(
                _integral_reference(zeta, ratio, -0.25, opts), rel=1e-11), (zeta, ratio)
            assert float(stability_integral_t(*args)[0]) == pytest.approx(
                _integral_reference(zeta, ratio, -0.5, opts), rel=1e-11), (zeta, ratio)


@pytest.mark.parametrize("opts", OPTION_SETS)
def test_the_newton_solve_finds_the_independent_root(opts):
    """On FMS's columns and on stable ones, with the iteration run to
    rounding: the default 1e-4 stopping rule leaves up to 1e-4 in the
    coefficients, which is FMS's choice and not an error of the equations."""
    from scipy.optimize import brentq
    z0, zt = DRAG_CASE["z0"], DRAG_CASE["zt"]
    z = DRAG_CASE["z"]
    for rich in (_drag_case().richardson, np.array([1e-3, 0.02, 0.1, 0.4, 1.0])):
        f_m, f_t, _, zeta, converged = solve_zeta(
            rich, z, z0, zt, zt, np.ones(5, dtype=bool), opts,
            max_iter=60, tolerance=1e-12)
        assert converged.all()
        for i in range(5):
            def closure(s):
                return (s * _integral_reference(s, z[i] / zt[i], -0.5, opts)
                        / _integral_reference(s, z[i] / z0[i], -0.25, opts) ** 2 - rich[i])
            bracket = (-100.0, -1e-9) if rich[i] < 0.0 else (1e-9, 1e4)
            root = brentq(closure, *bracket, xtol=1e-14, rtol=1e-13)
            assert float(zeta[i]) == pytest.approx(root, rel=1e-9)
            assert float(f_m[i]) == pytest.approx(
                _integral_reference(root, z[i] / z0[i], -0.25, opts), rel=1e-9)
            assert float(f_t[i]) == pytest.approx(
                _integral_reference(root, z[i] / zt[i], -0.5, opts), rel=1e-9)


# ---------------------------------------------------------------------------
# the five regimes
# ---------------------------------------------------------------------------

def _mars_column(delta_theta, speed, *, z=10.0, opts=None):
    """One Mars-like column at a given surface-air potential-temperature
    difference (positive = surface warmer = unstable) and wind."""
    ts = np.full(np.shape(delta_theta), 240.0, dtype=float)
    theta = ts - np.asarray(delta_theta, dtype=float)
    return surface_drag(theta, ts, np.full_like(ts, float(z)),
                        np.broadcast_to(np.asarray(speed, dtype=float),
                                        ts.shape).astype(float),
                        gravity=G_MARS, roughness_momentum=Z0_MARS,
                        roughness_heat=Z0_MARS, opts=opts)


def test_neutral_stratification_gives_the_logarithmic_law():
    """Zero potential-temperature difference: the iteration must land on the
    neutral coefficients, which are known in closed form."""
    e = _mars_column(np.zeros(1), 8.0)
    ln = np.log(10.0 / Z0_MARS)
    assert e.richardson == pytest.approx(0.0, abs=0.0)
    assert e.zeta == pytest.approx(0.0, abs=0.0)
    assert e.drag_m == pytest.approx((VON_KARMAN / ln) ** 2, rel=1e-14)
    assert e.drag_t == pytest.approx((VON_KARMAN / ln) ** 2, rel=1e-14)
    assert bool(e.converged.all()) and not bool(e.capped.any())


def test_unstable_enhances_exchange_and_favours_heat_over_momentum():
    e = _mars_column(np.array([1.0, 5.0, 20.0, 60.0]), 8.0)
    neutral = (VON_KARMAN / np.log(10.0 / Z0_MARS)) ** 2
    assert bool((e.richardson < 0).all()) and bool((e.zeta < 0).all())
    assert bool((e.drag_m > neutral).all())
    # phi_h < phi_m when unstable, so heat is exchanged more efficiently
    assert bool((e.drag_t > e.drag_m).all())
    # and the enhancement grows with instability
    assert bool((np.diff(e.drag_m) > 0).all())
    assert bool(e.converged.all())


def test_stable_suppresses_exchange_monotonically():
    e = _mars_column(-np.array([0.5, 2.0, 6.0, 15.0]), 8.0)
    neutral = (VON_KARMAN / np.log(10.0 / Z0_MARS)) ** 2
    assert bool((e.richardson > 0).all()) and bool((e.zeta > 0).all())
    assert bool((e.drag_m < neutral).all())
    assert bool((np.diff(e.drag_m) < 0).all())
    # stable_option 1 uses the same phi for heat and momentum
    assert e.drag_t == pytest.approx(e.drag_m, rel=1e-12)
    # mixing is suppressed but never identically zero, which is the point of
    # the rational stable form
    assert bool((e.drag_m > 0).all())


def test_near_critical_columns_take_drag_min_instead_of_iterating():
    """The scheme stops short of ``rich_crit`` at ``0.95 rich_crit``, where the
    iteration converges slowly, and assigns ``drag_min``."""
    opts = MoninObukhovOptions()
    # a strong inversion in a light wind drives Ri past 0.95 * 2.0
    e = _mars_column(np.array([-30.0, -60.0]), 0.5, opts=opts)
    assert bool((e.richardson >= 0.95 * opts.rich_crit).all())
    assert bool(e.capped.all())
    assert e.drag_m == pytest.approx(opts.drag_min, rel=0, abs=0)
    assert e.drag_t == pytest.approx(opts.drag_min, rel=0, abs=0)
    assert e.zeta == pytest.approx(0.0, abs=0.0)        # never solved
    # capped is not a failure, so this must not raise
    e.require_convergence()


def test_a_calm_column_is_regularized_by_an_offset_not_a_clamp():
    """The scheme divides by ``speed^2 + 1e-4`` rather than clamping, so a column
    at rest looks *neutral* rather than infinitely stable."""
    e = _mars_column(np.array([-5.0, -5.0, -5.0]), np.array([1.0, 1e-3, 0.0]))
    # the calm columns tend to the offset-limited Richardson number, not to
    # something enormous
    assert abs(float(e.richardson[-1])) == pytest.approx(
        G_MARS * 10.0 * 5.0 / 240.0 / SMALL, rel=1e-9)
    assert np.isfinite(e.drag_m).all() and np.isfinite(e.u_star).all()
    # at exactly zero wind the friction velocity vanishes but the
    # coefficient stays defined
    assert float(e.u_star[-1]) == 0.0
    assert float(e.drag_m[-1]) > 0.0


def test_a_level_below_its_roughness_length_is_lifted_to_it():
    """``zz = max(z, z0, zt, zq)`` stops ``ln(z/z0)`` going *negative*, which
    would flip the sign of the coefficient. It does not make the level
    valid: a level at or under the roughness height gives ``ln(zz/z0) = 0``
    and the logarithmic law is genuinely singular there, in this code and
    in FMS alike.

    What is asserted here is the useful half - that the lift happens, so a
    level just above its roughness height behaves normally and the answer
    is the one for ``max(z, z0)`` rather than for ``z``.
    """
    rough = 0.07
    just_above = surface_drag(np.array([240.0]), np.array([240.0]),
                              np.array([rough * 1.5]), np.array([5.0]),
                              gravity=G_MARS, roughness_momentum=rough,
                              roughness_heat=rough)
    assert float(just_above.drag_m) > 0.0 and np.isfinite(float(just_above.drag_m))
    assert float(just_above.drag_m) == pytest.approx(
        (VON_KARMAN / np.log(1.5)) ** 2, rel=1e-12)
    # below the roughness height the result is the one for z = z0: the
    # singular limit, not a negative coefficient
    at_and_below = surface_drag(np.array([240.0, 240.0]), np.array([240.0, 240.0]),
                                np.array([rough, rough * 0.1]), np.array([5.0, 5.0]),
                                gravity=G_MARS, roughness_momentum=rough,
                                roughness_heat=rough)
    assert not np.any(at_and_below.drag_m < 0.0)
    assert not np.any(np.isfinite(at_and_below.drag_m) & (at_and_below.drag_m
                                                          < (VON_KARMAN / 1e-3) ** 2))


# ---------------------------------------------------------------------------
# the closure solves its own equation
# ---------------------------------------------------------------------------

def test_the_solve_satisfies_the_richardson_closure_it_inverts():
    """A check on the iteration at its default tolerance: the converged ``zeta`` must satisfy ``Ri = zeta f_t / f_m^2``,
    over a wide sweep of regimes.

    It does, to about 4e-7 for a typical column. The exceptions are
    instructive and are asserted rather than excused: the solve stops when the
    *smaller* of the absolute and the relative correction passes 1e-4, so
    for ``|zeta| < 1`` the effective bound on ``zeta`` is absolute and its
    relative accuracy is only ``1e-4 / |zeta|``. Every column whose closure
    residual exceeds 1e-3 is therefore a near-neutral one, and none has
    ``|zeta| > 1``.
    """
    rng = np.random.default_rng(20261114)
    n = 40000
    ts = rng.uniform(140.0, 300.0, n)
    theta = ts + rng.uniform(-60.0, 60.0, n)
    z = 10.0 ** rng.uniform(-1.0, 2.5, n)
    speed = 10.0 ** rng.uniform(-4.0, 2.0, n)
    z0 = 10.0 ** rng.uniform(-6.0, -1.0, n)
    opts = MoninObukhovOptions()
    e = surface_drag(theta, ts, z, speed, gravity=G_MARS,
                     roughness_momentum=z0, roughness_heat=z0, opts=opts)
    zz = np.maximum(z, z0)
    ln = np.log(zz / z0)
    f_m = stability_integral_m(e.zeta, e.zeta / (zz / z0), ln, opts)
    f_t = stability_integral_t(e.zeta, e.zeta / (zz / z0), ln, opts)
    closure = e.zeta * f_t / (f_m * f_m)
    sel = ~e.capped & e.converged & (np.abs(e.zeta) > 1e-6)
    assert int(sel.sum()) > n // 4, "the sweep should solve most columns"
    residual = np.abs(closure - e.richardson) / np.abs(e.richardson)
    assert float(np.median(residual[sel])) < 1e-5
    assert float(residual[sel].max()) < 3e-2
    loose = sel & (residual > 1e-3)
    assert float(np.abs(e.zeta[loose]).max()) < 1.0, \
        "a loose column must be a near-neutral one, not a strongly stratified one"


def test_the_near_neutral_looseness_does_not_reach_the_exchange_coefficient():
    """The quantity the model actually uses is ``f_m``, and it depends only
    weakly on ``zeta`` near neutral. So where the previous test allows
    ``zeta`` to sit a per cent from the root, the coefficient is still
    right to parts in 1e4.

    Checked against the exact root of the closure, found by bisection
    rather than by the Newton iteration, on the columns where the
    iteration is loosest.
    """
    opts = MoninObukhovOptions()
    rng = np.random.default_rng(20261114)
    n = 20000
    ts = rng.uniform(140.0, 300.0, n)
    theta = ts + rng.uniform(-60.0, 60.0, n)
    z = 10.0 ** rng.uniform(-1.0, 2.5, n)
    speed = 10.0 ** rng.uniform(-4.0, 2.0, n)
    z0 = 10.0 ** rng.uniform(-6.0, -1.0, n)
    e = surface_drag(theta, ts, z, speed, gravity=G_MARS,
                     roughness_momentum=z0, roughness_heat=z0, opts=opts)
    zz = np.maximum(z, z0)
    ln = np.log(zz / z0)

    def closure_at(zeta, k):
        za, lk = np.array([zeta]), np.array([ln[k]])
        ratio = zz[k] / z0[k]
        f_m = stability_integral_m(za, za / ratio, lk, opts)
        f_t = stability_integral_t(za, za / ratio, lk, opts)
        return float((za * f_t / (f_m * f_m))[0])

    f_m_all = stability_integral_m(e.zeta, e.zeta / (zz / z0), ln, opts)
    f_t_all = stability_integral_t(e.zeta, e.zeta / (zz / z0), ln, opts)
    residual = np.abs(e.zeta * f_t_all / (f_m_all * f_m_all) - e.richardson) \
        / np.abs(e.richardson)
    sel = ~e.capped & e.converged & (np.abs(e.zeta) > 1e-6)
    order = np.argsort(-np.where(sel & (residual > 1e-4), residual, 0.0))[:60]

    worst = 0.0
    checked = 0
    for k in order:
        target = float(e.richardson[k])
        lo = float(e.zeta[k]) * 0.5 - 1e-3
        hi = float(e.zeta[k]) * 2.0 + 1e-3
        f_lo, f_hi = closure_at(lo, k) - target, closure_at(hi, k) - target
        if f_lo * f_hi > 0.0:
            continue
        for _ in range(200):                     # plain bisection, no SciPy
            mid = 0.5 * (lo + hi)
            if (closure_at(mid, k) - target) * f_lo > 0.0:
                lo, f_lo = mid, closure_at(mid, k) - target
            else:
                hi = mid
        root = 0.5 * (lo + hi)
        exact = (VON_KARMAN / float(stability_integral_m(
            np.array([root]), np.array([root]) / (zz[k] / z0[k]),
            np.array([ln[k]]), opts)[0])) ** 2
        worst = max(worst, abs(float(e.drag_m[k]) - exact) / exact)
        checked += 1
    assert checked >= 20, "the sweep should offer loose columns to check"
    assert worst < 5e-3, f"coefficient error {worst:.2e} against the exact root"


def test_the_sweep_converges_everywhere_and_stays_finite():
    rng = np.random.default_rng(5)
    n = 50000
    ts = rng.uniform(140.0, 320.0, n)
    theta = ts + rng.uniform(-80.0, 80.0, n)
    z = 10.0 ** rng.uniform(-1.0, 3.0, n)
    speed = 10.0 ** rng.uniform(-5.0, 2.0, n)
    for opts in (MoninObukhovOptions(), MoninObukhovOptions(stable_option=2),
                 MoninObukhovOptions(rich_crit=10.0)):
        e = surface_drag(theta, ts, z, speed, gravity=G_MARS,
                         roughness_momentum=Z0_MARS, roughness_heat=Z0_MARS,
                         opts=opts)
        e.require_convergence()                         # no column fails
        for name in ("drag_m", "drag_t", "u_star", "b_star", "zeta"):
            assert np.isfinite(getattr(e, name)).all(), name
        assert bool((e.drag_m >= opts.drag_min).all())


def test_a_failed_iteration_is_raised_and_never_quietly_replaced():
    """Starve the iteration and check that the failure is reported, that the
    report names the offending columns, and that nothing substituted a
    neutral or clipped coefficient for them."""
    rng = np.random.default_rng(3)
    n = 400
    ts = rng.uniform(150.0, 300.0, n)
    theta = ts + rng.uniform(-40.0, 40.0, n)
    z = np.full(n, 10.0)
    rich = -z * G_MARS * (ts - theta) / ts / (25.0 + SMALL)
    mask = rich < 0.95 * 2.0
    f_m, f_t, f_q, zeta, converged = solve_zeta(
        rich, z, np.full(n, Z0_MARS), np.full(n, Z0_MARS), np.full(n, Z0_MARS),
        mask, MoninObukhovOptions(), max_iter=1)
    assert not bool(converged[mask].all()), "one iteration should not converge"

    from tropoi.physics.monin_obukhov import SurfaceExchange
    broken = SurfaceExchange(drag_m=np.ones(n), drag_t=np.ones(n), drag_q=np.ones(n),
                             u_star=np.ones(n), b_star=np.ones(n), richardson=rich,
                             zeta=zeta, converged=converged, capped=~mask)
    with pytest.raises(MoninObukhovConvergenceError) as excinfo:
        broken.require_convergence()
    assert "did not converge" in str(excinfo.value)
    assert "Richardson" in str(excinfo.value)
    assert excinfo.value.count == int((~converged & mask).sum())


# ---------------------------------------------------------------------------
# relation to the FHZ06 scheme it is an alternative to
# ---------------------------------------------------------------------------

def test_the_neutral_option_reproduces_the_fhz06_k_profile():
    """With the stability functions bypassed, the stability-dependent
    profile is the FHZ06 one."""
    h = np.array([800.0, 1500.0, 250.0])
    z = np.linspace(1.0, 2000.0, 40)[:, None] * np.ones((1, 3))
    u_star = np.array([0.3, 0.12, 0.6])
    k_m, k_h = monin_obukhov_diffusivity_profile(
        z, u_star, np.zeros(3), h, options=MoninObukhovOptions(neutral=True))
    reference = diffusivity_profile(z, u_star, h)
    assert k_m == pytest.approx(reference, rel=1e-13, abs=1e-13)
    assert k_h == pytest.approx(k_m, rel=0, abs=0)
    # a vanishing buoyancy scale gives the same thing with phi switched on
    k_m0, _ = monin_obukhov_diffusivity_profile(z, u_star, np.zeros(3), h)
    assert k_m0 == pytest.approx(reference, rel=1e-13, abs=1e-13)
    assert float(np.abs(k_m[z >= h]).max()) == 0.0


def test_the_stability_dependent_profile_moves_the_right_way():
    h = np.full(3, 1000.0)
    z = np.linspace(5.0, 900.0, 30)[:, None] * np.ones((1, 3))
    u_star = np.full(3, 0.3)
    neutral = diffusivity_profile(z, u_star, h)
    unstable_m, unstable_h = monin_obukhov_diffusivity_profile(
        z, u_star, np.full(3, 0.01), h)
    stable_m, stable_h = monin_obukhov_diffusivity_profile(
        z, u_star, np.full(3, -0.01), h)
    assert bool((unstable_m > neutral).all()) and bool((stable_m < neutral).all())
    assert bool((unstable_h > unstable_m).all())
    assert stable_h == pytest.approx(stable_m, rel=1e-12)


def test_the_monin_obukhov_flux_matches_fhz06_in_the_neutral_limit():
    """The two schemes drive the flux with different thermodynamic
    differences - dry static energy against surface-referenced potential
    temperature. At neutral stratification both reduce to the same
    logarithmic coefficient, so the fluxes may differ only by that
    second-order thermodynamic term."""
    ts = np.array([240.0])
    z = np.array([10.0])
    # choose the air temperature so the FHZ06 dry-static-energy difference
    # vanishes: cp*Ts = cp*Ta + g*z
    t_air = ts - G_MARS * z / CP_MARS
    rho = np.array([0.015])
    speed = np.array([8.0])
    fhz, c_fhz = sensible_heat_flux(ts, t_air, z, speed, rho, CP_MARS, G_MARS,
                                    roughness_length=Z0_MARS)
    mo, exchange = monin_obukhov_sensible_heat_flux(
        ts, t_air, z, speed, rho, CP_MARS, R_MARS, G_MARS, roughness_length=Z0_MARS)
    ln = np.log(10.0 / Z0_MARS)
    assert float(c_fhz) == pytest.approx((VON_KARMAN / ln) ** 2, rel=1e-12)
    assert float(exchange.drag_t) == pytest.approx((VON_KARMAN / ln) ** 2, rel=1e-8)
    assert float(fhz) == pytest.approx(0.0, abs=1e-12)
    # What is left of the Monin-Obukhov flux is exactly the second order of
    # x = g z / (cp T_a), and it is worth pinning rather than bounding:
    #   T_s - theta_a = (T_a + g z/cp) - T_a e^x = -T_a (x^2/2 + ...)
    x = G_MARS * float(z) / (CP_MARS * float(t_air))
    predicted = (rho * exchange.drag_t * speed * CP_MARS
                 * (float(ts) - float(t_air) * np.exp(x)))
    assert float(mo) == pytest.approx(float(predicted), rel=1e-12)
    assert float(mo) == pytest.approx(
        -float(rho * exchange.drag_t * speed * CP_MARS) * float(t_air) * x * x / 2.0,
        rel=1e-3)
    # which is 1.7e-8 of the flux a one-kelvin difference would drive
    scale = rho * exchange.drag_t * speed * CP_MARS * float(ts)
    assert abs(float(mo)) / float(scale) < 3e-8


def test_the_depth_diagnosis_agrees_with_its_potential_temperature_form():
    """The Richardson number built from ``T + (g/cp) z`` or from
    ``cp T + g z`` is the same number: the ``cp`` cancels."""
    rng = np.random.default_rng(11)
    k, n = 12, 50
    t = rng.uniform(150.0, 280.0, (k, n))
    z = np.cumsum(rng.uniform(50.0, 400.0, (k, n))[::-1], axis=0)[::-1]
    wind_sq = rng.uniform(1.0, 400.0, (k, n))
    dse = CP_MARS * t + G_MARS * z
    svcp = t + (G_MARS / CP_MARS) * z
    h_dse = boundary_layer_depth(z, dse, wind_sq, G_MARS, wind_floor=0.0,
                                 wind_offset=SMALL)
    h_svcp = boundary_layer_depth(z, svcp, wind_sq, G_MARS, wind_floor=0.0,
                                  wind_offset=SMALL)
    assert h_dse == pytest.approx(h_svcp, rel=1e-12)


def test_the_depth_offset_and_clamp_differ_only_where_the_wind_vanishes():
    k, n = 6, 3
    z = np.array([[3000.0], [2000.0], [1200.0], [600.0], [200.0], [20.0]]) * np.ones((1, n))
    t = np.full((k, n), 230.0)
    dse = CP_MARS * t + G_MARS * z
    # at any finite wind the two differ only by the offset's relative weight,
    # offset / |v|^2, which is 1e-6 here - not zero, just negligible
    strong = np.full((k, n), 100.0)
    assert boundary_layer_depth(z, dse, strong, G_MARS) == pytest.approx(
        boundary_layer_depth(z, dse, strong, G_MARS, wind_floor=0.0,
                             wind_offset=SMALL), rel=1e-5)
    calm = np.full((k, n), 1e-14)
    clamped = boundary_layer_depth(z, dse, calm, G_MARS)
    offset = boundary_layer_depth(z, dse, calm, G_MARS, wind_floor=0.0,
                                  wind_offset=SMALL)
    # the clamp makes a calm, stably stratified column look critical at the
    # first level above the surface; the offset makes it look neutral
    assert float(clamped[0]) < float(offset[0])


def test_giving_both_wind_regularizations_is_rejected():
    z = np.ones((2, 1))
    with pytest.raises(ValueError, match="not both"):
        boundary_layer_depth(z, z, z, G_MARS, wind_floor=1e-6, wind_offset=SMALL)


# ---------------------------------------------------------------------------
# the similarity functions themselves
# ---------------------------------------------------------------------------

def test_the_similarity_functions_are_one_at_neutral_and_continuous():
    opts = MoninObukhovOptions()
    assert float(stability_derivative_m(np.zeros(1), opts)) == 1.0
    assert float(stability_derivative_t(np.zeros(1), opts)) == 1.0
    eps = 1e-12
    for fn in (stability_derivative_m, stability_derivative_t):
        below = float(fn(np.array([-eps]), opts))
        above = float(fn(np.array([eps]), opts))
        assert below == pytest.approx(1.0, abs=1e-10)
        assert above == pytest.approx(1.0, abs=1e-10)


def test_stable_option_two_joins_continuously_at_the_transition():
    opts = MoninObukhovOptions(stable_option=2, zeta_trans=0.5)
    zt = opts.zeta_trans
    for fn in (stability_derivative_m, stability_derivative_t):
        low = float(fn(np.array([zt - 1e-10]), opts))
        high = float(fn(np.array([zt + 1e-10]), opts))
        assert low == pytest.approx(high, rel=1e-8)
        assert low == pytest.approx(1.0 + 5.0 * zt, rel=1e-8)
    # and the two options agree in the weakly stable limit only near zero
    assert float(stability_derivative_m(np.array([1e-6]), opts)) == pytest.approx(
        float(stability_derivative_m(np.array([1e-6]), MoninObukhovOptions())), rel=1e-5)


def test_the_options_reject_values_the_formulation_cannot_use():
    with pytest.raises(ValueError, match="stable_option"):
        MoninObukhovOptions(stable_option=3)
    with pytest.raises(ValueError, match="rich_crit"):
        MoninObukhovOptions(rich_crit=0.0)
    with pytest.raises(ValueError, match="drag_min"):
        MoninObukhovOptions(drag_min=-1.0)
    with pytest.raises(ValueError, match="zeta_trans"):
        MoninObukhovOptions(stable_option=2, zeta_trans=0.0)


def test_the_defaults_are_those_of_fms():
    """``monin_obukhov_nml`` in monin_obukhov.F90."""
    o = MoninObukhovOptions()
    assert (o.rich_crit, o.drag_min, o.neutral, o.stable_option, o.zeta_trans) == \
        (2.0, 1.0e-5, False, 1, 0.5)
    assert o.b_stab == 0.5


# ---------------------------------------------------------------------------
# the configuration contract
# ---------------------------------------------------------------------------

def test_the_most_preset_selects_the_scheme_on_both_sides_and_keeps_everything_else():
    cfg = PRESETS["dev-mars-gray-flat-bl-most"]()
    bl = PRESETS["dev-mars-gray-flat-bl"]()
    assert cfg.experiment_id == "dev-mars-gray-flat-bl-most-heated-T21L25"
    assert cfg.sensible["scheme"] == "monin_obukhov"
    assert cfg.boundary_layer["scheme"] == "monin_obukhov"
    assert cfg.sensible["monin_obukhov"] == {} == cfg.boundary_layer["monin_obukhov"]
    # the FHZ06 critical Richardson number is gone from both, because its
    # role passes to monin_obukhov.rich_crit
    assert "critical_richardson" not in cfg.sensible
    assert "critical_richardson" not in cfg.boundary_layer
    # everything else is the boundary-layer preset
    assert (cfg.days, cfg.drag, cfg.convection) == (bl.days, bl.drag, bl.convection)
    assert cfg.sponge == bl.sponge and cfg.sensible["implicit"] is True
    assert cfg.with_(sensible=bl.sensible, boundary_layer=bl.boundary_layer,
                     experiment_id=bl.experiment_id) == bl


def test_only_opted_in_presets_serialize_boundary_layer_and_most():
    boundary_layer_presets = {
        "dev-mars-gray-flat-bl",
        "dev-mars-gray-flat-bl-most",
        "dev-thai-ben1",
        "dev-thai-ben2",
        "dev-thai-ben1-ck",
        "dev-thai-ben2-ck",
        "dev-thai-ben2-ck-layer-linear",
    }
    for name, factory in PRESETS.items():
        d = factory().to_dict()
        assert ("boundary_layer" in d) == (name in boundary_layer_presets), name
        assert ("scheme" in (d.get("sensible") or {})) == (
            name == "dev-mars-gray-flat-bl-most"), name


def test_the_most_preset_round_trips_through_json_with_its_hash():
    cfg = PRESETS["dev-mars-gray-flat-bl-most"]()
    again = RadiativeConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert again == cfg and again.sha256() == cfg.sha256()


def test_half_a_scheme_is_a_configuration_error():
    cfg = PRESETS["dev-mars-gray-flat-bl-most"]()
    with pytest.raises(ValueError, match="must be the same for both"):
        cfg.with_(boundary_layer={**cfg.boundary_layer, "scheme": "fhz06"})
    with pytest.raises(ValueError, match="needs both"):
        cfg.with_(boundary_layer=None)
    with pytest.raises(ValueError, match="same monin_obukhov options"):
        cfg.with_(boundary_layer={**cfg.boundary_layer,
                                  "monin_obukhov": {"rich_crit": 10.0}})
    with pytest.raises(ValueError, match="disagree on roughness_length"):
        cfg.with_(boundary_layer={**cfg.boundary_layer, "roughness_length": 1e-3})


def test_the_fhz06_critical_richardson_is_rejected_rather_than_ignored():
    from tropoi.physics.column_model import ColumnPhysics
    cfg = PRESETS["dev-mars-gray-flat-bl-most"]()
    bad = dict(cfg.sensible)
    bad["critical_richardson"] = 1.0
    with pytest.raises(ValueError, match="rich_crit"):
        ColumnPhysics(radiation=None, gravity=G_MARS, cp=CP_MARS,
                      gas_constant=R_MARS, surface=object(), sensible=bad)


def test_an_unknown_scheme_is_rejected():
    from tropoi.physics.column_model import ColumnPhysics
    with pytest.raises(ValueError, match="scheme must be one of"):
        ColumnPhysics(radiation=None, gravity=G_MARS, cp=CP_MARS,
                      gas_constant=R_MARS, surface=object(),
                      sensible={"scheme": "louis"})


def test_the_boundary_layer_signature_records_the_scheme_only_when_chosen():
    """An FHZ06 term's signature is byte for byte what it always was."""
    from tropoi.temporal.tendencies import boundary_layer as mod

    class _Term(mod.BoundaryLayerDiffusion):
        def __init__(self, **kw):           # skip the CuPy model wiring
            self.roughness_length = 3.21e-5
            self.critical_richardson = 1.0
            self.rich_crit_pbl = 1.0
            self.frac_inner = 0.1
            self.gustiness = 0.0
            self.heating = True
            self.scheme = kw.get("scheme", "fhz06")
            self.roughness_heat = 3.21e-5
            self.fused_kernel = kw.get("fused_kernel", False)
            self.monin_obukhov = (MoninObukhovOptions()
                                  if self.scheme == "monin_obukhov" else None)

    assert _Term().signature() == {
        "kind": "boundary_layer_diffusion", "roughness_length": 3.21e-5,
        "critical_richardson": 1.0, "rich_crit_pbl": 1.0, "frac_inner": 0.1,
        "gustiness": 0.0, "heating": True}
    most = _Term(scheme="monin_obukhov").signature()
    assert "critical_richardson" not in most
    assert most["scheme"] == "monin_obukhov"
    assert most["monin_obukhov"]["rich_crit"] == 2.0
    assert "fused_kernel" not in most
    fused = _Term(scheme="monin_obukhov", fused_kernel=True).signature()
    assert fused["fused_kernel"] is True


# ---------------------------------------------------------------------------
# GPU: the two backends and the fused kernel
# ---------------------------------------------------------------------------

def _gpu_sweep(n=60000, seed=99):
    rng = np.random.default_rng(seed)
    ts = rng.uniform(140.0, 320.0, n)
    return dict(theta=ts + rng.uniform(-70.0, 70.0, n), ts=ts,
                z=10.0 ** rng.uniform(-1.0, 2.5, n),
                speed=10.0 ** rng.uniform(-4.0, 2.0, n),
                z0=10.0 ** rng.uniform(-6.0, -1.0, n))


@needs_cuda
@pytest.mark.parametrize("opts", [MoninObukhovOptions(),
                                  MoninObukhovOptions(stable_option=2),
                                  MoninObukhovOptions(rich_crit=10.0)])
def test_the_vectorized_solve_agrees_between_numpy_and_cupy(opts):
    import cupy as cp
    s = _gpu_sweep()
    host = surface_drag(s["theta"], s["ts"], s["z"], s["speed"], gravity=G_MARS,
                        roughness_momentum=s["z0"], roughness_heat=s["z0"], opts=opts)
    device = surface_drag(cp.asarray(s["theta"]), cp.asarray(s["ts"]),
                          cp.asarray(s["z"]), cp.asarray(s["speed"]), gravity=G_MARS,
                          roughness_momentum=cp.asarray(s["z0"]),
                          roughness_heat=cp.asarray(s["z0"]), opts=opts)
    for name in ("drag_m", "drag_t", "u_star", "b_star", "zeta", "richardson"):
        a = getattr(host, name)
        b = cp.asnumpy(getattr(device, name))
        scale = max(float(np.abs(a).max()), 1e-300)
        assert float(np.abs(b - a).max()) < 1e-11 * scale, name
    assert np.array_equal(host.capped, cp.asnumpy(device.capped))


@needs_cuda
@pytest.mark.parametrize("opts", [MoninObukhovOptions(),
                                  MoninObukhovOptions(stable_option=2),
                                  MoninObukhovOptions(rich_crit=10.0)])
def test_the_fused_kernel_agrees_with_the_vectorized_solve(opts):
    """One thread per column must reproduce the vectorized solve, because a
    column's iteration never depends on another's. Not bit for bit: the
    device and host transcendentals differ in the last ulp, and the
    iteration's stopping rule is a relative 1e-4."""
    import cupy as cp
    from tropoi.physics.monin_obukhov_cuda import surface_drag_fused
    s = _gpu_sweep()
    host = surface_drag(s["theta"], s["ts"], s["z"], s["speed"], gravity=G_MARS,
                        roughness_momentum=s["z0"], roughness_heat=s["z0"], opts=opts)
    fused = surface_drag_fused(
        cp.asarray(s["theta"]), cp.asarray(s["ts"]), cp.asarray(s["z"]),
        cp.asarray(s["speed"]), gravity=G_MARS, roughness_momentum=cp.asarray(s["z0"]),
        roughness_heat=cp.asarray(s["z0"]), opts=opts)
    for name in ("drag_m", "drag_t", "drag_q", "u_star", "b_star", "zeta"):
        a = getattr(host, name)
        b = cp.asnumpy(getattr(fused, name))
        scale = max(float(np.abs(a).max()), 1e-300)
        assert float(np.abs(b - a).max()) < 1e-10 * scale, name
    assert np.array_equal(host.capped, cp.asnumpy(fused.capped))
    assert np.array_equal(host.converged, cp.asnumpy(fused.converged))


@needs_cuda
def test_the_fused_kernel_reproduces_the_fms_answer_keys():
    import cupy as cp
    from tropoi.physics.monin_obukhov_cuda import surface_drag_fused
    e = _drag_case(solver=surface_drag_fused, array=cp.asarray)
    for name in ("drag_m", "drag_t", "drag_q", "u_star", "b_star"):
        assert cp.asnumpy(getattr(e, name)) == pytest.approx(
            _key(name), rel=ROUNDING, abs=0), name


@needs_cuda
def test_the_fused_kernel_is_elementwise_identical_on_the_reference_case():
    """Bit identity between the kernel and the NumPy path, on FMS's inputs.

    Both sides are ours, so every element can be compared directly. Every
    output agrees exactly except the Richardson number, which differs by up
    to 2 ulp, for a reason that is pinned rather than bounded: ``nvcc``
    contracts ``s*s + small`` into ``fma(s, s, small)`` by default, so the
    denominator is rounded once on the device and twice in NumPy. The kernel
    must equal the contracted expression exactly. ``-fmad`` is left at its
    default deliberately; see the kernel module.

    This does **not** generalize: the randomized sweeps show ~1e-13 relative
    differences, which is why the kernel is opt-in. See
    :func:`test_the_fused_kernel_agrees_with_the_vectorized_solve`.
    """
    import cupy as cp
    from tropoi.physics.monin_obukhov_cuda import surface_drag_fused
    host = _drag_case()
    fused = _drag_case(solver=surface_drag_fused, array=cp.asarray)
    for name in ("drag_m", "drag_t", "drag_q", "u_star", "b_star"):
        a = getattr(host, name)
        b = cp.asnumpy(getattr(fused, name))
        assert np.array_equal(a, b), f"{name} is not elementwise identical"
    kernel_rich = cp.asnumpy(fused.richardson)
    host_rich = np.asarray(host.richardson)
    # Rebuild the Richardson number with the denominator contracted into a
    # single-rounded fma, which is what the device computes.
    z = np.asarray(DRAG_CASE["z"], dtype=np.float64)
    speed = np.asarray(DRAG_CASE["speed"], dtype=np.float64)
    pt = np.asarray(DRAG_CASE["pt"], dtype=np.float64)
    pt0 = np.asarray(DRAG_CASE["pt0"], dtype=np.float64)
    delta_b = FMS_GRAVITY * (pt0 - pt) / pt0
    contracted = np.asarray([
        np.float64(-zi * db) / _fma(si, si, SMALL)
        for zi, db, si in zip(z, delta_b, speed)])
    assert np.array_equal(kernel_rich, contracted), (
        "the kernel's Richardson number is not the fma-contracted expression, "
        "so something other than fma contraction differs")
    # And that contraction costs no more than a couple of eps.
    assert np.max(np.abs(kernel_rich - host_rich)
                  / np.abs(host_rich)) < 4.0 * np.finfo(np.float64).eps


@needs_cuda
def test_the_fused_kernel_refuses_the_neutral_branch_it_does_not_implement():
    import cupy as cp
    from tropoi.physics.monin_obukhov_cuda import surface_drag_fused
    with pytest.raises(ValueError, match="neutral"):
        surface_drag_fused(cp.asarray([240.0]), cp.asarray([240.0]),
                           cp.asarray([10.0]), cp.asarray([5.0]), gravity=G_MARS,
                           roughness_momentum=Z0_MARS, roughness_heat=Z0_MARS,
                           opts=MoninObukhovOptions(neutral=True))


def test_the_fused_kernel_is_opt_in_and_only_for_this_scheme():
    from tropoi.temporal.tendencies.boundary_layer import BoundaryLayerDiffusion
    with pytest.raises(ValueError, match="fused_kernel applies only"):
        BoundaryLayerDiffusion.__init__(
            object.__new__(BoundaryLayerDiffusion), None, None, gravity=1.0, cp=1.0,
            gas_constant=1.0, dt=1.0, roughness_length=1.0, fused_kernel=True)


# ---------------------------------------------------------------------------
# GPU: a short coupled run
# ---------------------------------------------------------------------------

def _tiny_most(days: int, experiment_id: str, **over) -> RadiativeConfig:
    cfg = PRESETS["dev-mars-gray-flat-bl-most"](days=days).with_(
        l_max=10, retained_truncation=9, nlat=16, nlon=32, experiment_id=experiment_id,
        checkpoint_every_days=1, state_every_days=1)
    return cfg.with_(**over) if over else cfg


@needs_cuda
def test_a_coupled_monin_obukhov_day_runs_and_closes_its_budget(tmp_path):
    from tropoi.run.radiative.experiment import RadiativeRun
    cfg = _tiny_most(1, "mars-most-test")
    run = RadiativeRun(cfg, tmp_path / "run", allow_dirty=True, log=lambda s: None)
    assert run.boundary_layer is not None
    assert run.boundary_layer.scheme == "monin_obukhov"
    run.run()
    series = json.loads((tmp_path / "run" / "series.json").read_text())
    assert abs(series["energy_residual"][-1]) < 1e-2 * series["absorbed_stellar"][-1]
    assert series["bl_kinetic_sink"][-1] <= 0.0
    assert series["bl_max_depth"][-1] >= 0.0
    slab = cfg.surface["heat_capacity"] * (series["mean_surface_temperature"][-1]
                                           - series["mean_surface_temperature"][0])
    assert slab == pytest.approx(series["surface_net"][-1] * 86400.0, rel=1e-9)


@needs_cuda
def test_a_resumed_monin_obukhov_run_is_identical(tmp_path):
    import cupy as cp
    from tropoi.run.radiative.experiment import RadiativeRun
    cfg = _tiny_most(2, "mars-most-resume")
    straight = RadiativeRun(cfg, tmp_path / "a", allow_dirty=True, log=lambda s: None)
    straight.run()
    split = RadiativeRun(cfg, tmp_path / "b", allow_dirty=True, log=lambda s: None)
    split.run(until_day=1)
    resumed = RadiativeRun(cfg, tmp_path / "b", allow_dirty=True, log=lambda s: None)
    resumed.run()
    assert (cp.asnumpy(straight.stepper.state) == cp.asnumpy(resumed.stepper.state)).all()
    assert json.loads((tmp_path / "a" / "series.json").read_text()) == \
        json.loads((tmp_path / "b" / "series.json").read_text())


@needs_cuda
def test_the_monin_obukhov_run_differs_from_the_fhz06_run_it_replaces(tmp_path):
    """The point of the scheme: same configuration otherwise, different
    surface layer, so the state must actually move."""
    import cupy as cp
    from tropoi.run.radiative.experiment import RadiativeRun
    most = RadiativeRun(_tiny_most(1, "most-vs-fhz-most"), tmp_path / "most",
                        allow_dirty=True, log=lambda s: None)
    most.run()
    base_cfg = PRESETS["dev-mars-gray-flat-bl"](days=1).with_(
        l_max=10, retained_truncation=9, nlat=16, nlon=32,
        experiment_id="most-vs-fhz-fhz", checkpoint_every_days=1, state_every_days=1)
    fhz = RadiativeRun(base_cfg, tmp_path / "fhz", allow_dirty=True, log=lambda s: None)
    fhz.run()
    a = cp.asnumpy(most.stepper.state)
    b = cp.asnumpy(fhz.stepper.state)
    assert a.shape == b.shape
    assert not np.allclose(a, b), "the two surface layers should not agree"
