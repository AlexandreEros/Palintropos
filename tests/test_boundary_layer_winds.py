"""The boundary layer's level-batched wind synthesis against its per-level
reference (CUDA-gated).

``BoundaryLayerDiffusion._winds`` synthesizes the 4K wind derivatives of
all levels together; ``_winds_reference`` is the per-level evaluation it
replaces. The inverse Laplacian and the derivative operators act
elementwise on the coefficients, so both paths synthesize bitwise the same
coefficients a, and the final combination u = (psi_snt / R + chi_lam) /
cos(lat), v = (psi_lam - chi_snt / R) / cos(lat) is the same sequence of
elementwise operations. What may differ is the evaluation order of the
synthesis f_i = sum_j w_j Re(Y_ij a_j) (w_j = 2 for m > 0, 1 for m = 0):

* dense evaluator: per level, two matrix-vector products; batched, one
  GEMM over the stacked levels, whose summation order cuBLAS chooses;
* separable evaluator (production): the Legendre kernel gives each output
  its own fixed-order sum over l whatever K is, so the batched Legendre
  stage is the per-level arithmetic; cuFFT may plan a batched irfft
  differently from a single one.

Neither is guaranteed to be bitwise, so the comparison is a forward-error
bound, not identity. With u = 2^-53 and gamma_n = n u / (1 - n u), any
evaluation of a real dot product of n terms in any order satisfies
|fl(x.y) - x.y| <= gamma_n |x|.|y| (Higham, Accuracy and Stability of
Numerical Algorithms, 2nd ed., eq. 3.5; it holds for any summation tree
and with fused multiply-adds). Re(Y_ij a_j) contributes two real products,
and |Re Y||Re a| + |Im Y||Im a| <= |Y||a|, so with nb = (l_max+1)(l_max+2)/2
basis functions and A_i = sum_j w_j |Y_ij| |a_j|, the dense evaluator's
2 Re(Y a) - Re(Y a_m0) satisfies

    |f^ - f| <= gamma_{2nb+2} (2 sum_j |Y_ij||a_j| + sum_{m=0} |Y_ij||a_j|)
             <= 3 gamma_{2nb+2} A_i,

and two evaluations differ by at most E_i = 6 gamma_{2nb+2} A_i. The
separable path's longest chain of roundings is n = l_max+1 in the
Legendre sum plus O(log nlon) butterfly stages, with unit-modulus
exponentials so that its componentwise error is a multiple of the same
A_i; that chain is more than an order of magnitude shorter than 2nb+2,
so E_i bounds it as well. The elementwise combination adds, for each
evaluation, at most gamma_3 (|psi_snt|/R + |chi_lam|)/cos(lat) (three
roundings), so

    |u_b - u_r| <= (E[psi_snt]/R + E[chi_lam]) / cos(lat)
                   + 2 gamma_3 (A[psi_snt]/R + A[chi_lam]) (1 + 3 gamma_{2nb+2}) / cos(lat),

and likewise for v. A_i itself is evaluated in floating point (a sum of
non-negative terms, relative error <= gamma_{nb+1}), which the bound
absorbs by a factor (1 + gamma_{nb+1}).

The fields are the production T21 grid of ``dev-mars-gray-flat-bl`` with
vorticity and divergence drawn at every retained (l, m) on a red spectrum
of realistic magnitude.
"""
from __future__ import annotations

import numpy as np
import pytest


def _has_cuda() -> bool:
    try:
        import cupy
        return bool(cupy.is_available())
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_cuda(), reason="needs CuPy and a CUDA GPU")

UNIT = 2.0 ** -53


def _gamma(n: int) -> float:
    return n * UNIT / (1.0 - n * UNIT)


def _abs_synthesis(sh, a):
    """A_i = sum_j w_j |Y_ij| |a_j| on the evaluator's points, (K, n_points)."""
    import cupy as cp
    n = sh.l_max + 1
    w = cp.where(cp.arange(n) == 0, 1.0, 2.0)
    if hasattr(sh, "Y_matrix"):                                  # dense
        flat = cp.abs(a[:, sh.l_indices, sh.m_indices]) * w[cp.asarray(sh.m_indices)]
        return flat @ cp.abs(sh.Y_matrix).T
    # separable: |Y_lm(lat_j, lon)| = |N_lm P_l^m(x_j)| for every longitude;
    # _P_syn tabulates N_lm P_l^m(x_j) times nlon (zero where m > l)
    p = cp.abs(sh._P_syn) / sh.nlon
    rows = cp.einsum("jlm,klm->kj", p, cp.abs(a) * w)
    return cp.repeat(rows[:, :, None], sh.nlon, axis=2).reshape(a.shape[0], -1)


def _state(run, seed):
    """The run's state with vorticity and divergence on a red spectrum:
    |a_lm| ~ 1e-5 s^-1 * (l / 5)^-1, every retained l >= 1, m <= l."""
    import cupy as cp
    m = run.model
    K = m.nlev
    y = cp.asnumpy(run.stepper.state).copy()
    n = y.shape[-1]
    cut = m._trunc_cut
    rng = np.random.default_rng(seed)
    l = np.arange(n)[:, None]
    mm = np.arange(n)[None, :]
    keep = (mm <= l) & (l >= 1) & (l <= cut)
    scale = np.where(keep, 1e-5 / np.maximum(l / 5.0, 1.0), 0.0)
    for rows in (slice(0, K), slice(K, 2 * K)):
        c = rng.standard_normal((K, n, n)) + 1j * rng.standard_normal((K, n, n))
        c[:, :, 0] = c[:, :, 0].real
        y[rows] = c * scale
    return cp.asarray(y)


@pytest.mark.parametrize("evaluator", ["separable", "dense"])
def test_batched_winds_are_the_per_level_winds_within_the_synthesis_bound(
        tmp_path, monkeypatch, evaluator):
    import warnings
    import cupy as cp
    from tropoi.run.radiative.config import PRESETS
    from tropoi.run.radiative.experiment import RadiativeRun
    monkeypatch.setenv("TROPOI_SH_BACKEND", evaluator)
    cfg = PRESETS["dev-mars-gray-flat-bl"](days=1).with_(experiment_id=f"bl-winds-{evaluator}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)      # dense on Gauss lat-lon
        run = RadiativeRun(cfg, tmp_path / "run", allow_dirty=True, log=lambda s: None)
    bl = run.boundary_layer
    m = run.model
    sh = m._ps.sh
    assert hasattr(sh, "Y_matrix") == (evaluator == "dense")
    K = m.nlev
    coslat = m._ps.coslat.reshape(1, -1)
    n = sh.l_max + 1
    nb = n * (n + 1) // 2
    g_syn, g3 = _gamma(2 * nb + 2), _gamma(3)
    absorb = 1.0 + _gamma(nb + 1)

    for seed in (0, 1):
        coeffs = _state(run, seed)
        u_b, v_b = bl._winds(coeffs)
        u_r, v_r = bl._winds_reference(coeffs)
        assert u_b.shape == u_r.shape == (K, coslat.size)

        psi_lam, psi_snt = m._stack_derivs(m._inv_laplacian(coeffs[0:K]))
        chi_lam, chi_snt = m._stack_derivs(m._inv_laplacian(coeffs[K:2 * K]))
        A = {name: _abs_synthesis(sh, c) * absorb for name, c in
             (("psi_lam", psi_lam), ("psi_snt", psi_snt),
              ("chi_lam", chi_lam), ("chi_snt", chi_snt))}
        E = {name: 6.0 * g_syn * a for name, a in A.items()}
        grow = 1.0 + 3.0 * g_syn
        bound_u = ((E["psi_snt"] / m.R + E["chi_lam"])
                   + 2.0 * g3 * grow * (A["psi_snt"] / m.R + A["chi_lam"])) / coslat
        bound_v = ((E["psi_lam"] + E["chi_snt"] / m.R)
                   + 2.0 * g3 * grow * (A["psi_lam"] + A["chi_snt"] / m.R)) / coslat

        du = cp.abs(u_b - u_r)
        dv = cp.abs(v_b - v_r)
        assert bool((du <= bound_u).all()), float((du / bound_u).max())
        assert bool((dv <= bound_v).all()), float((dv / bound_v).max())
