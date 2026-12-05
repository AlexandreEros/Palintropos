"""The canonical implicit column diffusion (pt/physics/column_diffusion.h).

CPU: the CPU library against independent solutions of the same system
(dense LU in double, an extended-precision Thomas sweep), with tolerances
derived from the system's conditioning, plus conservation, shared
right-hand sides and the refusal of malformed input. GPU: the CUDA build
against the CPU build. Both perform the same correctly rounded IEEE
operations in the same order with no FMA, so they agree bitwise.
"""
from __future__ import annotations

import numpy as np
import pytest

from tropoi.physics import column_diffusion
from tropoi.physics.boundary_layer import implicit_column_diffusion
from tropoi.physics.native.library import DIFFUSION

EPS = np.finfo(np.float64).eps


def _has_cuda() -> bool:
    try:
        import cupy
        return bool(cupy.is_available())
    except Exception:
        return False


needs_cuda = pytest.mark.skipif(not _has_cuda(), reason="needs CuPy and a CUDA GPU")


def _system(rng, K, n, *, stiffness=1.0, bottom=True):
    q = rng.normal(0.0, 20.0, (K, n)) + 250.0
    mass = rng.uniform(0.05, 5.0, (K, n))
    cond = rng.uniform(0.0, stiffness, (K - 1, n))
    g_b = rng.uniform(0.0, 0.01, n) if bottom else None
    return q, mass, cond, g_b


def _dense(mass, cond, w, g_b, j):
    K = mass.shape[0]
    A = np.zeros((K, K))
    for k in range(K):
        A[k, k] = mass[k, j]
        if k > 0:
            A[k, k] += w * cond[k - 1, j]
            A[k, k - 1] = -w * cond[k - 1, j]
        if k < K - 1:
            A[k, k] += w * cond[k, j]
            A[k, k + 1] = -w * cond[k, j]
    if g_b is not None:
        A[K - 1, K - 1] += w * g_b[j]
    return A


def _extended(q, mass, cond, w, g_b, j):
    """The same system in longdouble (assembled from the float64 inputs)."""
    L = np.longdouble
    A = _dense(mass.astype(L), cond.astype(L), L(w), None if g_b is None else g_b.astype(L), j)
    K = A.shape[0]
    rhs = mass[:, j].astype(L) * q[:, j].astype(L)
    c = np.zeros(K, dtype=L)
    d = np.zeros(K, dtype=L)
    c[0] = A[0, 1] / A[0, 0] if K > 1 else 0
    d[0] = rhs[0] / A[0, 0]
    for k in range(1, K):
        den = A[k, k] - A[k, k - 1] * c[k - 1]
        c[k] = A[k, k + 1] / den if k < K - 1 else 0
        d[k] = (rhs[k] - A[k, k - 1] * d[k - 1]) / den
    x = np.zeros(K, dtype=L)
    x[-1] = d[-1]
    for k in range(K - 2, -1, -1):
        x[k] = d[k] - c[k] * x[k + 1]
    return x


@pytest.mark.parametrize("stiffness", [1e-2, 1.0, 1e3])
def test_the_solve_is_accurate_to_its_conditioning(stiffness):
    """Thomas elimination without pivoting is backward stable on a strictly
    diagonally dominant matrix (Higham, *Accuracy and Stability of
    Numerical Algorithms*, 2nd ed., §9.6): the backward error is a small
    multiple of the unit round-off per row. The forward error is therefore
    bounded by cond(A) times that. The tolerance is ``8 K eps cond_inf(A)
    max|x|`` per column, against an extended-precision solution of the same
    float64-assembled system; the stiff case (w g / m up to ~1e7) is the
    one where this bound is far from round-off."""
    rng = np.random.default_rng(3)
    K, n, w = 40, 16, 1200.0
    q, mass, cond, g_b = _system(rng, K, n, stiffness=stiffness)
    out = implicit_column_diffusion(q, mass, cond, w, bottom_conductance=g_b)
    for j in range(n):
        A = _dense(mass, cond, w, g_b, j)
        ref = _extended(q, mass, cond, w, g_b, j)
        kappa = np.linalg.cond(A, np.inf)
        err = float(np.max(np.abs(out[:, j].astype(np.longdouble) - ref)))
        assert err <= 8 * K * EPS * kappa * float(np.max(np.abs(ref))), (j, err, kappa)


def test_the_column_integral_is_conserved_with_zero_flux_boundaries():
    """With no bottom conductance every column of A sums to m, so
    m.x - m.q = 1.(A x - m q) is the sum of the solve's residual. Backward
    stability bounds that residual by a small multiple of eps |A| |x|
    (Higham §9.6), so the conservation error is bounded by
    ``8 eps 1.|A||x|`` plus the rounding of the two K-term sums,
    ``2 K eps sum(m |q|)``. Note that 1.|A| = m + 2 w (g_above + g_below):
    the stiffer the column, the looser the bound, which is the honest
    statement for any direct elimination."""
    rng = np.random.default_rng(5)
    K, n, w = 40, 64, 3600.0
    q, mass, cond, _ = _system(rng, K, n, stiffness=10.0, bottom=False)
    out = implicit_column_diffusion(q, mass, cond, w)
    before = (mass * q).sum(axis=0)
    after = (mass * out).sum(axis=0)
    g = np.zeros((K + 1, n))
    g[1:K] = cond
    abs_colsum = mass + 2.0 * w * (g[:K] + g[1:])               # 1.|A|, column by column
    bound = 8 * EPS * (abs_colsum * np.abs(out)).sum(axis=0) \
        + 2 * K * EPS * (mass * np.abs(q)).sum(axis=0)
    assert np.all(np.abs(after - before) <= bound)
    # a maximum principle: an M-matrix with zero-flux boundaries creates no
    # new extrema; allow the forward-error bound of the accuracy test
    for j in range(n):
        kappa = np.linalg.cond(_dense(mass, cond, w, None, j), np.inf)
        tol = 8 * K * EPS * kappa * np.abs(q[:, j]).max()
        assert out[:, j].max() <= q[:, j].max() + tol
        assert out[:, j].min() >= q[:, j].min() - tol


def test_shared_right_hand_sides_equal_separate_solves_bitwise():
    """R right-hand sides share one assembled matrix; each is eliminated
    with the same operations as a single solve, so the results are equal
    bit for bit."""
    rng = np.random.default_rng(9)
    K, n = 30, 33
    q, mass, cond, g_b = _system(rng, K, n)
    v = rng.normal(0.0, 10.0, (K, n))
    both = implicit_column_diffusion(np.stack((q, v)), mass, cond, 900.0, bottom_conductance=g_b)
    assert both.shape == (2, K, n)
    assert np.array_equal(both[0], implicit_column_diffusion(q, mass, cond, 900.0,
                                                             bottom_conductance=g_b))
    assert np.array_equal(both[1], implicit_column_diffusion(v, mass, cond, 900.0,
                                                             bottom_conductance=g_b))


def test_columns_may_have_any_trailing_shape():
    rng = np.random.default_rng(13)
    K = 6
    q, mass, cond, g_b = _system(rng, K, 12)
    flat = implicit_column_diffusion(q, mass, cond, 600.0, bottom_conductance=g_b)
    shaped = implicit_column_diffusion(q.reshape(K, 3, 4), mass.reshape(K, 3, 4),
                                       cond.reshape(K - 1, 3, 4), 600.0,
                                       bottom_conductance=g_b.reshape(3, 4))
    assert np.array_equal(shaped.reshape(K, 12), flat)


def test_a_single_level_relaxes_only_through_the_bottom():
    q, mass = np.array([[10.0, 20.0]]), np.array([[2.0, 4.0]])
    out = implicit_column_diffusion(q, mass, np.zeros((0, 2)), 100.0,
                                    bottom_conductance=np.array([0.01, 0.0]))
    assert out[0, 0] == pytest.approx(10.0 * 2.0 / (2.0 + 1.0))
    assert out[0, 1] == 20.0


def test_no_columns_give_an_empty_result():
    out = implicit_column_diffusion(np.zeros((5, 0)), np.ones((5, 0)), np.zeros((4, 0)), 60.0,
                                    bottom_conductance=np.zeros(0))
    assert out.shape == (5, 0)


@needs_cuda
def test_no_columns_give_an_empty_result_on_the_gpu():
    import cupy as cp
    out = implicit_column_diffusion(cp.zeros((2, 5, 0)), cp.ones((5, 0)), cp.zeros((4, 0)), 60.0)
    assert out.shape == (2, 5, 0)


def test_malformed_input_is_refused():
    rng = np.random.default_rng(1)
    q, mass, cond, g_b = _system(rng, 5, 4)
    with pytest.raises(ValueError, match="conductance"):
        implicit_column_diffusion(q, mass, cond[:-1], 60.0)
    with pytest.raises(ValueError, match="bottom_conductance"):
        implicit_column_diffusion(q, mass, cond, 60.0, bottom_conductance=g_b[:-1])
    with pytest.raises(ValueError, match="does not match"):
        implicit_column_diffusion(q[:, :-1], mass, cond, 60.0)
    cap = column_diffusion.host_library().level_capacity
    K = cap + 1
    with pytest.raises(ValueError, match="levels"):
        implicit_column_diffusion(np.ones((K, 1)), np.ones((K, 1)), np.ones((K - 1, 1)), 1.0)


def test_the_library_is_verified_on_load_and_has_its_own_identity():
    from tropoi.physics.native.library import LIBRARY as RADIATION
    lib = column_diffusion.host_library()
    assert lib.digest == DIFFUSION.digest()
    assert "-ffp-contract=off" in lib.flags
    closure = {p.name for p in DIFFUSION.sources(DIFFUSION.host)}
    assert {"thomas.h", "column_diffusion.h", "portable.h"} <= closure
    assert DIFFUSION.digest() != RADIATION.digest()
    assert "column_diffusion.h" not in {p.name for p in RADIATION.sources(RADIATION.host)}


@needs_cuda
@pytest.mark.parametrize("K", [1, 25, 40, 70])
def test_the_cuda_build_is_the_cpu_build_bitwise(K):
    import cupy as cp
    rng = np.random.default_rng(K)
    n = 1000
    q, mass, cond, g_b = _system(rng, K, n, stiffness=5.0)
    v = rng.normal(0.0, 30.0, (K, n))
    stacked = np.stack((q, v))
    host = implicit_column_diffusion(stacked, mass, cond, 1200.0, bottom_conductance=g_b)
    dev = implicit_column_diffusion(cp.asarray(stacked), cp.asarray(mass), cp.asarray(cond),
                                    1200.0, bottom_conductance=cp.asarray(g_b))
    assert np.array_equal(cp.asnumpy(dev).view(np.int64), host.view(np.int64))
    no_bottom = implicit_column_diffusion(cp.asarray(q), cp.asarray(mass), cp.asarray(cond), 1200.0)
    assert np.array_equal(cp.asnumpy(no_bottom), implicit_column_diffusion(q, mass, cond, 1200.0))
