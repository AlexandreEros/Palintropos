"""Batched spectral derivatives over levels are bitwise the per-level ones.

``PrimitiveEquationsModel._stack_derivs`` applies ``d_lambda_coeffs`` and
``sin_theta_d_theta_coeffs`` to a (K, l, m) stack in one broadcast call each,
where it used to call them level by level and stack the results. These tests
compare the bytes of the two (not ``array_equal``, which would hide signed
zeros), at the level counts and stack depths of the production cases: 20, 25
and 40 levels, and the 2K stacks the drag sinks pass.

The reference is the per-level loop written out here with the pre-batching
statement of each operator, so it does not depend on the code under test.
"""
from __future__ import annotations

import pytest


def _has_cuda():
    try:
        import cupy as cp
        return cp.is_available()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_cuda(),
                                reason="CUDA/CuPy not available")


def _model(l_max, nlat, nlon, nlev):
    from tropoi.spatial.planet import Planet
    from tropoi.spatial.environment import PlanetaryParameters
    from tropoi.spatial.sigma_coordinate import SigmaGrid
    from tropoi.temporal.tendencies.primitive_equations import PrimitiveEquationsModel
    planet = Planet.generate(
        params=PlanetaryParameters.from_earth_like(day_hours=24.0),
        grid_type="latlon", nlat=nlat, nlon=nlon, l_max=l_max,
        grid_resolution=3)
    return PrimitiveEquationsModel(planet, SigmaGrid.uniform(nlev))


@pytest.fixture(scope="module", params=[(22, 32, 64), (43, 64, 128)],
                ids=["T21", "T42"])
def resolution(request):
    return request.param


def _stack(shape, seed):
    """Random complex coefficients with signed zeros and exact zeros mixed in."""
    import cupy as cp
    rng = cp.random.default_rng(seed)
    re = rng.standard_normal(shape) * 10.0 ** rng.integers(-8, 9, shape)
    im = rng.standard_normal(shape) * 10.0 ** rng.integers(-8, 9, shape)
    re[..., 0, :] = -0.0
    im[..., :, 0] = -0.0
    re[..., ::7, ::5] = 0.0
    return (re + 1j * im).astype(cp.complex128)


def _reference(so, coeffs):
    """The per-level statement of both operators, as before batching."""
    import cupy as cp
    lam, snt = [], []
    for c in coeffs:
        im = so._im_m_over_R
        im[0, 0] = 0.0
        lam.append(so._im_m_over_R * c)
        g = cp.zeros_like(c, dtype=cp.complex128)
        g[1:, :] += so._C_plus[:-1, :] * c[:-1, :]
        g[:-1, :] += so._C_minus[1:, :] * c[1:, :]
        snt.append(g)
    return cp.stack(lam), cp.stack(snt)


def _same_bytes(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert a.get().tobytes() == b.get().tobytes()


@pytest.mark.parametrize("nlev,depth", [(20, 20), (25, 25), (40, 40),
                                        (20, 40), (25, 50), (40, 80), (20, 1)])
def test_stack_derivs_bitwise_per_level(resolution, nlev, depth):
    l_max, nlat, nlon = resolution
    model = _model(l_max, nlat, nlon, nlev)
    n_l, n_m = model.so._C_plus.shape
    coeffs = _stack((depth, n_l, n_m), seed=1000 * nlev + depth)
    ref_lam, ref_snt = _reference(model.so, coeffs)
    lam, snt = model._stack_derivs(coeffs)
    _same_bytes(lam, ref_lam)
    _same_bytes(snt, ref_snt)


def test_single_array_unchanged(resolution):
    """The 2-D calls (ln p_s, shallow water) give the per-level bytes."""
    l_max, nlat, nlon = resolution
    model = _model(l_max, nlat, nlon, 5)
    n_l, n_m = model.so._C_plus.shape
    c = _stack((1, n_l, n_m), seed=7)
    ref_lam, ref_snt = _reference(model.so, c)
    _same_bytes(model.so.d_lambda_coeffs(c[0]), ref_lam[0])
    _same_bytes(model.so.sin_theta_d_theta_coeffs(c[0]), ref_snt[0])
