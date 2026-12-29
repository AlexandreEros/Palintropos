"""The level-batched weak-form curl and divergence (``SpectralOperators.
vector_curl_div_spectral_batch``) against the per-level statement of the
operator, written out here so that it does not depend on the code under test.
"""
from __future__ import annotations

import numpy as np
import pytest

# (l_max, nlat, nlon, levels): the coefficient shapes of the T21 and T42 runs
SHAPES = {"T21L25": (22, 32, 64, 25), "T21L40": (22, 32, 64, 40), "T42L20": (43, 64, 128, 20)}


def _cupy():
    try:
        import cupy as cp
        if cp.is_available():
            return cp
    except Exception:            # noqa: BLE001
        pass
    pytest.skip("CUDA/CuPy not available")


def _same(a, b):
    """Equal bytes: array_equal would hide signed zeros."""
    a, b = (x.get() if hasattr(x, "get") else x for x in (a, b))
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _operators(l_max, nlat, nlon, grid_type="latlon"):
    from tropoi.spatial.environment import PlanetaryParameters
    from tropoi.spatial.planet import Planet
    return Planet.generate(params=PlanetaryParameters.from_earth_like(day_hours=24.0),
                           grid_type=grid_type, nlat=nlat, nlon=nlon, l_max=l_max,
                           grid_resolution=3).so


def _wind(cp, so, K, seed=0):
    """K random tangent fields on the product sampling (levels of different size)."""
    rng = np.random.default_rng(seed)
    n = so._product_space.coslat.shape[0]
    scale = 10.0 ** rng.integers(-8, 3, (K, 1))
    return tuple(cp.asarray(scale * rng.standard_normal((K, n))) for _ in range(2))


def _per_level(cp, so, f_east, f_north, truncate):
    """One level at a time, one CuPy operation at a time: im/R times the
    analysis, plus or minus S^T of the other analysis over R."""
    sh, c_plus = so._vector_analysis_pieces()
    n = so.l_max + 1
    a = sh.transform_batch(f_east / so._product_space.coslat)
    b = sh.transform_batch(f_north / so._product_space.coslat)

    def adjoint(c):
        out = c_plus * c[1:n + 1, :n]
        out[1:, :] += so._C_minus[1:, :] * c[:n - 1, :n]
        return out

    curls, divs = [], []
    for k in range(f_east.shape[0]):
        div = so.d_lambda_coeffs(a[k, :n, :n]) + adjoint(b[k]) / so.R
        curl = so.d_lambda_coeffs(b[k, :n, :n]) - adjoint(a[k]) / so.R
        for c in (curl, div):
            if truncate:
                so._truncate_product(c)
        curls.append(curl)
        divs.append(div)
    return cp.stack(curls), cp.stack(divs)


@pytest.mark.parametrize("truncate", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
def test_the_batch_is_the_per_level_operator_bitwise(shape, truncate):
    cp = _cupy()
    *grid, K = SHAPES[shape]
    so = _operators(*grid)
    wind = _wind(cp, so, K)
    for got, want in zip(so.vector_curl_div_spectral_batch(*wind, truncate=truncate),
                         _per_level(cp, so, *wind, truncate)):
        assert got.shape == (K, so.l_max + 1, so.l_max + 1)
        assert _same(got, want)


def test_the_batch_on_the_geodesic_grid_is_the_per_level_operator_bitwise():
    cp = _cupy()
    so = _operators(10, None, None, grid_type="geodesic")
    wind = _wind(cp, so, 6)
    for got, want in zip(so.vector_curl_div_spectral_batch(*wind),
                         _per_level(cp, so, *wind, True)):
        assert _same(got, want)
