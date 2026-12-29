"""The weak-form curl and divergence (``SpectralOperators.
vector_curl_div_spectral`` and ``_batch``) and its native coupling step
(``tropoi.spatial.curl_div_native``).

* CPU library (these run without CuPy): every output is within the rounding
  bound derived in ``pt/spatial/curl_div.h`` of the exact value, computed in
  rational arithmetic; the zero structure is exact.
* GPU: bitwise the CPU library, and equal to the per-level CuPy statement of
  the operator, written out here so that it does not depend on the code
  under test.

The analytic recovery of known curls and divergences is in
``test_pe_tendency.py``.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from tropoi.numerics.native.build import NativeLibraryUnavailable
from tropoi.spatial import curl_div_native as native

# (l_max, nlat, nlon, levels): the coefficient shapes of the T21 and T42 runs
SHAPES = {"T21L25": (22, 32, 64, 25), "T21L40": (22, 32, 64, 40), "T42L20": (43, 64, 128, 20)}
EARTH = 6.371e6
#: a radius with R * fl(1/R) != 1, where CuPy's complex division by R is not
#: the multiplication by fl(1/R)
INEXACT_RADIUS = 5000015.0


def _cupy():
    try:
        import cupy as cp
        if cp.is_available():
            return cp
    except Exception:            # noqa: BLE001
        pass
    pytest.skip("CUDA/CuPy not available")


@pytest.fixture
def host():
    try:
        return native.host_library()
    except NativeLibraryUnavailable as exc:
        pytest.skip(str(exc))


def _same(a, b):
    """Equal bytes: array_equal would hide signed zeros."""
    a, b = (x.get() if hasattr(x, "get") else x for x in (a, b))
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


# -- the coupling step on its own ------------------------------------------------------------------

def _coefficients(n, radius):
    l, m = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float), indexing="ij")
    valid = m <= l
    plus = l * np.sqrt(np.maximum((l + 1) ** 2 - m**2, 0) / ((2 * l + 1) * (2 * l + 3)))
    minus = -(l + 1) * np.sqrt(np.maximum(l**2 - m**2, 0) / np.maximum((2 * l - 1) * (2 * l + 1), 1))
    return dict(zonal=np.arange(n) * (1.0 / radius), c_plus=np.where(valid, plus, 0.0),
                c_minus=np.where(valid, minus, 0.0), inv_radius=1.0 / radius)


def _analyses(K, n, seed=0):
    """Two random (K, n + 1, n + 1) analyses, zero above the diagonal."""
    rng = np.random.default_rng(seed)
    shape = (2, K, n + 1, n + 1)
    x = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * 10.0 ** rng.integers(-6, 7, shape)
    return tuple(np.tril(x))


@pytest.mark.parametrize("radius", [EARTH, INEXACT_RADIUS])
@pytest.mark.parametrize("n", [1, 2, 23])
def test_every_output_is_within_its_rounding_bound(host, n, radius):
    """|computed - exact| <= gamma_4 * (sum of the magnitudes of the three
    terms), with gamma_4 = 4u/(1 - 4u): the coupling terms take a product, a
    sum, the multiplication by 1/R and the final sum. Exact means rational
    arithmetic on the same float64 inputs, so the check has no error of its
    own."""
    east, north = _analyses(2, n)
    c = _coefficients(n, radius)
    curl, div = native.curl_div(east, north, **c)
    u = Fraction(1, 2**53)
    gamma = 4 * u / (1 - 4 * u)
    F = lambda v: Fraction(float(v))                                       # noqa: E731
    r = F(c["inv_radius"])

    def terms(x, y, k, l, m):
        """i z x and (1/R) S^T y as (real, imaginary) lists of terms."""
        z = F(c["zonal"][m])
        out = [[-z * F(x[k, l, m].imag)], [z * F(x[k, l, m].real)]]
        for part, get in enumerate((np.real, np.imag)):
            up = r * F(c["c_plus"][l, m]) * F(get(y[k, l + 1, m]))
            down = r * F(c["c_minus"][l, m]) * F(get(y[k, l - 1, m])) if l else Fraction(0)
            out[part] += [up, down]
        return out

    for k in range(2):
        for l in range(n):
            for m in range(l + 1):
                for got, x, y, sign in ((div, east, north, 1), (curl, north, east, -1)):
                    for part, t in enumerate(terms(x, y, k, l, m)):
                        exact = t[0] + sign * (t[1] + t[2])
                        value = F((got[k, l, m].real, got[k, l, m].imag)[part])
                        assert abs(value - exact) <= gamma * sum(map(abs, t)), (k, l, m, part)


def test_the_zero_structure_is_exact(host):
    n, cut = 23, 14
    east, north = _analyses(3, n)
    c = _coefficients(n, EARTH)
    l, m = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    full = native.curl_div(east, north, **c)
    for kept, out in ((m <= l, full), ((m <= l) & (l <= cut) & (m <= cut),
                                       native.curl_div(east, north, **c, cut=cut))):
        for f, g in zip(full, out):
            assert _same(g[:, kept], f[:, kept])                  # the cut changes nothing it keeps
            assert not g[:, ~kept].tobytes().strip(b"\0")         # +0 exactly elsewhere
            assert not np.any(g[:, 0, 0])                         # no monopole
    zero = np.zeros_like(east)
    for g in native.curl_div(zero, zero, **c):
        assert not g.tobytes().strip(b"\0")                       # a zero field gives +0


def test_levels_are_independent(host):
    east, north = _analyses(4, 9)
    c = _coefficients(9, EARTH)
    both = native.curl_div(east, north, **c)
    for k in range(4):
        for f, g in zip(both, native.curl_div(east[k:k + 1], north[k:k + 1], **c)):
            assert _same(f[k:k + 1], g)
    assert native.curl_div(east[:0], north[:0], **c)[0].shape == (0, 9, 9)


def test_inputs_of_another_type_shape_or_layout_are_refused():
    east, north = _analyses(2, 5)
    c = _coefficients(5, EARTH)
    with pytest.raises(TypeError):
        native.curl_div(east.astype(np.complex64), north, **c)
    with pytest.raises(ValueError):
        native.curl_div(east[:, :5, :5], north[:, :5, :5], **c)      # not extended
    with pytest.raises(ValueError):
        native.curl_div(east, north[:1], **c)
    with pytest.raises(ValueError):
        native.curl_div(np.asfortranarray(east), north, **c)
    with pytest.raises(TypeError):
        native.curl_div(east, north, **{**c, "c_plus": c["c_plus"].astype(complex)})


@pytest.mark.parametrize("cut", [None, 14])
@pytest.mark.parametrize("K,n", [(25, 23), (40, 23), (20, 44), (1, 87)])
def test_the_cpu_library_is_the_cuda_build_bitwise(host, K, n, cut):
    cp = _cupy()
    east, north = _analyses(K, n)
    c = _coefficients(n, EARTH)
    on_gpu = {k: cp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in c.items()}
    for f, g in zip(native.curl_div(east, north, **c, cut=cut),
                    native.curl_div(cp.asarray(east), cp.asarray(north), **on_gpu, cut=cut)):
        assert _same(f, g)


# -- the operator: transforms and coupling -----------------------------------------------------------

def _operators(l_max, nlat, nlon, grid_type="latlon"):
    from tropoi.spatial.environment import PlanetaryParameters
    from tropoi.spatial.planet import Planet
    # an exact radius: the oblate constructors derive theirs with pow, whose
    # last bit depends on the platform's math library
    return Planet.generate(params=PlanetaryParameters.ideal_sphere(EARTH, 86400.0),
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
    sh, _, c_plus, _ = so._vector_analysis_pieces()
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


def _assert_per_level_values(cp, so, K, truncate):
    """Equal values. CuPy divides a complex array by a real R as a complex
    division, which was measured (CuPy 13.4.1 and 14.0.1) to equal the
    multiplication by fl(1/R) when R * fl(1/R) == 1; at such a radius the
    native step reproduces the CuPy operations. Values are compared, not bytes: CuPy's promoted complex
    products give some of the zeros (curl_00, the imaginary parts at m = 0)
    a negative sign."""
    assert so.R * (1.0 / so.R) == 1.0, "the comparison is exact only at such a radius"
    wind = _wind(cp, so, K)
    for got, want in zip(so.vector_curl_div_spectral_batch(*wind, truncate=truncate),
                         _per_level(cp, so, *wind, truncate)):
        assert got.shape == (K, so.l_max + 1, so.l_max + 1)
        assert cp.array_equal(got, want)


@pytest.mark.parametrize("truncate", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
def test_the_batch_is_the_per_level_operator(shape, truncate):
    cp = _cupy()
    *grid, K = SHAPES[shape]
    _assert_per_level_values(cp, _operators(*grid), K, truncate)


def test_the_batch_on_the_geodesic_grid_is_the_per_level_operator():
    cp = _cupy()
    _assert_per_level_values(cp, _operators(10, None, None, grid_type="geodesic"), 6, True)


@pytest.mark.parametrize("truncate", [False, True])
def test_one_level_is_the_batch_bitwise(truncate):
    cp = _cupy()
    so = _operators(22, 32, 64)
    east, north = _wind(cp, so, 3)
    batch = so.vector_curl_div_spectral_batch(east, north, truncate=truncate)
    for k in range(3):
        for f, g in zip(batch, so.vector_curl_div_spectral(east[k], north[k], truncate=truncate)):
            assert _same(f[k], g)
