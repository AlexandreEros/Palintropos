"""The spherical-harmonic basis kernel (``sh_matrix.cu``) against SciPy.

Every transform takes its Legendre functions from this kernel, so it is
checked element by element against an evaluation that shares no code with it.
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy", reason="CUDA/CuPy not available")
if not cp.is_available():
    pytest.skip("CUDA/CuPy not available", allow_module_level=True)

from scipy.special import sph_harm_y

from tropoi.spatial.transforms.fast_geodesic_sh import PointSetSphericalHarmonics

# The recurrence and the trigonometric factors each lose a few ulp per degree;
# the measured maximum is 6e-14 at l_max = 85 (transforms/cuda/README.md).
ROUNDING = 1.0e-12


def _basis(lat, lon, l_max):
    return cp.asnumpy(PointSetSphericalHarmonics(lat, lon, l_max).Y_matrix)


def _reference(lat, lon, l_max):
    l, m = np.tril_indices(l_max + 1)          # the kernel's order, l(l+1)/2 + m
    return sph_harm_y(l[None], m[None], np.pi / 2 - lat[:, None], lon[:, None])


@pytest.mark.parametrize("l_max", [1, 21, 42, 85, 200])
def test_the_basis_matches_scipy(l_max):
    """Normalization, Condon-Shortley phase, layout and values. At
    ``l_max = 200`` an unnormalized recurrence would have overflowed."""
    rng = np.random.default_rng(l_max)
    lat = np.arcsin(rng.uniform(-1.0, 1.0, 60))
    lon = rng.uniform(-np.pi, np.pi, 60)
    error = np.abs(_basis(lat, lon, l_max) - _reference(lat, lon, l_max))
    assert error.max() < ROUNDING


def test_the_poles_are_exact():
    """Only m = 0 survives at a pole, with ``Y_l0 = (+-1)^l sqrt((2l+1)/4pi)``."""
    l_max = 30
    y = _basis(np.array([np.pi / 2, -np.pi / 2]), np.array([0.3, -2.0]), l_max)
    l, m = np.tril_indices(l_max + 1)
    assert np.all(y[:, m > 0] == 0.0)
    expected = np.sqrt((2 * np.arange(l_max + 1) + 1) / (4 * np.pi))
    assert y[0, m == 0].real == pytest.approx(expected, rel=1e-13)
    assert y[1, m == 0].real == pytest.approx(
        expected * (-1.0) ** np.arange(l_max + 1), rel=1e-13)


def test_the_basis_is_real_at_longitude_zero():
    """The separable and the legacy transforms tabulate it there."""
    lat = np.linspace(-1.5, 1.5, 31)
    assert np.all(_basis(lat, np.zeros(31), 42).imag == 0.0)
