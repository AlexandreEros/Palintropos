"""The energy flux between scales against exact identities of advection by a non-divergent wind (CPU)."""
from __future__ import annotations

import numpy as np
import pytest

from tropoi.representation.diagnostics.energy_flux import energy_flux, energy_transfer, vorticity_advection
from tropoi.representation.diagnostics.spectral import kinetic_energy_modes
from tropoi.spatial.grids.quadrature import gauss_latitudes
from tropoi.spatial.laplacian import laplacian_eigenvalues
from tropoi.spatial.transforms.host_gauss import HostGaussTransform
from tropoi.spatial.transforms.host_synthesis import (synthesize_gradient_latlon, synthesize_latlon,
                                                      synthesize_wind_latlon)
from tropoi.spatial.truncation import gauss_grid_for_truncation

EPS = np.finfo(np.float64).eps
RADIUS = 6.37122e6


def field(l_max, degrees=None, seed=0, slope=-1.0):
    """Random vorticity [1/s] with every order of the given degrees, up to the last one stored."""
    rng = np.random.default_rng(seed)
    n, m = np.indices((l_max + 1, l_max + 1))
    c = (rng.normal(size=n.shape) + 1j * rng.normal(size=n.shape)) * 1e-5 * np.maximum(n, 1.0) ** slope
    c[(m > n) | (n == 0) | (False if degrees is None else ~np.isin(n, degrees))] = 0
    c[:, 0] = c[:, 0].real
    return c


def rounding(zeta, radius=RADIUS, enstrophy=False):
    """The rounding error a sum of T may carry: the terms summed, times eps, times the sum of their magnitudes.

    A term is one product of psi (for ``enstrophy``, of zeta) with either half of the Jacobian at one node, with its weight. The halves
    cancel in part, or wholly for a single degree, so their magnitudes and not the result set the scale."""
    L = zeta.shape[-1] - 1
    nlat, nlon = gauss_grid_for_truncation(L)
    lat, lon = np.degrees(gauss_latitudes(nlat)), 360.0 * np.arange(nlon) / nlon
    u, v = synthesize_wind_latlon(zeta, 0 * zeta, radius, lat, lon)
    east, north = synthesize_gradient_latlon(zeta, radius, lat, lon)
    psi = zeta.copy()
    if not enstrophy:
        psi[1:] /= laplacian_eigenvalues(L, radius)[1:, None]
    size = np.abs(synthesize_latlon(psi, lat, lon)) * (np.abs(u * east) + np.abs(v * north))
    weights = HostGaussTransform(1, nlat, nlon).weights[:, None] / (2 * nlon)      # of a mean over the sphere
    return 2 * nlat * nlon * EPS * (weights * size).sum()


# -- the transform ---------------------------------------------------------------------

@pytest.mark.parametrize("l_max", [1, 21, 63])
def test_analysis_and_synthesis_are_inverse_and_agree_with_the_mesh_evaluation(l_max):
    nlat, nlon = gauss_grid_for_truncation(l_max)
    sh = HostGaussTransform(l_max, nlat, nlon)
    c = np.stack([field(l_max, seed=s) for s in range(3)]) * 1e5
    values = sh.synthesize(c)
    lat, lon = np.degrees(gauss_latitudes(nlat)), 360.0 * np.arange(nlon) / nlon
    direct = np.stack([synthesize_latlon(k, lat, lon) for k in c])
    terms = (l_max + 1) ** 2                   # summed for each value, each at most |a| |Y|
    size = np.abs(c).sum(axis=(1, 2)).max() * np.sqrt((2 * l_max + 1) / (4 * np.pi))
    assert np.abs(values - direct).max() <= terms * EPS * 2 * size
    back = sh.analyze(values)
    assert np.abs(back - c).max() <= nlat * nlon * EPS * 4 * np.pi * np.abs(values).max()


def test_a_grid_with_too_few_longitudes_is_refused():
    with pytest.raises(ValueError, match="longitudes"):
        HostGaussTransform(21, 32, 42)


# -- the advection ---------------------------------------------------------------------

def test_the_advection_is_the_wind_times_the_gradient():
    """N against -(u, v) . grad(zeta) from the host's wind and gradient, analysed on a finer grid."""
    zeta = field(15)
    nlat, nlon = 40, 80
    lat, lon = np.degrees(gauss_latitudes(nlat)), 360.0 * np.arange(nlon) / nlon
    u, v = synthesize_wind_latlon(zeta, 0 * zeta, RADIUS, lat, lon)
    east, north = synthesize_gradient_latlon(zeta, RADIUS, lat, lon)
    want = -HostGaussTransform(15, nlat, nlon).analyze(u * east + v * north)
    got = vorticity_advection(zeta)
    terms = nlat * nlon
    assert np.abs(got - want).max() <= terms * EPS * 4 * np.pi * (np.abs(u * east) + np.abs(v * north)).max()


@pytest.mark.parametrize("n", [2, 5, 17])
def test_solid_rotation_carries_one_degree_round(n):
    """zeta = 2 w sin(phi) + zeta', zeta' of one degree: N = -i m w (1 - 2 / (n (n + 1))) zeta'.

    The wind w a cos(phi) moves zeta' east at the rate w, and the wind of zeta' crosses the gradient of
    2 w sin(phi), as a Rossby-Haurwitz wave does. This fixes the sign and size of N."""
    L, w = 21, 3e-6
    wave = field(L, [n], seed=n)
    zeta = wave.copy()
    zeta[1, 0] += 2 * w * np.sqrt(4 * np.pi / 3)         # sin(phi) = sqrt(4 pi / 3) Y_10
    want = -1j * np.arange(L + 1) * w * (1 - 2 / (n * (n + 1))) * wave
    nlat, nlon = gauss_grid_for_truncation(L)
    got = vorticity_advection(zeta)
    # the two halves of the Jacobian, bounded by the largest wind and gradient
    lat, lon = np.degrees(gauss_latitudes(nlat)), 360.0 * np.arange(nlon) / nlon
    u, v = synthesize_wind_latlon(zeta, 0 * zeta, RADIUS, lat, lon)
    east, north = synthesize_gradient_latlon(zeta, RADIUS, lat, lon)
    bound = nlat * nlon * EPS * 4 * np.pi * (np.abs(u * east) + np.abs(v * north)).max()
    assert np.abs(got - want).max() <= bound < 1e-6 * np.abs(want).max()
    assert np.abs(energy_transfer(zeta, radius=RADIUS)).max() <= rounding(zeta), "a turning pattern moves no energy"


# -- the transfer ----------------------------------------------------------------------

@pytest.mark.parametrize("l_max", [10, 21, 63])
def test_the_transfer_sums_to_zero_on_a_grid_without_aliasing(l_max):
    zeta = np.stack([field(l_max, seed=s) for s in range(4)])
    t = energy_transfer(zeta, radius=RADIUS)
    bounds = np.array([rounding(z) for z in zeta])
    assert (np.abs(t.sum(axis=-1)) <= bounds).all()
    assert (np.abs(t).max(axis=-1) > bounds).all(), "single degrees do exchange energy"
    coarse = energy_transfer(zeta, radius=RADIUS, grid=(l_max + 2, 2 * l_max + 4))
    assert (np.abs(coarse.sum(axis=-1)) > bounds).all(), "an aliased product does not conserve energy"
    # enstrophy is conserved too: its transfer is n (n + 1) / a^2 times that of energy
    of_enstrophy = (t * -laplacian_eigenvalues(l_max, RADIUS)).sum(axis=-1)
    assert (np.abs(of_enstrophy) <= [rounding(z, enstrophy=True) for z in zeta]).all()
    # so what passes degree n is what the degrees above it gain
    above = np.cumsum(t[..., ::-1], axis=-1)[..., ::-1]
    assert (np.abs(energy_flux(t)[..., :-1] - above[..., 1:]) <= bounds[:, None]).all()


def test_the_smallest_truncation_works():
    zeta = field(1)
    assert np.abs(energy_transfer(zeta, radius=RADIUS)).max() <= rounding(zeta)


@pytest.mark.parametrize("n", [1, 4, 21])
def test_a_field_of_one_degree_moves_no_energy(n):
    """psi and zeta are proportional: N vanishes."""
    zeta = field(21, [n], seed=n)
    assert np.abs(energy_transfer(zeta, radius=RADIUS)).max() <= rounding(zeta)


def test_the_transfer_is_the_rate_of_change_of_the_kinetic_energy_spectrum():
    """E is quadratic, so (E(zeta + e N) - E(zeta - e N)) / 2e is its rate along N for any e: this ties sign,
    factor and units of T to the kinetic energy per degree."""
    zeta, N = field(21, seed=3), vorticity_advection(field(21, seed=3))
    e = np.abs(zeta).max() / np.abs(N).max()

    def energy(z):
        return kinetic_energy_modes(z, radius=RADIUS).sum(axis=1) / (4 * np.pi * RADIUS ** 2)

    up, down = energy(zeta + e * N), energy(zeta - e * N)
    t = energy_transfer(zeta, radius=RADIUS)
    assert np.abs(t).max() > 0 and (np.abs((up - down) / (2 * e) - t) <= 4 * 22 * EPS * (up + down) / (2 * e)).all()


@pytest.mark.parametrize("degrees, moves", [([3, 6], False), ([3, 5, 6], False), ([3, 4, 6], True)])
def test_which_degrees_exchange_energy(degrees, moves):
    """Two alone cannot: what one gains the other loses, of energy and of enstrophy alike. Three can if
    their sum is odd: the Jacobian of two harmonics has the parity opposite to that of their product."""
    zeta = field(12, degrees, seed=5)
    assert (np.abs(energy_transfer(zeta, radius=RADIUS)).max() > rounding(zeta)) == moves


def test_im_of_order_zero_is_not_part_of_the_field():
    zeta = field(10)
    other = zeta.copy()
    other[:, 0] += 1j * 1e-5
    assert np.array_equal(energy_transfer(zeta, radius=RADIUS), energy_transfer(other, radius=RADIUS))


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="zeta_lm"):
        vorticity_advection(np.zeros((3, 4), complex))
    with pytest.raises(ValueError, match="radius"):
        energy_transfer(field(5), radius=0.0)
