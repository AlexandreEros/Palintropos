"""How the rotational wind moves kinetic energy between scales, from saved vorticity (NumPy only).

Definition
----------
For the rotational (non-divergent) wind ``V = k x grad(psi)``, ``psi = lap^-1 zeta``, of one level, with
``N`` the coefficients of ``-div(V zeta)``,

    T(n)  = a^2 / (4 pi n (n + 1)) * sum over m = -n .. n of Re( conj(zeta_nm) N_nm )     [m^2 s^-3]
    Pi(n) = -( T(1) + ... + T(n) )

``T(n)`` is the rate at which advection by ``V`` changes the kinetic energy of degree ``n``, as a mean over
the sphere. ``Pi(n) > 0`` means that energy passes through degree ``n`` towards smaller scales. ``V`` has
no divergence, so ``-div(V zeta) = -V . grad(zeta)``, which is what is evaluated here.

What it leaves out
------------------
Advection by the divergent wind, vertical advection, conversion from potential energy, forcing and
friction. It is a property of the saved field, not the tendency a run applied: every stored degree takes
part, while the solvers drop the products of degrees above ``product_truncation_cut(l_max)``. Saved times
only, as for every diagnostic of saved states.

Exactness
---------
``psi V . grad(zeta)`` is a polynomial of degree at most ``3 L - 1``, so the Gauss grid of
:func:`~tropoi.spatial.truncation.gauss_grid_for_truncation` integrates it exactly. ``T`` then sums to zero
over all degrees, to rounding: advection by a wind without divergence conserves energy. On a grid too coarse
for the product it does not.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from tropoi.spatial.laplacian import invert_laplacian, laplacian_eigenvalues
from tropoi.spatial.transforms.host_gauss import HostGaussTransform
from tropoi.spatial.transforms.host_synthesis import sin_theta_d_theta
from tropoi.spatial.truncation import gauss_grid_for_truncation

__all__ = ["energy_flux", "energy_transfer", "vorticity_advection"]

_BATCH = 32                    # states transformed at once: bounds the memory, not the result


@lru_cache(maxsize=4)
def _transform(l_max: int, nlat: int, nlon: int) -> HostGaussTransform:
    return HostGaussTransform(l_max, nlat, nlon)


def _vorticity(zeta_lm) -> np.ndarray:
    zeta = np.array(zeta_lm, dtype=np.complex128)
    if zeta.ndim < 2 or zeta.shape[-2] != zeta.shape[-1] or zeta.shape[-1] < 2:
        raise ValueError(f"zeta_lm must be (..., L+1, L+1) coefficients with L >= 1, got shape {zeta.shape}")
    zeta[..., 0] = zeta[..., 0].real           # what a real field holds: Im(a_l0) is not part of it
    return zeta


def vorticity_advection(zeta_lm, grid=None) -> np.ndarray:
    """``N``: the coefficients of ``-V . grad(zeta)`` [s^-2], up to the degree of ``zeta_lm`` [s^-1].

    ``zeta_lm`` is ``(..., L+1, L+1)``; the radius cancels. ``grid`` is the ``(nlat, nlon)`` the product
    is formed on, by default one that leaves no aliasing.
    """
    zeta = _vorticity(zeta_lm)
    L = zeta.shape[-1] - 1
    nlat, nlon = gauss_grid_for_truncation(L) if grid is None else grid
    # sin(theta) d/dtheta raises the degree by one, which takes a fifth longitude at L = 1
    transform = _transform(L + 1, nlat, max(nlon, 2 * L + 3) if grid is None else nlon)
    cos2 = (1.0 - transform.x ** 2)[:, None]
    im = 1j * np.arange(L + 1)
    flat = zeta.reshape(-1, L + 1, L + 1)
    out = np.empty_like(flat)
    for k in range(0, len(flat), _BATCH):
        z = flat[k:k + _BATCH]
        psi = invert_laplacian(z, laplacian_eigenvalues(L, 1.0))         # on the unit sphere: psi / a^2

        def east(c):                           # d/dlambda
            return transform.synthesize(np.pad(im * c, ((0, 0), (0, 1), (0, 1))))

        def north(c):                          # cos(phi) d/dphi
            return -transform.synthesize(sin_theta_d_theta(c))

        advection = (east(psi) * north(z) - north(psi) * east(z)) / cos2
        out[k:k + _BATCH] = -transform.analyze(advection)[:, :L + 1, :L + 1]
    return out.reshape(zeta.shape)


def energy_transfer(zeta_lm, *, radius: float, grid=None) -> np.ndarray:
    """``T(n)`` for ``n = 0 .. L`` [m^2 s^-3] of each state in ``zeta_lm`` ``(..., L+1, L+1)``; ``T(0) = 0``."""
    radius = float(radius)
    if not (np.isfinite(radius) and radius > 0.0):
        raise ValueError("radius must be finite and positive")
    zeta = _vorticity(zeta_lm)
    n = np.arange(zeta.shape[-1], dtype=np.float64)
    pairs = np.where(n == 0, 1.0, 2.0)         # an order m > 0 stands for +m and -m
    product = ((zeta.conj() * vorticity_advection(zeta, grid)).real * pairs).sum(axis=-1)
    product[..., 0] = 0.0
    product[..., 1:] /= -laplacian_eigenvalues(n.size - 1, 1.0)[1:]
    return product * radius ** 2 / (4.0 * np.pi)


def energy_flux(transfer) -> np.ndarray:
    """``Pi(n)`` from ``T(n)`` on the last axis: energy per time through ``n`` to smaller scales."""
    return -np.cumsum(transfer, axis=-1)
