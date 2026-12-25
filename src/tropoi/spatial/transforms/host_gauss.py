"""Host (NumPy) spherical-harmonic transform on a Gauss-Legendre grid, both ways, in float64.

The basis is that of :mod:`~tropoi.spatial.transforms.host_synthesis`, from the same recursion, and the
grid that of :mod:`~tropoi.spatial.grids.quadrature`: latitudes north to south, longitudes from 0. It is
for diagnostics of saved states, which need products of fields analysed back into coefficients and must
work without CUDA; the solvers use :class:`SeparableGaussSphericalHarmonics`. Analysis is exact to
rounding for a field of degree ``p`` as long as ``p + l_max <= 2 nlat - 1`` and ``p + l_max < nlon``.
"""
from __future__ import annotations

import numpy as np

from tropoi.spatial.grids.quadrature import gauss_latitude_nodes
from tropoi.spatial.transforms.host_synthesis import legendre_values

__all__ = ["HostGaussTransform"]


class HostGaussTransform:
    """Fields ``(..., nlat, nlon)`` to and from coefficients ``(..., l_max + 1, l_max + 1)``."""

    def __init__(self, l_max: int, nlat: int, nlon: int):
        if nlon <= 2 * l_max:
            raise ValueError(f"orders up to {l_max} need more than {2 * l_max} longitudes, got {nlon}")
        self.l_max, self.nlat, self.nlon = int(l_max), int(nlat), int(nlon)
        self.x, self.weights = gauss_latitude_nodes(nlat)
        n = self.l_max + 1
        self.legendre = np.zeros((n, self.nlat, n))        # (order, latitude, degree)
        for l, m, p in legendre_values(n, self.x):
            self.legendre[m, :, l] = p

    @staticmethod
    def _sum(table, values):
        """``table`` (m, i, k) times complex ``values`` (..., k, m), as (..., i, m)."""
        lead = values.shape[:-2]
        flat = np.ascontiguousarray(np.moveaxis(values.reshape(-1, *values.shape[-2:]), (2, 1), (0, 1)))
        out = np.matmul(table, flat.view(np.float64)).view(np.complex128)
        return np.moveaxis(out, (0, 1), (2, 1)).reshape(*lead, table.shape[1], table.shape[0])

    def synthesize(self, coeffs) -> np.ndarray:
        """The real field of ``coeffs``; as everywhere, ``Im(a_l0)`` does not enter."""
        c = np.asarray(coeffs, dtype=np.complex128)
        return np.fft.irfft(self._sum(self.legendre, c), n=self.nlon, axis=-1, norm="forward")

    def analyze(self, values) -> np.ndarray:
        """The coefficients of a real field, by Gauss quadrature."""
        f = np.fft.rfft(np.asarray(values, dtype=np.float64), axis=-1, norm="forward")[..., :self.l_max + 1]
        return self._sum(self.legendre.transpose(0, 2, 1), 2 * np.pi * self.weights[:, None] * f)
