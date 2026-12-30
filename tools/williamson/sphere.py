"""Spherical harmonics in NumPy, independent of the solver's own transform.

Orthonormal complex harmonics with the Condon-Shortley phase; a real field is
``Re(sum_l a_l0 Y_l0) + 2 Re(sum_{m>0} a_lm Y_lm)``, coefficients are stored as
``a[..., l, m]`` for ``m >= 0``.
"""
from __future__ import annotations

import numpy as np


def legendre(l_max: int, lat) -> tuple[np.ndarray, np.ndarray]:
    """``P[l, m, j]`` and ``dP/dlat`` with ``Y_lm = P_lm(lat) exp(i m lon)``."""
    s, c = np.sin(np.asarray(lat, float)), np.cos(np.asarray(lat, float))
    n = l_max + 2
    p = np.zeros((n, n, s.size))
    p[0, 0] = np.sqrt(0.25 / np.pi)
    for m in range(1, n):
        p[m, m] = -np.sqrt((2 * m + 1) / (2 * m)) * c * p[m - 1, m - 1]
    for m in range(n - 1):
        p[m + 1, m] = np.sqrt(2 * m + 3) * s * p[m, m]
        for l in range(m + 2, n):
            a = np.sqrt((4 * l * l - 1) / (l * l - m * m))
            b = np.sqrt(((l - 1) ** 2 - m * m) / (4 * (l - 1) ** 2 - 1))
            p[l, m] = a * (s * p[l - 1, m] - b * p[l - 2, m])
    d = np.zeros((l_max + 1, l_max + 1, s.size))
    for l in range(l_max + 1):      # dP_lm/dlat from the ladder operators
        for m in range(l + 1):
            up = np.sqrt((l - m) * (l + m + 1)) * p[l, m + 1] if m < l else 0.0
            down = (np.sqrt((l + m) * (l - m + 1)) * p[l, m - 1] if m
                    else -np.sqrt(l * (l + 1)) * p[l, 1])
            d[l, m] = 0.5 * (down - up) if m else -np.sqrt(l * (l + 1)) * p[l, 1]
    return p[:l_max + 1, :l_max + 1], d


class Grid:
    """A latitude-longitude grid; Gauss-Legendre latitudes unless given."""

    def __init__(self, l_max: int, nlat: int, nlon: int | None = None, *, lat=None,
                 weights=None, lon=None):
        self.l_max = l_max
        if lat is None:
            x, w = np.polynomial.legendre.leggauss(nlat)
            lat, weights = np.arcsin(x), w
        self.lat = np.asarray(lat, float)
        self.lon = 2 * np.pi * np.arange(nlon) / nlon if lon is None else np.asarray(lon, float)
        #: Area weights of the rows, normalized so that the sphere's mean is a sum.
        self.weights = np.asarray(weights, float) / np.sum(weights) / self.lon.size
        self.p, self.dp = legendre(l_max, self.lat)
        self.phase = np.exp(1j * np.outer(np.arange(l_max + 1), self.lon))
        self.phase[1:] *= 2.0

    def _sum(self, a, p):
        return np.einsum("...mj,mi->...ji", np.einsum("...lm,lmj->...mj", a, p, optimize=True),
                         self.phase, optimize=True).real

    def field(self, a):
        return self._sum(a, self.p)

    def gradient(self, a):
        """``(d/dlon) / cos(lat)`` and ``d/dlat``."""
        m = np.arange(self.l_max + 1)
        return (self._sum(1j * m * a, self.p) / np.cos(self.lat)[:, None], self._sum(a, self.dp))

    def wind(self, zeta, delta, radius):
        """East and north wind of a vorticity and a divergence."""
        l = np.arange(self.l_max + 1.0)
        inverse = np.zeros_like(l)
        inverse[1:] = -radius / (l[1:] * (l[1:] + 1))
        psi_x, psi_y = self.gradient(zeta * inverse[:, None])
        chi_x, chi_y = self.gradient(delta * inverse[:, None])
        return chi_x - psi_y, psi_x + chi_y

    def analyze(self, f):
        """Coefficients of a field sampled on this grid."""
        m = np.arange(self.l_max + 1)
        fm = np.einsum("...ji,mi->...mj", f, np.exp(-1j * np.outer(m, self.lon)), optimize=True)
        return np.einsum("...mj,lmj,j->...lm", fm, self.p, 4 * np.pi * self.weights, optimize=True)

    def mean(self, f):
        return np.einsum("...ji,j->...", f, self.weights)


def turned(l_max: int, alpha: float):
    """The map from coefficients to those about an axis tilted by ``alpha`` towards
    longitude 180, as a function on ``a[..., l, m]``."""
    g = Grid(l_max, l_max + 1, 2 * l_max + 2)
    lonp, latp = np.meshgrid(g.lon, g.lat)
    xp, y, zp = np.cos(latp) * np.cos(lonp), np.cos(latp) * np.sin(lonp), np.sin(latp)
    x, z = np.cos(alpha) * xp - np.sin(alpha) * zp, np.sin(alpha) * xp + np.cos(alpha) * zp
    lat, lon = np.arcsin(np.clip(z, -1, 1)).ravel(), np.arctan2(y, x).ravel()
    p, _ = legendre(l_max, lat)
    l, m = np.tril_indices(l_max + 1)
    basis = p[l, m] * np.exp(1j * m[:, None] * lon) * np.where(m, 2.0, 1.0)[:, None]

    def apply(a):
        f = (a[..., l, m] @ basis).real
        return g.analyze(f.reshape(*a.shape[:-2], g.lat.size, g.lon.size))
    return apply
