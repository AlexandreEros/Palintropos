import numpy as np
import cupy as cp

from tropoi.spatial.grids.integration import simpson_2d
from tropoi.spatial.transforms.cuda.cuda_utils import raw_module_from_cuda

class LatLonSphericalHarmonics:
    """Legacy Simpson-rule transform on a latitude-longitude mesh.

    A comparison implementation with a known quadrature bias, not a production
    transform (see README.md in this directory). Its basis is the production
    one, tabulated by ``cuda/sh_matrix.cu`` at longitude zero.
    """

    def __init__(self, l_max: int, lon_grid: np.ndarray | None = None, colat_grid: np.ndarray | None = None):
        if not cp.is_available():
            raise ImportError("CuPy is required for CUDA implementation")

        self.l_max = l_max
        self._basis_kernel = raw_module_from_cuda("sh_matrix").get_function(
            "generate_sph_harm_basis")

        self._grid_prepared = False
        if lon_grid is not None or colat_grid is not None:
            if lon_grid is None or colat_grid is None:
                raise ValueError("lon_grid and colat_grid must be provided together.")
            self.set_grid(lon_grid, colat_grid)

    def set_grid(self, lon_grid: np.ndarray, colat_grid: np.ndarray) -> None:
        lon = cp.asarray(lon_grid, dtype=cp.float64)
        colat = cp.asarray(colat_grid, dtype=cp.float64)

        if lon.ndim == 2 or colat.ndim == 2:
            if lon.ndim != 2 or colat.ndim != 2 or lon.shape != colat.shape:
                raise ValueError("lon_grid and colat_grid must have the same 2D shape.")

            lon_1d = lon[0, :]
            colat_1d = colat[:, 0]

            if lon.shape[0] > 1 and not cp.allclose(lon, lon_1d[None, :]):
                raise ValueError("lon_grid rows must be identical for meshgrid inputs.")
            if colat.shape[1] > 1 and not cp.allclose(colat, colat_1d[:, None]):
                raise ValueError("colat_grid columns must be identical for meshgrid inputs.")

            lon = lon_1d
            colat = colat_1d
        elif lon.ndim != 1 or colat.ndim != 1:
            raise ValueError("lon_grid and colat_grid must be 1D arrays or 2D meshgrids.")

        self.lambda_grid_gpu = cp.ascontiguousarray(lon)
        self.phi_grid_gpu = cp.ascontiguousarray(colat)
        self.n_lambda = self.lambda_grid_gpu.size
        self.n_phi = self.phi_grid_gpu.size
        self.sin_phi = cp.sin(self.phi_grid_gpu)

        # Normalized Legendre functions N_lm P_l^m(cos phi), (l, m, n_phi):
        # at longitude zero the basis is real.
        size = self.l_max + 1
        l, m = np.tril_indices(size)        # the kernel's order of (l, m)
        rows = cp.zeros((self.n_phi, l.size), dtype=cp.complex128)
        block = 256
        self._basis_kernel(((self.n_phi + block - 1) // block,), (block,),
                           (cp.pi / 2.0 - self.phi_grid_gpu, cp.zeros(self.n_phi),
                            rows, self.n_phi, self.l_max))
        self.P_cache = cp.zeros((size, size, self.n_phi), dtype=cp.float64)
        self.P_cache[cp.asarray(l), cp.asarray(m)] = rows.real.T

        # Precompute E_m
        m_vals = cp.arange(0, self.l_max + 1, dtype=cp.int32)
        self.E_cache = cp.exp(1j * m_vals[:, None] * self.lambda_grid_gpu[None, :])
        self._grid_prepared = True

    def transform(self, f_values):
        if not self._grid_prepared: raise ValueError("Grid not prepared")
        f_values_gpu = cp.asarray(f_values)
        sin_phi = self.sin_phi[:, None]
        coeffs = cp.zeros((self.l_max + 1, self.l_max + 1), dtype=cp.complex128)

        for l in range(self.l_max + 1):
            for m in range(0, l + 1):
                # the Condon-Shortley phase (-1)^m is already in P_cache
                Y_lm = self.P_cache[l, m, :, None] * self.E_cache[m, None, :]

                integrand = f_values_gpu * cp.conj(Y_lm) * sin_phi
                coeffs[l, m] = simpson_2d(integrand, self.lambda_grid_gpu, self.phi_grid_gpu)
        return coeffs

    def inv_transform(self, coeffs):
        """
        Inverse Transform from Laplace coefficients to spatial grid

        f = sum( a_lm * Y_lm )

        Parameters
        ----------
        coeffs_grid : cp.ndarray, shape (l_max+1, l_max+1)
            Spectral coefficients (real basis, m>=0 layout)
        Returns
        -------
        f_recon : cp.ndarray, shape (n_lat, n_lon)
            Reconstructed field values on the original grid (2D array of shape (n_lat, n_lon)).
        """
        if not self._grid_prepared: raise ValueError("Grid not prepared")
        f_recon = cp.zeros((self.n_phi, self.n_lambda), dtype=cp.float64)
        for l in range(coeffs.shape[0]):
            # m=0
            Y_l0 = self.P_cache[l, 0, :, None]
            f_recon += cp.real(coeffs[l, 0] * Y_l0)
            # m>0
            for m in range(1, coeffs.shape[1]):
                # the Condon-Shortley phase (-1)^m is already in P_cache
                Y_lm = self.P_cache[l, m, :, None] * self.E_cache[m, None, :]
                f_recon += 2.0 * cp.real(coeffs[l, m] * Y_lm)
        return f_recon
