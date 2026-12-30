"""The separable Gauss-grid transform in FP32, for a fixed number of fields.

The batched synthesis and analysis of :class:`~tropoi.spatial.transforms.
separable_gauss_sh.SeparableGaussSphericalHarmonics` in single precision. The
Legendre tables are computed in FP64 by that class and rounded once. The FFT
plans and the work arrays belong to the object, so its results are overwritten
by its next call; callers that keep them must copy.
"""
from __future__ import annotations

import numpy as np

from tropoi.spatial.transforms.separable_gauss_sh import SeparableGaussSphericalHarmonics

__all__ = ["SingleGaussTransform"]

_BLOCK = 128


class SingleGaussTransform:
    """``fields_in`` syntheses and ``fields_out`` analyses per call."""

    def __init__(self, sh: SeparableGaussSphericalHarmonics, fields_in: int, fields_out: int):
        import cupy as cp
        from cupy.cuda import cufft
        from tropoi.spatial.transforms.cuda.cuda_utils import raw_module_from_cuda
        if not isinstance(sh, SeparableGaussSphericalHarmonics):
            raise ValueError("the FP32 transform needs the separable evaluator, not "
                             f"{type(sh).__name__}")
        self.nlat, self.nlon, self.n = sh.nlat, sh.nlon, sh.n_lm
        self._bins = sh.n_rfft
        self.fields_in, self.fields_out = int(fields_in), int(fields_out)
        # _P_syn carries nlon to cancel irfft's 1 / nlon; the bare C2R has none
        self._synthesis_table = cp.ascontiguousarray((sh._P_syn / sh.nlon).astype(np.float32))
        self._analysis_table = cp.ascontiguousarray(sh._P_ana.astype(np.float32))
        module = raw_module_from_cuda("legendre_stages_single")
        self._k_synthesis = module.get_function("legendre_synthesis_single")
        self._k_analysis = module.get_function("legendre_analysis_single")
        self._forward = cufft.Plan1d(self.nlon, cufft.CUFFT_R2C, self.fields_out * self.nlat)
        self._inverse = cufft.Plan1d(self.nlon, cufft.CUFFT_C2R, self.fields_in * self.nlat)
        spectrum = (self.nlat, self._bins)
        self._half_in = cp.empty((self.fields_in, *spectrum), np.complex64)
        self._half_out = cp.empty((self.fields_out, *spectrum), np.complex64)
        self._fields = cp.empty((self.fields_in, self.nlat * self.nlon), np.float32)
        self._coefficients = cp.empty((self.fields_out, self.n, self.n), np.complex64)

    @staticmethod
    def _check(a, dtype, shape):
        if a.dtype != dtype or a.shape != shape or not a.flags.c_contiguous:
            raise ValueError(f"expected a contiguous {np.dtype(dtype)} array of shape {shape}, "
                             f"got {a.dtype} {a.shape}")

    def synthesize(self, coefficients):
        """``(fields_in, n, n)`` complex64 -> ``(fields_in, points)`` float32."""
        from cupy.cuda import cufft
        self._check(coefficients, np.complex64, (self.fields_in, self.n, self.n))
        self._k_synthesis(((self._half_in.size + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
            self._synthesis_table, coefficients, self._half_in,
            *(np.int32(v) for v in (self.fields_in, self.nlat, self.n, self._bins))))
        self._inverse.fft(self._half_in, self._fields, cufft.CUFFT_INVERSE)
        return self._fields

    def analyze(self, fields):
        """``(fields_out, points)`` float32 -> ``(fields_out, n, n)`` complex64."""
        from cupy.cuda import cufft
        self._check(fields, np.float32, (self.fields_out, self.nlat * self.nlon))
        self._forward.fft(fields, self._half_out, cufft.CUFFT_FORWARD)
        self._k_analysis(((self._coefficients.size + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
            self._analysis_table, self._half_out, self._coefficients,
            *(np.int32(v) for v in (self.fields_out, self.nlat, self.n, self._bins))))
        return self._coefficients
