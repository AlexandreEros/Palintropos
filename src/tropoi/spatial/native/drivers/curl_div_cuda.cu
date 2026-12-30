// CUDA driver of the weak-form curl and divergence (tropoi.spatial), compiled
// at run time by NVRTC through CuPy (tropoi.spatial.curl_div_native). One
// thread per output coefficient of every level; the arithmetic is
// pt/spatial/curl_div.h.
#include "pt/spatial/curl_div.h"

extern "C" __global__ void pt_curl_div(const int K, const int n, const int cut,
                                       const double* __restrict__ zonal,
                                       const double* __restrict__ c_plus,
                                       const double* __restrict__ c_minus,
                                       const double inv_radius, const double* __restrict__ east,
                                       const double* __restrict__ north,
                                       double* __restrict__ curl, double* __restrict__ div) {
    const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long nn = (long long)n * n;
    if (j >= K * nn) return;
    const long long k = j / nn;
    const int lm = (int)(j - k * nn);
    const pt::spatial::CurlDivInputs in{n, cut, zonal, c_plus, c_minus, inv_radius, east, north};
    pt::spatial::curl_div_coefficient(in, k, lm / n, lm % n, curl, div);
}
