// CUDA driver of the sigma-coordinate column operators (tropoi.spatial),
// compiled at run time by NVRTC through CuPy (tropoi.spatial.sigma_native).
// One thread per grid column for the grid-point operators, one per spectral
// coefficient for the hydrostatic recursion; the arithmetic is
// pt/spatial/sigma_column.h. The level count K is a template argument: the
// Python side appends one extern "C" entry per K, so CuPy caches the module.
#include "pt/spatial/sigma_column.h"

#define PT_SIGMA_GRID_PARAMS                                                              \
    const long long N, const double* __restrict__ coef, const double* __restrict__ g_full, \
        const double* __restrict__ v_grad_lnps, const double* __restrict__ u,              \
        const double* __restrict__ v, const double* __restrict__ temperature,              \
        double* __restrict__ dlnps_dt, double* __restrict__ sigma_dot,                     \
        double* __restrict__ omega_over_p, double* __restrict__ adv_u,                     \
        double* __restrict__ adv_v, double* __restrict__ adv_t
#define PT_SIGMA_GRID_ARGS \
    N, coef, g_full, v_grad_lnps, u, v, temperature, dlnps_dt, sigma_dot, omega_over_p, adv_u, adv_v, adv_t

#define PT_SIGMA_HYDROSTATIC_PARAMS                                                      \
    const long long M, const double* __restrict__ coef, const double* __restrict__ temp, \
        const double* __restrict__ phi_s, double* __restrict__ phi_full,                  \
        double* __restrict__ phi_below
#define PT_SIGMA_HYDROSTATIC_ARGS M, coef, temp, phi_s, phi_full, phi_below

template <int K>
__device__ __forceinline__ void sigma_grid(PT_SIGMA_GRID_PARAMS) {
    const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N) return;
    const pt::spatial::SigmaCoefficients c(K, coef);
    const pt::spatial::GridColumns in{N, g_full, v_grad_lnps, u, v, temperature};
    const pt::spatial::GridOutputs out{dlnps_dt, sigma_dot, omega_over_p, adv_u, adv_v, adv_t};
    pt::spatial::grid_column<K>(c, in, out, j);
}

template <int K>
__device__ __forceinline__ void sigma_hydrostatic(PT_SIGMA_HYDROSTATIC_PARAMS) {
    const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= M) return;
    const pt::spatial::SigmaCoefficients c(K, coef);
    pt::spatial::hydrostatic_column(c, M, j, temp, phi_s, phi_full, phi_below);
}
