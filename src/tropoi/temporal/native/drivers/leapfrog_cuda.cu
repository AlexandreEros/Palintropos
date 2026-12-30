// CUDA driver of the semi-implicit leapfrog step (tropoi.temporal), compiled
// at run time by NVRTC through CuPy (tropoi.temporal.leapfrog_native) for one
// number of levels (PT_K) and degrees (PT_N). The arithmetic is
// pt/temporal/leapfrog.h; the transforms between the stages are the model's.
#include "pt/temporal/leapfrog.h"

#define THREAD ((long long)blockIdx.x * blockDim.x + threadIdx.x)

using namespace pt::temporal;

extern "C" __global__ void pt_spectral_fields(const double* __restrict__ x,
                                              const double* __restrict__ inv_lap,
                                              const double* __restrict__ zonal,
                                              const double* __restrict__ c_plus,
                                              const double* __restrict__ c_minus,
                                              const double inv_radius, double* __restrict__ out) {
    const long long i = THREAD, nn = PT_N * PT_N;
    if (i >= (PT_K + 1) * nn) return;
    const int lm = (int)(i % nn);
    const Horizontal h{inv_lap, zonal, c_plus, c_minus, inv_radius};
    spectral_fields<PT_K, PT_N>((int)(i / nn), lm / PT_N, lm % PT_N, x, h, out);
}

// levels [5, K]: thickness, interface, alpha, ratio, and (relaxation) ln(sigma / p0);
// power [K]; rate = 0: no relaxation
extern "C" __global__ void pt_column_terms(
    const long long points, const double* __restrict__ in, const double* __restrict__ inv_coslat,
    const double* __restrict__ coriolis, const double* __restrict__ levels, const double r_dry,
    const double kappa, const double t_ref, const double* __restrict__ rate,
    const double* __restrict__ warm, const double* __restrict__ stability,
    const double* __restrict__ power, const double relax_kappa, const double t_min,
    double* __restrict__ out) {
    const long long i = THREAD;
    if (i >= points) return;
    const Column c{inv_coslat, coriolis, levels, levels + PT_K, levels + 2 * PT_K,
                   levels + 3 * PT_K, r_dry, kappa, t_ref};
    const Relaxation relax{rate, warm, stability, levels + 4 * PT_K, power, relax_kappa, t_min};
    column_terms<PT_K>(i, points, in, c, relax, out);
}

extern "C" __global__ void pt_advance(
    const double* __restrict__ prev, const double* __restrict__ curr, const double* __restrict__ a,
    const double* __restrict__ extra, const double* __restrict__ zonal,
    const double* __restrict__ c_plus, const double* __restrict__ c_minus, const double inv_radius,
    const int cut, const double* __restrict__ c_l, const double* __restrict__ hydro,
    const double* __restrict__ tau, const double* __restrict__ nu,
    const double* __restrict__ inverse, const double* __restrict__ rate,
    const double* __restrict__ factor, const double* __restrict__ lagged,
    const double* __restrict__ surface, const double rt_ref, const double dt, const double raw_nu,
    const double raw_alpha, double* __restrict__ new_prev, double* __restrict__ new_curr) {
    const long long lm = THREAD;
    if (lm >= PT_N * PT_N) return;
    const Horizontal h{nullptr, zonal, c_plus, c_minus, inv_radius};
    const Implicit s{cut,  c_l,    hydro,  tau,     nu,     inverse, rate,
                     factor, lagged, surface, rt_ref, dt, raw_nu, raw_alpha};
    advance<PT_K, PT_N>((int)lm / PT_N, (int)lm % PT_N, prev, curr, a, extra, h, s, new_prev,
                        new_curr);
}
