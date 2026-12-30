// CUDA driver of the semi-implicit leapfrog step (tropoi.temporal), compiled
// at run time by NVRTC through CuPy (tropoi.temporal.leapfrog_native) for one
// number of levels (PT_K) and degrees (PT_N), and one pair of number types:
// PT_STATE of the spectral state and PT_GRID of the grid fields, pt::real
// unless given. The arithmetic is pt/temporal/leapfrog.h; the transforms
// between the stages are the caller's.
#include "pt/temporal/leapfrog.h"

#ifndef PT_STATE
#define PT_STATE pt::real
#endif
#ifndef PT_GRID
#define PT_GRID pt::real
#endif

#define THREAD ((long long)blockIdx.x * blockDim.x + threadIdx.x)

using namespace pt::temporal;

typedef pt::stored<PT_STATE>::type S;
typedef pt::stored<PT_GRID>::type G;

// mean [K + 1]: see spectral_fields; 0: none
extern "C" __global__ void pt_spectral_fields(const S* __restrict__ x,
                                              const S* __restrict__ inv_lap,
                                              const S* __restrict__ zonal,
                                              const S* __restrict__ c_plus,
                                              const S* __restrict__ c_minus, const S inv_radius,
                                              const S* __restrict__ mean, G* __restrict__ out) {
    const long long i = THREAD, nn = PT_N * PT_N;
    if (i >= (PT_K + 1) * nn) return;
    const int lm = (int)(i % nn);
    const Horizontal<PT_STATE> h{inv_lap, zonal, c_plus, c_minus, inv_radius};
    spectral_fields<PT_K, PT_N>((int)(i / nn), lm / PT_N, lm % PT_N, x, h, mean, out);
}

// levels [7, K]: thickness, interface, alpha, ratio, Tb - T_ref, Tb[k] - Tb[k-1],
// and (relaxation) ln(sigma / p0); power [K]; rate = 0: no relaxation
extern "C" __global__ void pt_column_terms(
    const long long points, const G* __restrict__ in, const G* __restrict__ inv_coslat,
    const G* __restrict__ coriolis, const G* __restrict__ levels, const G r_dry, const G kappa,
    const G t_ref, const G* __restrict__ rate, const G* __restrict__ warm,
    const G* __restrict__ stability, const G* __restrict__ power, const G relax_kappa,
    const G t_min, G* __restrict__ out) {
    const long long i = THREAD;
    if (i >= points) return;
    const Column<PT_GRID> c{inv_coslat, coriolis, levels, levels + PT_K, levels + 2 * PT_K,
                            levels + 3 * PT_K, levels + 4 * PT_K, levels + 5 * PT_K, r_dry, kappa,
                            t_ref};
    const Relaxation<PT_GRID> relax{rate, warm, stability, levels + 6 * PT_K, power, relax_kappa,
                                    t_min};
    column_terms<PT_K>(i, points, in, c, relax, out);
}

// The same for anomalies. relaxation [4, K, nlat] then [K]: k_T, a - Tb, a, b,
// T_min - Tb (AnomalyRelaxation); 0: none
extern "C" __global__ void pt_anomaly_column_terms(
    const long long points, const G* __restrict__ in, const G* __restrict__ inv_coslat,
    const G* __restrict__ coriolis, const G* __restrict__ levels, const G r_dry, const G kappa,
    const G t_ref, const G* __restrict__ relaxation, const G relax_kappa, const int nlat,
    const int nlon, G* __restrict__ out) {
    const long long i = THREAD;
    if (i >= points) return;
    const Column<PT_GRID> c{inv_coslat, coriolis, levels, levels + PT_K, levels + 2 * PT_K,
                            levels + 3 * PT_K, levels + 4 * PT_K, levels + 5 * PT_K, r_dry, kappa,
                            t_ref};
    const int n = PT_K * nlat;
    const AnomalyRelaxation<PT_GRID> relax{relaxation, relaxation + n, relaxation + 2 * n,
                                           relaxation + 3 * n, relaxation + 4 * n, relax_kappa,
                                           nlat, nlon};
    column_terms<PT_K>(i, points, in, c, relax, out);
}

extern "C" __global__ void pt_advance(
    const S* __restrict__ prev, const S* __restrict__ curr, const G* __restrict__ a,
    const double* __restrict__ extra, const S* __restrict__ zonal, const S* __restrict__ c_plus,
    const S* __restrict__ c_minus, const S inv_radius, const int cut, const S* __restrict__ c_l,
    const S* __restrict__ hydro, const S* __restrict__ tau, const S* __restrict__ nu,
    const S* __restrict__ inverse, const S* __restrict__ rate, const S* __restrict__ factor,
    const S* __restrict__ lagged, const S* __restrict__ surface, const S rt_ref, const S dt,
    const S raw_nu, const S raw_alpha, S* __restrict__ new_prev, S* __restrict__ new_curr) {
    const long long lm = THREAD;
    if (lm >= PT_N * PT_N) return;
    const Horizontal<PT_STATE> h{nullptr, zonal, c_plus, c_minus, inv_radius};
    const Implicit<PT_STATE> s{cut,    c_l,    hydro,   tau,    nu, inverse, rate,
                               factor, lagged, surface, rt_ref, dt, raw_nu,  raw_alpha};
    advance<PT_K, PT_N>((int)lm / PT_N, (int)lm % PT_N, prev, curr, a, extra, h, s, new_prev,
                        new_curr);
}
