// Sigma-coordinate column operators of the primitive-equation tendency
// (tropoi.spatial): the portable C++ statement of the operators of
// tropoi/spatial/sigma_coordinate.py, operation for operation.
//
// The Python functions there stay the public API and the numerical reference.
// This header evaluates the same expressions in the same order on one column
// (one grid point, or one spectral coefficient for the hydrostatic recursion),
// so a GPU or CPU driver reproduces the CuPy path bit for bit:
//
// * every sum over levels uses the canonical level-axis orders of
//   pt/numerics/level_sums.h (CuPy's sum(axis=0) and cumsum(axis=0));
// * every product is one rounded multiplication (pt/portable.h; no FMA);
// * the vertical-grid coefficients are NOT recomputed here: the caller passes
//   the values SigmaGrid holds and the Python-float products the Python
//   operators form from them (SigmaCoefficients);
// * structural boundaries are kept as the Python operators build them: the
//   top interface sigma-velocity is weighted[0] * 0.0 (the "exact zero" row,
//   with the sign IEEE gives it), the bottom one total - total, the top-level
//   omega/p has no beta term, and the geopotential recursion starts from the
//   surface value and never computes the sigma = 0 interface.
//
// Complex spectral coefficients (the hydrostatic recursion) are pairs of
// doubles. A real scalar c times a complex z is evaluated as CuPy evaluates
// a Python float times a complex128 array: the scalar is promoted to the
// complex (c, 0.0) and multiplied as (lr rr - li ri, lr ri + li rr), each
// product rounded. This was measured bitwise against CuPy 13.4.1 and 14.0.1
// (tests/test_sigma_column_native.py); it differs from (c a, c b) in the sign
// of zero parts.
#pragma once
#include "pt/portable.h"
#include "pt/numerics/level_sums.h"

namespace pt {
namespace spatial {

// Coefficients of a K-level SigmaGrid, in one array of 6K + 1 doubles:
//   thickness[K]          Dsigma_k                                (SigmaGrid.thickness)
//   interfaces[K + 1]     sigma_{k-1/2}, 0.0 .. 1.0               (SigmaGrid.interfaces)
//   alpha[K]              alpha_k                                 (SigmaGrid.alpha)
//   beta_over_dsig[K]     interface_log_ratios[k] / thickness[k]  ([0] unused: never read)
//   two_dsig[K]           2.0 * thickness[k]
//   r_beta[K]             r_dry * interface_log_ratios[k]         ([0] unused: never read)
// and r_alpha[K] = r_dry * alpha[k] after them (7K + 1 doubles in all).
struct SigmaCoefficients {
    int K;
    const double* thickness;
    const double* interfaces;
    const double* alpha;
    const double* beta_over_dsig;
    const double* two_dsig;
    const double* r_beta;
    const double* r_alpha;
    PT_HD SigmaCoefficients(int K_, const double* c)
        : K(K_), thickness(c), interfaces(c + K_), alpha(c + 2 * K_ + 1),
          beta_over_dsig(c + 3 * K_ + 1), two_dsig(c + 4 * K_ + 1), r_beta(c + 5 * K_ + 1),
          r_alpha(c + 6 * K_ + 1) {}
};

PT_HD constexpr int sigma_coefficient_count(int K) { return 7 * K + 1; }

// Level-major (K, N) arrays of one column j.
struct GridColumns {
    long long N;
    const double* g_full;       // G = delta + V . grad ln p_s
    const double* v_grad_lnps;  // A = V . grad ln p_s
    const double* u;
    const double* v;
    const double* temperature;
};

struct GridOutputs {
    double* dlnps_dt;      // (N)
    double* sigma_dot;     // (K + 1, N)
    double* omega_over_p;  // (K, N)
    double* adv_u;         // (K, N): vertical_advection(sigma_dot, u)
    double* adv_v;
    double* adv_t;
};

// vertical_advection of one field X of column j, given the column's interface
// sigma-velocity sd(k) (k = 0..K):
//   out[k] = [sd(k+1) (X[k+1] - X[k]) + sd(k) (X[k] - X[k-1])] / (2 Dsigma_k),
// the lower term first, each term present only where its interface is
// interior; K = 1 gives X * 0.0.
template <class SigmaDot>
PT_HD void vertical_advection_column(const SigmaCoefficients& c, long long N, long long j,
                                     const double* X, SigmaDot sd, double* out) {
    const int K = c.K;
    if (K == 1) {
        out[j] = (real(X[j]) * real(0.0)).v;
        return;
    }
    real above(0.0), here(X[j]);
    for (int k = 0; k < K; ++k) {
        real acc;
        if (k < K - 1) {
            const real below(X[(long long)(k + 1) * N + j]);
            acc = sd(k + 1) * (below - here);
            if (k > 0) acc = acc + sd(k) * (here - above);
            out[(long long)k * N + j] = (acc / real(c.two_dsig[k])).v;
            above = here;
            here = below;
        } else {
            acc = sd(k) * (here - above);
            out[(long long)k * N + j] = (acc / real(c.two_dsig[k])).v;
        }
    }
}

// The grid-point operators of column j, as _tendency_batched calls them:
// column_mass_tendency, interface_sigma_dot, omega_over_p and the three
// vertical advections (u, v, T). CAP >= K is the scratch capacity.
template <int CAP>
PT_HD void grid_column(const SigmaCoefficients& c, const GridColumns& in, const GridOutputs& out,
                       long long j) {
    const int K = c.K;
    const long long N = in.N;
    // weighted[k] = Dsigma_k * G_k (_thickness_weighted)
    real p[CAP];
    for (int k = 0; k < K; ++k)
        p[k] = real(c.thickness[k]) * real(in.g_full[(long long)k * N + j]);
    const real w0 = p[0];
    // column_mass_tendency: -(weighted.sum(axis=0))
    out.dlnps_dt[j] = (-level_sum(K, [&](int k) { return p[k]; })).v;
    // partial = weighted.cumsum(axis=0)
    level_inclusive_scan(p, K);
    const real total = p[K - 1];
    // interface_sigma_dot: row 0 = weighted[0] * 0.0; rows 1..K-1 =
    // interfaces[k] * total - partial[k-1]; row K = total - total.
    auto sd = [&](int k) -> real {
        if (k == 0) return w0 * real(0.0);
        if (k == K) return total - total;
        return real(c.interfaces[k]) * total - p[k - 1];
    };
    for (int k = 0; k <= K; ++k) out.sigma_dot[(long long)k * N + j] = sd(k).v;
    // omega_over_p: row 0 = A_0 - alpha_0 G_0; row k = (A_k - (beta_k /
    // Dsigma_k) partial[k-1]) - alpha_k G_k.
    for (int k = 0; k < K; ++k) {
        const long long i = (long long)k * N + j;
        const real A(in.v_grad_lnps[i]), G(in.g_full[i]);
        real wp = A;
        if (k > 0) wp = wp - real(c.beta_over_dsig[k]) * p[k - 1];
        out.omega_over_p[i] = (wp - real(c.alpha[k]) * G).v;
    }
    vertical_advection_column(c, N, j, in.u, sd, out.adv_u);
    vertical_advection_column(c, N, j, in.v, sd, out.adv_v);
    vertical_advection_column(c, N, j, in.temperature, sd, out.adv_t);
}

// A real scalar times a complex value, as CuPy evaluates python_float *
// complex128 (the scalar promoted to (s, 0.0)).
struct cplx {
    real re, im;
};
PT_HD cplx scale_left(real s, cplx z) {
    const real zero(0.0);
    return cplx{s * z.re - zero * z.im, s * z.im + zero * z.re};
}
// complex128 * 0.0 (the scalar on the right): (a 0 - b 0, a 0 + b 0).
PT_HD cplx times_zero(cplx z) {
    const real zero(0.0);
    return cplx{z.re * zero - z.im * zero, z.re * zero + z.im * zero};
}
PT_HD cplx operator+(cplx a, cplx b) { return cplx{a.re + b.re, a.im + b.im}; }

// hydrostatic_geopotential of spectral coefficient j (complex, interleaved
// re/im; level-major (K, M) arrays of complex values):
//   phi_below[K-1] = T[K-1] * 0.0 + phi_s
//   phi_below[k-1] = phi_below[k] + (r beta_k) T[k],  k = K-1 .. 1
//   phi_full[k]    = phi_below[k] + (r alpha_k) T[k]
PT_HD void hydrostatic_column(const SigmaCoefficients& c, long long M, long long j,
                              const double* T, const double* phi_s, double* phi_full,
                              double* phi_below) {
    const int K = c.K;
    auto load = [&](const double* a, long long i) { return cplx{real(a[2 * i]), real(a[2 * i + 1])}; };
    auto store = [&](double* a, long long i, cplx z) {
        a[2 * i] = z.re.v;
        a[2 * i + 1] = z.im.v;
    };
    cplx t = load(T, (long long)(K - 1) * M + j);
    cplx below = times_zero(t) + load(phi_s, j);
    for (int k = K - 1; k >= 0; --k) {
        const long long i = (long long)k * M + j;
        store(phi_below, i, below);
        store(phi_full, i, below + scale_left(real(c.r_alpha[k]), t));
        if (k > 0) {
            below = below + scale_left(real(c.r_beta[k]), t);
            t = load(T, (long long)(k - 1) * M + j);
        }
    }
}

}  // namespace spatial
}  // namespace pt
