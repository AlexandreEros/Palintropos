// Backward-Euler vertical diffusion of a column (tropoi.physics).
//
// The canonical implementation of tropoi.physics.boundary_layer.
// implicit_column_diffusion: for layer masses m_k (kg m^-2), interface
// conductances g_k (kg m^-2 s^-1) between layers k and k+1, an optional
// conductance g_b from the lowest layer to a surface value of zero, and a
// window w (s), the new values q' solve
//
//     m_k (q'_k - q_k) = w [ g_{k-1} (q'_{k-1} - q'_k) + g_k (q'_{k+1} - q'_k) ]
//                        (- w g_b q'_{K-1} in the lowest layer),
//
// a symmetric, strictly diagonally dominant M-matrix system (m_k > 0,
// g >= 0) eliminated by pt::thomas without pivoting. The matrix is assembled
// once per column and shared by every right-hand side (u and v share it).
//
// Arrays are level-major: element (k, j) of a field of N columns is at
// k * N + j; right-hand side r of nrhs starts at r * K * N.
#pragma once
#include "pt/numerics/thomas.h"
#include "pt/portable.h"

namespace pt {
namespace physics {

// One column j. CAP bounds K (scratch arrays live on the stack). Returns
// nonzero if K is out of range.
template <int CAP>
PT_HD int implicit_column_diffusion(const int K, const long long N, const long long j,
                                    const int nrhs, const double* q, const double* mass,
                                    const double* conductance, const double* bottom,
                                    const double window, double* out) {
    if (K < 1 || K > CAP) return 1;
    real lower[CAP], diag[CAP], upper[CAP], rhs[CAP], cprime[CAP], x[CAP];
    const real w(window);
    for (int k = 0; k < K; ++k) {
        const real g_above = k > 0 ? real(conductance[(long long)(k - 1) * N + j]) : real(0.0);
        const real g_below = k < K - 1 ? real(conductance[(long long)k * N + j])
                                       : (bottom ? real(bottom[j]) : real(0.0));
        diag[k] = real(mass[(long long)k * N + j]) + w * (g_above + g_below);
        if (k < K - 1) {
            const real off = -(w * real(conductance[(long long)k * N + j]));
            lower[k] = off;
            upper[k] = off;
        }
    }
    for (int r = 0; r < nrhs; ++r) {
        const double* qr = q + (long long)r * K * N;
        double* outr = out + (long long)r * K * N;
        for (int k = 0; k < K; ++k)
            rhs[k] = real(mass[(long long)k * N + j]) * real(qr[(long long)k * N + j]);
        thomas<CAP>(K, lower, diag, upper, rhs, cprime, x);
        for (int k = 0; k < K; ++k) outr[(long long)k * N + j] = x[k].v;
    }
    return 0;
}

}  // namespace physics
}  // namespace pt
