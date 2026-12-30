// Weak-form curl and divergence of a tangent vector field in spectral space
// (tropoi.spatial): the one statement of the coupling step of
// SpectralOperators.vector_curl_div_spectral (derivation in
// tropoi/temporal/tendencies/PRIMITIVE_EQUATIONS.md, section 8a).
//
// With a and b the analyses of F_east / cos(lat) and F_north / cos(lat),
//
//     div_lm  = i (m/R) a_lm + (1/R) (S^T b)_lm
//     curl_lm = i (m/R) b_lm - (1/R) (S^T a)_lm
//     (S^T x)_lm = C+_lm x_{l+1,m} + C-_lm x_{l-1,m}
//
// for 0 <= m <= l < n. a and b extend one degree further (n + 1 rows and
// columns), because the row l = n - 1 reads x_{n,m}. Entries with m > l, or
// with l or m above the truncation cut, are +0.
//
// Arithmetic: m/R, C+, C- and 1/R are the caller's values, never recomputed
// here, and every product is one rounded multiplication (pt/portable.h). Each
// real part of an output is a sum of three terms. The coupling terms take the
// most operations: the product, the sum of the two, the multiplication by 1/R
// and the final sum. So an output differs from the exact value for the given
// coefficients by at most gamma_4 = 4u / (1 - 4u) times the sum of the
// magnitudes of its three terms (u = 2^-53).
#pragma once
#include "pt/portable.h"

namespace pt {
namespace spatial {

struct CurlDivInputs {
    int n;                   // degrees (and orders) of the output, l_max + 1
    int cut;                 // highest degree and order kept (n - 1: all)
    const double* zonal;     // [n]     m / R
    const double* c_plus;    // [n, n]  C+_lm, with its true value at l = n - 1
    const double* c_minus;   // [n, n]  C-_lm
    double inv_radius;       // 1 / R
    const double* east;      // [K, n + 1, n + 1] complex, interleaved: a
    const double* north;     // the same: b
};

// Coefficient (l, m) of level k; curl and div are [K, n, n] complex,
// interleaved.
PT_HD void curl_div_coefficient(const CurlDivInputs& in, long long k, int l, int m, double* curl,
                                double* div) {
    const long long n = in.n, w = n + 1;
    const long long o = 2 * ((k * n + l) * n + m);
    if (m > l || l > in.cut || m > in.cut) {
        curl[o] = curl[o + 1] = div[o] = div[o + 1] = 0.0;
        return;
    }
    const long long i = 2 * ((k * w + l) * w + m);
    const real zero(0.0), z(in.zonal[m]), r(in.inv_radius);
    const real cp(in.c_plus[l * n + m]), cm(in.c_minus[l * n + m]);
    // (1/R) S^T x, one real part at a time (part = 0 or 1)
    auto coupled = [&](const double* x, int part) -> real {
        real s = cp * real(x[i + 2 * w + part]);
        if (l > 0) s = s + cm * real(x[i - 2 * w + part]);
        return r * s;
    };
    // i z x = (0 - z Im x, 0 + z Re x): the zeros only settle the sign of a
    // zero result, so that a zero field gives +0
    const real a_re(in.east[i]), a_im(in.east[i + 1]), b_re(in.north[i]), b_im(in.north[i + 1]);
    div[o] = ((zero - z * a_im) + coupled(in.north, 0)).v;
    div[o + 1] = ((zero + z * a_re) + coupled(in.north, 1)).v;
    curl[o] = ((zero - z * b_im) - coupled(in.east, 0)).v;
    curl[o + 1] = ((zero + z * b_re) - coupled(in.east, 1)).v;
}

}  // namespace spatial
}  // namespace pt
