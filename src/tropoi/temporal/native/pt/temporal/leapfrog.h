// One semi-implicit leapfrog step of the dry primitive equations, as three
// pointwise stages around the two spherical-harmonic transforms
// (tropoi.temporal): spectral_fields, synthesis, column_terms, analysis,
// advance. SEMI_IMPLICIT.md derives the scheme; section 10 states this form.
//
// The step advances dX/dt = N(X) + L X - R X with L and the centred damping R
// implicit. The explicit part N = (full tendency) - L X is written out here,
// without forming either: with T' = T - T_ref, A = V . grad(ln p_s) and
// G = delta + A,
//
//     N_zeta  = curl F,        N_delta = div F - lap(|V|^2 / 2 + Phi_s)
//     F       = -(zeta + f) k x V - sdot dV/dsigma - R_d T' grad(ln p_s)
//     N_T     = -V . grad T - sdot dT/dsigma
//               + kappa (T' (omega/p)(G, A) + T_ref (omega/p)(A, A))
//     N_lnps  = -sum_k A_k Dsigma_k
//
// Stacks are [row][l][m] complex, interleaved, with the state's rows
// zeta[K], delta[K], T[K], ln p_s. Grid fields are [field][point].
#pragma once
#include "pt/portable.h"

namespace pt {
namespace temporal {

struct cplx {
    real re, im;
};
PT_HD cplx operator+(cplx a, cplx b) { return {a.re + b.re, a.im + b.im}; }
PT_HD cplx operator-(cplx a, cplx b) { return {a.re - b.re, a.im - b.im}; }
PT_HD cplx operator*(real r, cplx a) { return {r * a.re, r * a.im}; }
PT_HD cplx times_i(real r, cplx a) { return {-(r * a.im), r * a.re}; }
PT_HD cplx load(const double* a, long long i) { return {real(a[2 * i]), real(a[2 * i + 1])}; }
PT_HD void store(double* a, long long i, cplx v) {
    a[2 * i] = v.re.v;
    a[2 * i + 1] = v.im.v;
}

struct Horizontal {
    const double* inv_lap;  // [N]     1 / (-l (l + 1) / R^2), 0 at l = 0
    const double* zonal;    // [N]     m / R
    const double* c_plus;   // [N, N]  C+_lm and C-_lm of sin(theta) d/dtheta
    const double* c_minus;  // [N, N]
    double inv_radius;
};

// Stage 1: state -> coefficients of the 7K + 3 synthesized fields:
// u cos(lat), v cos(lat), zeta, delta, T, (1/R) dT/dlambda,
// (1/R) sin(theta) dT/dtheta (K each), the same two derivatives of ln p_s,
// ln p_s. Index k = K stands for the ln p_s fields.
template <int K, int N>
PT_HD void spectral_fields(int k, int l, int m, const double* x, const Horizontal& h,
                           double* out) {
    const long long nn = (long long)N * N;
    const int lm = l * N + m;
    // (1/R) sin(theta) d/dtheta of row r, its degree-l' entry scaled by w[l']
    auto meridional = [&](int r, const double* w) -> cplx {
        cplx s;
        if (l > 0) {
            const real c(h.c_plus[lm - N]);
            s = (w ? c * real(w[l - 1]) : c) * load(x, r * nn + lm - N);
        }
        if (l < N - 1) {
            const real c(h.c_minus[lm + N]);
            s = s + (w ? c * real(w[l + 1]) : c) * load(x, r * nn + lm + N);
        }
        return real(h.inv_radius) * s;
    };
    auto put = [&](int f, cplx v) { store(out, f * nn + lm, v); };
    const real zonal(h.zonal[m]), inv_lap(h.inv_lap[l]);
    if (k == K) {
        const cplx q = load(x, 3 * K * nn + lm);
        put(7 * K, times_i(zonal, q));
        put(7 * K + 1, meridional(3 * K, nullptr));
        put(7 * K + 2, q);
        return;
    }
    const cplx zeta = load(x, k * nn + lm), delta = load(x, (K + k) * nn + lm),
               t = load(x, (2 * K + k) * nn + lm);
    put(k, meridional(k, h.inv_lap) + times_i(zonal, inv_lap * delta));
    put(K + k, times_i(zonal, inv_lap * zeta) - meridional(K + k, h.inv_lap));
    put(2 * K + k, zeta);
    put(3 * K + k, delta);
    put(4 * K + k, t);
    put(5 * K + k, times_i(zonal, t));
    put(6 * K + k, meridional(2 * K + k, nullptr));
}

struct Column {
    const double* inv_coslat;  // [points]
    const double* coriolis;    // [points]  f
    const double* thickness;   // [K]  Dsigma
    const double* interface;   // [K]  sigma at the top of layer k
    const double* alpha;       // [K]  Simmons-Burridge alpha
    const double* ratio;       // [K]  ln(sigma_{k+1/2} / sigma_{k-1/2}) / Dsigma, 0 at the top
    double r_dry, kappa, t_ref;
};

// Held-Suarez Newtonian relaxation -k_T (T - T_eq) (temporal.tendencies.
// held_suarez), evaluated with the columns because it reads the same fields.
// rate = nullptr: none.
struct Relaxation {
    const double* rate;       // [K, points]  k_T
    const double* warm;       // [points]     T_max - DT_y sin^2(lat)
    const double* stability;  // [points]     Dtheta_z cos^2(lat)
    const double* log_ratio;  // [K]          ln(sigma_k / p0)
    const double* power;      // [K]          (sigma_k / p0)^kappa
    double kappa, t_min;
};

// Stage 2: the explicit terms of one column. in: the synthesized fields; out:
// F_east / cos(lat), F_north / cos(lat), N_T, |V|^2 / 2 (K each), N_lnps.
template <int K>
PT_HD void column_terms(long long i, long long points, const double* in, const Column& c,
                        const Relaxation& relax, double* out) {
    auto field = [&](int f, int k) -> real { return real(in[(f * K + k) * points + i]); };
    auto put = [&](int f, int k, real v) { out[(f * K + k) * points + i] = v.v; };
    const real ic(c.inv_coslat[i]), f(c.coriolis[i]), r_dry(c.r_dry), kappa(c.kappa),
        t_ref(c.t_ref), half(0.5);
    const real q_lam = field(7, 0), q_snt = real(in[(7 * K + 1) * points + i]),
               q = real(in[(7 * K + 2) * points + i]);
    real u[K], v[K], t[K], a[K], g[K], total, total_a;
    for (int k = 0; k < K; ++k) {
        u[k] = field(0, k) * ic;
        v[k] = field(1, k) * ic;
        t[k] = field(4, k);
        a[k] = (u[k] * q_lam - v[k] * q_snt) * ic;
        g[k] = field(3, k) + a[k];
        total = total + real(c.thickness[k]) * g[k];
        total_a = total_a + real(c.thickness[k]) * a[k];
    }
    const real growth = relax.rate ? exp(real(relax.kappa) * q) : real(0.0);
    real above, above_a, sdot;  // the sums over the layers above k, and sigma-dot at its top
    for (int k = 0; k < K; ++k) {
        const real thickness(c.thickness[k]);
        const real below = above + thickness * g[k];
        const real sdot_below = k < K - 1 ? real(c.interface[k + 1]) * total - below : real(0.0);
        real du, dv, dt;  // 2 Dsigma sigma-dot d/dsigma
        if (k < K - 1) {
            du = sdot_below * (u[k + 1] - u[k]);
            dv = sdot_below * (v[k + 1] - v[k]);
            dt = sdot_below * (t[k + 1] - t[k]);
        }
        if (k > 0) {
            du = du + sdot * (u[k] - u[k - 1]);
            dv = dv + sdot * (v[k] - v[k - 1]);
            dt = dt + sdot * (t[k] - t[k - 1]);
        }
        const real w = half / thickness, ratio(c.ratio[k]), alpha(c.alpha[k]);
        const real t_dev = t[k] - t_ref;
        const real omega = (a[k] - ratio * above) - alpha * g[k];
        const real omega_a = (a[k] - ratio * above_a) - alpha * a[k];
        const real eta = field(2, k) + f, rt = r_dry * t_dev * ic;
        real heating = (v[k] * field(6, k) - u[k] * field(5, k)) * ic - w * dt +
                       kappa * (t_dev * omega + t_ref * omega_a);
        if (relax.rate) {
            const real warm(relax.warm[i]), stability(relax.stability[i]);
            const real t_eq = maximum(
                real(relax.t_min), (warm - stability * (real(relax.log_ratio[k]) + q)) *
                                       (real(relax.power[k]) * growth));
            heating = heating - real(relax.rate[k * points + i]) * (t[k] - t_eq);
        }
        put(0, k, (eta * v[k] - w * du - rt * q_lam) * ic);
        put(1, k, (rt * q_snt - eta * u[k] - w * dv) * ic);
        put(2, k, heating);
        put(3, k, half * (u[k] * u[k] + v[k] * v[k]));
        above = below;
        above_a = above_a + thickness * a[k];
        sdot = sdot_below;
    }
    put(4, 0, -total_a);
}

struct Implicit {
    int cut;                // highest degree of the explicit terms and of L's T and ln p_s rows
    const double* c_l;      // [N]          l (l + 1) / R^2
    const double* hydro;    // [K, K]       Phi = G T, upper triangular
    const double* tau;      // [K, K]       adiabatic conversion, lower triangular
    const double* nu;       // [K]
    const double* inverse;  // [N, K, K]    M_l^-1
    const double* rate;     // [3K + 1, N]  centred damping R (0: none)
    const double* factor;   // [3K + 1, N]  1 / (1 + dt R)
    const double* lagged;   // [3K + 1, N]  factor of the damping applied after the solve (1: none)
    const double* surface;  // [N, N] complex: Phi_s
    double rt_ref, dt, raw_nu, raw_alpha;
};

// Stage 3, for one (l, m): the weak-form curl and divergence of F
// (pt/spatial/curl_div.h), the implicit solve, and the RAW filter. a: the
// analyses of the column terms; extra: further explicit tendencies (physics)
// in the state's layout, or nullptr. Writes the filtered middle level and the
// new one.
template <int K, int N>
PT_HD void advance(int l, int m, const double* prev, const double* curr, const double* a,
                   const double* extra, const Horizontal& h, const Implicit& s, double* new_prev,
                   double* new_curr) {
    const long long nn = (long long)N * N;
    const int lm = l * N + m;
    if (m > l) {
        for (int r = 0; r < 3 * K + 1; ++r) {
            store(new_prev, r * nn + lm, cplx());
            store(new_curr, r * nn + lm, cplx());
        }
        return;
    }
    const bool kept = l <= s.cut;
    const real mask(kept ? 1.0 : 0.0), dt(s.dt), two_dt = real(2.0) * dt;
    auto analysis = [&](int f, int k, int o) -> cplx { return load(a, (f * K + k) * nn + o); };
    auto coupled = [&](int f, int k) -> cplx {
        cplx x = real(h.c_plus[lm]) * analysis(f, k, lm + N);
        if (l > 0) x = x + real(h.c_minus[lm]) * analysis(f, k, lm - N);
        return real(h.inv_radius) * x;
    };
    auto further = [&](int r) -> cplx { return extra ? load(extra, r * nn + lm) : cplx(); };
    auto of = [&](const double* table, int r) -> real { return real(table[r * N + l]); };
    auto finish = [&](int r, cplx next) {
        next = of(s.lagged, r) * next;
        const cplx c = load(curr, r * nn + lm);
        const cplx d = real(s.raw_nu) * ((load(prev, r * nn + lm) - real(2.0) * c) + next);
        store(new_prev, r * nn + lm, c + real(s.raw_alpha) * d);
        store(new_curr, r * nn + lm, next - (real(1.0) - real(s.raw_alpha)) * d);
    };
    const real c_l(s.c_l[l]), zonal(h.zonal[m]);
    cplx n_t[K], t_star[K], rhs[K], d_bar[K];
    const cplx q_prev = load(prev, 3 * K * nn + lm);
    const cplx n_q = (kept ? analysis(4, 0, lm) : cplx()) + further(3 * K);
    const cplx q_star = of(s.factor, 3 * K) * (q_prev + dt * n_q);
    for (int k = 0; k < K; ++k) {
        n_t[k] = (kept ? analysis(2, k, lm) : cplx()) + further(2 * K + k);
        t_star[k] = of(s.factor, 2 * K + k) * (load(prev, (2 * K + k) * nn + lm) + dt * n_t[k]);
    }
    const cplx surface = c_l * load(s.surface, lm);
    for (int k = 0; k < K; ++k) {
        cplx n_zeta = further(k), n_delta = further(K + k);
        if (kept && l > 0) {
            n_zeta = n_zeta + (times_i(zonal, analysis(1, k, lm)) - coupled(0, k));
            n_delta = n_delta + ((times_i(zonal, analysis(0, k, lm)) + coupled(1, k)) +
                                 c_l * analysis(3, k, lm)) + surface;
        }
        cplx phi = (mask * real(s.rt_ref)) * q_star;
        for (int j = k; j < K; ++j) phi = phi + real(s.hydro[k * K + j]) * t_star[j];
        rhs[k] = load(prev, (K + k) * nn + lm) + dt * (n_delta + c_l * phi);
        const cplx zeta = load(prev, k * nn + lm);
        finish(k, zeta + (two_dt * of(s.factor, k)) * (n_zeta - of(s.rate, k) * zeta));
    }
    cplx mass;
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < K; ++j)
            d_bar[k] = d_bar[k] + real(s.inverse[((long long)l * K + k) * K + j]) * rhs[j];
        mass = mass + real(s.nu[k]) * d_bar[k];
    }
    for (int k = 0; k < K; ++k) {
        cplx conversion;
        for (int j = 0; j <= k; ++j) conversion = conversion + real(s.tau[k * K + j]) * d_bar[j];
        const cplx t = load(prev, (2 * K + k) * nn + lm);
        finish(2 * K + k, t + (two_dt * of(s.factor, 2 * K + k)) *
                                  ((n_t[k] - mask * conversion) - of(s.rate, 2 * K + k) * t));
        finish(K + k, real(2.0) * d_bar[k] - load(prev, (K + k) * nn + lm));
    }
    finish(3 * K, q_prev + (two_dt * of(s.factor, 3 * K)) *
                               ((n_q - mask * mass) - of(s.rate, 3 * K) * q_prev));
}

}  // namespace temporal
}  // namespace pt
