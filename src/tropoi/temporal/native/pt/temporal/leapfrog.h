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
//
// Number types: S, of the spectral state and its update; G, of the synthesized
// fields, the columns and the analyses. Both are pt::real by default. With
// FP32 grid fields, T and ln p_s are anomalies there, T' = T - Tb(sigma) and
// q' = ln p_s - qb, about FP64 constants (Relax::anomaly below); with an FP32
// state they are anomalies in the state too. The references enter only as
// differences formed in FP64: Tb - T_ref, Tb[k] - Tb[k-1], T_eq - Tb.
// SEMI_IMPLICIT.md, section 11.
#pragma once
#include "pt/portable.h"
#include "pt/single.h"

namespace pt {
namespace temporal {

template <class R>
struct cplx {
    R re, im;
};
template <class R>
PT_HD cplx<R> operator+(cplx<R> a, cplx<R> b) { return {a.re + b.re, a.im + b.im}; }
template <class R>
PT_HD cplx<R> operator-(cplx<R> a, cplx<R> b) { return {a.re - b.re, a.im - b.im}; }
template <class R>
PT_HD cplx<R> operator*(R r, cplx<R> a) { return {r * a.re, r * a.im}; }
template <class R>
PT_HD cplx<R> times_i(R r, cplx<R> a) { return {-(r * a.im), r * a.re}; }
// Entry i of an interleaved array of either type, as a number of type R.
template <class R, class T>
PT_HD cplx<R> load(const T* a, long long i) { return {R(a[2 * i]), R(a[2 * i + 1])}; }
template <class R, class T>
PT_HD void store(T* a, long long i, cplx<R> v) {
    a[2 * i] = (T)v.re.v;
    a[2 * i + 1] = (T)v.im.v;
}

template <class R>
struct Horizontal {
    typedef typename stored<R>::type T;
    const T* inv_lap;  // [N]     1 / (-l (l + 1) / R^2), 0 at l = 0
    const T* zonal;    // [N]     m / R
    const T* c_plus;   // [N, N]  C+_lm and C-_lm of sin(theta) d/dtheta
    const T* c_minus;  // [N, N]
    T inv_radius;
};

// Stage 1: state -> coefficients of the 7K + 3 synthesized fields:
// u cos(lat), v cos(lat), zeta, delta, T, (1/R) dT/dlambda,
// (1/R) sin(theta) dT/dtheta (K each), the same two derivatives of ln p_s,
// ln p_s. Index k = K stands for the ln p_s fields. mean [K + 1]: the (0, 0)
// coefficients of Tb and qb, subtracted from a full state before its fields
// are narrowed; nullptr: none (full fields, or a state of anomalies).
template <int K, int N, class S, class T>
PT_HD void spectral_fields(int k, int l, int m, const typename stored<S>::type* x,
                           const Horizontal<S>& h, const typename stored<S>::type* mean, T* out) {
    const long long nn = (long long)N * N;
    const int lm = l * N + m;
    // (1/R) sin(theta) d/dtheta of row r, its degree-l' entry scaled by w[l']
    auto meridional = [&](int r, const typename stored<S>::type* w) -> cplx<S> {
        cplx<S> s;
        if (l > 0) {
            const S c(h.c_plus[lm - N]);
            s = (w ? c * S(w[l - 1]) : c) * load<S>(x, r * nn + lm - N);
        }
        if (l < N - 1) {
            const S c(h.c_minus[lm + N]);
            s = s + (w ? c * S(w[l + 1]) : c) * load<S>(x, r * nn + lm + N);
        }
        return S(h.inv_radius) * s;
    };
    auto put = [&](int f, cplx<S> v) { store(out, f * nn + lm, v); };
    const S zonal(h.zonal[m]), inv_lap(h.inv_lap[l]);
    if (k == K) {
        cplx<S> q = load<S>(x, 3 * K * nn + lm);
        put(7 * K, times_i(zonal, q));
        put(7 * K + 1, meridional(3 * K, nullptr));
        if (mean && lm == 0) q.re = q.re - S(mean[K]);
        put(7 * K + 2, q);
        return;
    }
    const cplx<S> zeta = load<S>(x, k * nn + lm), delta = load<S>(x, (K + k) * nn + lm);
    cplx<S> t = load<S>(x, (2 * K + k) * nn + lm);
    put(k, meridional(k, h.inv_lap) + times_i(zonal, inv_lap * delta));
    put(K + k, times_i(zonal, inv_lap * zeta) - meridional(K + k, h.inv_lap));
    put(2 * K + k, zeta);
    put(3 * K + k, delta);
    put(5 * K + k, times_i(zonal, t));
    put(6 * K + k, meridional(2 * K + k, nullptr));
    if (mean && lm == 0) t.re = t.re - S(mean[k]);
    put(4 * K + k, t);
}

template <class R>
struct Column {
    typedef typename stored<R>::type T;
    const T* inv_coslat;  // [points]
    const T* coriolis;    // [points]  f
    const T* thickness;   // [K]  Dsigma
    const T* interface;   // [K]  sigma at the top of layer k
    const T* alpha;       // [K]  Simmons-Burridge alpha
    const T* ratio;       // [K]  ln(sigma_{k+1/2} / sigma_{k-1/2}) / Dsigma, 0 at the top
    const T* excess;      // [K]  Tb - T_ref       (anomalies only)
    const T* jump;        // [K]  Tb[k] - Tb[k-1]  (anomalies only)
    T r_dry, kappa, t_ref;
};

// Held-Suarez Newtonian relaxation -k_T (T - T_eq) (temporal.tendencies.
// held_suarez), evaluated with the columns because it reads the same fields.
// rate = nullptr: none. This form reads the full T and ln p_s.
template <class R>
struct Relaxation {
    typedef typename stored<R>::type T;
    static const bool anomaly = false;
    const T* rate;       // [K, points]  k_T
    const T* warm;       // [points]     T_max - DT_y sin^2(lat)
    const T* stability;  // [points]     Dtheta_z cos^2(lat)
    const T* log_ratio;  // [K]          ln(sigma_k / p0)
    const T* power;      // [K]          (sigma_k / p0)^kappa
    T kappa, t_min;

    PT_HD R growth(R q) const { return exp(R(kappa) * q); }
    PT_HD R cooling(long long i, long long points, int k, R t, R q, R growth) const {
        const R w(warm[i]), s(stability[i]);
        const R t_eq = maximum(R(t_min), (w - s * (R(log_ratio[k]) + q)) * (R(power[k]) * growth));
        return R(rate[k * points + i]) * (t - t_eq);
    }
};

// The same for T' and q'. With r_k = sigma_k e^qb / p0 and e = expm1(kappa q'),
// T_eq - Tb = max(T_min - Tb, (a - Tb) + a e - b q' (1 + e)), where
// b = Dtheta_z cos^2(lat) r_k^kappa and
// a = (T_max - DT_y sin^2(lat) - Dtheta_z cos^2(lat) ln r_k) r_k^kappa.
template <class R>
struct AnomalyRelaxation {
    typedef typename stored<R>::type T;
    static const bool anomaly = true;
    const T* rate;     // [K, nlat]  k_T
    const T* excess;   // [K, nlat]  a - Tb
    const T* a;        // [K, nlat]
    const T* b;        // [K, nlat]
    const T* minimum;  // [K]        T_min - Tb
    T kappa;
    int nlat, nlon;

    PT_HD R growth(R q) const { return expm1(R(kappa) * q); }
    PT_HD R cooling(long long i, long long, int k, R t, R q, R e) const {
        const int j = k * nlat + (int)(i / nlon);
        const R t_eq = maximum(R(minimum[k]),
                               R(excess[j]) + (R(a[j]) * e - R(b[j]) * q * (R(1.0) + e)));
        return R(rate[j]) * (t - t_eq);
    }
};

// Stage 2: the explicit terms of one column. in: the synthesized fields; out:
// F_east / cos(lat), F_north / cos(lat), N_T, |V|^2 / 2 (K each), N_lnps.
template <int K, class R, class Relax>
PT_HD void column_terms(long long i, long long points, const typename stored<R>::type* in,
                        const Column<R>& c, const Relax& relax, typename stored<R>::type* out) {
    auto field = [&](int f, int k) -> R { return R(in[(f * K + k) * points + i]); };
    auto put = [&](int f, int k, R v) { out[(f * K + k) * points + i] = v.v; };
    const R ic(c.inv_coslat[i]), f(c.coriolis[i]), r_dry(c.r_dry), kappa(c.kappa),
        t_ref(c.t_ref), half(0.5);
    const R q_lam = field(7, 0), q_snt = R(in[(7 * K + 1) * points + i]),
               q = R(in[(7 * K + 2) * points + i]);
    R u[K], v[K], t[K], a[K], g[K], total, total_a;
    for (int k = 0; k < K; ++k) {
        u[k] = field(0, k) * ic;
        v[k] = field(1, k) * ic;
        t[k] = field(4, k);
        a[k] = (u[k] * q_lam - v[k] * q_snt) * ic;
        g[k] = field(3, k) + a[k];
        total = total + R(c.thickness[k]) * g[k];
        total_a = total_a + R(c.thickness[k]) * a[k];
    }
    const R growth = relax.rate ? relax.growth(q) : R(0.0);
    auto step = [&](int k) -> R {  // T[k] - T[k-1]
        const R d = t[k] - t[k - 1];
        return Relax::anomaly ? d + R(c.jump[k]) : d;
    };
    R above, above_a, sdot;  // the sums over the layers above k, and sigma-dot at its top
    for (int k = 0; k < K; ++k) {
        const R thickness(c.thickness[k]);
        const R below = above + thickness * g[k];
        const R sdot_below = k < K - 1 ? R(c.interface[k + 1]) * total - below : R(0.0);
        R du, dv, dt;  // 2 Dsigma sigma-dot d/dsigma
        if (k < K - 1) {
            du = sdot_below * (u[k + 1] - u[k]);
            dv = sdot_below * (v[k + 1] - v[k]);
            dt = sdot_below * step(k + 1);
        }
        if (k > 0) {
            du = du + sdot * (u[k] - u[k - 1]);
            dv = dv + sdot * (v[k] - v[k - 1]);
            dt = dt + sdot * step(k);
        }
        const R w = half / thickness, ratio(c.ratio[k]), alpha(c.alpha[k]);
        const R t_dev = Relax::anomaly ? t[k] + R(c.excess[k]) : t[k] - t_ref;
        const R omega = (a[k] - ratio * above) - alpha * g[k];
        const R omega_a = (a[k] - ratio * above_a) - alpha * a[k];
        const R eta = field(2, k) + f, rt = r_dry * t_dev * ic;
        R heating = (v[k] * field(6, k) - u[k] * field(5, k)) * ic - w * dt +
                    kappa * (t_dev * omega + t_ref * omega_a);
        if (relax.rate) heating = heating - relax.cooling(i, points, k, t[k], q, growth);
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

template <class R>
struct Implicit {
    typedef typename stored<R>::type T;
    int cut;           // highest degree of the explicit terms and of L's T and ln p_s rows
    const T* c_l;      // [N]          l (l + 1) / R^2
    const T* hydro;    // [K, K]       Phi = G T, upper triangular
    const T* tau;      // [K, K]       adiabatic conversion, lower triangular
    const T* nu;       // [K]
    const T* inverse;  // [N, K, K]    M_l^-1
    const T* rate;     // [3K + 1, N]  centred damping R (0: none)
    const T* factor;   // [3K + 1, N]  1 / (1 + dt R)
    const T* lagged;   // [3K + 1, N]  factor of the damping applied after the solve (1: none)
    const T* surface;  // [N, N] complex: Phi_s
    T rt_ref, dt, raw_nu, raw_alpha;
};

// prev - 2 curr + next. The FP32 form subtracts neighbouring levels first.
PT_HD cplx<real> curvature(cplx<real> p, cplx<real> c, cplx<real> n) {
    return (p - real(2.0) * c) + n;
}
PT_HD cplx<single> curvature(cplx<single> p, cplx<single> c, cplx<single> n) {
    return (p - c) + (n - c);
}

// Stage 3, for one (l, m): the weak-form curl and divergence of F
// (pt/spatial/curl_div.h), the implicit solve, and the RAW filter. a: the
// analyses of the column terms; extra: further explicit tendencies (physics)
// in the state's layout, or nullptr. Writes the filtered middle level and the
// new one. The equations are linear in T and ln p_s and their (0, 0) coefficients
// are neither damped nor differentiated, so they hold for anomalies unchanged.
template <int K, int N, class R, class A>
PT_HD void advance(int l, int m, const typename stored<R>::type* prev,
                   const typename stored<R>::type* curr, const A* a, const double* extra,
                   const Horizontal<R>& h, const Implicit<R>& s, typename stored<R>::type* new_prev,
                   typename stored<R>::type* new_curr) {
    const long long nn = (long long)N * N;
    const int lm = l * N + m;
    if (m > l) {
        for (int r = 0; r < 3 * K + 1; ++r) {
            store(new_prev, r * nn + lm, cplx<R>());
            store(new_curr, r * nn + lm, cplx<R>());
        }
        return;
    }
    const bool kept = l <= s.cut;
    const R mask(kept ? 1.0 : 0.0), dt(s.dt), two_dt = R(2.0) * dt;
    auto analysis = [&](int f, int k, int o) -> cplx<R> {
        return load<R>(a, (f * K + k) * nn + o);
    };
    auto coupled = [&](int f, int k) -> cplx<R> {
        cplx<R> x = R(h.c_plus[lm]) * analysis(f, k, lm + N);
        if (l > 0) x = x + R(h.c_minus[lm]) * analysis(f, k, lm - N);
        return R(h.inv_radius) * x;
    };
    auto further = [&](int r) -> cplx<R> {
        return extra ? load<R>(extra, r * nn + lm) : cplx<R>();
    };
    auto of = [&](const typename stored<R>::type* table, int r) -> R {
        return R(table[r * N + l]);
    };
    auto finish = [&](int r, cplx<R> next) {
        next = of(s.lagged, r) * next;
        const cplx<R> c = load<R>(curr, r * nn + lm);
        const cplx<R> d = R(s.raw_nu) * curvature(load<R>(prev, r * nn + lm), c, next);
        store(new_prev, r * nn + lm, c + R(s.raw_alpha) * d);
        store(new_curr, r * nn + lm, next - (R(1.0) - R(s.raw_alpha)) * d);
    };
    const R c_l(s.c_l[l]), zonal(h.zonal[m]);
    cplx<R> n_t[K], t_star[K], rhs[K], d_bar[K];
    const cplx<R> q_prev = load<R>(prev, 3 * K * nn + lm);
    const cplx<R> n_q = (kept ? analysis(4, 0, lm) : cplx<R>()) + further(3 * K);
    const cplx<R> q_star = of(s.factor, 3 * K) * (q_prev + dt * n_q);
    for (int k = 0; k < K; ++k) {
        n_t[k] = (kept ? analysis(2, k, lm) : cplx<R>()) + further(2 * K + k);
        t_star[k] = of(s.factor, 2 * K + k) * (load<R>(prev, (2 * K + k) * nn + lm) + dt * n_t[k]);
    }
    const cplx<R> surface = c_l * load<R>(s.surface, lm);
    for (int k = 0; k < K; ++k) {
        cplx<R> n_zeta = further(k), n_delta = further(K + k);
        if (kept && l > 0) {
            n_zeta = n_zeta + (times_i(zonal, analysis(1, k, lm)) - coupled(0, k));
            n_delta = n_delta + ((times_i(zonal, analysis(0, k, lm)) + coupled(1, k)) +
                                 c_l * analysis(3, k, lm)) + surface;
        }
        cplx<R> phi = (mask * R(s.rt_ref)) * q_star;
        for (int j = k; j < K; ++j) phi = phi + R(s.hydro[k * K + j]) * t_star[j];
        rhs[k] = load<R>(prev, (K + k) * nn + lm) + dt * (n_delta + c_l * phi);
        const cplx<R> zeta = load<R>(prev, k * nn + lm);
        finish(k, zeta + (two_dt * of(s.factor, k)) * (n_zeta - of(s.rate, k) * zeta));
    }
    cplx<R> mass;
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < K; ++j)
            d_bar[k] = d_bar[k] + R(s.inverse[((long long)l * K + k) * K + j]) * rhs[j];
        mass = mass + R(s.nu[k]) * d_bar[k];
    }
    for (int k = 0; k < K; ++k) {
        cplx<R> conversion;
        for (int j = 0; j <= k; ++j) conversion = conversion + R(s.tau[k * K + j]) * d_bar[j];
        const cplx<R> t = load<R>(prev, (2 * K + k) * nn + lm);
        finish(2 * K + k, t + (two_dt * of(s.factor, 2 * K + k)) *
                                  ((n_t[k] - mask * conversion) - of(s.rate, 2 * K + k) * t));
        finish(K + k, R(2.0) * d_bar[k] - load<R>(prev, (K + k) * nn + lm));
    }
    finish(3 * K, q_prev + (two_dt * of(s.factor, 3 * K)) *
                               ((n_q - mask * mass) - of(s.rate, 3 * K) * q_prev));
}

}  // namespace temporal
}  // namespace pt
