// Correlated-k optics of one layer at one spectral point, and the tabulated
// band Planck source (proposed: tropoi/physics/native/pt/physics/radiation/
// kdist.h). The canonical C++ form of _CorrelatedK._layer_k / _tau and
// CorrelatedKLongwave.planck in tropoi/physics/radiation/kdist.py, in their
// operation order. The tables themselves (ln p and T grids, ln k of the active
// points, band Planck fractions) are prepared once on the host, by the same
// NumPy expressions as the Python providers, and passed in as data.
#pragma once
#include "pt/numerics/lookup.h"

namespace pt {
namespace radiation {

// One k-table: ln k (n_p, n_t, n_points) of the active (band, g) points.
struct KTableView {
    int n_p, n_t, n_points;
    const double* ln_p;   // (n_p,) increasing
    const double* temp;   // (n_t,) increasing
    const double* ln_k;   // (n_p, n_t, n_points)
};

// Whether the layer state lies outside the table (the error/clamp test).
PT_HD bool outside(const KTableView& t, real ln_p, real temperature) {
    return (ln_p < real(t.ln_p[0])) || (ln_p > real(t.ln_p[t.n_p - 1]))
        || (temperature < real(t.temp[0])) || (temperature > real(t.temp[t.n_t - 1]));
}

// _layer_k: k at (ln p, T) for point `point`, bilinear in (ln p, T) on ln k.
PT_HD real layer_k(const KTableView& t, real ln_p, real temperature, int point) {
    const real lp = clip(ln_p, real(t.ln_p[0]), real(t.ln_p[t.n_p - 1]));
    const real tt = clip(temperature, real(t.temp[0]), real(t.temp[t.n_t - 1]));
    const int ip = clip_index(searchsorted_left(t.ln_p, t.n_p, lp) - 1, 0, t.n_p - 2);
    const int it = clip_index(searchsorted_left(t.temp, t.n_t, tt) - 1, 0, t.n_t - 2);
    const real wp = interval_weight(t.ln_p, ip, lp);
    const real wt = interval_weight(t.temp, it, tt);
    const int np = t.n_points;
    const real s00 = real(t.ln_k[((long long)ip * t.n_t + it) * np + point]);
    const real s10 = real(t.ln_k[((long long)(ip + 1) * t.n_t + it) * np + point]);
    const real s01 = real(t.ln_k[((long long)ip * t.n_t + it + 1) * np + point]);
    const real s11 = real(t.ln_k[((long long)(ip + 1) * t.n_t + it + 1) * np + point]);
    const real out = (real(1.0) - wp) * (real(1.0) - wt) * s00 + wp * (real(1.0) - wt) * s10
                     + (real(1.0) - wp) * wt * s01 + wp * wt * s11;
    return exp(out);
}

// Band Planck source of point `point` at `temperature`: linear interpolation
// of the (fraction x weight) table on a uniform 1 K grid starting at t0, times
// sigma T^4. x_max is the host value (n_grid - 1.000001).
struct PlanckTableView {
    int n_points;
    double t0, x_max, sigma;
    const double* fraction;   // (n_grid, n_points)
};

PT_HD real planck_tabulated(const PlanckTableView& p, real temperature, int point) {
    const real x = clip(temperature - real(p.t0), real(0.0), real(p.x_max));
    const long long i = truncate(x);
    const real w = x - real((double)i);
    const real frac = (real(1.0) - w) * real(p.fraction[i * p.n_points + point])
                      + w * real(p.fraction[(i + 1) * p.n_points + point]);
    return frac * (real(p.sigma) * pow(temperature, 4.0));
}

// Gray (one-point) Planck source sigma T^4.
PT_HD real planck_gray(double sigma, real temperature) {
    return real(sigma) * pow(temperature, 4.0);
}

}  // namespace radiation
}  // namespace pt
