// Correlated-k optics of one layer at one spectral point, and the tabulated
// band Planck source (tropoi.physics). Written in the operation order of
// _CorrelatedK._layer_k / _tau and CorrelatedKLongwave.planck in
// tropoi/physics/radiation/kdist.py (the migration reference until radiation
// stage R3). The tables themselves (ln p and T grids, ln k of the active
// points, band Planck fractions) are prepared once on the host, by the same
// NumPy expressions as the Python providers, and passed in as data.
#pragma once
#include "pt/numerics/lookup.h"
#include "pt/portable.h"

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

// _layer_k, split into its point-independent part (the cell of the table and
// the four bilinear weight products, formed before they multiply ln k, as in
// the Python expression) and its evaluation at one point. layer_k is their
// composition.
struct TableWeights {
    long long base;            // ((ip n_t) + it) n_points
    real c00, c10, c01, c11;   // (1-wp)(1-wt), wp(1-wt), (1-wp)wt, wp wt
};

PT_HD TableWeights table_weights(const KTableView& t, real ln_p, real temperature) {
    const real lp = clip(ln_p, real(t.ln_p[0]), real(t.ln_p[t.n_p - 1]));
    const real tt = clip(temperature, real(t.temp[0]), real(t.temp[t.n_t - 1]));
    const int ip = clip_index(searchsorted_left(t.ln_p, t.n_p, lp) - 1, 0, t.n_p - 2);
    const int it = clip_index(searchsorted_left(t.temp, t.n_t, tt) - 1, 0, t.n_t - 2);
    const real wp = interval_weight(t.ln_p, ip, lp);
    const real wt = interval_weight(t.temp, it, tt);
    TableWeights w;
    w.base = ((long long)ip * t.n_t + it) * t.n_points;
    w.c00 = (real(1.0) - wp) * (real(1.0) - wt);
    w.c10 = wp * (real(1.0) - wt);
    w.c01 = (real(1.0) - wp) * wt;
    w.c11 = wp * wt;
    return w;
}

PT_HD real layer_k_at(const KTableView& t, const TableWeights& w, int point) {
    const long long np = t.n_points, row = (long long)t.n_t * np;
    const real s00 = real(t.ln_k[w.base + point]);
    const real s10 = real(t.ln_k[w.base + row + point]);
    const real s01 = real(t.ln_k[w.base + np + point]);
    const real s11 = real(t.ln_k[w.base + row + np + point]);
    return exp(w.c00 * s00 + w.c10 * s10 + w.c01 * s01 + w.c11 * s11);
}

// _layer_k: k at (ln p, T) for point `point`, bilinear in (ln p, T) on ln k.
PT_HD real layer_k(const KTableView& t, real ln_p, real temperature, int point) {
    return layer_k_at(t, table_weights(t, ln_p, temperature), point);
}

// Band Planck source of point `point` at `temperature`: linear interpolation
// of the (fraction x weight) table on a uniform 1 K grid starting at t0, times
// sigma T^4. x_max is the host value (n_grid - 1.000001).
struct PlanckTableView {
    int n_points;
    double t0, x_max, sigma;
    const double* fraction;   // (n_grid, n_points)
};

// The band Planck source split likewise: the grid cell, its weight and
// sigma T^4 do not depend on the point; planck_tabulated is the composition.
struct PlanckWeights {
    long long row;   // i n_points
    real w;          // x - i
    real s_t4;       // sigma T^4
};

PT_HD PlanckWeights planck_weights(const PlanckTableView& p, real temperature) {
    const real x = clip(temperature - real(p.t0), real(0.0), real(p.x_max));
    const long long i = truncate(x);
    PlanckWeights pw;
    pw.row = i * p.n_points;
    pw.w = x - real((double)i);
    pw.s_t4 = real(p.sigma) * pow(temperature, 4.0);
    return pw;
}

PT_HD real planck_at(const PlanckTableView& p, const PlanckWeights& pw, int point) {
    const real frac = (real(1.0) - pw.w) * real(p.fraction[pw.row + point])
                      + pw.w * real(p.fraction[pw.row + p.n_points + point]);
    return frac * pw.s_t4;
}

PT_HD real planck_tabulated(const PlanckTableView& p, real temperature, int point) {
    return planck_at(p, planck_weights(p, temperature), point);
}

// Gray (one-point) Planck source sigma T^4.
PT_HD real planck_gray(double sigma, real temperature) {
    return real(sigma) * pow(temperature, 4.0);
}

}  // namespace radiation
}  // namespace pt
