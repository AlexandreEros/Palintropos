// Composition of one column at one spectral point: optics, sources, layer
// properties and adding, in the order of tropoi/physics/radiation/scheme.py
// (Radiation._thermal / _stellar) and twostream.thermal_fluxes /
// stellar_fluxes. Drivers (CUDA: one thread per column and point; host: a
// loop) call thermal_point / stellar_point; the output layout is the
// driver's choice (Put).
//
// Optics: kind 0 = correlated-k tables (tau evaluated here, up to MAX_TABLES
// absorbers with scalar mass fractions); kind 1 = optical properties computed
// by a Python provider and passed in as (K, ncol, n) arrays (gray profiles,
// or any provider with no native form).
#pragma once
#include "pt/physics/radiation/kdist.h"
#include "pt/physics/radiation/twostream.h"

namespace pt {
namespace radiation {

constexpr int MAX_TABLES = 4;
enum Optics { TABLES = 0, ARRAYS = 1 };
enum Source { ISOTHERMAL = 0, LINEAR = 1, LAYER_LINEAR = 2 };

struct ColumnState {
    int K, ncol;
    const double* p_int;        // (K + 1, ncol)
    const double* temperature;  // (K, ncol)
};

struct OpticsInput {
    int kind;                   // Optics
    int n_tables;
    KTableView tables[MAX_TABLES];
    double q[MAX_TABLES];       // mass fraction of each table's absorber
    double gravity;
    // kind ARRAYS: (K, ncol, n_points); ssa/asym may be null (thermal: 0 tau)
    const double *tau, *ssa, *asym;
    int n_points;               // total spectral points of the provider
};

PT_HD real p_mid(const ColumnState& c, int k, int j) {
    return real(0.5) * (real(c.p_int[(k + 1) * c.ncol + j]) + real(c.p_int[k * c.ncol + j]));
}

// Layer optical depth (and ssa, asym) of layer k at point p. `n_outside`
// receives the number of tables whose range excludes the layer state (the
// reference counts layer states per table; the driver sums these).
PT_HD void layer_optics(const OpticsInput& o, const ColumnState& c, int k, int j, int p,
                        real& tau, real& ssa, real& asym, int& n_outside) {
    if (o.kind == TABLES) {
        const real ln_p = log(p_mid(c, k, j));
        const real t = real(c.temperature[k * c.ncol + j]);
        const real mass = (real(c.p_int[(k + 1) * c.ncol + j]) - real(c.p_int[k * c.ncol + j]))
                          / real(o.gravity);
        real acc(0.0);
        n_outside = 0;
        for (int i = 0; i < o.n_tables; ++i) {
            if (outside(o.tables[i], ln_p, t)) ++n_outside;
            acc = acc + layer_k(o.tables[i], ln_p, t, p) * (real(o.q[i]) * mass);
        }
        tau = acc;
        ssa = real(0.0) * tau;     // thermal: ssa None -> 0 tau; stellar k: 0.0 * tau
        asym = real(0.0) * tau;
        return;
    }
    const long long idx = ((long long)k * c.ncol + j) * o.n_points + p;
    tau = real(o.tau[idx]);
    n_outside = 0;
    ssa = o.ssa ? real(o.ssa[idx]) : real(0.0) * tau;
    asym = o.asym ? real(o.asym[idx]) : real(0.0) * tau;
}

struct PlanckInput {
    int tabulated;              // 1: band fractions (k-dist), 0: gray sigma T^4
    PlanckTableView table;
    double sigma;
};

PT_HD real planck(const PlanckInput& pl, real temperature, int p) {
    return pl.tabulated ? planck_tabulated(pl.table, temperature, p)
                        : planck_gray(pl.sigma, temperature);
}

// interface_temperature at interface i (scheme.interface_temperature)
PT_HD real interface_temperature(const ColumnState& c, int i, int j) {
    const int K = c.K;
    if (i == 0) return real(c.temperature[j]);
    if (i == K) return real(c.temperature[(K - 1) * c.ncol + j]);
    const real w = (real(c.p_int[i * c.ncol + j]) - p_mid(c, i - 1, j))
                   / (p_mid(c, i, j) - p_mid(c, i - 1, j));
    const real ta = real(c.temperature[(i - 1) * c.ncol + j]);
    const real tb = real(c.temperature[i * c.ncol + j]);
    return ta + w * (tb - ta);
}

struct ThermalBoundary {
    int closed;
    double emissivity, albedo;            // albedo = 1 - emissivity (host)
    const double* surface_temperature;    // (ncol,), surface
    const double* absorbed_bottom;        // (ncol,), closed
    const double* share_total;            // (ncol,), closed: sum over all points
};

// One column j, one point p, thermal stream. Scratch arrays hold CAP >= K
// layers. Returns the number of (layer, table) states outside a table.
template <int CAP, class Put>
PT_HD int thermal_point(const ColumnState& c, const OpticsInput& o, const PlanckInput& pl,
                         const ThermalBoundary& b, const TwoStreamConstants& tc, int source,
                         int j, int p, Put put) {
    const int K = c.K;
    real refl[CAP], trans[CAP], su[CAP], sd[CAP], albedo[CAP + 1], src[CAP + 1], denom[CAP];
    int n_outside = 0;
    real p_face = source == ISOTHERMAL ? real(0.0) : planck(pl, interface_temperature(c, 0, j), p);
    for (int k = 0; k < K; ++k) {
        real tau, ssa, asym;
        int out;
        layer_optics(o, c, k, j, p, tau, ssa, asym, out);
        n_outside += out;
        real g1, g2;
        thermal_coefficients(ssa, asym, tc, g1, g2);
        diffuse_layer(tau, g1, g2, refl[k], trans[k]);
        real p_top, p_bot;
        const real t_lay = real(c.temperature[k * c.ncol + j]);
        if (source == ISOTHERMAL) {
            p_top = p_bot = planck(pl, t_lay, p);
        } else {
            p_top = p_face;
            p_bot = planck(pl, interface_temperature(c, k + 1, j), p);
            p_face = p_bot;
            if (source == LAYER_LINEAR) {
                const real p_center = planck(pl, t_lay, p);
                const real half_slope = clip(real(0.5) * (p_bot - p_top), -p_center, p_center);
                p_top = p_center - half_slope;
                p_bot = p_center + half_slope;
            }
        }
        thermal_layer_sources(tau, g1, g2, refl[k], trans[k], p_top, p_bot, su[k], sd[k]);
    }
    real source_flux, surface_albedo;
    if (b.closed) {
        const real t_bottom = real(c.temperature[(K - 1) * c.ncol + j]);
        const real share = planck(pl, t_bottom, p) / real(b.share_total[j]);
        source_flux = real(b.absorbed_bottom[j]) * share;
        surface_albedo = real(1.0);
    } else {
        source_flux = real(b.emissivity) * planck(pl, real(b.surface_temperature[j]), p);
        surface_albedo = real(b.albedo);
    }
    adding(K, refl, trans, su, sd, surface_albedo, source_flux, real(0.0), albedo, src, denom,
           [&](int i, real up, real down) { put(i, up, down, real(0.0)); });
    return n_outside;
}

struct StellarInput {
    const double* toa;          // (ncol,)
    const double* mu0;          // (ncol,) or null (diffuse incidence)
    const double* weights;      // (n_points,) stellar fractions
    double albedo;              // scalar surface albedo, or
    const double* albedo_col;   // (ncol,) per column (null: scalar)
    int closure, scale, diffuse;
};

template <int CAP, class Put>
PT_HD int stellar_point(const ColumnState& c, const OpticsInput& o, const StellarInput& s,
                         const TwoStreamConstants& tc, int j, int p, Put put) {
    const int K = c.K;
    real refl[CAP], trans[CAP], su[CAP], sd[CAP], albedo[CAP + 1], src[CAP + 1], denom[CAP];
    real direct[CAP + 1];
    int n_outside = 0;
    const real flux0 = real(s.toa[j]) * real(s.weights[p]);
    const real surface_albedo = s.albedo_col ? real(s.albedo_col[j]) : real(s.albedo);
    real mu(1.0), flux = flux0;
    if (!s.diffuse) {
        const real m0 = real(s.mu0[j]);
        const bool lit = m0 > real(0.0);
        mu = where(lit, m0, real(1.0));
        flux = where(lit, flux0, real(0.0));
        direct[0] = flux;
    }
    for (int k = 0; k < K; ++k) {
        real tau, ssa, asym;
        int out;
        layer_optics(o, c, k, j, p, tau, ssa, asym, out);
        n_outside += out;
        if (s.scale) delta_scale(tau, ssa, asym);
        real g1, g2, g3;
        if (s.diffuse) {
            stellar_coefficients(ssa, asym, real(1.0), s.closure, tc, g1, g2, g3);
            diffuse_layer(tau, g1, g2, refl[k], trans[k]);
            su[k] = real(0.0) * refl[k];
            sd[k] = real(0.0) * refl[k];
        } else {
            stellar_coefficients(ssa, asym, mu, s.closure, tc, g1, g2, g3);
            diffuse_layer(tau, g1, g2, refl[k], trans[k]);
            real r_dir, t_dir, t_beam;
            direct_layer(tau, ssa, g1, g2, g3, mu, r_dir, t_dir, t_beam);
            direct[k + 1] = direct[k] * t_beam;
            su[k] = r_dir * direct[k];
            sd[k] = t_dir * direct[k];
        }
    }
    if (s.diffuse) {
        adding(K, refl, trans, su, sd, surface_albedo, real(0.0), flux, albedo, src, denom,
               [&](int i, real up, real down) { put(i, up, down, real(0.0) * down); });
    } else {
        adding(K, refl, trans, su, sd, surface_albedo, surface_albedo * direct[K], real(0.0),
               albedo, src, denom,
               [&](int i, real up, real down) { put(i, up, down + direct[i], direct[i]); });
    }
    return n_outside;
}

}  // namespace radiation
}  // namespace pt
