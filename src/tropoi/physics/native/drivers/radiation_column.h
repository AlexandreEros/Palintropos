// Composition of one column at one spectral point: optics, sources, layer
// properties and adding, in the order of the Python transfer it replaces
// (tropoi/physics/radiation/_reference.py, after twostream.thermal_fluxes /
// stellar_fluxes). Drivers (CUDA: one thread per column and point; host: a
// loop) call thermal_point / stellar_point; the output layout and the
// spectral summation (pt::blocked_pairwise_sum) are the driver's.
//
// Optics: kind 0 = correlated-k tables (tau evaluated here, up to MAX_TABLES
// absorbers, each with a scalar mass fraction or a (K, ncol) profile); kind 1
// = optical properties computed by the Python provider that defines them and
// passed in as (K, ncol, n) arrays (the gray profiles).
//
// Two stages. prepare_* evaluates, once per layer (or interface) and column,
// everything that does not depend on the spectral point: ln p, the absorber
// mass q m, each table's cell and bilinear weights, the Planck grid cell and
// weight and sigma T^4 at layers, interfaces and the surface (pt physics
// table_weights / planck_weights). thermal_point / stellar_point then read
// them (ColumnPrep). Each value is the one the reference computes, by the
// same operations on the same operands: the split moves work, not
// arithmetic.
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
    double q[MAX_TABLES];       // mass fraction of each table's absorber, or
    const double* q_profile[MAX_TABLES];   // its (K, ncol) profile (null: scalar)
    double gravity;
    // kind ARRAYS: (K, ncol, n_points); ssa/asym may be null (thermal: 0 tau)
    const double *tau, *ssa, *asym;
    int n_points;               // total spectral points of the provider
};

PT_HD real p_mid(const ColumnState& c, int k, int j) {
    return real(0.5) * (real(c.p_int[(k + 1) * c.ncol + j]) + real(c.p_int[k * c.ncol + j]));
}

// Point-independent data of one column, written by the prepare stage and
// read by every point. Layout: tables (n_tables, K, ncol); Planck locations
// (2K + 2, ncol): layers 0..K-1, interfaces K..2K, the surface 2K + 1.
struct ColumnPrep {
    int K, ncol, n_tables;
    long long* base;     // (n_tables, K, ncol)
    double* c;           // (n_tables, 4, K, ncol)
    double* q_mass;      // (n_tables, K, ncol)
    long long* p_row;    // (2K + 2, ncol)
    double* p_w;         // (2K + 2, ncol)
    double* p_st4;       // (2K + 2, ncol)

    PT_HD long long ti(int i, int k, int j) const { return ((long long)i * K + k) * ncol + j; }
    PT_HD long long ci(int i, int q, int k, int j) const {
        return (((long long)i * 4 + q) * K + k) * ncol + j;
    }
    PT_HD TableWeights table(int i, int k, int j) const {
        TableWeights w;
        w.base = base[ti(i, k, j)];
        w.c00 = real(c[ci(i, 0, k, j)]);
        w.c10 = real(c[ci(i, 1, k, j)]);
        w.c01 = real(c[ci(i, 2, k, j)]);
        w.c11 = real(c[ci(i, 3, k, j)]);
        return w;
    }
    PT_HD void set_table(int i, int k, int j, const TableWeights& w, real qm) {
        base[ti(i, k, j)] = w.base;
        c[ci(i, 0, k, j)] = w.c00.v;
        c[ci(i, 1, k, j)] = w.c10.v;
        c[ci(i, 2, k, j)] = w.c01.v;
        c[ci(i, 3, k, j)] = w.c11.v;
        q_mass[ti(i, k, j)] = qm.v;
    }
    PT_HD PlanckWeights planck(int loc, int j) const {
        const long long x = (long long)loc * ncol + j;
        PlanckWeights pw;
        pw.row = p_row[x];
        pw.w = real(p_w[x]);
        pw.s_t4 = real(p_st4[x]);
        return pw;
    }
    PT_HD void set_planck(int loc, int j, const PlanckWeights& pw) {
        const long long x = (long long)loc * ncol + j;
        p_row[x] = pw.row;
        p_w[x] = pw.w.v;
        p_st4[x] = pw.s_t4.v;
    }
};

// Prepare layer k of column j for the tables: returns the number of tables
// whose range excludes the layer state (the reference counts these per table).
PT_HD int prepare_layer_tables(const OpticsInput& o, const ColumnState& c, int k, int j,
                               ColumnPrep& prep) {
    if (o.kind != TABLES) return 0;
    const real ln_p = log(p_mid(c, k, j));
    const real t = real(c.temperature[k * c.ncol + j]);
    const real mass = (real(c.p_int[(k + 1) * c.ncol + j]) - real(c.p_int[k * c.ncol + j]))
                      / real(o.gravity);
    int n_outside = 0;
    for (int i = 0; i < o.n_tables; ++i) {
        if (outside(o.tables[i], ln_p, t)) ++n_outside;
        const real q = o.q_profile[i] ? real(o.q_profile[i][k * c.ncol + j]) : real(o.q[i]);
        prep.set_table(i, k, j, table_weights(o.tables[i], ln_p, t), q * mass);
    }
    return n_outside;
}

// Layer optical depth (and ssa, asym) of layer k at point p, from the prepared
// table weights (TABLES) or the provider arrays (ARRAYS).
PT_HD void layer_optics(const OpticsInput& o, const ColumnState& c, const ColumnPrep& prep,
                        int k, int j, int p, real& tau, real& ssa, real& asym) {
    if (o.kind == TABLES) {
        real acc(0.0);
        for (int i = 0; i < o.n_tables; ++i)
            acc = acc + layer_k_at(o.tables[i], prep.table(i, k, j), p)
                            * real(prep.q_mass[prep.ti(i, k, j)]);
        tau = acc;
        ssa = real(0.0) * tau;     // thermal: ssa None -> 0 tau; stellar k: 0.0 * tau
        asym = real(0.0) * tau;
        return;
    }
    const long long idx = ((long long)k * c.ncol + j) * o.n_points + p;
    tau = real(o.tau[idx]);
    ssa = o.ssa ? real(o.ssa[idx]) : real(0.0) * tau;
    asym = o.asym ? real(o.asym[idx]) : real(0.0) * tau;
}

struct PlanckInput {
    int tabulated;              // 1: band fractions (k-dist), 0: gray sigma T^4
    PlanckTableView table;
    double sigma;
};

PT_HD PlanckWeights planck_prepare(const PlanckInput& pl, real temperature) {
    if (pl.tabulated) return planck_weights(pl.table, temperature);
    PlanckWeights pw;
    pw.row = 0;
    pw.w = real(0.0);
    pw.s_t4 = planck_gray(pl.sigma, temperature);
    return pw;
}

PT_HD real planck(const PlanckInput& pl, const PlanckWeights& pw, int p) {
    return pl.tabulated ? planck_at(pl.table, pw, p) : pw.s_t4;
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

// Prepare Planck location `loc` of column j (layers 0..K-1 at the layer
// temperature, interfaces K..2K at the interface temperature, 2K + 1 at the
// surface temperature when there is a surface).
PT_HD void prepare_planck_location(const ColumnState& c, const PlanckInput& pl,
                                   const ThermalBoundary& b, int source, int loc, int j,
                                   ColumnPrep& prep) {
    const int K = c.K;
    real t;
    if (loc < K) {
        t = real(c.temperature[loc * c.ncol + j]);
    } else if (loc <= 2 * K) {
        if (source == ISOTHERMAL) return;
        t = interface_temperature(c, loc - K, j);
    } else {
        if (b.closed) return;
        t = real(b.surface_temperature[j]);
    }
    prep.set_planck(loc, j, planck_prepare(pl, t));
}

// One column j, one point p, thermal stream, from the prepared column.
// Scratch arrays hold CAP >= K layers.
template <int CAP, class Put>
PT_HD void thermal_point(const ColumnState& c, const ColumnPrep& prep, const OpticsInput& o,
                         const PlanckInput& pl, const ThermalBoundary& b,
                         const TwoStreamConstants& tc, int source, int j, int p, Put put) {
    const int K = c.K;
    real refl[CAP], trans[CAP], su[CAP], sd[CAP], albedo[CAP + 1], src[CAP + 1], denom[CAP];
    real p_face = source == ISOTHERMAL ? real(0.0) : planck(pl, prep.planck(K, j), p);
    for (int k = 0; k < K; ++k) {
        real tau, ssa, asym;
        layer_optics(o, c, prep, k, j, p, tau, ssa, asym);
        real g1, g2;
        thermal_coefficients(ssa, asym, tc, g1, g2);
        diffuse_layer(tau, g1, g2, refl[k], trans[k]);
        real p_top, p_bot;
        if (source == ISOTHERMAL) {
            p_top = p_bot = planck(pl, prep.planck(k, j), p);
        } else {
            p_top = p_face;
            p_bot = planck(pl, prep.planck(K + k + 1, j), p);
            p_face = p_bot;
            if (source == LAYER_LINEAR) {
                const real p_center = planck(pl, prep.planck(k, j), p);
                const real half_slope = clip(real(0.5) * (p_bot - p_top), -p_center, p_center);
                p_top = p_center - half_slope;
                p_bot = p_center + half_slope;
            }
        }
        thermal_layer_sources(tau, g1, g2, refl[k], trans[k], p_top, p_bot, su[k], sd[k]);
    }
    real source_flux, surface_albedo;
    if (b.closed) {
        const real share = planck(pl, prep.planck(K - 1, j), p) / real(b.share_total[j]);
        source_flux = real(b.absorbed_bottom[j]) * share;
        surface_albedo = real(1.0);
    } else {
        source_flux = real(b.emissivity) * planck(pl, prep.planck(2 * K + 1, j), p);
        surface_albedo = real(b.albedo);
    }
    adding(K, refl, trans, su, sd, surface_albedo, source_flux, real(0.0), albedo, src, denom,
           [&](int i, real up, real down) { put(i, up, down, real(0.0)); });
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
PT_HD void stellar_point(const ColumnState& c, const ColumnPrep& prep, const OpticsInput& o,
                         const StellarInput& s, const TwoStreamConstants& tc, int j, int p,
                         Put put) {
    const int K = c.K;
    real refl[CAP], trans[CAP], su[CAP], sd[CAP], albedo[CAP + 1], src[CAP + 1], denom[CAP];
    real direct[CAP + 1];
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
        layer_optics(o, c, prep, k, j, p, tau, ssa, asym);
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
}

}  // namespace radiation
}  // namespace pt
