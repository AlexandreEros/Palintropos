// Two-stream radiative transfer of one plane-parallel column at one spectral
// point (tropoi.physics).
//
// Every formula is written in the operation order of the Python
// implementation it replaces (tropoi/physics/radiation/twostream.py, kept as
// the migration reference until radiation stage R3): left-to-right products,
// the same parenthesization, host-folded constants passed in as doubles. So
// on the device, with every product a __dmul_rn (pt/portable.h), each value
// is bitwise the one CuPy computes elementwise. Conventions: index 0 is
// the top; K layers, K + 1 interfaces; fluxes positive in their own direction.
//
// The layer formulas are physics (Meador & Weaver 1980; Toon et al. 1989);
// the adding recurrence combines the layers. Nothing here knows about
// spectral points, optics providers, grids or devices.
#pragma once
#include "pt/portable.h"

namespace pt {
namespace radiation {

enum Closure { EDDINGTON = 0, QUADRATURE = 1, HEMISPHERIC = 2 };

// Host-folded constants of the Python expressions (computed in Python
// arithmetic and passed in, never re-derived here).
struct TwoStreamConstants {
    double diffusivity;       // d
    double half_diffusivity;  // 0.5 * d
    double r3;                // 3.0 ** 0.5
    double half_r3;           // 0.5 * r3
};

// thermal_coefficients: g1 = d (1 - 0.5 ssa (1 + g)), g2 = 0.5 d ssa (1 - g)
PT_HD void thermal_coefficients(real ssa, real asym, const TwoStreamConstants& c, real& g1,
                                real& g2) {
    g1 = real(c.diffusivity) * (real(1.0) - real(0.5) * ssa * (real(1.0) + asym));
    g2 = real(c.half_diffusivity) * ssa * (real(1.0) - asym);
}

// stellar_coefficients for a direct beam of cosine mu0
PT_HD void stellar_coefficients(real ssa, real asym, real mu0, int closure,
                                const TwoStreamConstants& c, real& g1, real& g2, real& g3) {
    if (closure == EDDINGTON) {
        g1 = real(0.25) * (real(7.0) - ssa * (real(4.0) + real(3.0) * asym));
        g2 = real(-0.25) * (real(1.0) - ssa * (real(4.0) - real(3.0) * asym));
        g3 = real(0.25) * (real(2.0) - real(3.0) * asym * mu0);
    } else if (closure == QUADRATURE) {
        g1 = real(c.half_r3) * (real(2.0) - ssa * (real(1.0) + asym));
        g2 = real(c.half_r3) * ssa * (real(1.0) - asym);
        g3 = real(0.5) * (real(1.0) - real(c.r3) * asym * mu0);
    } else {
        g1 = real(2.0) - ssa * (real(1.0) + asym);
        g2 = ssa * (real(1.0) - asym);
        g3 = real(0.5) * (real(1.0) - asym) + real(0.0) * mu0;
    }
}

// delta_scale (Joseph et al. 1976), f = g^2
PT_HD void delta_scale(real& tau, real& ssa, real& asym) {
    const real f = asym * asym;
    const real denom = real(1.0) - ssa * f;
    const real t = tau * denom;
    const real w = ssa * (real(1.0) - f) / denom;
    const real g = asym / (real(1.0) + asym);
    tau = t;
    ssa = w;
    asym = g;
}

// diffuse_layer: reflectance and transmittance of a homogeneous layer
PT_HD void diffuse_layer(real tau, real g1, real g2, real& refl, real& trans) {
    const real k = sqrt(maximum((g1 - g2) * (g1 + g2), real(1e-24)));
    const real e1 = exp(-k * tau);
    const real one_minus_e2 = -expm1(real(-2.0) * k * tau);
    const real denom = k * (real(2.0) - one_minus_e2) + g1 * one_minus_e2;
    refl = g2 * one_minus_e2 / denom;
    trans = real(2.0) * k * e1 / denom;
}

// thermal_layer_sources: emergent up (top) and down (bottom) fluxes of a layer
// whose flux-Planck source is linear in tau
PT_HD void thermal_layer_sources(real tau, real g1, real g2, real refl, real trans,
                                 real planck_top, real planck_bot, real& up, real& down) {
    const real emis = real(1.0) - refl - trans;
    const real s = g1 + g2;
    const bool thin = (tau * s) < real(1e-4);
    const real safe = where(thin, real(1.0), tau * s);
    const real lin = (planck_bot - planck_top) * (real(1.0) + refl - trans) / safe;
    const real mean = real(0.5) * emis * (planck_top + planck_bot);
    up = where(thin, mean, planck_top * (real(1.0) - refl) - trans * planck_bot + lin);
    down = where(thin, mean, planck_bot * (real(1.0) - refl) - trans * planck_top - lin);
}

// direct_layer: response to a unit direct beam through the layer top
PT_HD void direct_layer(real tau, real ssa, real g1, real g2, real g3, real mu0, real& r_dir,
                        real& t_dir, real& t_beam) {
    const real g4 = real(1.0) - g3;
    const real k = sqrt(maximum((g1 - g2) * (g1 + g2), real(1e-12)));
    mu0 = where(abs(real(1.0) - k * mu0) < real(1e-6), mu0 * real(1.0 + 2e-6), mu0);
    const real kmu = k * mu0;
    const real a1 = g1 * g4 + g2 * g3;
    const real a2 = g1 * g3 + g2 * g4;
    const real e1 = exp(-k * tau);
    const real e2 = e1 * e1;
    t_beam = exp(-tau / mu0);
    const real denom = (real(1.0) - kmu * kmu) * ((k + g1) + (k - g1) * e2);
    const real rd = ssa * ((real(1.0) - kmu) * (a2 + k * g3)
                           - (real(1.0) + kmu) * (a2 - k * g3) * e2
                           - real(2.0) * k * (g3 - a2 * mu0) * e1 * t_beam) / denom;
    const real t_tot = (t_beam * (real(1.0) - ssa * ((real(1.0) + kmu) * (a1 + k * g4)
                                                     - (real(1.0) - kmu) * (a1 - k * g4) * e2)
                                                  / denom)
                        + ssa * real(2.0) * k * (g4 + a1 * mu0) * e1 / denom);
    const real td = t_tot - t_beam;
    r_dir = maximum(rd, real(0.0));
    t_dir = maximum(td, real(0.0));
}

// adding: combine K layers and a lower boundary into interface fluxes.
// refl, trans, s_up, s_dn have K entries; albedo, src (scratch) K + 1 and
// denom (scratch) K. up and down receive K + 1 values, written through
// put(i, up_i, down_i) in interface order (top first), so a driver chooses
// the output layout.
template <class Put>
PT_HD void adding(const int K, const real* refl, const real* trans, const real* s_up,
                  const real* s_dn, real surface_albedo, real surface_source, real top_down,
                  real* albedo, real* src, real* denom, Put put) {
    albedo[K] = surface_albedo;
    src[K] = surface_source;
    for (int k = K - 1; k >= 0; --k) {
        denom[k] = real(1.0) / (real(1.0) - refl[k] * albedo[k + 1]);
        albedo[k] = refl[k] + trans[k] * trans[k] * albedo[k + 1] * denom[k];
        src[k] = s_up[k] + trans[k] * (src[k + 1] + albedo[k + 1] * s_dn[k]) * denom[k];
    }
    real down = top_down;
    for (int k = 0; k < K; ++k) {
        const real up = albedo[k] * down + src[k];
        const real next = (trans[k] * down + refl[k] * src[k + 1] + s_dn[k]) * denom[k];
        put(k, up, down);
        down = next;
    }
    put(K, albedo[K] * down + src[K], down);
}

}  // namespace radiation
}  // namespace pt
