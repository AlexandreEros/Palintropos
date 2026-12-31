// Dry convective adjustment of a column (tropoi.physics.convection).
//
// The adjusted profile is the weighted isotonic regression of potential
// temperature: the closest profile, in the norm weighted by w_k = Pi_k dp_k,
// whose theta does not decrease upward. It is found by pooling adjacent
// violators: go up the column, and while the block below is warmer (in theta)
// than the block above it, mix the two. The solution is unique, so the order
// of the merges does not matter; each layer is pushed once and merged at most
// once, O(K) for the column.
//
// A layer that is mixed with no other keeps its temperature exactly. Mixing
// conserves sum(T dp), the column's enthalpy, to rounding.
//
// Arrays are level-major, top first: element (k, j) of N columns is at
// k * N + j.
#pragma once
#include "pt/portable.h"

namespace pt {
namespace physics {

// One column j. CAP bounds K. exner = (p_k / p_lowest)^k_eff.
template <int CAP>
PT_HD void dry_adjustment(const int K, const long long N, const long long j,
                          const double* temperature, const double* pressure,
                          const double* thickness, const double k_eff, double* out) {
    double exner[CAP], weight[CAP], heat[CAP];     // per layer; per block for the last two
    int bottom[CAP];                               // the lowest layer of each block
    int blocks = 0;
    const double lowest = pressure[(long long)(K - 1) * N + j];
    for (int k = K - 1; k >= 0; --k) {
        const long long i = (long long)k * N + j;
        exner[k] = ::pow(pressure[i] / lowest, k_eff);
        double w = (real(exner[k]) * real(thickness[i])).v;
        double h = (real(temperature[i]) * real(thickness[i])).v;       // w theta = T dp
        int start = k;
        while (blocks > 0 && heat[blocks - 1] / weight[blocks - 1] > h / w) {
            --blocks;
            w += weight[blocks];
            h += heat[blocks];
            start = bottom[blocks];
        }
        weight[blocks] = w;
        heat[blocks] = h;
        bottom[blocks] = start;
        ++blocks;
    }
    int top = 0;
    for (int b = blocks - 1; b >= 0; --b) {
        const double theta = heat[b] / weight[b];
        for (int k = top; k <= bottom[b]; ++k) {
            const long long i = (long long)k * N + j;
            out[i] = top == bottom[b] ? temperature[i] : (real(theta) * real(exner[k])).v;
        }
        top = bottom[b] + 1;
    }
}

}  // namespace physics
}  // namespace pt
