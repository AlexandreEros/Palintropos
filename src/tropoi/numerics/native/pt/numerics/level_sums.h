// The canonical level-axis arithmetic (tropoi.numerics). No physics.
//
// Two separate operations over the n values of one column, top to bottom,
// each with its own evaluation order (owner decision 3, 3 December 2026;
// docs/validation/pe-performance):
//
// * level_sum: a 16-lane strided sum and a halving tree. Lane t (0..15)
//   adds levels t, t + 16, t + 32, ... to 0.0 in that order; then lanes
//   t += t + 8 (t < 8), t += t + 4 (t < 4), t += t + 2, t += t + 1; the
//   result is lane 0. A lane with no level stays 0.0 and still enters the
//   tree.
// * level_inclusive_scan: a Brent-Kung inclusive scan over the levels padded
//   to the next power of two P >= n. Up-sweep, for d = 1, 2, 4, ..., P/2:
//   x[k] = x[k - d] + x[k] for k = 2d - 1, 4d - 1, ...; down-sweep, for
//   d = P/4, ..., 1: x[k] = x[k - d] + x[k] for k = 3d - 1, 5d - 1, ....
//   No level below n reads a padded one, so the padding is not stored.
//
// These are the orders CuPy (CUB) was measured to use for x.sum(axis=0)
// and x.cumsum(axis=0) of a contiguous level-major float64 array, bitwise,
// on CuPy 13.4.1 and 14.0.1 at every production shape (tools/colab/
// level_sum_orders.py). They are defined here on their own terms: CuPy's sum
// uses another lane count at 40 levels with 31 or fewer columns, a shape no
// production grid has (the documented small-column exception), and the
// guard test checks CuPy at the production shapes only.
#pragma once
#include "../portable.h"

namespace pt {

constexpr int LEVEL_SUM_LANES = 16;

// value(k) returns the k-th level's addend, k = 0..n-1.
template <class Value>
PT_HD real level_sum(const int n, Value value) {
    real lane[LEVEL_SUM_LANES];
    for (int t = 0; t < LEVEL_SUM_LANES; ++t) {
        real acc(0.0);
        for (int k = t; k < n; k += LEVEL_SUM_LANES) acc = acc + value(k);
        lane[t] = acc;
    }
    for (int half = LEVEL_SUM_LANES / 2; half > 0; half /= 2)
        for (int t = 0; t < half; ++t) lane[t] = lane[t] + lane[t + half];
    return lane[0];
}

// In place on x[0..n): x[k] becomes the inclusive prefix sum of levels 0..k.
PT_HD void level_inclusive_scan(real* x, const int n) {
    int p = 1;
    while (p < n) p *= 2;
    for (int d = 1; d < p; d *= 2)
        for (int k = 2 * d - 1; k < n; k += 2 * d) x[k] = x[k - d] + x[k];
    for (int d = p / 4; d > 0; d /= 2)
        for (int k = 3 * d - 1; k < n; k += 2 * d) x[k] = x[k - d] + x[k];
}

}  // namespace pt
