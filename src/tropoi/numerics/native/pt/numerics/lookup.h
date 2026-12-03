// Table lookup primitives (tropoi.numerics). No physics.
//
// Each function reproduces, element by element, the NumPy/CuPy operation a
// tabulated law is evaluated with, so a native caller keeps that arithmetic:
//
// * clip(x, lo, hi): NumPy/CuPy clip; a NaN x propagates;
// * searchsorted_left(a, n, v): NumPy searchsorted(side="left") on an
//   increasing array: the first i with a[i] >= v (n if none, also for NaN);
// * clip_index: integer clip of an index;
// * truncate: astype(int64) of a non-negative double (toward zero);
// * interval_weight: the linear interpolation weight in cell i.
#pragma once
#include "../portable.h"

namespace pt {

PT_HD real clip(real x, real lo, real hi) {
    if (is_nan(x)) return x;
    return x.v < lo.v ? lo : (x.v > hi.v ? hi : x);
}

PT_HD int searchsorted_left(const double* a, const int n, const real v) {
    if (is_nan(v)) return n;            // NumPy and CuPy sort NaN last
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (a[mid] < v.v) lo = mid + 1; else hi = mid;
    }
    return lo;
}

PT_HD int clip_index(int i, int lo, int hi) { return i < lo ? lo : (i > hi ? hi : i); }

PT_HD long long truncate(real x) { return (long long)x.v; }

// (x - a[i]) / (a[i + 1] - a[i])
PT_HD real interval_weight(const double* a, int i, real x) {
    return (x - real(a[i])) / (real(a[i + 1]) - real(a[i]));
}

}  // namespace pt
