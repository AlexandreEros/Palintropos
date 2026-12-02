// Table lookup primitives (proposed: tropoi/numerics/native/pt/numerics/lookup.h).
//
// No physics. Each function reproduces the NumPy/CuPy operation it replaces,
// element by element, so a native caller can keep the reference arithmetic:
//
// * sqrt, log: correctly rounded / libdevice, as CuPy's ufuncs;
// * clip(x, lo, hi): NumPy/CuPy clip; a NaN x propagates;
// * searchsorted_left(a, n, v): NumPy searchsorted(side="left") on an
//   increasing array: the first i with a[i] >= v (n if none, also for NaN);
// * clip_index: integer clip of an index;
// * truncate: astype(int64) of a non-negative double.
//
// (Proposed additions to pt/portable.h: sqrt and log next to exp and expm1.
// They are kept here in the prototype so that the substrate's build digest,
// which covers portable.h, does not change.)
#pragma once
#include "pt/portable.h"   // the production portability layer, unchanged

namespace pt {

PT_HD real sqrt(real a) { return real(::sqrt(a.v)); }
PT_HD real log(real a) { return real(::log(a.v)); }

PT_HD real clip(real x, real lo, real hi) {
    if (is_nan(x)) return x;
    return x.v < lo.v ? lo : (x.v > hi.v ? hi : x);
}

PT_HD int searchsorted_left(const double* a, const int n, const real v) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (a[mid] < v.v) lo = mid + 1; else hi = mid;
    }
    return lo;
}

PT_HD int clip_index(int i, int lo, int hi) { return i < lo ? lo : (i > hi ? hi : i); }

PT_HD long long truncate(real x) { return (long long)x.v; }

// Linear interpolation weight (x - a[i]) / (a[i + 1] - a[i]).
PT_HD real interval_weight(const double* a, int i, real x) {
    return (x - real(a[i])) / (real(a[i + 1]) - real(a[i]));
}

}  // namespace pt
