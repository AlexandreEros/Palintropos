// The FP32 number of the native code, beside pt::real (pt/portable.h), for
// code templated on its number type.
//
// Unlike pt::real it makes no promise of bitwise agreement between compilers:
// a product may be contracted into a fused multiply-add, which is faster and
// rounds once instead of twice. Constants are converted from FP64 once.
#pragma once
#include "pt/portable.h"

namespace pt {

struct single {
    float v;
    PT_HD single() : v(0.0f) {}
    PT_HD single(float x) : v(x) {}
    PT_HD explicit single(double x) : v((float)x) {}
};

PT_HD single operator*(single a, single b) { return single(a.v * b.v); }
PT_HD single operator+(single a, single b) { return single(a.v + b.v); }
PT_HD single operator-(single a, single b) { return single(a.v - b.v); }
PT_HD single operator/(single a, single b) { return single(a.v / b.v); }
PT_HD single operator-(single a) { return single(-a.v); }
PT_HD single exp(single a) { return single(::expf(a.v)); }
PT_HD single expm1(single a) { return single(::expm1f(a.v)); }
// NaN propagates, as in pt::maximum of pt::real.
PT_HD single maximum(single a, single b) {
    return a.v != a.v || a.v > b.v ? a : b;
}

// The built-in type a number is stored as.
template <class R> struct stored;
template <> struct stored<real> { typedef double type; };
template <> struct stored<single> { typedef float type; };

}  // namespace pt
