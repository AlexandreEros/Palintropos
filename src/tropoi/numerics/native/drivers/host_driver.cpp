// CPU exports of the canonical numerics (tropoi.numerics._native): the
// numerical algorithms on their own, for verifying them against independent
// implementations (a tridiagonal solver, NumPy's lookups and reductions,
// the C library's functions). Built once at installation (setuptools
// Extension tropoi.numerics._native) and called through a plain C ABI with
// ctypes. Must be compiled with -ffp-contract=off.
#include <Python.h>
#include "pt/numerics/level_sums.h"
#include "pt/numerics/lookup.h"
#include "pt/numerics/summation.h"
#include "pt/numerics/thomas.h"

#ifndef PT_BUILD_DIGEST
#error "PT_BUILD_DIGEST must be defined by the build (setup.py)"
#endif
#ifndef PT_BUILD_FLAGS
#define PT_BUILD_FLAGS "unknown"
#endif

namespace {
//: rows of the largest tridiagonal system pt_numerics_thomas solves
constexpr int THOMAS_ROWS = 513;
//: levels of the longest column pt_numerics_level_scan scans
constexpr int LEVEL_SCAN_ROWS = 512;
}  // namespace

extern "C" {

//: bumped whenever an exported signature changes
int pt_numerics_abi_version() { return 1; }
const char* pt_numerics_build_digest() { return PT_BUILD_DIGEST; }
const char* pt_numerics_build_flags() { return PT_BUILD_FLAGS; }
int pt_numerics_thomas_rows() { return THOMAS_ROWS; }

// One tridiagonal system of n rows with pt::thomas. Returns 0, or -1 if n is
// out of range.
int pt_numerics_thomas(int n, const double* lower, const double* diag, const double* upper,
                       const double* rhs, double* x) {
    constexpr int CAP = THOMAS_ROWS;
    if (n < 1 || n > CAP) return -1;
    pt::real lo[CAP], di[CAP], up[CAP], r[CAP], c[CAP], out[CAP];
    for (int i = 0; i < n; ++i) {
        di[i] = diag[i];
        r[i] = rhs[i];
        if (i < n - 1) { lo[i] = lower[i]; up[i] = upper[i]; }
    }
    pt::thomas<CAP>(n, lo, di, up, r, c, out);
    for (int i = 0; i < n; ++i) x[i] = out[i].v;
    return 0;
}

// out[i] = f(x[i]) for the portable functions: 0 exp, 1 expm1, 2 sqrt, 3 log.
// Returns 0, or -1 for an unknown function.
int pt_numerics_portable_unary(int f, long long n, const double* x, double* out) {
    if (f < 0 || f > 3) return -1;
    for (long long i = 0; i < n; ++i) {
        const pt::real v(x[i]);
        out[i] = (f == 0 ? pt::exp(v) : f == 1 ? pt::expm1(v) : f == 2 ? pt::sqrt(v)
                                                                       : pt::log(v)).v;
    }
    return 0;
}

// The canonical sum (pt::blocked_pairwise_sum) of each of m rows of n values.
void pt_numerics_blocked_pairwise_sum(long long m, int n, const double* x, double* out) {
    for (long long r = 0; r < m; ++r) {
        const double* row = x + r * n;
        out[r] = pt::blocked_pairwise_sum(n, [&](int i) { return pt::real(row[i]); }).v;
    }
}

// pt::level_sum of each of m columns of a level-major (n, m) array.
void pt_numerics_level_sum(int n, long long m, const double* x, double* out) {
    for (long long j = 0; j < m; ++j)
        out[j] = pt::level_sum(n, [&](int k) { return pt::real(x[(long long)k * m + j]); }).v;
}

// pt::level_inclusive_scan of each of m columns of a level-major (n, m)
// array, n <= LEVEL_SCAN_ROWS.
int pt_numerics_level_scan(int n, long long m, const double* x, double* out) {
    if (n < 1 || n > LEVEL_SCAN_ROWS) return 1;
    pt::real col[LEVEL_SCAN_ROWS];
    for (long long j = 0; j < m; ++j) {
        for (int k = 0; k < n; ++k) col[k] = pt::real(x[(long long)k * m + j]);
        pt::level_inclusive_scan(col, n);
        for (int k = 0; k < n; ++k) out[(long long)k * m + j] = col[k].v;
    }
    return 0;
}

// pt::searchsorted_left of each v[i] in the increasing a (n,).
void pt_numerics_searchsorted_left(int n, const double* a, long long m, const double* v,
                                   long long* out) {
    for (long long i = 0; i < m; ++i) out[i] = pt::searchsorted_left(a, n, pt::real(v[i]));
}

// pt::clip(x, lo, hi) and pt::truncate(x) elementwise (truncate of the clipped
// value, as astype(int64) after clip in the table lookups).
void pt_numerics_clip_truncate(long long m, const double* x, double lo, double hi,
                               double* clipped, long long* truncated) {
    for (long long i = 0; i < m; ++i) {
        const pt::real c = pt::clip(pt::real(x[i]), pt::real(lo), pt::real(hi));
        clipped[i] = c.v;
        truncated[i] = pt::truncate(c);
    }
}

}  // extern "C"

// A minimal module object, so that setuptools can build and install the
// library as an extension; the functions above are reached through ctypes.
static struct PyModuleDef pt_module = {PyModuleDef_HEAD_INIT, "_native",
                                       "Native CPU exports of tropoi.numerics (C ABI).", -1,
                                       nullptr};
PyMODINIT_FUNC PyInit__native(void) { return PyModule_Create(&pt_module); }
