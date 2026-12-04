// CPU driver of the sigma-coordinate column operators
// (tropoi.spatial._sigma_native): pt/spatial/sigma_column.h in loops over
// columns, with a fixed level capacity (larger columns are refused, never
// truncated). No CUDA. Built once at installation (setup.py) with
// -ffp-contract=off and called through a plain C ABI with ctypes. A GPU run
// never needs it; it serves CPU use, portability and CI's test of the
// arithmetic (gated bitwise against the CUDA build, owner decision 5).
#include <Python.h>
#include "pt/spatial/sigma_column.h"

#ifndef PT_BUILD_DIGEST
#error "PT_BUILD_DIGEST must be defined by the build (setup.py)"
#endif
#ifndef PT_BUILD_FLAGS
#define PT_BUILD_FLAGS "unknown"
#endif

namespace {
//: level capacity of the CPU build
constexpr int HOST_CAP = 256;
}  // namespace

extern "C" {

//: bumped whenever an exported signature changes
int pt_spatial_abi_version() { return 1; }
const char* pt_spatial_build_digest() { return PT_BUILD_DIGEST; }
const char* pt_spatial_build_flags() { return PT_BUILD_FLAGS; }
int pt_spatial_level_capacity() { return HOST_CAP; }

// Grid-point operators of N columns (level-major arrays, see the header).
int pt_spatial_grid_columns(int K, long long N, const double* coef, const double* g_full,
                            const double* v_grad_lnps, const double* u, const double* v,
                            const double* temperature, double* dlnps_dt, double* sigma_dot,
                            double* omega_over_p, double* adv_u, double* adv_v, double* adv_t) {
    if (K < 1 || K > HOST_CAP) return 1;
    const pt::spatial::SigmaCoefficients c(K, coef);
    const pt::spatial::GridColumns in{N, g_full, v_grad_lnps, u, v, temperature};
    const pt::spatial::GridOutputs out{dlnps_dt, sigma_dot, omega_over_p, adv_u, adv_v, adv_t};
    for (long long j = 0; j < N; ++j) pt::spatial::grid_column<HOST_CAP>(c, in, out, j);
    return 0;
}

// Hydrostatic recursion of M complex spectral coefficients (interleaved).
int pt_spatial_hydrostatic(int K, long long M, const double* coef, const double* temp,
                           const double* phi_s, double* phi_full, double* phi_below) {
    if (K < 1 || K > HOST_CAP) return 1;
    const pt::spatial::SigmaCoefficients c(K, coef);
    for (long long j = 0; j < M; ++j)
        pt::spatial::hydrostatic_column(c, M, j, temp, phi_s, phi_full, phi_below);
    return 0;
}

}  // extern "C"

// A minimal module object, so that setuptools can build and install the
// library as an extension; the functions above are reached through ctypes.
static struct PyModuleDef pt_module = {PyModuleDef_HEAD_INIT, "_sigma_native",
                                       "Native CPU driver of the sigma-coordinate column "
                                       "operators (C ABI).",
                                       -1, nullptr};
PyMODINIT_FUNC PyInit__sigma_native(void) { return PyModule_Create(&pt_module); }
