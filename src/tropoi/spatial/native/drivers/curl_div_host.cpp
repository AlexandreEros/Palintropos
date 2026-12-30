// CPU driver of the weak-form curl and divergence
// (tropoi.spatial._curl_div_native): pt/spatial/curl_div.h in loops over
// levels and coefficients. No CUDA. Built once at installation (setup.py)
// with -ffp-contract=off and called through a plain C ABI with ctypes. A GPU
// run never needs it; it serves CPU use, portability and CI's test of the
// arithmetic.
#include <Python.h>
#include "pt/spatial/curl_div.h"

#ifndef PT_BUILD_DIGEST
#error "PT_BUILD_DIGEST must be defined by the build (setup.py)"
#endif
#ifndef PT_BUILD_FLAGS
#define PT_BUILD_FLAGS "unknown"
#endif

extern "C" {

//: bumped whenever an exported signature changes
int pt_curl_div_abi_version() { return 1; }
const char* pt_curl_div_build_digest() { return PT_BUILD_DIGEST; }
const char* pt_curl_div_build_flags() { return PT_BUILD_FLAGS; }

// Curl and divergence of K levels (array layouts: CurlDivInputs).
void pt_curl_div_levels(int K, int n, int cut, const double* zonal, const double* c_plus,
                        const double* c_minus, double inv_radius, const double* east,
                        const double* north, double* curl, double* div) {
    const pt::spatial::CurlDivInputs in{n, cut, zonal, c_plus, c_minus, inv_radius, east, north};
    for (long long k = 0; k < K; ++k)
        for (int l = 0; l < n; ++l)
            for (int m = 0; m < n; ++m)
                pt::spatial::curl_div_coefficient(in, k, l, m, curl, div);
}

}  // extern "C"

// A minimal module object, so that setuptools can build and install the
// library as an extension; the functions above are reached through ctypes.
static struct PyModuleDef pt_module = {PyModuleDef_HEAD_INIT, "_curl_div_native",
                                       "Native CPU driver of the weak-form curl and "
                                       "divergence (C ABI).",
                                       -1, nullptr};
PyMODINIT_FUNC PyInit__curl_div_native(void) { return PyModule_Create(&pt_module); }
