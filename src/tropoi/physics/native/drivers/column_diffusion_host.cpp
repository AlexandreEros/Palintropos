// CPU driver of the implicit column diffusion
// (tropoi.physics._column_diffusion_native): pt/physics/column_diffusion.h in
// a loop over columns, with a fixed level capacity (larger columns are
// refused, never truncated). No CUDA. Built at installation (setup.py) with
// -ffp-contract=off and called through a plain C ABI with ctypes. It uses
// the same operations in the same order as the CUDA build, all of them
// single correctly rounded IEEE operations, so the two agree bitwise.
#include <Python.h>
#include "pt/physics/column_diffusion.h"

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
int pt_diffusion_abi_version() { return 1; }
const char* pt_diffusion_build_digest() { return PT_BUILD_DIGEST; }
const char* pt_diffusion_build_flags() { return PT_BUILD_FLAGS; }
int pt_diffusion_level_capacity() { return HOST_CAP; }

// nrhs right-hand sides of N columns of K levels sharing one matrix.
// bottom may be null (zero-flux lower boundary).
int pt_diffusion_columns(int K, long long N, int nrhs, const double* q, const double* mass,
                         const double* conductance, const double* bottom, double window,
                         double* out) {
    if (K < 1 || K > HOST_CAP || nrhs < 1) return 1;
    for (long long j = 0; j < N; ++j)
        pt::physics::implicit_column_diffusion<HOST_CAP>(K, N, j, nrhs, q, mass, conductance,
                                                         bottom, window, out);
    return 0;
}

}  // extern "C"

// A minimal module object, so that setuptools can build and install the
// library as an extension; the functions above are reached through ctypes.
static struct PyModuleDef pt_module = {PyModuleDef_HEAD_INIT, "_column_diffusion_native",
                                       "Native CPU driver of the implicit column diffusion "
                                       "(C ABI).",
                                       -1, nullptr};
PyMODINIT_FUNC PyInit__column_diffusion_native(void) { return PyModule_Create(&pt_module); }
