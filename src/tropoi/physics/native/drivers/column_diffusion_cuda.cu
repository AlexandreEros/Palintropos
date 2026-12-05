// CUDA driver of the implicit column diffusion (tropoi.physics), compiled at
// run time by NVRTC through CuPy (tropoi.physics.column_diffusion). One
// thread per column; the arithmetic is pt/physics/column_diffusion.h. The
// level capacity CAP is a template argument: the Python side appends one
// extern "C" entry per capacity, so CuPy caches the module on disk.
#include "pt/physics/column_diffusion.h"

#define PT_DIFFUSION_PARAMS                                                              \
    const int K, const long long N, const int nrhs, const double* __restrict__ q,        \
        const double* __restrict__ mass, const double* __restrict__ conductance,         \
        const int has_bottom, const double* __restrict__ bottom, const double window,    \
        double* __restrict__ out
#define PT_DIFFUSION_ARGS K, N, nrhs, q, mass, conductance, has_bottom, bottom, window, out

template <int CAP>
__device__ __forceinline__ void column_diffusion(PT_DIFFUSION_PARAMS) {
    const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N) return;
    pt::physics::implicit_column_diffusion<CAP>(K, N, j, nrhs, q, mass, conductance,
                                                has_bottom ? bottom : nullptr, window, out);
}
