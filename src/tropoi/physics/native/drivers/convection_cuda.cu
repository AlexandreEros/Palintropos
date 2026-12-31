// CUDA driver of the dry convective adjustment, compiled at run time by NVRTC
// through CuPy (tropoi.physics.convection). One thread per column; the
// arithmetic is pt/physics/convection.h. PT_LEVELS, the level count, is defined
// by the Python side.
#include "pt/physics/convection.h"

extern "C" __global__ void pt_dry_adjustment(
    const int K, const long long N, const double* __restrict__ temperature,
    const double* __restrict__ pressure, const double* __restrict__ thickness,
    const double k_eff, double* __restrict__ out) {
    const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < N)
        pt::physics::dry_adjustment<PT_LEVELS>(K, N, j, temperature, pressure, thickness, k_eff, out);
}
