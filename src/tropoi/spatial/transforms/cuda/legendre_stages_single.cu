// The Legendre stages of legendre_stages.cu in FP32
// (tropoi.spatial.transforms.single_gauss_sh), with two differences: only the
// degrees l >= m are summed, and the synthesis writes the whole half-spectrum
// of the inverse real FFT (bins above l_max are zero), so that the FFT needs
// no padding copy. Zonal wavenumber m is bin m (2 l_max < nlon).

// a[k,l,m] = sum_j Pw[j,l,m] F[k,j,m]; zero for m > l
extern "C" __global__ void legendre_analysis_single(const float* __restrict__ Pw,  // (nlat, n, n)
                                                    const float2* __restrict__ F,  // (K, nlat, nrf)
                                                    float2* __restrict__ out,      // (K, n, n)
                                                    const int K, const int nlat, const int n,
                                                    const int nrf) {
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= K * n * n) return;
    const int m = idx % n, l = (idx / n) % n, k = idx / (n * n);
    float2 s = {0.0f, 0.0f};
    if (m <= l) {
        const float* p = Pw + l * n + m;
        const float2* f = F + (size_t)k * nlat * nrf + m;
        for (int j = 0; j < nlat; ++j) {
            const float w = p[(size_t)j * n * n];
            const float2 c = f[(size_t)j * nrf];
            s.x += w * c.x;
            s.y += w * c.y;
        }
    }
    out[idx] = s;
}

// H[k,j,m] = sum_l Ps[j,l,m] a[k,l,m]; the imaginary part of m = 0 is dropped
extern "C" __global__ void legendre_synthesis_single(const float* __restrict__ Ps,  // (nlat, n, n)
                                                     const float2* __restrict__ a,  // (K, n, n)
                                                     float2* __restrict__ H,  // (K, nlat, nrf)
                                                     const int K, const int nlat, const int n,
                                                     const int nrf) {
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= K * nlat * nrf) return;
    const int m = idx % nrf, j = (idx / nrf) % nlat, k = idx / (nrf * nlat);
    float2 s = {0.0f, 0.0f};
    if (m < n) {
        const float* p = Ps + (size_t)j * n * n + m;
        const float2* c = a + (size_t)k * n * n + m;
        for (int l = m; l < n; ++l) {
            s.x += p[l * n] * c[l * n].x;
            s.y += p[l * n] * c[l * n].y;
        }
    }
    if (m == 0) s.y = 0.0f;
    H[idx] = s;
}
