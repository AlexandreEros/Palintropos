"""GPU evaluation of a selection: one quantity, four coordinates, one role each.

The selection model is the existing Viewer's
(``tropoi.representation.visual.selection``): time, vertical (sigma), latitude
and longitude each take a role, ``x``/``y`` (a plotting axis), ``fixed``,
``reduce`` (``mean``, ``min`` or ``max``) or ``none`` (the quantity has no
such coordinate). Its rules are kept:

* time: a fixed time is a saved state (optionally, and labelled, a linear
  blend of the two nearest saved states); a time mean uses the Viewer's cell
  weights; min/max are over the saved samples;
* vertical: an axis or a reduction uses the native full levels; a fixed sigma
  surface is linear in ln sigma between the bracketing nominal full levels
  and masked outside them; there is no vertical mean (no approved weighting
  rule), only min/max;
* latitude/longitude: a reduction uses the native Gaussian grid (Gauss weights;
  plain mean over equally spaced longitudes), refused when the archive has no
  Gaussian grid; fixed points and axes are exact band-limited synthesis at the
  requested points;
* reductions apply in the order longitude, latitude, vertical, time.

Evaluation, all on the device. Every coordinate becomes a sample set; each
sample is a weighted combination of native samples. For quantities linear in
the stored coefficients (stored fields, u, v, an affine layer depth) a mean
reduction is folded into weights *before* synthesis: a time mean into weights
over saved states, a longitude mean into the m = 0 term, a latitude mean into
a Gauss-weighted Legendre row. This is exact (to float32) and keeps the cost
proportional to the result's size. A fold is used only while every earlier
reduction in the order is itself folded. Everything else (min/max, and any
reduction of a nonlinear quantity such as wind speed, surface pressure,
pressure or density) is evaluated on its native samples and then reduced.

Stages per time chunk:
  prepare   C[t, k, basis, (l,m)] = sum of taps over A[state, row, (l,m)],
            including the Helmholtz map from (zeta, delta) to u cos(lat) and
            v cos(lat) coefficients of degree L + 1 (host_synthesis' formulas)
  legendre  G[t, k, basis, lat, m] = sum_l C P_lm(sin lat)
  fourier   V[t, k, lat, lon] = f( sum_m w_m Re(G e^{i m lon}) ), f the quantity
  reduce    CuPy reductions over expanded coordinates
"""
from __future__ import annotations

import collections
import hashlib
import math
import struct
import time
import zlib
from dataclasses import dataclass, field

import cupy as cp
import numpy as np

from archive import GpuArchive, gauss_nodes, triangle

COORDS = ("time", "vertical", "latitude", "longitude")
ORDER = ("longitude", "latitude", "vertical", "time")     # the Viewer's reduction order
END_TOLERANCE = 1.0e-9                                     # pe_surfaces.END_TOLERANCE
POLE_OFFSET_DEG = 1.0e-5                                   # host_synthesis.POLE_OFFSET_DEG
NO_VERTICAL_MEAN = ("no vertical mean: it needs a mass (dp) weighting rule that has not been "
                    "approved (the Viewer refuses it too)")
NO_QUADRATURE = "this archive's native grid is not Gaussian, so no horizontal mean rule is defined"

FN_FIRST, FN_EXP, FN_HYPOT, FN_PRESSURE, FN_DENSITY, FN_AFFINE = range(6)


@dataclass(frozen=True)
class Quantity:
    id: str
    name: str
    symbol: str
    units: str
    bases: tuple                 # ((kind, field), ...), kind in scalar / psi / chi
    fn: int
    linear: bool                 # linear (or affine) in the stored coefficients
    levels: bool                 # has a vertical coordinate in a PE archive
    signed: bool = False
    wind: int = 0                # 1 u, 2 v, 3 both (wind speed): outputs of the wind stage


#: Helmholtz parts of the wind (psi from zeta; chi from delta, zero in a BVE archive).
WIND = (("psi", "zeta"), ("chi", "delta"))

QUANTITIES = {q.id: q for q in (
    Quantity("temperature", "Air temperature", "T", "K", (("scalar", "temperature"),), FN_FIRST, True, True),
    Quantity("zeta", "Relative vorticity", "ζ", "s⁻¹", (("scalar", "zeta"),), FN_FIRST, True, True, True),
    Quantity("delta", "Horizontal divergence", "δ", "s⁻¹", (("scalar", "delta"),), FN_FIRST, True, True, True),
    Quantity("u", "Eastward wind", "u", "m s⁻¹", WIND, FN_FIRST, True, True, True, 1),
    Quantity("v", "Northward wind", "v", "m s⁻¹", WIND, FN_FIRST, True, True, True, 2),
    Quantity("wind_speed", "Wind speed", "|V|", "m s⁻¹", WIND, FN_HYPOT, False, True, False, 3),
    Quantity("ln_ps", "Surface pressure", "pₛ", "Pa", (("scalar", "ln_ps"),), FN_EXP, False, False),
    Quantity("pressure", "Air pressure", "p", "Pa", (("scalar", "ln_ps"),), FN_PRESSURE, False, True),
    Quantity("density", "Air density", "ρ", "kg m⁻³", (("scalar", "temperature"), ("scalar", "ln_ps")),
             FN_DENSITY, False, True),
    Quantity("phi", "Layer-thickness geopotential anomaly", "φ", "m² s⁻²", (("scalar", "phi"),), FN_FIRST,
             True, False, True),
    Quantity("layer_depth", "Layer thickness", "h", "m", (("scalar", "phi"),), FN_AFFINE, True, False),
)}

#: What the Viewer offers that this GPU path does not evaluate (stated, not hidden).
NOT_COVERED = ("geopotential, geopotential height (hydrostatic integration); sigma_dot, mass-flux "
               "divergences, surface-pressure tendency (continuity); meridional mass streamfunction; "
               "surface and ground temperatures (grid resources, not spectral); terrain; fixed "
               "pressure and height surfaces; recorded series; wind layers")


def available(info) -> list[Quantity]:
    out = []
    for q in QUANTITIES.values():
        need = {f for k, f in q.bases if k != "chi"}
        if not need <= set(info.fields):
            continue
        if q.id in ("pressure", "density") and info.solver != "pe":
            continue
        if q.id == "density" and not info.gas_constant:
            continue
        if q.id == "layer_depth" and not (info.gravity and info.mean_depth is not None):
            continue
        out.append(q)
    return out


def has_vertical(info, q: Quantity) -> bool:
    return info.solver == "pe" and q.levels and info.nlev > 0


# ----------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------

_SRC = r"""
extern "C" {

// Orthonormal P_lm(x) with the Condon-Shortley phase (host_synthesis._order_sums
// recursion), m-major packed, degree L, computed in double. One thread per (row, m).
// mode 0: P * scale[j];  1: H = dP/dlat;  2: Q = P / cos(lat).
// H uses cos^2 dP/dx = -l x P_l + sqrt((2l+1)(l^2-m^2)/(2l-1)) P_{l-1}, dP/dlat = cos dP/dx.
__global__ void legendre_table(const double* __restrict__ x, const double* __restrict__ scale,
                               const int* __restrict__ off, int L, int nk, int nrow, int mode,
                               float* __restrict__ P)
{
    int j = blockIdx.x;
    int m = threadIdx.x + blockIdx.y * blockDim.x;
    if (j >= nrow || m > L) return;
    double xx = x[j], c = sqrt(fmax(0.0, 1.0 - xx * xx)), sc = scale[j];
    double pmm = 0.28209479177387814;            // 1/sqrt(4 pi)
    for (int k = 1; k <= m; ++k) pmm = -sqrt((2.0 * k + 1.0) / (2.0 * k)) * c * pmm;
    float* row = P + (long long)j * nk + off[m];
    double pp = 0.0, pc = pmm;
    for (int l = m; l <= L; ++l) {
        if (l == m + 1) { pp = pmm; pc = sqrt(2.0 * m + 3.0) * xx * pmm; }
        else if (l > m + 1) {
            double a = sqrt((4.0 * l * l - 1.0) / ((double)l * l - (double)m * m));
            double b = sqrt((((double)l - 1.0) * (l - 1.0) - (double)m * m) / (4.0 * (l - 1.0) * (l - 1.0) - 1.0));
            double pn = a * (xx * pc - b * pp);
            pp = pc; pc = pn;
        }
        double prev = (l == m) ? 0.0 : pp;      // P_{l-1}^m
        double v;
        if (mode == 0) v = pc * sc;
        else if (mode == 1) v = (-l * xx * pc + sqrt((2.0 * l + 1.0) * ((double)l * l - (double)m * m) / (2.0 * l - 1.0)) * prev) / c;
        else v = pc / c;
        row[l - m] = (float)v;
    }
}

__device__ __forceinline__ float2 tapsum(const float2* __restrict__ A, long long ss, long long sr,
        int idx, int rb, int perlev, int ta, int tb, const int* __restrict__ ts,
        const float* __restrict__ tw, int ka, int kb, const int* __restrict__ kl,
        const float* __restrict__ kw)
{
    float re = 0.f, im = 0.f;
    for (int t = ta; t < tb; ++t) {
        const float2* a = A + (long long)ts[t] * ss + idx;
        float w = tw[t];
        if (perlev) {
            for (int q = ka; q < kb; ++q) {
                float2 v = a[(long long)(rb + kl[q]) * sr];
                float ww = w * kw[q];
                re += ww * v.x; im += ww * v.y;
            }
        } else {
            float2 v = a[(long long)rb * sr];
            re += w * v.x; im += w * v.y;
        }
    }
    return make_float2(re, im);
}

// C[r][k], r = (it * nK + ik) * nB + b, it relative to t0.
// kind 0: the stored field; 1: psi/a from zeta; 2: chi/a from delta (zero without delta);
// psi_lm / a = ilap_l zeta_lm with ilap_l = -a / (l (l + 1)), 0 for l = 0.
__global__ void prepare(const float2* __restrict__ A, long long ss, long long sr,
        const int* __restrict__ tptr, const int* __restrict__ ts, const float* __restrict__ tw,
        int t0, int nT,
        const int* __restrict__ kptr, const int* __restrict__ kl, const float* __restrict__ kw, int nK,
        const int* __restrict__ bkind, const int* __restrict__ brow0, const int* __restrict__ bper, int nB,
        const float* __restrict__ ilap, int nk, float2* __restrict__ C)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    long long r = blockIdx.y + (long long)gridDim.y * blockIdx.z;
    if (k >= nk || r >= (long long)nT * nK * nB) return;
    int b = r % nB, ik = (r / nB) % nK, it = r / ((long long)nB * nK) + t0;
    int kind = bkind[b], r0 = brow0[b];
    float2 out = make_float2(0.f, 0.f);
    if (r0 >= 0) {
        out = tapsum(A, ss, sr, k, r0, bper[b], tptr[it], tptr[it + 1], ts, tw, kptr[ik], kptr[ik + 1], kl, kw);
        if (kind != 0) { float f = ilap[k]; out.x *= f; out.y *= f; }
    }
    C[r * nk + k] = out;
}

// G[r * nPhi + j][m] = sum_l C[r][(l,m)] P[j][(l,m)] for m < Mc (orders beyond Mc are
// not needed, e.g. only m = 0 after a longitude mean). One thread per (r, j, m).
__global__ void legendre(const float2* __restrict__ C, const float* __restrict__ P,
                         const int* __restrict__ off, int L, int nk, long long NR, int nPhi, int Mc,
                         float2* __restrict__ G)
{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x
                + (long long)blockIdx.y * gridDim.x * blockDim.x;
    if (t >= NR * nPhi * Mc) return;
    unsigned int tt = (unsigned int)t, uMc = Mc, unPhi = nPhi;   // < 2^32 per chunk
    unsigned int blk = tt / uMc;
    int m = tt - blk * uMc;
    unsigned int r = blk / unPhi;
    int j = blk - r * unPhi;
    const float2* c = C + (long long)r * nk;
    const float* p = P + (long long)j * nk;
    float re = 0.f, im = 0.f;
    int k0 = off[m] - m;
    for (int l = m; l <= L; ++l) {
        float pv = p[k0 + l];
        float2 a = c[k0 + l];
        re += pv * a.x; im += pv * a.y;
    }
    G[(long long)blk * Mc + m] = make_float2(re, im);
}

// Wind from psi/a and chi/a rows (C[(s*2)], C[(s*2+1)]) with H = dP/dlat, Q = P/cos(lat):
//   U_m = sum_l (-psi H + i m chi Q),  V_m = sum_l (i m psi Q + chi H)
// so u = (-dpsi/dlat + dchi/dlon / cos) / a and v = (dpsi/dlon / cos + dchi/dlat) / a.
// outs: 1 = u, 2 = v, 3 = u and v (G rows per sample: 1 or 2).
__global__ void legendre_wind(const float2* __restrict__ C, const float* __restrict__ H,
                              const float* __restrict__ Q, const int* __restrict__ off, int L, int nk,
                              long long NS, int nPhi, int outs, int Mc, float2* __restrict__ G)
{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x
                + (long long)blockIdx.y * gridDim.x * blockDim.x;
    if (t >= NS * nPhi * Mc) return;
    unsigned int tt = (unsigned int)t, uMc = Mc, unPhi = nPhi;   // < 2^32 per chunk
    unsigned int blk = tt / uMc;
    int m = tt - blk * uMc;
    long long s = blk / unPhi;
    int j = blk - (unsigned int)s * unPhi;
    const float2* psi = C + (2 * s) * nk;
    const float2* chi = C + (2 * s + 1) * nk;
    const float* h = H + (long long)j * nk;
    const float* q = Q + (long long)j * nk;
    int nBo = (outs == 3) ? 2 : 1;
    float2 ph = make_float2(0.f, 0.f), cq = ph, pq = ph, chh = ph;
    int k0 = off[m] - m;
    for (int l = m; l <= L; ++l) {
        float hv = h[k0 + l], qv = q[k0 + l];
        float2 a = psi[k0 + l], b = chi[k0 + l];
        ph.x += hv * a.x; ph.y += hv * a.y;
        pq.x += qv * a.x; pq.y += qv * a.y;
        cq.x += qv * b.x; cq.y += qv * b.y;
        chh.x += hv * b.x; chh.y += hv * b.y;
    }
    float fm = (float)m;
    if (outs & 1)
        G[((s * nBo) * nPhi + j) * Mc + m] = make_float2(-ph.x - fm * cq.y, -ph.y + fm * cq.x);
    if (outs & 2)
        G[((s * nBo + (outs == 3 ? 1 : 0)) * nPhi + j) * Mc + m] =
            make_float2(-fm * pq.y + chh.x, fm * pq.x + chh.y);
}

// Block-per-(r, j) variants: threads of a block share one C row and one table row
// (better cache reuse when every order is needed). G rows have Mc entries.
__global__ void legendre_blk(const float2* __restrict__ C, const float* __restrict__ P,
                             const int* __restrict__ off, int L, int nk, long long NR, int nPhi, int Mc,
                             float2* __restrict__ G)
{
    long long blk = blockIdx.x + (long long)gridDim.x * blockIdx.y;
    if (blk >= NR * nPhi) return;
    long long r = blk / nPhi;
    int j = blk % nPhi;
    const float2* c = C + r * nk;
    const float* p = P + (long long)j * nk;
    for (int m = threadIdx.x; m < Mc; m += blockDim.x) {
        float re = 0.f, im = 0.f;
        int k0 = off[m] - m;
        for (int l = m; l <= L; ++l) {
            float pv = p[k0 + l];
            float2 a = c[k0 + l];
            re += pv * a.x; im += pv * a.y;
        }
        G[blk * Mc + m] = make_float2(re, im);
    }
}

__global__ void legendre_wind_blk(const float2* __restrict__ C, const float* __restrict__ H,
                                  const float* __restrict__ Q, const int* __restrict__ off, int L, int nk,
                                  long long NS, int nPhi, int outs, int Mc, float2* __restrict__ G)
{
    long long blk = blockIdx.x + (long long)gridDim.x * blockIdx.y;
    if (blk >= NS * nPhi) return;
    long long s = blk / nPhi;
    int j = blk % nPhi;
    const float2* psi = C + (2 * s) * nk;
    const float2* chi = C + (2 * s + 1) * nk;
    const float* h = H + (long long)j * nk;
    const float* q = Q + (long long)j * nk;
    int nBo = (outs == 3) ? 2 : 1;
    for (int m = threadIdx.x; m < Mc; m += blockDim.x) {
        float2 ph = make_float2(0.f, 0.f), cq = ph, pq = ph, chh = ph;
        int k0 = off[m] - m;
        for (int l = m; l <= L; ++l) {
            float hv = h[k0 + l], qv = q[k0 + l];
            float2 a = psi[k0 + l], b = chi[k0 + l];
            ph.x += hv * a.x; ph.y += hv * a.y;
            pq.x += qv * a.x; pq.y += qv * a.y;
            cq.x += qv * b.x; cq.y += qv * b.y;
            chh.x += hv * b.x; chh.y += hv * b.y;
        }
        float fm = (float)m;
        if (outs & 1)
            G[((s * nBo) * nPhi + j) * Mc + m] = make_float2(-ph.x - fm * cq.y, -ph.y + fm * cq.x);
        if (outs & 2)
            G[((s * nBo + (outs == 3 ? 1 : 0)) * nPhi + j) * Mc + m] =
                make_float2(-fm * pq.y + chh.x, fm * pq.x + chh.y);
    }
}

#ifndef MMC
#define MMC 24
#endif
#define RB 16
// V[(tk * nPhi + j)][lam] = f(x_b), x_b = sum_m Re(G[(tk*nB+b)*nPhi + j][m] Ph[m][lam]).
// MMC (= L + 1, set per archive at compile time) lets each thread keep its column's
// phases in registers when MMC <= 48; RB rows of G are broadcast from shared memory.
__global__ void fourier(const float2* __restrict__ G, const float2* __restrict__ Ph, int MM, int nLam,
                        long long nTK, int nB, int nPhi, int nK, const float* __restrict__ ksig,
                        const int* __restrict__ kmask, int fn, float p0, float p1, int Mc,
                        float* __restrict__ V)
{
    extern __shared__ float2 g[];
    long long rowblk = blockIdx.y + (long long)gridDim.y * blockIdx.z;
    long long row0 = rowblk * RB, nrows = nTK * nPhi;
    if (row0 >= nrows) return;
    int nr = (int)min((long long)RB, nrows - row0);
    for (int i = threadIdx.x; i < nr * nB * MMC; i += blockDim.x) {
        int rr = i / (nB * MMC), rem = i % (nB * MMC), b = rem / MMC, m = rem % MMC;
        long long row = row0 + rr, tk = row / nPhi;
        int j = row % nPhi;
        g[i] = (m < Mc) ? G[((tk * nB + b) * nPhi + j) * Mc + m] : make_float2(0.f, 0.f);
    }
    __syncthreads();
    int lam = blockIdx.x * blockDim.x + threadIdx.x;
    if (lam >= nLam) return;
#if MMC <= 48
    float2 e[MMC];
    #pragma unroll
    for (int m = 0; m < MMC; ++m) e[m] = Ph[(long long)m * nLam + lam];
#endif
    for (int rr = 0; rr < nr; ++rr) {
        long long row = row0 + rr, tk = row / nPhi;
        int ik = tk % nK;
        float x0 = 0.f, x1 = 0.f;
        for (int b = 0; b < nB; ++b) {
            const float2* gb = g + (rr * nB + b) * MMC;
            float acc = 0.f;
#if MMC <= 48
            #pragma unroll
            for (int m = 0; m < MMC; ++m) acc += gb[m].x * e[m].x - gb[m].y * e[m].y;
#else
            for (int m = 0; m < MMC; ++m) {
                float2 ee = Ph[(long long)m * nLam + lam];
                acc += gb[m].x * ee.x - gb[m].y * ee.y;
            }
#endif
            if (b == 0) x0 = acc; else x1 = acc;
        }
        float v, s = ksig[ik];
        switch (fn) {
            case 1: v = expf(x0); break;
            case 2: v = hypotf(x0, x1); break;
            case 3: v = s * expf(x0); break;
            case 4: v = s * expf(x1) / (p0 * x0); break;
            case 5: v = p0 + p1 * x0; break;
            default: v = x0;
        }
        if (kmask[ik]) v = __int_as_float(0x7fc00000);
        V[row * nLam + lam] = v;
    }
}

__device__ __forceinline__ float apply_fn(int fn, float x0, float x1, float s, float p0, float p1)
{
    switch (fn) {
        case 1: return expf(x0);
        case 2: return hypotf(x0, x1);
        case 3: return s * expf(x0);
        case 4: return s * expf(x1) / (p0 * x0);
        case 5: return p0 + p1 * x0;
        default: return x0;
    }
}

// Same result as fourier, one thread per (row, lam): for few longitude columns (a fixed
// longitude, or a longitude mean), where fourier would leave most of each block idle.
__global__ void fourier_rows(const float2* __restrict__ G, const float2* __restrict__ Ph, int MM, int nLam,
                             long long nTK, int nB, int nPhi, int nK, const float* __restrict__ ksig,
                             const int* __restrict__ kmask, int fn, float p0, float p1, int Mc,
                             float* __restrict__ V)
{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x
                + (long long)blockIdx.y * gridDim.x * blockDim.x;
    long long nrows = nTK * nPhi;
    if (t >= nrows * nLam) return;
    unsigned int tt = (unsigned int)t, unLam = nLam, unPhi = nPhi;   // < 2^32 per chunk
    unsigned int row = tt / unLam;
    int lam = tt - row * unLam;
    unsigned int tk = row / unPhi;
    int j = row - tk * unPhi, ik = tk % (unsigned int)nK;
    float x[2] = {0.f, 0.f};
    for (int b = 0; b < nB; ++b) {
        const float2* g = G + ((long long)(tk * nB + b) * nPhi + j) * Mc;
        float acc = 0.f;
        for (int m = 0; m < Mc; ++m) {
            float2 e = Ph[(long long)m * nLam + lam], gg = g[m];
            acc += gg.x * e.x - gg.y * e.y;
        }
        x[b] = acc;
    }
    float v = apply_fn(fn, x[0], x[1], ksig[ik], p0, p1);
    if (kmask[ik]) v = __int_as_float(0x7fc00000);
    V[(long long)row * nLam + lam] = v;
}

// RGBA of the plot: pixel -> sample (ix, iy), then colour map; row 0 = bottom.
__global__ void present(const float* __restrict__ V, int nx, const int* __restrict__ ix,
                        const int* __restrict__ iy, int pw, int ph,
                        const unsigned int* __restrict__ lut, int nlut,
                        const float* __restrict__ lim, unsigned int nanc,
                        unsigned int* __restrict__ out)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y;
    if (px >= pw || py >= ph) return;
    int sx = ix[px], sy = iy[py];
    unsigned int c = nanc;
    if (sx >= 0 && sy >= 0) {
        float v = V[(long long)sy * nx + sx];
        if (!isnan(v)) {
            float lo = lim[0], hi = lim[1];
            float t = (v - lo) / fmaxf(hi - lo, 1e-30f);
            t = fminf(fmaxf(t, 0.f), 1.f);
            c = lut[(int)(t * (nlut - 1) + 0.5f)];
        }
    }
    out[(long long)py * pw + px] = c;
}

}
"""


_NAN = "__int_as_float(0x7fc00000)"
#: min/max ignoring NaN (NaN only where every sample is NaN), the Viewer's rule; unlike
#: cupy.nanmin/nanmax they never synchronize with the host.
fmin_reduce = cp.ReductionKernel("float32 x", "float32 y", "x", "fminf(a, b)", "y = a", _NAN, "fmin_reduce")
fmax_reduce = cp.ReductionKernel("float32 x", "float32 y", "x", "fmaxf(a, b)", "y = a", _NAN, "fmax_reduce")


class Uploader:
    """Small per-frame host arrays to the device in one asynchronous copy from a ring
    of pinned buffers (pageable copies would block until the stream is idle)."""

    def __init__(self, stream, slots=8, size=1 << 20):
        self.stream = stream
        self.size = [size] * slots
        self.mem = [cp.cuda.alloc_pinned_memory(size) for _ in range(slots)]
        self.events = [None] * slots
        self.i = 0

    def __call__(self, *arrays):
        arrays = [np.ascontiguousarray(a) for a in arrays]
        offs, total = [], 0
        for a in arrays:
            offs.append(total)
            total += (a.nbytes + 15) // 16 * 16
        slot = self.i % len(self.mem)
        self.i += 1
        if self.events[slot] is not None:
            self.events[slot].synchronize()
        if total > self.size[slot]:
            self.size[slot] = 1 << max(20, total.bit_length())
            self.mem[slot] = cp.cuda.alloc_pinned_memory(self.size[slot])
        host = np.frombuffer(self.mem[slot], np.uint8, max(total, 16))
        for a, o in zip(arrays, offs):
            host[o:o + a.nbytes] = a.view(np.uint8).reshape(-1)
        dev = cp.empty(max(total, 16), dtype=cp.uint8)
        dev.set(host, stream=self.stream)
        self.events[slot] = self.stream.record()
        return [dev[o:o + a.nbytes].view(a.dtype).reshape(a.shape) for a, o in zip(arrays, offs)]


class Memo:
    """LRU of reusable device intermediates, bounded in bytes (not entries)."""

    def __init__(self, max_bytes):
        self.max_bytes = int(max_bytes)
        self.d = collections.OrderedDict()
        self.bytes = 0

    @staticmethod
    def _size(v):
        if isinstance(v, (list, tuple)):
            return sum(Memo._size(x) for x in v)
        return int(getattr(v, "nbytes", 0))

    def get(self, k):
        v = self.d.get(k)
        if v is not None:
            self.d.move_to_end(k)
        return v

    def __setitem__(self, k, v):
        if k in self.d:
            self.bytes -= self._size(self.d.pop(k))
        n = self._size(v)
        if n > self.max_bytes:
            return
        self.d[k] = v
        self.bytes += n
        while self.bytes > self.max_bytes and self.d:
            self.bytes -= self._size(self.d.popitem(last=False)[1])

    def clear(self):
        self.d.clear()
        self.bytes = 0

    def __len__(self):
        return len(self.d)


def _flat(n_threads: int, block: int):
    """2-D grid covering n_threads threads in blocks of `block` (x limited to 65535)."""
    nb = max(1, (n_threads + block - 1) // block)
    gx = min(nb, 65535)
    return gx, (nb + gx - 1) // gx


def _grid(n_blocks: int):
    """Spread a 1-D block count over (y, z) under the 65535 limit."""
    y = min(n_blocks, 65535)
    return y, (n_blocks + y - 1) // y


# ----------------------------------------------------------------------------
# Selection plan (host side, small arrays)
# ----------------------------------------------------------------------------

class SelectionError(ValueError):
    pass


@dataclass
class CoordPlan:
    role: str
    op: str | None = None
    fold: bool = False
    n: int = 1                      # samples along this dimension after evaluation
    positions: np.ndarray | None = None   # axis positions (deg, s, sigma)
    weights: np.ndarray | None = None     # expanded-mean weights (normalized), or None = plain
    note: str = ""


@dataclass
class Plan:
    q: Quantity
    coords: dict
    tptr: np.ndarray
    ts: np.ndarray
    tw: np.ndarray
    kptr: np.ndarray
    kl: np.ndarray
    kw: np.ndarray
    ksig: np.ndarray
    kmask: np.ndarray
    lat_x: np.ndarray        # sin(lat) of evaluated rows (before a fold)
    lat_scale: np.ndarray
    lat_fold_w: np.ndarray | None
    lon_rad: np.ndarray
    lon_fold: bool
    notes: list = field(default_factory=list)


def sigma_bracket(full, s):
    """(k, w, masked) for a constant-sigma surface: the Viewer's rule (nominal
    levels, linear in ln sigma, masked outside [sigma_1, sigma_K] widened by END_TOLERANCE)."""
    full = np.asarray(full, dtype=np.float64)
    if s < full[0] * (1 - END_TOLERANCE) or s > full[-1] * (1 + END_TOLERANCE):
        return 0, 0.0, True
    k = int(np.clip(np.searchsorted(full, s, side="right") - 1, 0, full.size - 2))
    ls = np.log(full)
    w = float(np.clip((math.log(s) - ls[k]) / (ls[k + 1] - ls[k]), 0.0, 1.0))
    return k, w, False


def time_cell_weights(seconds):
    """The Viewer's selection.time_weights: None when equal (plain 1/N mean)."""
    t = np.asarray(seconds, dtype=float)
    if t.size < 3:
        return None
    w = np.empty_like(t)
    w[1:-1] = (t[2:] - t[:-2]) / 2
    w[0], w[-1] = t[1] - t[0], t[-1] - t[-2]
    return None if np.all(w == w[0]) else w


def roles_of(sel):
    return {c: (sel.get(c) or {"role": "none"})["role"] for c in COORDS}


def make_plan(info, sel, points=None, interpolate_time=False) -> Plan:
    """``sel``: dict(quantity, time, vertical, latitude, longitude), each coordinate
    a dict with ``role`` and, by role: fixed time ``index`` (float with
    ``interpolate_time``), fixed vertical ``sigma`` or ``level``, fixed lat/lon
    ``value`` (deg); axis/reduce time ``first``/``last``; reduce ``op``.
    ``points`` gives lat/lon axis sample positions (deg)."""
    q = QUANTITIES[sel["quantity"]]
    points = points or {}
    roles = roles_of(sel)
    vert = has_vertical(info, q)
    if vert and roles["vertical"] == "none":
        raise SelectionError(f"{q.name} has a vertical coordinate: give it a role")
    if not vert and roles["vertical"] != "none":
        raise SelectionError(f"{q.name} has no vertical coordinate in this archive")
    axes = [c for c in COORDS if roles[c] in ("x", "y")]
    for a in ("x", "y"):
        if sum(roles[c] == a for c in COORDS) > 1:
            raise SelectionError(f"only one coordinate can be the {a} axis")
    # which mean reductions fold into weights before synthesis
    fold, expanded_seen = {}, False
    for c in ORDER:
        if roles[c] != "reduce":
            continue
        op = sel[c].get("op", "mean")
        if c == "vertical" and op == "mean":
            raise SelectionError(NO_VERTICAL_MEAN)
        if c in ("latitude", "longitude") and not info.quadrature:
            raise SelectionError(NO_QUADRATURE)
        if op not in ("mean", "min", "max"):
            raise SelectionError(f"unknown reduction {op!r}")
        if op == "mean" and q.linear and not expanded_seen:
            fold[c] = True
        else:
            fold[c], expanded_seen = False, True
    coords = {}
    notes = []
    S = info.times.size
    # --- time -----------------------------------------------------------------
    t = sel["time"]
    tl_ptr, tl_s, tl_w = [0], [], []
    if t["role"] == "fixed":
        x = float(t["index"])
        if not 0 <= x <= S - 1:
            raise SelectionError("saved time index out of range")
        if interpolate_time and x != round(x) and S > 1:
            i0 = min(int(math.floor(x)), S - 2)
            w = x - i0
            tl_s += [i0, i0 + 1]
            tl_w += [1 - w, w]
            notes.append(f"time: linear blend of saved states {i0} and {i0 + 1} (w = {w:.3f}); "
                         "not a saved state")
        else:
            tl_s.append(int(round(x)))
            tl_w.append(1.0)
        tl_ptr.append(len(tl_s))
        coords["time"] = CoordPlan("fixed", positions=np.array(
            [np.interp(x, np.arange(S), info.times) if interpolate_time else info.times[int(round(x))]]))
    else:
        first, last = int(t.get("first", 0)), int(t.get("last", S - 1))
        if not 0 <= first <= last < S:
            raise SelectionError("saved time range out of range")
        idx = np.arange(first, last + 1)
        secs = info.times[idx]
        if t["role"] == "reduce" and fold.get("time"):
            w = time_cell_weights(secs)
            w = np.full(idx.size, 1.0 / idx.size) if w is None else w / w.sum()
            tl_s += idx.tolist()
            tl_w += w.tolist()
            tl_ptr.append(len(tl_s))
            coords["time"] = CoordPlan("reduce", op="mean", fold=True, n=1)
        else:
            tl_s += idx.tolist()
            tl_w += [1.0] * idx.size
            tl_ptr += list(range(1, idx.size + 1))
            cpn = CoordPlan(t["role"], op=t.get("op") if t["role"] == "reduce" else None, n=idx.size,
                            positions=secs)
            if t["role"] == "reduce" and cpn.op == "mean":
                w = time_cell_weights(secs)
                cpn.weights = None if w is None else w / w.sum()
            coords["time"] = cpn
    # --- vertical -------------------------------------------------------------
    v = sel.get("vertical") or {"role": "none"}
    kp, kl, kw, ksig, kmask = [0], [], [], [], []
    if v["role"] == "none":
        kp.append(0)
        ksig.append(1.0)
        kmask.append(0)
        coords["vertical"] = CoordPlan("none")
    elif v["role"] == "fixed":
        full = info.full_levels
        if "level" in v:
            k = int(v["level"])
            if not 0 <= k < info.nlev:
                raise SelectionError("native level index out of range")
            kl.append(k)
            kw.append(1.0)
            ksig.append(float(full[k]))
            kmask.append(0)
        else:
            s = float(v["sigma"])
            k, w, masked = sigma_bracket(full, s)
            if not masked:
                kl += [k, k + 1]
                kw += [1 - w, w]
            ksig.append(s)
            kmask.append(int(masked))
            if masked:
                notes.append(f"sigma = {s:g} lies outside the native full levels: masked")
        kp.append(len(kl))
        coords["vertical"] = CoordPlan("fixed", positions=np.array(ksig))
    else:
        for k in range(info.nlev):
            kl.append(k)
            kw.append(1.0)
            kp.append(len(kl))
            ksig.append(float(info.full_levels[k]))
            kmask.append(0)
        coords["vertical"] = CoordPlan(v["role"], op=v.get("op") if v["role"] == "reduce" else None,
                                       n=info.nlev, positions=info.full_levels.copy())
    # --- horizontal -------------------------------------------------------------
    lat_n = w_n = lon_n = None
    if info.quadrature:
        lat_n, w_n, lon_n = gauss_nodes(info.nlat, info.nlon)
    hp = {}
    for c in ("latitude", "longitude"):
        h = sel[c]
        if h["role"] == "fixed":
            hp[c] = np.array([float(h["value"])])
            coords[c] = CoordPlan("fixed", positions=hp[c].copy())
        elif h["role"] == "reduce":
            hp[c] = lat_n if c == "latitude" else lon_n
            cpn = CoordPlan("reduce", op=h.get("op", "mean"), fold=fold[c],
                            n=1 if fold[c] else hp[c].size)
            if c == "latitude" and cpn.op == "mean":
                cpn.weights = w_n / w_n.sum()
            coords[c] = cpn
        elif h["role"] in ("x", "y"):
            pts = points.get(c)
            if pts is None:
                raise SelectionError(f"axis points for {c} are required")
            hp[c] = np.asarray(pts, dtype=np.float64)
            coords[c] = CoordPlan(h["role"], n=hp[c].size, positions=hp[c].copy())
        else:
            raise SelectionError(f"{c} needs a role")
    lat = hp["latitude"]
    # Wind: the Viewer's polar rule (latitude clipped to +-(90 - POLE_OFFSET_DEG)); the 1/cos
    # factors live in the double-precision dP/dlat and P/cos tables, not in a float32 scale.
    lat_eval = np.clip(lat, -(90.0 - POLE_OFFSET_DEG), 90.0 - POLE_OFFSET_DEG) if q.wind else lat
    scale = np.ones_like(lat)
    plan = Plan(q=q, coords=coords,
                tptr=np.asarray(tl_ptr, np.int32), ts=np.asarray(tl_s, np.int32),
                tw=np.asarray(tl_w, np.float32),
                kptr=np.asarray(kp, np.int32), kl=np.asarray(kl, np.int32),
                kw=np.asarray(kw, np.float32), ksig=np.asarray(ksig, np.float32),
                kmask=np.asarray(kmask, np.int32),
                lat_x=np.sin(np.radians(lat_eval)), lat_scale=scale,
                lat_fold_w=(w_n / w_n.sum()) if coords["latitude"].fold else None,
                lon_rad=np.radians(hp["longitude"]), lon_fold=coords["longitude"].fold,
                notes=notes)
    if any(c.fold for c in coords.values()):
        plan.notes.append("folded before synthesis (exact for a linear quantity): " +
                          ", ".join(f"{c} mean" for c in ORDER if coords[c].fold))
    return plan


# ----------------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------------

def _key(*arrays) -> str:
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes() if isinstance(a, np.ndarray) else repr(a).encode())
    return h.hexdigest()


class Engine:
    """Evaluates selections of one resident archive on the device."""

    #: bytes of intermediate arrays per time chunk
    CHUNK_BYTES = 96 << 20
    #: upper bound for memoized intermediates (also at most a quarter of free memory)
    MEMO_BYTES = 256 << 20

    def __init__(self, arch: GpuArchive, layout: str = "strided", stream=None):
        self.arch, self.info = arch, arch.info
        self.stream = stream or cp.cuda.Stream(non_blocking=True)
        mod = cp.RawModule(code=_SRC, options=("--std=c++14", f"-DMMC={arch.L + 1}"))
        self.k_table = mod.get_function("legendre_table")
        self.k_prepare = mod.get_function("prepare")
        self.k_legendre = mod.get_function("legendre")
        self.k_wind = mod.get_function("legendre_wind")
        self.k_legendre_blk = mod.get_function("legendre_blk")
        self.k_wind_blk = mod.get_function("legendre_wind_blk")
        self.k_fourier = mod.get_function("fourier")
        self.k_fourier_rows = mod.get_function("fourier_rows")
        self.k_present = mod.get_function("present")
        L = arch.L
        self.L, self.MM, self.nk = L, L + 1, arch.nk
        self.off_d = cp.asarray(arch.off)
        # psi / a = ilap zeta, ilap_l = -a / (l (l + 1)), l = 0 set to zero (host_synthesis)
        a = self.info.radius
        ll = arch.tri_l.astype(np.float64)
        self.ilap_d = cp.asarray(np.where(ll > 0, -a / np.maximum(ll * (ll + 1.0), 1.0), 0.0).astype(np.float32))
        self.lut = {"signed": cp.asarray(lut_diverging()), "sequential": cp.asarray(lut_sequential())}
        self.lim = cp.zeros(2, dtype=cp.float32)
        self.up = Uploader(self.stream)
        self.layout = None
        self.Q, self.Q_rows = None, None
        free, _ = cp.cuda.runtime.memGetInfo()
        self.memo = Memo(min(self.MEMO_BYTES, free // 4))
        self.timing = {}
        self.set_layout(layout)

    # -- storage layout ----------------------------------------------------------
    def set_layout(self, layout: str, quantity: Quantity | None = None):
        """``strided``: read A[state, row, k] in place. ``rearranged``: copy the rows a
        quantity reads into Q[row, state, k] (time-contiguous per row) first."""
        if layout not in ("strided", "rearranged"):
            raise ValueError(layout)
        self.layout = layout
        self.memo.clear()
        if layout == "strided":
            self.Q, self.Q_rows = None, None
        elif quantity is not None:
            self.rearrange(quantity)

    def rearrange(self, q: Quantity) -> float:
        """Build the per-quantity contiguous copy; returns seconds (synchronized)."""
        info = self.info
        names = sorted({f for _, f in q.bases if f in info.fields})
        rows, base = [], {}
        for nme in names:
            f = info.fields[nme]
            base[nme] = len(rows)
            rows += list(range(f["row0"], f["row0"] + f["count"]))
        key = tuple(rows)
        if self.Q_rows is not None and self.Q_rows[0] == key:
            return 0.0
        self.Q = None
        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        with self.stream:
            self.Q = cp.ascontiguousarray(self.arch.A[:, cp.asarray(rows)].transpose(1, 0, 2))
        self.stream.synchronize()
        dt = time.perf_counter() - t0
        self.Q_rows = (key, base)
        self.memo.clear()
        return dt

    def _source(self, q: Quantity):
        """(array, state stride, row stride, row base per field) for the current layout."""
        A, info = self.arch.A, self.info
        S, R, nk = A.shape
        if self.layout == "strided":
            return A, R * nk, nk, {n: f["row0"] for n, f in info.fields.items()}
        self.rearrange(q)
        return self.Q, nk, S * nk, self.Q_rows[1]

    # -- tables ------------------------------------------------------------------
    def legendre_rows(self, x: np.ndarray, scale: np.ndarray, mode: int = 0) -> cp.ndarray:
        """Table rows at sin(lat) = x: mode 0 P * scale, 1 dP/dlat, 2 P / cos(lat)."""
        n = x.size
        P = cp.empty((n, self.nk), dtype=cp.float32)
        bx = 32
        xd, sd = self.up(np.asarray(x, np.float64), np.asarray(scale, np.float64))
        self.k_table((n, (self.MM + bx - 1) // bx), (bx,),
                     (xd, sd, self.off_d, np.int32(self.L), np.int32(self.nk), np.int32(n), np.int32(mode), P))
        return P

    #: kernel shape for the Legendre stage: "flat" (thread per (r, j, m)), "block" (block
    #: per (r, j)) or "auto". Measured on the MX110 (Ben 2, L = 22): flat was faster or equal
    #: for scalars (6x for m = 0 only), block 20-30 % faster in most wind cases.
    LEGENDRE_SHAPE = "auto"

    def legendre_shape(self, Mc, wind=False):
        if self.LEGENDRE_SHAPE != "auto":
            return self.LEGENDRE_SHAPE
        return "block" if wind and Mc > 1 else "flat"

    def _tables(self, plan, wind):
        """Latitude tables (memoized): P, or (H, Q) for the wind; folded rows for a latitude mean."""
        key = _key(plan.lat_x, plan.lat_scale, plan.lat_fold_w is not None, wind)
        got = self.memo.get(("T", key))
        if got is None:
            modes = (1, 2) if wind else (0,)
            got = []
            for mode in modes:
                T = self.legendre_rows(plan.lat_x, plan.lat_scale, mode)
                if plan.lat_fold_w is not None:     # Gauss-weighted mean row
                    T = cp.ascontiguousarray(self.up(np.asarray(plan.lat_fold_w, np.float32))[0][None, :] @ T)
                got.append(T)
            self.memo[("T", key)] = got
        return key, got

    def phases(self, lon_rad: np.ndarray, fold: bool) -> cp.ndarray:
        m = cp.arange(self.MM, dtype=cp.float32)[:, None]
        if fold:      # longitude mean: only m = 0 survives
            return (m == 0).astype(cp.complex64)
        w = cp.where(m == 0, 1.0, 2.0).astype(cp.float32)
        lam = self.up(np.asarray(lon_rad, np.float32))[0][None, :]
        return cp.ascontiguousarray((w * cp.exp(1j * m * lam)).astype(cp.complex64))

    # -- evaluation ----------------------------------------------------------------
    def evaluate(self, sel, points=None, interpolate_time=False, plan=None, timing=False):
        """Returns (values, plan): values a device float32 array with one dimension
        per axis role, ordered (y, x); masked samples are NaN. On device memory
        exhaustion the memo is dropped and the evaluation retried once."""
        try:
            return self._evaluate(sel, points, interpolate_time, plan, timing)
        except cp.cuda.memory.OutOfMemoryError:
            self.memo.clear()
            self.stream.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            return self._evaluate(sel, points, interpolate_time, plan, timing)

    def _evaluate(self, sel, points=None, interpolate_time=False, plan=None, timing=False):
        plan = plan or make_plan(self.info, sel, points, interpolate_time)
        q, co = plan.q, plan.coords
        info = self.info
        src, ss, sr, rowbase = self._source(q)
        nB = len(q.bases)                       # coefficient rows per (time, level) sample
        nBo = 2 if q.wind == 3 else 1 if q.wind else nB   # rows the Fourier stage sums
        bkind, brow0, bper = [], [], []
        for kind, fname in q.bases:
            bkind.append({"scalar": 0, "psi": 1, "chi": 2}[kind])
            brow0.append(rowbase.get(fname, -1))
            bper.append(int(info.fields.get(fname, info.fields.get("zeta", {"levels": False}))["levels"]))
        nT = plan.tptr.size - 1
        nK = plan.kptr.size - 1
        nPhi = 1 if plan.lat_fold_w is not None else plan.lat_x.size
        nLam = 1 if plan.lon_fold else plan.lon_rad.size
        MM, nk = self.MM, self.nk
        Mc = 1 if plan.lon_fold else MM          # orders that survive the longitude stage
        per_t = nK * (nB * nk * 8 + nBo * nPhi * Mc * 8) + nK * nPhi * nLam * 8
        chunk = max(1, min(nT, self.CHUNK_BYTES // max(per_t, 1)))
        st = self.stream
        marks = []
        with st:
            if timing:
                marks.append(("start", st.record()))
            up = self.up(plan.tptr, plan.ts, plan.tw, plan.kptr, plan.kl, plan.kw, plan.ksig, plan.kmask,
                         *(np.asarray(x, np.int32) for x in (bkind, brow0, bper)))
            d = dict(zip(("tptr", "ts", "tw", "kptr", "kl", "kw", "ksig", "kmask"), up[:8]), b=up[8:])
            lat_key, tables = self._tables(plan, bool(q.wind))
            ph_key = _key(plan.lon_rad, plan.lon_fold)
            Ph = self.memo.get(("Ph", ph_key))
            if Ph is None:
                Ph = self.memo[("Ph", ph_key)] = self.phases(plan.lon_rad, plan.lon_fold)
            ckey = _key(q.id, self.layout, plan.tptr, plan.ts, plan.tw, plan.kptr, plan.kl, plan.kw)
            out, acc = None, None
            tco = co["time"]
            for t0 in range(0, nT, chunk):
                nt = min(chunk, nT - t0)
                NR = nt * nK * nB
                ck = (ckey, t0, nt)
                C = self.memo.get(("C",) + ck)
                if C is None:
                    C = cp.empty((NR, nk), dtype=cp.complex64)
                    gy, gz = _grid(NR)
                    self.k_prepare(((nk + 127) // 128, gy, gz), (128,),
                                   (src, np.int64(ss), np.int64(sr), d["tptr"], d["ts"], d["tw"],
                                    np.int32(t0), np.int32(nt), d["kptr"], d["kl"], d["kw"], np.int32(nK),
                                    *d["b"], np.int32(nB), self.ilap_d, np.int32(nk), C))
                    self.memo[("C",) + ck] = C          # chunks too: the LRU bounds the bytes
                if timing:
                    marks.append(("prepare", st.record()))
                gk = ("G", ck, lat_key, Mc)
                G = self.memo.get(gk)
                if G is None:
                    NS = nt * nK
                    G = cp.empty((NS * nBo * nPhi, Mc), dtype=cp.complex64)
                    nG = (NS if q.wind else NR) * nPhi
                    if self.legendre_shape(Mc, bool(q.wind)) == "flat":   # one thread per (r, j, m)
                        grid, block = _flat(nG * Mc, 128), (128,)
                        kw, kl = self.k_wind, self.k_legendre
                    else:                                   # one block per (r, j)
                        gx = min(nG, 65535)
                        grid, block = (gx, (nG + gx - 1) // gx), (32 if Mc <= 32 else 64,)
                        kw, kl = self.k_wind_blk, self.k_legendre_blk
                    if q.wind:
                        kw(grid, block, (C, tables[0], tables[1], self.off_d, np.int32(self.L), np.int32(nk),
                                         np.int64(NS), np.int32(nPhi), np.int32(q.wind), np.int32(Mc), G))
                    else:
                        kl(grid, block, (C, tables[0], self.off_d, np.int32(self.L), np.int32(nk),
                                         np.int64(NR), np.int32(nPhi), np.int32(Mc), G))
                    self.memo[gk] = G
                if timing:
                    marks.append(("legendre", st.record()))
                V = cp.empty((nt * nK * nPhi, nLam), dtype=cp.float32)
                rows = nt * nK * nPhi
                fargs = (G, Ph, np.int32(MM), np.int32(nLam), np.int64(nt * nK), np.int32(nBo),
                         np.int32(nPhi), np.int32(nK), d["ksig"], d["kmask"], np.int32(q.fn),
                         np.float32(self._p0(q)), np.float32(self._p1(q)), np.int32(Mc), V)
                if nLam >= 64:
                    gy, gz = _grid((rows + 15) // 16)
                    bx = 128 if nLam >= 128 else 64
                    self.k_fourier(((nLam + bx - 1) // bx, gy, gz), (bx,), fargs,
                                   shared_mem=16 * nBo * MM * 8)
                else:                                 # few columns: one thread per (row, lam)
                    gx, gy = _flat(rows * nLam, 128)
                    self.k_fourier_rows((gx, gy), (128,), fargs)
                if timing:
                    marks.append(("fourier", st.record()))
                V = V.reshape(nt, nK, nPhi, nLam)
                V = self._spatial(V, co)
                if tco.role == "reduce" and not tco.fold:
                    acc = self._time_accumulate(acc, V, tco, t0)
                elif nt == nT:
                    out = V                     # one chunk: no copy
                else:
                    if out is None:
                        out = cp.empty((nT,) + V.shape[1:], dtype=cp.float32)
                    out[t0:t0 + nt] = V
                if timing:
                    marks.append(("reduce", st.record()))
            if acc is not None:
                out = acc
            values = self._arrange(out, sel)
            if timing:
                marks.append(("arrange", st.record()))
        if timing:
            st.synchronize()
            t = {}
            for (name, ev), (_, prev) in zip(marks[1:], marks[:-1]):
                t[name] = t.get(name, 0.0) + cp.cuda.get_elapsed_time(prev, ev)
            self.timing = t
        return values, plan

    def fetch(self, values) -> np.ndarray:
        """Host copy of a result, ordered after the engine's (non-blocking) stream."""
        out = values.get(stream=self.stream)
        self.stream.synchronize()
        return out

    def _p0(self, q):
        if q.fn == FN_DENSITY:
            return float(self.info.gas_constant)
        if q.fn == FN_AFFINE:
            return float(self.info.mean_depth)
        return 0.0

    def _p1(self, q):
        return 1.0 / float(self.info.gravity) if q.fn == FN_AFFINE else 0.0

    def _red(self, V, axis, op, weights):
        if op == "mean":                      # weighted sum as a matrix-vector product (cuBLAS)
            n = V.shape[axis]
            w = np.full(n, 1.0 / n) if weights is None else np.asarray(weights)
            w = self.up(w.astype(np.float32))[0]
            Vm = cp.moveaxis(V, axis, -1)
            out = cp.ascontiguousarray(Vm).reshape(-1, n) @ w
            return cp.expand_dims(out.reshape(Vm.shape[:-1]), axis)
        f = fmin_reduce if op == "min" else fmax_reduce
        return f(V, axis=axis, keepdims=True)

    def _spatial(self, V, co):
        for c, ax in (("longitude", 3), ("latitude", 2), ("vertical", 1)):
            p = co[c]
            if p.role == "reduce" and not p.fold:
                V = self._red(V, ax, p.op, p.weights)
        return V

    def _time_accumulate(self, acc, V, tco, t0):
        nt = V.shape[0]
        if tco.op == "mean":
            w = (np.full(tco.n, 1.0 / tco.n) if tco.weights is None else tco.weights)[t0:t0 + nt]
            part = (V * self.up(np.asarray(w, np.float32))[0].reshape(-1, 1, 1, 1)).sum(axis=0, keepdims=True)
            return part if acc is None else acc + part
        f = fmin_reduce if tco.op == "min" else fmax_reduce
        part = f(V, axis=0, keepdims=True)
        if acc is None:
            return part
        return (cp.fmin if tco.op == "min" else cp.fmax)(acc, part)

    @staticmethod
    def _arrange(cube, sel):
        roles = roles_of(sel)
        order = dict(time=0, vertical=1, latitude=2, longitude=3)
        keep = [c for c in (next((c for c in COORDS if roles[c] == "y"), None),
                            next((c for c in COORDS if roles[c] == "x"), None)) if c is not None]
        drop = tuple(order[c] for c in order if c not in keep)
        arr = cp.squeeze(cube, axis=drop) if drop else cube
        if len(keep) == 2 and order[keep[0]] > order[keep[1]]:
            arr = arr.T
        return cp.ascontiguousarray(arr)

    # -- display -----------------------------------------------------------------
    def present(self, values, ix, iy, out, lut="sequential", limits=None, signed=False,
                nan_rgba=0xFF505050):
        """Colour-map ``values`` (ny, nx) into ``out`` (ph, pw) RGBA through pixel maps."""
        with self.stream:
            if limits is None:          # per frame, on the device, no host sync
                lo, hi = fmin_reduce(values), fmax_reduce(values)
                if signed:
                    a = cp.maximum(cp.abs(lo), cp.abs(hi))
                    lo, hi = -a, a
                self.lim[0] = lo
                self.lim[1] = hi
            else:
                self.lim[...] = self.up(np.asarray(limits, dtype=np.float32))[0]
            ph, pw = out.shape
            table = self.lut[lut]
            self.k_present(((pw + 127) // 128, ph), (128,),
                           (values, np.int32(values.shape[-1]), ix, iy, np.int32(pw), np.int32(ph),
                            table, np.int32(table.size), self.lim, np.uint32(nan_rgba), out))


# ----------------------------------------------------------------------------
# Colour maps and PNG
# ----------------------------------------------------------------------------

def _pack(stops, n=256):
    stops = np.asarray(stops, dtype=float)
    t = np.linspace(0, 1, n)
    rgb = np.stack([np.interp(t, stops[:, 0], stops[:, i]) for i in (1, 2, 3)], -1)
    rgb8 = np.round(rgb * 255).astype(np.uint32)
    return rgb8[:, 0] | (rgb8[:, 1] << 8) | (rgb8[:, 2] << 16) | (np.uint32(255) << 24)


def lut_diverging(n=256):
    """Dark blue - white - dark red, for signed quantities (zero at the centre)."""
    return _pack([[0.00, 0.020, 0.188, 0.380], [0.15, 0.129, 0.400, 0.674], [0.30, 0.263, 0.576, 0.765],
                  [0.42, 0.573, 0.773, 0.871], [0.50, 0.969, 0.969, 0.969], [0.58, 0.992, 0.859, 0.780],
                  [0.70, 0.957, 0.647, 0.510], [0.85, 0.839, 0.376, 0.302], [1.00, 0.404, 0.000, 0.122]], n)


def lut_sequential(n=256):
    """A monotone-lightness dark violet - teal - yellow ramp for positive quantities."""
    return _pack([[0.00, 0.050, 0.030, 0.230], [0.15, 0.230, 0.090, 0.450], [0.32, 0.250, 0.300, 0.560],
                  [0.50, 0.130, 0.520, 0.560], [0.68, 0.180, 0.700, 0.470], [0.84, 0.560, 0.840, 0.270],
                  [1.00, 0.990, 0.910, 0.150]], n)


def write_png(path, rgba_u32: np.ndarray, flip=True):
    """``rgba_u32`` (H, W) packed RGBA8 with row 0 at the bottom; writes a PNG."""
    img = rgba_u32[::-1] if flip else rgba_u32
    h, w = img.shape
    raw = np.ascontiguousarray(img).view(np.uint8).reshape(h, w * 4)
    data = b"".join(b"\x00" + raw[i].tobytes() for i in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(data, 6)) + chunk(b"IEND", b""))
