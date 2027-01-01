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
  and masked outside them; a vertical mean (an extension: the Viewer refuses it)
  uses the native layers, each weighted by its thickness in sigma between the
  archive's interfaces (the model's own layer sum; for one column the mass-weighted
  mean, since dp = p_s dsigma); min/max use the native full levels;
* latitude/longitude: a reduction uses the native Gaussian grid (Gauss weights;
  plain mean over equally spaced longitudes), refused when the archive has no
  Gaussian grid; fixed points and axes are exact band-limited synthesis at the
  requested points;
* reductions apply in the order longitude, latitude, vertical, time;
* a reduction may be limited to a range (an extension of the Viewer's language):
  saved states ``first``..``last`` in time, as before, and native samples between
  ``first`` and ``last`` in sigma, latitude or longitude (degrees, inclusive). A
  longitude range runs eastward from ``first`` and wraps past 360 when ``last`` <
  ``first``. A latitude mean keeps the Gauss weights of the rows in range, a longitude
  mean the plain mean of the longitudes in range. A vertical min/max takes the full
  levels in range; a vertical mean over sigma ``first``..``last`` takes each layer's
  overlap with the interval (a layer cut by an end counts with the part inside).

Evaluation, all on the device. Every coordinate becomes a sample set; each
sample is a weighted combination of native samples. For quantities linear in
the stored coefficients (stored fields, u, v, an affine layer depth) a mean
reduction is folded into weights *before* synthesis: a time mean into weights
over saved states, a longitude mean into the m = 0 term, a latitude mean into
a Gauss-weighted Legendre row (a longitude range: one phase column, the mean of
e^{i m lon} over the longitudes in range). This is exact (to float32) and keeps the cost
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
from dataclasses import dataclass, field, replace

import cupy as cp
import numpy as np

from tropoi.spatial.laplacian import laplacian_eigenvalues

from . import surfaces
from .archive import GpuArchive, grid_nodes, native_nodes, nearest_node, triangle
from .catalog import (ALONG_LEVELS, ZONAL, NATIVE, FN_AFFINE, FN_DENSITY, FN_KE, FN_SUM, NO_INTERFACE_MEAN, NO_LEVEL_MEAN, NO_SURFACE_MEAN, NO_QUADRATURE, NO_VERTICAL_MEAN,
                      NOT_SPECTRAL, QUANTITIES, SPECTRA, SURFACE_PRESSURE, Quantity, SelectionError, Spectrum,
                      coordinates, directed, has_vertical, in_range, layer_weights, levels_shown, no_anomaly, round_parallels)
from .contours import LABEL_BOX
from .terrain import hydrostatic_weights

ORDER = ("longitude", "latitude", "vertical", "time")     # the Viewer's reduction order
END_TOLERANCE = 1.0e-9                                     # pe_surfaces.END_TOLERANCE
POLE_OFFSET_DEG = 1.0e-5                                   # host_synthesis.POLE_OFFSET_DEG
#: contours: automatic interval at most this many bands; most levels one plot draws (the
#: Viewer's MAX_LEVELS); half-size in pixels of the box kept free around a label
AUTO_BANDS, MAX_LEVELS = 12, 200


# ----------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------

#: helpers the display kernels and the overlay kernels (strokes.py) share
SHARED = r"""
// Distance in pixels to the nearest contour line (a multiple k of the interval, inside the
// limits) crossing the 3 x 3 neighbourhood; 1e9 when none does. g = levels per pixel.
__device__ __forceinline__ float contour_distance(const float* __restrict__ F, int pw, int ph, int px,
        int py, float inv, float klo, float khi, float* k_out, float* g_out)
{
    const float* c = F + (long long)py * pw + px;
    float f = c[0] * inv;
    if (isnan(f)) return 1e9f;
    float k = rintf(f);
    if (k < klo || k > khi) return 1e9f;
    float a = f, b = f;
    int xm = px > 0 ? -1 : 0, xp = px < pw - 1 ? 1 : 0, ym = py > 0 ? -1 : 0, yp = py < ph - 1 ? 1 : 0;
    for (int j = ym; j <= yp; ++j) for (int i = xm; i <= xp; ++i) {
        float v = c[j * pw + i] * inv;
        a = fminf(a, v); b = fmaxf(b, v);              // NaN neighbours are ignored
    }
    if (!(a < k && b >= k)) return 1e9f;
    float l = c[xm] * inv, r = c[xp] * inv, d = c[ym * pw] * inv, u = c[yp * pw] * inv;
    int nx = xp - xm, ny = yp - ym;
    if (isnan(l)) { l = f; nx = xp; }
    if (isnan(r)) { r = f; nx -= xp; }
    if (isnan(d)) { d = f; ny = yp; }
    if (isnan(u)) { u = f; ny -= yp; }
    float gx = nx > 0 ? (r - l) / nx : 0.f, gy = ny > 0 ? (u - d) / ny : 0.f;
    float g = sqrtf(gx * gx + gy * gy);
    *k_out = k; *g_out = g;
    return g > 0.f ? fabsf(f - k) / g : 1e9f;
}

__device__ __forceinline__ unsigned int blend(unsigned int c, unsigned int ink, float a)
{
    unsigned int out = 0xFF000000u;
    for (int s = 0; s < 24; s += 8) {
        float x = (float)((c >> s) & 255u), y = (float)((ink >> s) & 255u);
        out |= (unsigned int)(x + a * (y - x) + 0.5f) << s;
    }
    return out;
}
"""

_SRC = SHARED + r"""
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
// 3: the static row S (surface elevation), the same for every state and level.
// psi_lm / a = ilap_l zeta_lm with ilap_l = -a / (l (l + 1)), 0 for l = 0.
// band[k]: 1 for a coefficient kept, 0 for one outside the selected band (all ones by default).
__global__ void prepare(const float2* __restrict__ A, long long ss, long long sr,
        const int* __restrict__ tptr, const int* __restrict__ ts, const float* __restrict__ tw,
        int t0, int nT,
        const int* __restrict__ kptr, const int* __restrict__ kl, const float* __restrict__ kw, int nK,
        const int* __restrict__ bkind, const int* __restrict__ brow0, const int* __restrict__ bper, int nB,
        const float* __restrict__ ilap, const float* __restrict__ band, int nk,
        const float2* __restrict__ S, float2* __restrict__ C)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    long long r = blockIdx.y + (long long)gridDim.y * blockIdx.z;
    if (k >= nk || r >= (long long)nT * nK * nB) return;
    int b = r % nB, ik = (r / nB) % nK, it = r / ((long long)nB * nK) + t0;
    int kind = bkind[b], r0 = brow0[b];
    float2 out = make_float2(0.f, 0.f);
    if (kind == 3) {
        out.x = S[k].x * band[k]; out.y = S[k].y * band[k];
    } else if (r0 >= 0) {
        out = tapsum(A, ss, sr, k, r0, bper[b], tptr[it], tptr[it + 1], ts, tw, kptr[ik], kptr[ik + 1], kl, kw);
        float f = band[k];
        if (kind != 0) f *= ilap[k];
        out.x *= f; out.y *= f;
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
                        const int* __restrict__ kmask, int fn, float p0, float p1, float p2, int Mc,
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
            case 6: v = 0.5f * (x0 * x0 + x1 * x1); break;
            case 7: v = p0 + p1 * x0 + p2 * x1; break;
            default: v = x0;
        }
        if (kmask[ik]) v = __int_as_float(0x7fc00000);
        V[row * nLam + lam] = v;
    }
}

__device__ __forceinline__ float apply_fn(int fn, float x0, float x1, float s, float p0, float p1, float p2)
{
    switch (fn) {
        case 1: return expf(x0);
        case 2: return hypotf(x0, x1);
        case 3: return s * expf(x0);
        case 4: return s * expf(x1) / (p0 * x0);
        case 5: return p0 + p1 * x0;
        case 6: return 0.5f * (x0 * x0 + x1 * x1);
        case 7: return p0 + p1 * x0 + p2 * x1;
        default: return x0;
    }
}

// Same result as fourier, one thread per (row, lam): for few longitude columns (a fixed
// longitude, or a longitude mean), where fourier would leave most of each block idle.
__global__ void fourier_rows(const float2* __restrict__ G, const float2* __restrict__ Ph, int MM, int nLam,
                             long long nTK, int nB, int nPhi, int nK, const float* __restrict__ ksig,
                             const int* __restrict__ kmask, int fn, float p0, float p1, float p2, int Mc,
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
    float v = apply_fn(fn, x[0], x[1], ksig[ik], p0, p1, p2);
    if (kmask[ik]) v = __int_as_float(0x7fc00000);
    V[(long long)row * nLam + lam] = v;
}

// Values on surfaces of constant pressure: V[t][p][i] = fn(a, b), each of a and b linear in ln sigma
// between two of the nW levels from k0 on (A[t][w][i], B alike or absent), at ln sigma = lnp[p] - lps[t][i].
// x: ln sigma of all K levels. A sample without a value is a NaN with the code of surfaces.py.
__global__ void on_pressure(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ lps,
                            long long nt, int nW, int k0, const float* __restrict__ x, int K, long long nI,
                            const float* __restrict__ lnp, int nP, int fn, float gas, float* __restrict__ V)
{
    long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x + (long long)blockIdx.y * gridDim.x * blockDim.x;
    if (at >= nt * nP * nI) return;
    long long tp = at / nI, i = at - tp * nI, t = tp / nP;
    float d = lnp[tp - t * nP] - lps[t * nI + i];
    int code = d > 0.f ? 1 : d < x[0] ? 2 : d > x[K - 1] ? 3 : 0;
    if (!code) {
        int lo = 0, hi = K - 1;                       // x[lo] <= d <= x[hi]
        while (hi - lo > 1) {
            int mid = (lo + hi) / 2;
            if (x[mid] <= d) lo = mid; else hi = mid;
        }
        int w = lo - k0;
        if (w < 0 || w + 1 >= nW) code = 4;
        else {
            float s = (d - x[lo]) / (x[lo + 1] - x[lo]);
            const float* a = A + (t * nW + w) * nI + i;
            float va = a[0] + s * (a[nI] - a[0]), vb = 0.f;
            if (B) {
                const float* b = B + (t * nW + w) * nI + i;
                vb = b[0] + s * (b[nI] - b[0]);
            }
            V[at] = fn == 2 ? hypotf(va, vb) : fn == 6 ? 0.5f * (va * va + vb * vb)
                  : fn == 4 ? expf(lnp[tp - t * nP]) / (gas * va) : va;
            return;
        }
    }
    V[at] = __int_as_float(0x7fc00000 | code);
}

// The same on surfaces of constant geopotential: V[(t, z), i]. PHI[t][w][i]: the geopotential of the levels,
// which decreases downward; G[i]: that of the ground; phi[z]: the targets. A is absent for pressure.
__global__ void on_height(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ PHI,
                          const float* __restrict__ G, const float* __restrict__ lps, long long nt, int nW, int k0,
                          const float* __restrict__ x, int K, long long nI, const float* __restrict__ phi, int nZ,
                          int fn, float gas, float* __restrict__ V)
{
    long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x + (long long)blockIdx.y * gridDim.x * blockDim.x;
    if (at >= nt * nZ * nI) return;
    long long tz = at / nI, i = at - tz * nI, t = tz / nZ;
    const float* h = PHI + t * nW * nI + i;
    float p = phi[tz - t * nZ];
    int code = p < G[i] ? 1 : p > h[0] ? (k0 ? 4 : 2) : p < h[(nW - 1) * nI] ? (k0 + nW < K ? 4 : 3) : 0;
    if (code) { V[at] = __int_as_float(0x7fc00000 | code); return; }
    int lo = 0, hi = nW - 1;                          // h[lo] >= p >= h[hi]
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (h[mid * nI] >= p) lo = mid; else hi = mid;
    }
    float s = (h[lo * nI] - p) / (h[lo * nI] - h[hi * nI]);
    float va = 0.f, vb = 0.f, q = 0.f;
    if (A) { const float* a = A + (t * nW + lo) * nI + i; va = a[0] + s * (a[nI] - a[0]); }
    if (B) { const float* b = B + (t * nW + lo) * nI + i; vb = b[0] + s * (b[nI] - b[0]); }
    if (fn == 3 || fn == 4) q = expf(lps[t * nI + i] + x[k0 + lo] + s * (x[k0 + hi] - x[k0 + lo]));
    V[at] = fn == 2 ? hypotf(va, vb) : fn == 6 ? 0.5f * (va * va + vb * vb) : fn == 3 ? q : fn == 4 ? q / (gas * va) : va;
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

// Pixels whose sample is a NaN that says "below the ground" (surfaces.py) get the colour of the ground.
__global__ void ground(const unsigned int* __restrict__ V, int nx, const int* __restrict__ ix,
                       const int* __restrict__ iy, int pw, int ph, unsigned int below, unsigned int colour,
                       unsigned int* __restrict__ out)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y;
    if (px >= pw || py >= ph || ix[px] < 0 || iy[py] < 0) return;
    if (V[(long long)iy[py] * nx + ix[px]] == below) out[(long long)py * pw + px] = colour;
}

// Magnitude and phase: the hue of the phase (degrees, -180..180) over the background, with an
// opacity from the magnitude between lim[0] and lim[1]; NaN magnitude: the mask colour.
__global__ void present_phase(const float* __restrict__ M, const float* __restrict__ A, int nx,
                              const int* __restrict__ ix, const int* __restrict__ iy, int pw, int ph,
                              const unsigned int* __restrict__ hue, int nhue, const float* __restrict__ lim,
                              unsigned int back, unsigned int nanc, unsigned int* __restrict__ out)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y;
    if (px >= pw || py >= ph) return;
    int sx = ix[px], sy = iy[py];
    unsigned int c = nanc;
    if (sx >= 0 && sy >= 0) {
        long long i = (long long)sy * nx + sx;
        float m = M[i];
        if (!isnan(m)) {
            float a = fminf(fmaxf((m - lim[0]) / fmaxf(lim[1] - lim[0], 1e-30f), 0.f), 1.f);
            float t = (A[i] + 180.f) / 360.f;
            t = t - floorf(t);
            unsigned int h = hue[(int)(t * nhue) % nhue];
            unsigned int o = 0xFF000000u;
            for (int s = 0; s < 24; s += 8) {
                float x = (float)((back >> s) & 255u), y = (float)((h >> s) & 255u);
                o |= (unsigned int)(x + a * (y - x) + 0.5f) << s;
            }
            c = o;
        }
    }
    out[(long long)py * pw + px] = c;
}

// Limits of one frame: lim[0], lim[1] in; symmetric about zero for a signed field; widened
// for a line's value axis (pad, including zero when signed); lim[2] = contour interval:
// the requested one, or the smallest of 1, 2, 2.5, 5 x 10^k giving at most `target`
// intervals, and never more than `maxlev` levels (the Viewer's niceStep and MAX_LEVELS).
__device__ double nice_step(double raw)
{
    double base = pow(10.0, floor(log10(raw)));
    const double f[5] = {1.0, 2.0, 2.5, 5.0, 10.0};
    for (int i = 0; i < 5; ++i) if (f[i] * base >= raw * (1.0 - 1e-6)) return f[i] * base;
    return 10.0 * base;
}
__global__ void finish_limits(float* __restrict__ lim, int symmetric, int line, int zero, float pad,
                              float interval, int target, int maxlev)
{
    double lo = lim[0], hi = lim[1];
    if (symmetric) { double a = fmax(fabs(lo), fabs(hi)); lo = -a; hi = a; }
    if (line) {
        if (zero) { lo = fmin(lo, 0.0); hi = fmax(hi, 0.0); }
        if (!(hi > lo)) { lo -= 1.0; hi += 1.0; }
        double w = (hi - lo) * pad; lo -= w; hi += w;
    }
    double step = 0.0, range = hi - lo;
    if (interval >= 0.f && range > 0.0 && isfinite(range)) {
        step = interval > 0.f ? (double)interval : nice_step(range / target);
        if (floor(hi / step) - ceil(lo / step) + 1.0 > maxlev) step = nice_step(range / (maxlev - 1));
    }
    lim[0] = (float)lo; lim[1] = (float)hi; lim[2] = (float)step;
}

// The field at every pixel, linear between neighbouring samples; NaN if a used corner is NaN.
__global__ void resample(const float* __restrict__ V, int nx,
                         const int* __restrict__ x0, const int* __restrict__ x1, const float* __restrict__ wx,
                         const int* __restrict__ y0, const int* __restrict__ y1, const float* __restrict__ wy,
                         int pw, int ph, float* __restrict__ F)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y;
    if (px >= pw || py >= ph) return;
    float u = wx[px], w = wy[py];
    const float* a = V + (long long)y0[py] * nx;
    const float* b = V + (long long)y1[py] * nx;
    float lo = (u < 1.f ? (1.f - u) * a[x0[px]] : 0.f) + (u > 0.f ? u * a[x1[px]] : 0.f);
    float hi = (u < 1.f ? (1.f - u) * b[x0[px]] : 0.f) + (u > 0.f ? u * b[x1[px]] : 0.f);
    F[(long long)py * pw + px] = (w < 1.f ? (1.f - w) * lo : 0.f) + (w > 0.f ? w * hi : 0.f);
}

__device__ __forceinline__ unsigned int lookup(const unsigned int* __restrict__ lut, int nlut,
                                               float v, float lo, float hi)
{
    float t = fminf(fmaxf((v - lo) / fmaxf(hi - lo, 1e-30f), 0.f), 1.f);
    return lut[(int)(t * (nlut - 1) + 0.5f)];
}
// Black on light colours, white on dark ones (contours.ink does the same on the host).
__device__ __forceinline__ unsigned int ink_on(unsigned int c)
{
    float y = 0.299f * (c & 255u) + 0.587f * ((c >> 8) & 255u) + 0.114f * ((c >> 16) & 255u);
    return y > 110.f ? 0xFF000000u : 0xFFFFFFFFu;
}

// The colour of the band [k D, (k + 1) D) that v lies in: that of its centre value. Values beyond
// the limits take the outermost band's.
__device__ __forceinline__ unsigned int band_colour(const unsigned int* __restrict__ lut, int nlut,
                                                    const float* __restrict__ lim, float v)
{
    float inv = 1.f / lim[2];
    float b = fminf(fmaxf(floorf(v * inv), floorf(lim[0] * inv + 1e-3f)), ceilf(lim[1] * inv - 1e-3f) - 1.f);
    return lookup(lut, nlut, (b + 0.5f) * lim[2], lim[0], lim[1]);
}

// Filled bands with a line at every level inside the limits.
__global__ void contour_shade(const float* __restrict__ F, int pw, int ph, const unsigned int* __restrict__ lut,
                              int nlut, const float* __restrict__ lim, unsigned int nanc,
                              unsigned int* __restrict__ out)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y;
    if (px >= pw || py >= ph) return;
    float v = F[(long long)py * pw + px], lo = lim[0], hi = lim[1], D = lim[2];
    unsigned int c = nanc;
    if (!isnan(v)) {
        if (D > 0.f) {
            float inv = 1.f / D, k, g;
            c = band_colour(lut, nlut, lim, v);
            float d = contour_distance(F, pw, ph, px, py, inv, ceilf(lo * inv - 1e-3f), floorf(hi * inv + 1e-3f), &k, &g);
            if (d < 1.05f)
                c = blend(c, ink_on(lookup(lut, nlut, k * D, lo, hi)), 0.75f * fminf(1.05f - d, 1.f));
        } else c = lookup(lut, nlut, v, lo, hi);
    }
    out[(long long)py * pw + px] = c;
}

// One label per tile: the contour pixel nearest the tile's centre whose box of half-size
// (mx, my) stays inside the tile, where neighbouring lines are more than 9 pixels apart.
// The tile's record of `out`, `size` integers long, starts with (x, y, k); x = -1 when it has none.
__global__ void contour_labels(const float* __restrict__ F, int pw, int ph, const float* __restrict__ lim,
                               int tx, int ty, int mx, int my, int size, int* __restrict__ out)
{
    __shared__ float best[128];
    __shared__ int at[128];
    __shared__ float lev[128];
    int bx = blockIdx.x, by = blockIdx.y, id = threadIdx.x;
    int xa = bx * pw / tx + mx, xb = (bx + 1) * pw / tx - mx;
    int ya = by * ph / ty + my, yb = (by + 1) * ph / ty - my;
    int w = xb - xa, h = yb - ya;
    float D = lim[2], s = 1e30f, sk = 0.f;
    int sp = -1;
    if (D > 0.f && w > 0 && h > 0) {
        float inv = 1.f / D, klo = ceilf(lim[0] * inv - 1e-3f), khi = floorf(lim[1] * inv + 1e-3f), k, g;
        float cx = 0.5f * (xa + xb), cy = 0.5f * (ya + yb);
        for (int i = id; i < w * h; i += 128) {
            int px = xa + i % w, py = ya + i / w;
            float e = (px - cx) * (px - cx) + (py - cy) * (py - cy);
            if (e >= s) continue;
            float d = contour_distance(F, pw, ph, px, py, inv, klo, khi, &k, &g);
            if (d < 0.6f && g < 1.f / 9.f) { s = e; sp = py * pw + px; sk = k; }
        }
    }
    best[id] = s; at[id] = sp; lev[id] = sk;
    __syncthreads();
    if (id == 0) {
        int b = 0;
        for (int i = 1; i < 128; ++i) if (best[i] < best[b]) b = i;
        int* o = out + size * (by * tx + bx);
        o[0] = at[b] < 0 ? -1 : at[b] % pw;
        o[1] = at[b] < 0 ? -1 : at[b] / pw;
        o[2] = (int)lev[b];
    }
}

// What lies under each label's box, without the line it labels: the rest of the tile's record. From
// the frame before its lines are drawn, or, for filled contours, the bands of the field F.
__global__ void label_ground(const unsigned int* __restrict__ frame, const float* __restrict__ F, int pw,
                             const unsigned int* __restrict__ lut, int nlut, const float* __restrict__ lim,
                             unsigned int nanc, int tx, int mx, int my, int size, int* __restrict__ out)
{
    int* o = out + size * (blockIdx.y * tx + blockIdx.x);
    if (o[0] < 0) return;
    int w = 2 * mx + 1;
    for (int i = threadIdx.x; i < size - 3; i += blockDim.x) {
        long long at = (long long)(o[1] - my + i / w) * pw + o[0] - mx + i % w;
        o[3 + i] = (int)(!F ? frame[at] : isnan(F[at]) ? nanc : band_colour(lut, nlut, lim, F[at]));
    }
}

// A line plot: samples joined by straight segments, broken at NaN, with a dot per sample when
// `dot` > 0. The first `apart` samples and the last `rest` are joined to nothing and have a dot `lone`, or
// a stroke at the edge when they are off the scale. profile = 1 puts the coordinate on y and the value on x. pos: sample positions in
// pixels along the coordinate; first/last: the segments that can touch each pixel.
__global__ void present_line(const float* __restrict__ V, const float* __restrict__ pos, int n,
                             const int* __restrict__ first, const int* __restrict__ last, int profile,
                             float some, float lone, int apart, int rest, int over, int pw, int ph, const float* __restrict__ lim,
                             unsigned int back, unsigned int ink, unsigned int* __restrict__ out)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y;
    if (px >= pw || py >= ph) return;
    int c = profile ? py : px, nv = profile ? pw : ph;
    float x = c + 0.5f, y = (profile ? px : py) + 0.5f;
    float lo = lim[0], s = nv / fmaxf(lim[1] - lo, 1e-30f), a = 0.f;
    for (int i = first[c]; i <= last[c] || (n == 1 && i == 0); ++i) {
        float xa = pos[i], ya = (V[i] - lo) * s;
        float dot = i < apart || i >= n - rest ? lone : some, next = i + 1 < apart || i + 1 >= n - rest ? lone : some;
        if ((i < apart || i >= n - rest) && lone > 0.f && (ya > nv || ya < 0.f) && fabsf(x - xa) < 1.5f)
            a = fmaxf(a, (ya > nv ? y > nv - 10.f : y < 10.f) ? 1.f : 0.f);
        if (dot > 0.f && !isnan(ya)) a = fmaxf(a, dot + 0.5f - hypotf(x - xa, y - ya));
        if (i + 1 >= n) break;
        float xb = pos[i + 1], yb = (V[i + 1] - lo) * s;
        if (isnan(yb)) continue;
        if ((i + 1 < apart || i + 1 >= n - rest) && lone > 0.f && (yb > nv || yb < 0.f) && fabsf(x - xb) < 1.5f)
            a = fmaxf(a, (yb > nv ? y > nv - 10.f : y < 10.f) ? 1.f : 0.f);
        if (next > 0.f) a = fmaxf(a, next + 0.5f - hypotf(x - xb, y - yb));
        if (isnan(ya) || i < apart || i + 1 >= n - rest) continue;
        float dx = xb - xa, dy = yb - ya, q = dx * dx + dy * dy;
        float t = q > 0.f ? fminf(fmaxf(((x - xa) * dx + (y - ya) * dy) / q, 0.f), 1.f) : 0.f;
        a = fmaxf(a, 1.4f - hypotf(x - xa - t * dx, y - ya - t * dy));
    }
    unsigned int* o = out + (long long)py * pw + px;
    unsigned int under = over ? *o : back;
    *o = a > 0.f ? blend(under, ink, fminf(a, 1.f)) : under;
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


def _departures(V, round_):
    """``V`` less the mean along the last axis of ``round_``, taken of its differences from the first value there: float32
    keeps the few digits in which a large value changes round a parallel."""
    first = round_[..., :1]
    return (V - first) - (round_ - first).mean(axis=-1, keepdims=True)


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
    lon_avg: bool = False    # a folded longitude range: one phase column averaged over lon_rad
    band: np.ndarray | None = None    # per packed coefficient: 1 kept, 0 outside the band (None: all)
    notes: list = field(default_factory=list)
    mass_plan: "Plan | None" = None   # p_s on the same samples: horizontal means <p_s X> / <p_s>
    anomaly: bool = False    # without the zonal mean, hence without a constant part
    factor: Quantity | None = None    # what is synthesised, where ``q`` is the product of it and ``other``'s
    other: "Plan | None" = None       # the second factor of the product, on the same samples
    parallel: "Plan | None" = None    # the quantity at every native longitude of the samples, whose mean is taken off
    column: object = None    # how each sample is formed from the levels of other quantities (columns.py)
    functions: np.ndarray | None = None        # (sample, function of time): of a compact file, in place of the taps in time


def sigma_bracket(full, s):
    """(k, w, masked) for a constant-sigma surface: the Viewer's rule (nominal
    levels, linear in ln sigma, masked outside [sigma_1, sigma_K] widened by END_TOLERANCE)."""
    full = np.asarray(full, dtype=np.float64)
    if s < full[0] * (1 - END_TOLERANCE) or s > full[-1] * (1 + END_TOLERANCE):
        return 0, 0.0, True
    if full.size == 1:                         # one level: its value, nothing to interpolate
        return 0, 0.0, False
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


def _limited(part):
    return part.get("first") is not None and part.get("last") is not None


def roles_of(sel):
    return {c: (sel.get(c) or {"role": "none"})["role"] for c in coordinates(sel)}


@dataclass
class GridPlan:
    """What a gridded selection reads: native indices per coordinate, and the reductions."""
    q: Quantity
    coords: dict
    index: dict
    notes: list = field(default_factory=list)
    mass_plan: None = None
    anomaly: bool = False
    functions: np.ndarray | None = None        # (sample, function of time), where the time is phases of clocks


def make_grid_plan(info, sel, points=None, interpolate_time=False) -> GridPlan:
    """``sel`` as for :func:`make_plan`, on a gridded quantity; ``info`` is its own view
    (:meth:`ArchiveInfo.on`). Everything is a native sample: a fixed time, level, latitude or
    longitude takes the nearest one, which the plan's positions state, and nothing is
    interpolated. Reductions follow the spectral path's rules (cell weights in time, layer
    thickness, Gauss weights)."""
    q = QUANTITIES[sel["quantity"]]
    roles, vert = roles_of(sel), has_vertical(info, q)
    if sel.get("domain") == "spectral":
        raise SelectionError(f"{q.name}: {NOT_SPECTRAL[q.id]}")
    if vert != (roles["vertical"] != "none"):
        raise SelectionError(f"{q.name} has {'a' if vert else 'no'} vertical coordinate")
    for a in ("x", "y"):
        if sum(r == a for r in roles.values()) > 1:
            raise SelectionError(f"only one coordinate can be the {a} axis")
    lat, w_lat, lon = grid_nodes(info)
    nodes = dict(time=info.times, vertical=info.full_levels, latitude=lat, longitude=lon)
    coords, index, notes, functions = {}, {}, [], None
    if "phases" in sel["time"]:
        functions, at = phase_functions(info, sel["time"])
        if not np.array_equal(info.times, info.basis.times):
            raise SelectionError(f"{q.name}: saved {info.times.size} times only, which are on no clock")
        nodes["time"], sel = at, {**sel, "time": {"index": 0, **sel["time"]}}
    if interpolate_time and roles["time"] == "fixed" and functions is None:
        notes.append("saved states of a gridded quantity are not blended")
    for c in NATIVE:
        part, role = sel.get(c) or {"role": "none"}, roles[c]
        x = nodes[c]
        if role == "none":
            index[c], coords[c] = np.zeros(1, np.int64), CoordPlan("none")
            continue
        if role == "fixed":
            if c == "time":
                i = int(np.clip(round(part.get("index", 0)), 0, x.size - 1))
            elif c == "vertical":
                i = (int(np.clip(part["level"], 0, x.size - 1)) if "level" in part
                     else int(np.argmin(np.abs(x - part["sigma"]))))
            else:
                i, at = nearest_node(info, c, part["value"])
            if c in ("time", "vertical"):
                at = x[i]
            index[c], coords[c] = np.array([i]), CoordPlan("fixed", positions=np.array([at]))
            continue
        idx = np.arange(x.size)
        op = part.get("op", "mean") if role == "reduce" else None
        weights = None
        if c == "time":
            idx = np.arange(part.get("first", 0), part.get("last", x.size - 1) + 1)
            if op == "mean":
                weights = time_cell_weights(x[idx]) if functions is None else np.ones(idx.size)
        elif role != "reduce":
            if c in ("latitude", "longitude"):
                idx = native_nodes(info)[c == "longitude"][1]
        elif c == "vertical" and op == "mean":
            if info.interfaces is None:
                raise SelectionError(NO_LEVEL_MEAN if info.vertical == "level" else NO_INTERFACE_MEAN)
            first, last = (part["first"], part["last"]) if _limited(part) else info.interfaces[[0, -1]]
            weights = layer_weights(info.interfaces, first, last)
            idx = np.flatnonzero(weights > 0)
            weights = weights[idx]
        else:
            if _limited(part):
                idx = np.flatnonzero(in_range(x, part["first"], part["last"], wrap=c == "longitude"))
            if c == "latitude" and op == "mean":
                weights = np.asarray(w_lat)[idx]
        if idx.size == 0:
            raise SelectionError(f"no saved {c} sample in the range")
        if weights is not None:
            weights = weights / weights.sum()
        index[c] = idx
        coords[c] = CoordPlan(role, op=op, n=idx.size, positions=x[idx], weights=weights)
    return GridPlan(q, coords, index, notes, anomaly="anomaly" in sel, functions=functions)


def make_plan(info, sel, points=None, interpolate_time=False, allow_fold=True) -> Plan:
    """``sel``: dict(quantity, time, vertical, latitude, longitude), each coordinate
    a dict with ``role`` and, by role: fixed time ``index`` (float with
    ``interpolate_time``), fixed vertical ``sigma`` or ``level``, fixed lat/lon
    ``value`` (deg); axis/reduce time ``first``/``last``; reduce ``op``; reduce vertical,
    latitude or longitude ``first``/``last`` (sigma or degrees, optional).
    ``points`` gives lat/lon axis sample positions (deg). ``weighting`` =
    ``SURFACE_PRESSURE`` weights the latitude and longitude means by p_s. ``anomaly`` = ``ZONAL``
    takes the mean round the parallel off every sample, before any reduction."""
    q = QUANTITIES[sel["quantity"]]
    if q.formed:
        from . import columns
        return columns.make_plan(info, sel, points, interpolate_time)
    if q.factors:                              # nothing folds: a product of means is not the mean of the product
        one, two = (replace(p, q=q, factor=p.q) for p in (
            make_plan(info, {**sel, "quantity": f, "anomaly": ZONAL}, points, interpolate_time, allow_fold=False) for f in q.factors))
        return replace(one, other=two)
    zonal = q.eddy or "anomaly" in sel and q.linear       # left out as the order m = 0
    points = points or {}
    roles = roles_of(sel)
    vert = has_vertical(info, q)
    if vert and roles["vertical"] == "none":
        raise SelectionError(f"{q.name} has a vertical coordinate: give it a role")
    if not vert and roles["vertical"] != "none":
        raise SelectionError(f"{q.name} has no vertical coordinate in this archive")
    axes = [c for c in NATIVE if roles[c] in ("x", "y")]
    for a in ("x", "y"):
        if sum(roles[c] == a for c in NATIVE) > 1:
            raise SelectionError(f"only one coordinate can be the {a} axis")
    band = band_mask(info, sel.get("band"), zonal)
    mass = mass_weighting(info, sel, q)
    # which mean reductions fold into weights before synthesis. With p_s weights the horizontal
    # means are expanded, and so is a time mean (p_s varies in time); a vertical mean still folds,
    # since p_s does not vary along sigma: <p_s sum_k w_k X_k> = sum_k w_k <p_s X_k>
    fold, expanded_seen = {}, False
    for c in ORDER:
        if roles[c] != "reduce":
            continue
        op = sel[c].get("op", "mean")
        if mass and (c in ("latitude", "longitude") or c == "time"):
            if c != "time" and not info.quadrature:
                raise SelectionError(NO_QUADRATURE)
            fold[c] = False
            if c == "time":
                expanded_seen = True
            continue
        if c == "vertical" and op == "mean" and (info.interfaces is None or info.interfaces.size != info.nlev + 1):
            raise SelectionError(NO_VERTICAL_MEAN)
        if c in ("latitude", "longitude") and not info.quadrature:
            raise SelectionError(NO_QUADRATURE)
        if op not in ("mean", "min", "max"):
            raise SelectionError(f"unknown reduction {op!r}")
        if op == "mean" and q.linear and not expanded_seen and allow_fold:
            fold[c] = True
        else:
            fold[c], expanded_seen = False, True
    coords = {}
    notes = []
    S = info.times.size
    # --- time -----------------------------------------------------------------
    t = sel["time"]
    tl_ptr, tl_s, tl_w = [0], [], []
    functions = None
    if "phases" in t:                          # no saved state at all: the climate at a place of each clock
        functions, seconds = phase_functions(info, t)
        n = len(functions)
        tl_s, tl_w, tl_ptr = [0] * n, [1.0] * n, list(range(n + 1))
        coords["time"] = CoordPlan(t["role"], op=t.get("op") if t["role"] == "reduce" else None, n=n, positions=seconds)
        if t["role"] == "reduce" and t.get("op", "mean") == "mean" and fold.get("time"):
            functions, tl_s, tl_w, tl_ptr = functions.mean(axis=0, keepdims=True), [0], [1.0], [0, 1]
            coords["time"] = CoordPlan("reduce", op="mean", fold=True, n=1)
        notes.append("time: the climate that the clocks hold, without weather; not a moment of the run")
    elif t["role"] == "fixed":
        x = float(t["index"])
        if not 0 <= x <= S - 1:
            raise SelectionError("saved time index out of range")
        if interpolate_time and x != round(x) and info.basis is not None:
            functions = info.basis.between(x)
        if interpolate_time and x != round(x) and S > 1:
            i0 = min(int(math.floor(x)), S - 2)
            w = x - i0
            tl_s += [i0, i0 + 1]
            tl_w += [1 - w, w]
            notes.append(f"time: between saved states {i0} and {i0 + 1}, the clocks at that very time; not a saved state" if info.basis is not None
                         else f"time: linear blend of saved states {i0} and {i0 + 1} (w = {w:.3f}); not a saved state")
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
            if not masked and full.size == 1:
                kl.append(k)
                kw.append(1.0)
            elif not masked:
                kl += [k, k + 1]
                kw += [1 - w, w]
            ksig.append(s)
            kmask.append(int(masked))
            if masked:
                notes.append(f"sigma = {s:g} lies outside the native full levels: masked")
        kp.append(len(kl))
        coords["vertical"] = CoordPlan("fixed", positions=np.array(ksig))
    elif v["role"] == "reduce" and v.get("op", "mean") == "mean":
        faces = info.interfaces
        a, b = (float(v["first"]), float(v["last"])) if _limited(v) else (faces[0], faces[-1])
        dsig = layer_weights(faces, a, b)
        levels = np.flatnonzero(dsig > 0)
        if levels.size == 0:
            raise SelectionError(f"no native layer lies between sigma = {min(a, b):g} and {max(a, b):g}")
        w = dsig[levels] / dsig[levels].sum()
        whole = dsig[levels] / np.diff(faces)[levels]
        cut = int((whole < 1 - 1e-9).sum())
        if fold.get("vertical"):          # one sample: the weighted sum of the layers' coefficients
            kl += levels.tolist()
            kw += w.tolist()
            kp.append(len(kl))
            ksig.append(1.0)
            kmask.append(0)
            coords["vertical"] = CoordPlan("reduce", op="mean", fold=True, n=1,
                                           positions=info.full_levels[levels].copy())
        else:
            for k in levels.tolist():
                kl.append(k)
                kw.append(1.0)
                kp.append(len(kl))
                ksig.append(float(info.full_levels[k]))
                kmask.append(0)
            coords["vertical"] = CoordPlan("reduce", op="mean", n=levels.size, weights=w,
                                           positions=info.full_levels[levels].copy())
        notes.append(f"vertical mean: Δσ-weighted over σ {min(a, b):.4g}–{max(a, b):.4g} "
                     f"({levels.size} layer{'s' * (levels.size != 1)}{f', {cut} cut at an end' if cut else ''})")
    else:
        levels = np.arange(info.nlev)
        if v["role"] == "reduce" and _limited(v):
            lo, hi = sorted((float(v["first"]), float(v["last"])))
            levels = levels[in_range(info.full_levels, lo, hi)]
            if levels.size == 0:
                raise SelectionError(f"no native level lies between sigma = {lo:g} and {hi:g}")
        elif v["role"] in ("x", "y"):
            levels = levels_shown(info.full_levels, v)
        for k in levels.tolist():
            kl.append(k)
            kw.append(1.0)
            kp.append(len(kl))
            ksig.append(float(info.full_levels[k]))
            kmask.append(0)
        coords["vertical"] = CoordPlan(v["role"], op=v.get("op") if v["role"] == "reduce" else None,
                                       n=levels.size, positions=info.full_levels[levels].copy())
    if q.column:                              # each level's taps through the hydrostatic sum
        kp, kl, kw = _through(hydrostatic_weights(info.interfaces), kp, kl, kw)
        notes.append("Φ: the model's hydrostatic sum over the native layers below, from the reference sphere")
    # --- horizontal -------------------------------------------------------------
    lat_n = w_n = lon_n = None
    if info.quadrature:
        lat_n, w_n, lon_n = grid_nodes(info)
    hp, lat_w, lon_avg = {}, None, False
    for c in ("latitude", "longitude"):
        h = sel[c]
        if h["role"] == "fixed":
            hp[c] = np.array([float(h["value"])])
            coords[c] = CoordPlan("fixed", positions=hp[c].copy())
        elif h["role"] == "reduce":
            nodes = lat_n if c == "latitude" else lon_n
            keep = np.ones(nodes.size, bool)
            if _limited(h):
                a, b = float(h["first"]), float(h["last"])
                if c == "latitude":
                    a, b = sorted((a, b))
                keep = in_range(nodes, a, b, wrap=c == "longitude")
                if not keep.any():
                    raise SelectionError(f"no native {c} lies between {a:g} and {b:g} degrees")
            hp[c] = nodes[keep]
            cpn = CoordPlan("reduce", op=h.get("op", "mean"), fold=fold[c],
                            n=1 if fold[c] else hp[c].size)
            if c == "latitude":
                lat_w = w_n[keep] / w_n[keep].sum()
                if cpn.op == "mean":
                    cpn.weights = lat_w
            elif fold[c] and not keep.all():
                lon_avg = True          # m > 0 terms survive a partial circle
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
                lat_fold_w=lat_w if coords["latitude"].fold else None,
                lon_rad=np.radians(hp["longitude"]), lon_fold=coords["longitude"].fold and not lon_avg,
                lon_avg=lon_avg,
                notes=notes, anomaly=zonal, functions=functions)
    for c in ("vertical", "latitude", "longitude"):
        p = sel.get(c) or {}
        if p.get("role") == "reduce" and _limited(p) and not (c == "vertical" and coords[c].op == "mean"):
            notes.append(f"{c} {p.get('op', 'mean')} over {coords[c].positions.size if c == 'vertical' else hp[c].size} "
                         "native samples in range")
    if any(c.fold for c in coords.values()):
        plan.notes.append("folded before synthesis (exact for a linear quantity): " +
                          ", ".join(f"{c} mean" for c in ORDER if coords[c].fold))
    plan.band = band
    if "anomaly" in sel and not zonal:
        if not info.quadrature:
            raise SelectionError(NO_QUADRATURE)
        plan.parallel = make_plan(info, {**{k: s for k, s in sel.items() if k not in ("anomaly", "weighting")},
                                         "longitude": dict(role="reduce", op="max")}, points, interpolate_time)     # every one a sample
    band = band_mask(info, sel.get("band"))
    if band is not None:
        b = sel["band"]
        plan.notes.append(f"band n {b['degree'][0]}–{b['degree'][1]}, m {b['order'][0]}–{b['order'][1]}: "
                          f"{int(band.sum())} of {band.size} coefficients"
                          + (" of ζ and δ" if q.wind else ""))
    if mass:
        ps_sel = dict(quantity="surface_pressure", time=sel["time"], vertical={"role": "none"},
                      latitude=sel["latitude"], longitude=sel["longitude"])
        plan.mass_plan = make_plan(info, ps_sel, points, interpolate_time)
        assert np.array_equal(plan.mass_plan.tptr, plan.tptr) and np.array_equal(plan.mass_plan.ts, plan.ts)
        plan.notes.append(f"{' and '.join(mass)} mean weighted by surface pressure: <pₛ X> / <pₛ> "
                          "on the native samples")
    elif sel.get("weighting") == SURFACE_PRESSURE:
        plan.notes.append("pₛ weighting: no latitude or longitude mean to weight")
    return plan


def phase_functions(info, t) -> tuple:
    """((sample, function), positions) of a time given by ``phases``, {name of a clock: a phase from 0 to 1, or many}, of a compact file."""
    if info.basis is None:
        raise SelectionError("the phases of clocks are in compact files: 'tropoi compact' makes one of a run")
    try:
        functions = info.basis.at_phases(t["phases"])
        given = np.broadcast_arrays(*(np.atleast_1d(v) for v in t["phases"].values()))
        return functions, np.array(given[0], dtype=np.float64) if given else np.zeros(1)
    except ValueError as err:
        raise SelectionError(str(err)) from err


@dataclass
class SurfacePlan:
    """Surfaces of constant pressure or geopotential height: the native-level plans of the parts and of ln p_s
    (for heights also of the geopotential and the ground), all expanded, and what interpolates between their
    levels. Every reduction comes after the interpolation."""
    q: Quantity
    coords: dict
    parts: list                      # Plan of each interpolated part, on the levels first .. first + count
    ps: Plan
    first: int
    count: int
    x: np.ndarray                    # ln sigma of all levels
    at: np.ndarray                   # the surfaces: ln p, or the geopotential g Z
    notes: list
    phi: Plan | None = None
    ground: Plan | None = None
    mass_plan: None = None

    @property
    def tptr(self):
        return self.ps.tptr


def make_surface_plan(info, sel, bounds, points=None, interpolate_time=False) -> SurfacePlan:
    """``sel`` as for :func:`make_plan`, on pressure or height (surfaces.surface); ``bounds`` are those of
    ln p_s for each saved state, or of the geopotential for each state and level."""
    q, v, kind = QUANTITIES[sel["quantity"]], sel["vertical"], surfaces.surface(sel)
    why = surfaces.refusal(info, q.id, kind)
    if sel.get("domain") == "spectral":
        why = "coefficients belong to σ surfaces"
    elif sel.get("weighting"):
        why = "pₛ weights belong to σ layers"
    elif sel.get("anomaly"):
        why = ALONG_LEVELS
    elif v["role"] == "reduce":
        why = NO_SURFACE_MEAN.format(kind)
    if why:
        raise SelectionError(f"{q.name}: {why}")
    p = np.atleast_1d(np.asarray(v[kind] if v["role"] == "fixed" else points["vertical"], dtype=np.float64))
    if not np.isfinite(p).all() or kind == "pressure" and (p <= 0).any():
        raise SelectionError("a pressure must be positive" if kind == "pressure" else "a height must be finite")
    whole = {**sel, "vertical": dict(role="reduce", op="max")}         # every level a sample of its own
    ps = make_plan(info, {k: s for k, s in {**sel, "quantity": "ln_ps", "vertical": dict(role="none")}.items()
                          if k != "band"}, points, interpolate_time, allow_fold=False)
    x, phi, ground = surfaces.positions(info), None, None
    if kind == "pressure":
        at = np.log(p)
        first, count = surfaces.window(x, at, float(bounds[0][ps.ts].min()), float(bounds[1][ps.ts].max()))
    else:
        at = p * float(info.gravity)
        first, count = surfaces.height_window(at, bounds[0][ps.ts].min(axis=0), bounds[1][ps.ts].max(axis=0))

    def levels(name):                      # the plan of a field on the levels read
        part = make_plan(info, {**whole, "quantity": name}, points, interpolate_time, allow_fold=False)
        a, b = part.kptr[first], part.kptr[first + count]
        return replace(part, kptr=part.kptr[first:first + count + 1] - a, kl=part.kl[a:b], kw=part.kw[a:b],
                       ksig=part.ksig[first:first + count], kmask=part.kmask[first:first + count])

    parts = [levels(name) for name in surfaces.PARTS[kind][q.id]]
    if kind == "height":                   # the band is of the field shown, not of where the levels are
        whole.pop("band", None)
        phi = levels("geopotential")
        ground = make_plan(info, {**{k: s for k, s in sel.items() if k != "band"}, "quantity": "terrain",
                                  "time": dict(role="fixed", index=0), "vertical": dict(role="none")}, points, allow_fold=False)
    coords = {**(parts or [phi])[0].coords, "vertical": CoordPlan(v["role"], n=p.size, positions=p)}
    notes = [n for n in (parts or [phi])[0].notes if not n.startswith("vertical")]
    notes.append(f"{kind}: linear in ln σ between levels, {count} of {info.nlev} read")
    if any(c.role == "reduce" for c in coords.values()):
        notes.append(f"interpolated to the {kind} at every sample first, then reduced")
    return SurfacePlan(q, coords, parts, ps, first, count, x, at, notes, phi, ground)


def _through(H, kp, kl, kw):
    """The level taps (CSR ``kp``, ``kl``, ``kw``) of a field that is ``H`` times a stored one."""
    ptr, lev, wt = [0], [], []
    for a, b in zip(kp[:-1], kp[1:]):
        row = np.asarray(kw[a:b], dtype=np.float64) @ H[np.asarray(kl[a:b], dtype=int)]
        at = np.flatnonzero(row)
        lev += at.tolist()
        wt += row[at].tolist()
        ptr.append(len(lev))
    return ptr, lev, wt


def band_mask(info, band, zonal=False):
    """``band`` = dict(degree=[n0, n1], order=[m0, m1]) (inclusive): 1 for each packed coefficient
    (l, m) inside, 0 outside; None when every coefficient is kept. ``zonal``: without the order 0, the zonal mean."""
    if not (band or zonal):
        return None
    band = band or {}
    _, tl, tm = triangle(info.l_max)
    (n0, n1), (m0, m1) = (sorted(int(v) for v in band.get(c, (0, info.l_max))) for c in ("degree", "order"))
    if zonal and m1 == 0:
        raise SelectionError("the order 0 alone is the zonal mean: it has no zonal anomaly")
    keep = (tl >= n0) & (tl <= n1) & (tm >= max(m0, int(zonal))) & (tm <= m1)
    if keep.all():
        return None
    if not keep.any():
        raise SelectionError(f"no coefficient has degree {n0}–{n1} and order {m0}–{m1} (order ≤ degree)")
    return keep.astype(np.float32)


NO_MASS = ("surface-pressure weights apply to quantities on the sigma levels of a primitive-equation "
           "archive with ln pₛ")


def mass_weighting(info, sel, q):
    """The horizontal coordinates whose means ``sel`` weights by p_s (empty: none). Refused for
    a quantity not on sigma levels, and with a horizontal min or max (which p_s would weight it?)."""
    if sel.get("weighting") != SURFACE_PRESSURE:
        return ()
    if not (has_vertical(info, q) and "ln_ps" in info.fields):
        raise SelectionError(NO_MASS)
    red = [c for c in ("longitude", "latitude") if (sel.get(c) or {}).get("role") == "reduce"]
    other = [c for c in red if sel[c].get("op", "mean") != "mean"]
    if other:
        raise SelectionError(f"surface-pressure weights apply to means; {other[0]} has {sel[other[0]]['op']}")
    return tuple(red)


# ----------------------------------------------------------------------------
# Spectra: the stored coefficients themselves (horizontal domain "spectral")
# ----------------------------------------------------------------------------

#: reductions over n or m sum power (Parseval: the sum over every (n, m) is the global mean square)
SPECTRAL_VALUES = ("power", "amplitude")


def spectrum_of(info, qid):
    """The Spectrum of quantity ``qid`` in this archive, or a SelectionError saying why not."""
    sp = SPECTRA.get(qid)
    if sp is None:
        raise SelectionError(NOT_SPECTRAL.get(qid, f"{qid} has no spectrum here"))
    if sp.fields[0] not in info.fields:
        raise SelectionError(f"this archive does not store {sp.fields[0]}")
    return sp


@dataclass
class SpectralPlan:
    sp: Spectrum
    value: str                    # power or amplitude
    log: bool
    taps: Plan                    # time and vertical taps; of waves round parallels also the latitudes
    coords: dict                  # time, vertical (from taps), degree or latitude, order: CoordPlan
    index: dict                   # degree/order: fixed index, or None
    keep: np.ndarray              # packed coefficients in the band; of waves round parallels the orders in it
    notes: list = field(default_factory=list)
    mass_plan: None = None

    @property
    def q(self) -> Quantity:
        return QUANTITIES[self.sp.of or self.sp.id]


def make_spectral_plan(info, sel, interpolate_time=False) -> SpectralPlan:
    """``sel``: domain "spectral"; quantity (``spectrum`` for another one of its coefficients); value
    power (default) or amplitude (magnitude and phase); scale log or linear; time and vertical as on the
    grid; degree and order each x, y, fixed (``value``, an integer) or, for power, reduce (``op`` sum,
    min or max over the band)."""
    sp = spectrum_of(info, sel.get("spectrum", sel["quantity"]))
    value = sel.get("value", "power")
    if value not in SPECTRAL_VALUES:
        raise SelectionError(f"unknown spectral value {value!r}")
    if value == "amplitude" and sp.ke:
        raise SelectionError("kinetic energy has no phase: it is a sum of squares (show its power)")
    L = info.l_max
    coords, index = _wavenumbers(sel, ("degree", "order"), L, value)
    # the time and vertical taps from the grid plan of a field with the same vertical; power is
    # quadratic, so its means are taken of the power (no fold), amplitude's of the coefficients
    base = "zeta" if sp.ke else sp.id
    gsel = dict(quantity=base, time=sel["time"], vertical=sel.get("vertical") or {"role": "none"},
                latitude=dict(role="fixed", value=0.0), longitude=dict(role="fixed", value=0.0))
    taps = make_plan(info, gsel, interpolate_time=interpolate_time, allow_fold=value == "amplitude")
    coords.update(time=taps.coords["time"], vertical=taps.coords["vertical"])
    _, tl, tm = triangle(L)
    band = band_mask(info, sel.get("band"))
    keep = np.ones(tl.size, bool) if band is None else band > 0
    notes = [n for n in taps.notes if not n.startswith("folded")]
    if value == "power":
        notes.append("power: each coefficient's share of the global mean square "
                     + ("of the wind, ½ a² (|ζ|² + |δ|²) / (n (n + 1))" if sp.ke else f"of {sp.symbol}")
                     + "; means over time and σ are of the power")
    else:
        notes.append("hue: phase of the coefficient; opacity: its magnitude, √(power)"
                     + ("; means are of the coefficients" if any(c.fold for c in taps.coords.values()) else ""))
    if band is not None:
        b = sel["band"]
        notes.append(f"band n {b['degree'][0]}–{b['degree'][1]}, m {b['order'][0]}–{b['order'][1]}: "
                     f"{int(keep.sum())} of {keep.size} coefficients")
    return SpectralPlan(sp=sp, value=value, log=sel.get("scale", "log") == "log", taps=taps, coords=coords,
                        index=index, keep=keep, notes=notes)


def make_parallel_plan(info, sel, points=None, interpolate_time=False) -> SpectralPlan:
    """``sel``: domain "parallels", the waves round each circle of latitude: order as in :func:`make_spectral_plan`; time,
    vertical and latitude as on the grid. There is no longitude: the waves are made of it."""
    q = QUANTITIES[sel["quantity"]]
    why = round_parallels(q.id) or (surfaces.surface(sel) and "waves round a parallel are of the σ levels")
    if why:
        raise SelectionError(f"{q.name}: {why}")
    if sel.get("weighting"):
        raise SelectionError("pₛ weights are of the field, not of its waves")
    value = sel.get("value", "power")
    if value not in SPECTRAL_VALUES:
        raise SelectionError(f"unknown spectral value {value!r}")
    if value == "amplitude" and q.fn == FN_KE:
        raise SelectionError("kinetic energy has no phase: it is a sum of squares (show its power)")
    coords, index = _wavenumbers(sel, ("order",), info.l_max, value, ("latitude",))
    taps = make_plan(info, one_meridian(sel), points, interpolate_time, allow_fold=value == "amplitude")
    coords.update({c: taps.coords[c] for c in ("time", "vertical", "latitude")})
    _, _, tm = triangle(info.l_max)
    keep = np.ones(info.l_max + 1, bool)
    if taps.band is not None:
        keep[:] = False
        keep[tm[taps.band > 0]] = True
    notes = [n for n in taps.notes if not n.startswith("folded")]
    notes.append(f"power: each order's share of the mean {'of K' if q.fn == FN_KE else f'square of {q.symbol}'} round the parallel; means are of the power"
                 if value == "power" else "hue: phase of the wave at longitude 0°; opacity: its magnitude, √(power)")
    return SpectralPlan(sp=Spectrum(q.id, q.name, q.symbol, q.units, (), ke=q.fn == FN_KE), value=value,
                        log=sel.get("scale", "log") == "log", taps=taps, coords=coords, index=index, keep=keep, notes=notes)


def one_meridian(sel) -> dict:
    """The selection on the grid that has the time, levels and latitudes of one of waves round the parallels."""
    return {**{k: v for k, v in sel.items() if k not in ("domain", "order", "value", "scale")}, "longitude": dict(role="fixed", value=0.0)}


def _wavenumbers(sel, which, L, value, others=()):
    """(coords, index) of the wavenumbers ``which`` of a selection of coefficients; ``others``: more that are reduced."""
    roles = roles_of(sel)
    for a in ("x", "y"):
        if sum(r == a for r in roles.values()) > 1:
            raise SelectionError(f"only one coordinate can be the {a} axis")
    coords, index = {}, {}
    for c in which:
        part = sel.get(c) or {}
        r = part.get("role")
        if r == "fixed":
            k = int(part["value"])
            if not 0 <= k <= L:
                raise SelectionError(f"{c} {k} is outside 0..{L}")
            index[c] = k
            coords[c] = CoordPlan("fixed", positions=np.array([float(k)]))
        elif r in ("x", "y"):
            index[c] = None
            coords[c] = CoordPlan(r, n=L + 1, positions=np.arange(L + 1, dtype=float))
        elif r == "reduce":
            op = part.get("op", "sum")
            if value == "amplitude":
                raise SelectionError(f"a sum, min or max over {c} is defined for power, not for a complex coefficient")
            if op not in ("sum", "min", "max"):
                raise SelectionError(f"{c} reduces by sum, min or max of power, not {op}")
            index[c] = None
            coords[c] = CoordPlan("reduce", op=op, n=L + 1)
        else:
            raise SelectionError(f"{c} needs a role")
    if value == "amplitude":
        for c in ("time", "vertical", *others):
            part = sel.get(c) or {}
            if part.get("role") == "reduce" and part.get("op", "mean") != "mean":
                raise SelectionError(f"{c} {part['op']} of a complex coefficient is not defined (a mean is)")
    return coords, index


# ----------------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------------

def _key(*arrays) -> str:
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes() if isinstance(a, np.ndarray) else repr(a).encode())
    return h.hexdigest()


def _inverse_laplacian(info):
    """1 / eigenvalue of the Laplacian per degree (m^2), zero at degree 0."""
    lam = laplacian_eigenvalues(info.l_max, info.radius)
    out = np.zeros_like(lam)
    out[1:] = 1.0 / lam[1:]
    return out


IDLE = 128 << 20               # bytes that the pool of a compact file may hold unused when a plot begins: more go back to the card
BOUNDED = 16                   # rebuilt states, up to which the levels a surface lies between are looked for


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
        self.k_pressure = mod.get_function("on_pressure")
        self.k_height = mod.get_function("on_height")
        self.k_ground = mod.get_function("ground")
        self._bounds = {}
        self.k_fourier_rows = mod.get_function("fourier_rows")
        self.k_present = mod.get_function("present")
        self.k_present_phase = mod.get_function("present_phase")
        for name in ("finish_limits", "resample", "contour_shade", "contour_labels", "label_ground", "present_line"):
            setattr(self, "k_" + name, mod.get_function(name))
        L = arch.L
        self.L, self.MM, self.nk = L, L + 1, arch.nk
        self.off_d = cp.asarray(arch.off)
        self.tri_m_d = cp.asarray(arch.tri_m.astype(np.int64))      # order m of each packed coefficient
        # psi / a = ilap zeta, ilap_l = -a / (l (l + 1)), l = 0 set to zero (host_synthesis)
        a = self.info.radius
        self.ilap_d = cp.asarray((_inverse_laplacian(self.info)[arch.tri_l] / a).astype(np.float32))
        self.band_all = cp.ones(arch.nk, dtype=cp.float32)
        self.lim = cp.zeros(4, dtype=cp.float32)      # low, high, contour interval (0 = none)
        self.field = None                             # per-pixel field of the contour display
        self.up = Uploader(self.stream)
        self.layout = None
        self.Q, self.Q_rows = None, None
        free, _ = cp.cuda.runtime.memGetInfo()
        self.memo = Memo(min(self.MEMO_BYTES, free // 4))
        self.long_rows = None                  # (key, matrix) of the last long transform, in the computer's memory (transform.py)
        self.formed = {}                     # finished values of formed quantities (columns.keep)
        self.few, self.kept = 0, None          # how many frequencies the states are rebuilt from (0: the saved states), and by what (kept.py)
        self.timing = {}
        self.set_layout(layout)

    # -- storage layout ----------------------------------------------------------
    def set_layout(self, layout: str, quantity: Quantity | None = None):
        """``strided``: read A[state, row, k] in place. ``rearranged``: copy the rows a
        quantity reads into Q[row, state, k] (time-contiguous per row) first."""
        if layout not in ("strided", "rearranged"):
            raise ValueError(layout)
        if self.info.basis is not None:        # there are no states to put side by side
            layout = "strided"
        self.layout = layout
        self.memo.clear()
        self.formed.clear()
        if layout == "strided":
            self.Q, self.Q_rows = None, None
        elif quantity is not None:
            self.rearrange(quantity)

    def rearrange(self, q: Quantity) -> float:
        """Build the per-quantity contiguous copy; returns seconds (synchronized)."""
        if q.grid is not None or not q.bases:
            return 0.0                       # already contiguous in time per plane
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
            self.Q = cp.ascontiguousarray(self.arch.A[:, cp.asarray(rows, dtype=np.int64)].transpose(1, 0, 2))
        self.stream.synchronize()
        dt = time.perf_counter() - t0
        self.Q_rows = (key, base)
        self.memo.clear()
        self.formed.clear()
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
        key = _key(plan.lat_x, plan.lat_scale, plan.lat_fold_w is not None,
                   plan.lat_fold_w if plan.lat_fold_w is not None else np.zeros(0), wind)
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

    def phases(self, lon_rad: np.ndarray, fold: bool, avg: bool = False) -> cp.ndarray:
        m = cp.arange(self.MM, dtype=cp.float32)[:, None]
        if fold:      # longitude mean: only m = 0 survives
            return (m == 0).astype(cp.complex64)
        if avg:       # mean over a longitude range: one column, the mean phase (double precision)
            mm = np.arange(self.MM)[:, None]
            col = np.where(mm == 0, 1.0, 2.0) * np.exp(1j * mm * np.asarray(lon_rad, np.float64)[None, :])
            return cp.ascontiguousarray(self.up(col.mean(axis=1, keepdims=True).astype(np.complex64))[0])
        w = cp.where(m == 0, 1.0, 2.0).astype(cp.float32)
        lam = self.up(np.asarray(lon_rad, np.float32))[0][None, :]
        return cp.ascontiguousarray((w * cp.exp(1j * m * lam)).astype(cp.complex64))

    # -- evaluation ----------------------------------------------------------------
    def evaluate(self, sel, points=None, interpolate_time=False, plan=None, timing=False):
        """Returns (values, plan): values a device float32 array with one dimension
        per axis role, ordered (y, x); masked samples are NaN. On device memory
        exhaustion the memo is dropped and the evaluation retried once. A selection in the
        spectral domain gives the coefficients' power or amplitude (see _spectrum), one with
        ``frequency`` those of the oscillations at it (transform.evaluate). With ``kept`` = K every state read, here and in what
        this calls, is the one rebuilt from the K strongest frequencies of the run (:meth:`rank`)."""
        was, self.few = self.few, int(sel.get("kept", self.few))
        if self.info.basis is not None and (pool := cp.get_default_memory_pool()).free_bytes() > IDLE:
            pool.free_all_blocks()             # here, when the last plot is done: after one it would hold the window until the GPU is
        try:
            if self.few and self.kept is None:
                self.rank()
            return self._evaluated(sel, points, interpolate_time, plan, timing)
        finally:
            self.few = was

    def _condensed(self, plan, quadratic):
        """``plan`` with its mean over time made of fewer samples, for a compact file and what is ``quadratic`` in the coefficients. Of samples
        w_i(t) F_i the mean of a product, Σ_ij F_i G_ij H_j, has nothing of time but G_ij = Σ_t ω_t w_i(t) w_j(t) = Σ_k R_ki R_kj: the rows of R stand
        for the states, as many as there are functions, and give the same mean to rounding."""
        basis, t = self.info.basis, plan.coords["time"]
        if plan.q.fn in (FN_AFFINE, FN_SUM) or all(kind == "static" for kind, _ in plan.q.bases):      # a constant beside the sum over functions
            return plan
        if basis is None or not quadratic or t.role != "reduce" or t.op != "mean" or t.fold or plan.tptr.size - 1 <= basis.count:
            return plan
        W = (basis.samples(plan.tptr, plan.ts, plan.tw) if plan.functions is None else plan.functions).astype(np.float64)
        weights = np.full(len(W), 1 / len(W)) if t.weights is None else t.weights
        R = np.linalg.qr(W * np.sqrt(weights)[:, None], mode="r").astype(np.float32)
        n = len(R)
        fewer = dict(tptr=np.arange(n + 1, dtype=np.int32), ts=np.zeros(n, np.int32), tw=np.ones(n, np.float32), functions=R)
        return replace(plan, **fewer, other=None if plan.other is None else replace(plan.other, **fewer),
                       coords={**plan.coords, "time": replace(t, n=n, weights=np.ones(n))})

    def rank(self, progress=lambda done: None):
        """The frequencies of the run from the strongest on (fewer.rank). Read and ranked once; ``progress`` is told the share done."""
        if self.kept is None:
            from . import fewer
            from .kept import keeper
            info, arch = self.info, self.arch
            if why := fewer.refusal(info):
                raise SelectionError(why)
            at = fewer.window(info.times, info.sky.solar, info.sky.orbit)
            whole = at.states[-1] - at.states[0] + 1 == at.n

            def read(row):
                x = arch.states(row, int(at.states[0]), int(at.states[-1]) + 1)
                return x if whole else x[at.states - at.states[0]]

            self.kept = keeper(self, fewer.rank(info, at, arch.tri_l, arch.tri_m, read, progress))
        return self.kept.ranking

    def _evaluated(self, sel, points, interpolate_time, plan, timing):
        q, key = QUANTITIES[sel["quantity"]], None
        if q.formed and plan is None and not timing and "frequency" not in sel:       # dear, and asked for again while lines move over it
            from . import columns
            key = columns.key(sel, points, interpolate_time)
            if key in self.formed:
                self.formed[key] = self.formed.pop(key)       # the last used stays longest
                return self.formed[key]
        if "anomaly" in sel:
            why = "the zonal anomaly of coefficients is those of the orders from 1" if directed(sel) else no_anomaly(
                self.info.on(QUANTITIES[sel["quantity"]]), sel["quantity"])
            if why:
                raise SelectionError(f"{QUANTITIES[sel['quantity']].name}: {why}")
        if "frequency" in sel:
            run, args = self._waves, (sel, points)
        elif QUANTITIES[sel["quantity"]].plane:
            run, args = self._plane, (sel, points, interpolate_time)
        elif QUANTITIES[sel["quantity"]].grid is not None:
            return self._gridded(sel, points, interpolate_time, plan)
        elif sel.get("domain") == "spectral":
            run, args = self._spectrum, (sel, interpolate_time, plan, timing)
        elif sel.get("domain") == "parallels":
            run, args = self._parallels, (sel, points, interpolate_time, plan, timing)
        else:
            run, args = self._evaluate, (sel, points, interpolate_time, plan, timing)
        try:
            out = run(*args)
            if key is not None:
                columns.keep(self.formed, key, out)
            return out
        except cp.cuda.memory.OutOfMemoryError:
            self.memo.clear()
            self.formed.clear()
            if self.kept is not None:
                self.kept.memo.clear()
            self.stream.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            return run(*args)

    def _plane(self, sel, points=None, interpolate_time=False):
        """A streamfunction of the flow in the plane of the plot."""
        from . import planes
        return planes.evaluate(self, sel, points, interpolate_time)

    def _waves(self, sel, points=None):
        """The oscillations of a quantity."""
        from . import transform
        return transform.evaluate(self, sel, points)

    def _gridded(self, sel, points=None, interpolate_time=False, plan=None):
        """A gridded quantity: its native samples, reduced and arranged like the others."""
        q = QUANTITIES[sel["quantity"]]
        plan = plan or make_grid_plan(self.info.on(q), sel, points, interpolate_time)
        g = self.info.grids[q.grid]
        held = self.arch.grids.get(g.array)
        if held is None:
            raise SelectionError(f"{q.name}: the {g.array} array does not fit in this GPU's memory")
        data, plane = held
        t, k, j, i = (plan.index[c] for c in NATIVE)
        tco = plan.coords["time"]
        read = i.size if not plan.anomaly else data.shape[-1]
        chunk = max(1, self.CHUNK_BYTES // max(k.size * j.size * read * 4 * len(g.planes), 1))
        out, acc = [], None
        with self.stream:
            kd, jd, idd = (cp.asarray(x) for x in (k, j, i))
            for t0 in range(0, t.size, chunk):
                V = self._nodes(g, data, plane, t[t0:t0 + chunk], kd, jd, idd, plan.anomaly, plan.functions)
                V = self._spatial(V, plan.coords)
                if tco.role == "reduce":
                    acc = self._time_accumulate(acc, V, tco, t0)
                else:
                    out.append(V)
            cube = acc if acc is not None else out[0] if len(out) == 1 else cp.concatenate(out)
            return self._arrange(cube.astype(cp.float32), sel), plan

    def _nodes(self, g, data, plane, part, k, j, i, anomaly=False, functions=None):
        """The samples of a gridded quantity at the consecutive saved states ``part``, as saved or rebuilt; or at those rows of ``functions``."""
        if self.info.basis is not None and self.arch.grids.timeless[g.array]:
            V = self._native(g, data, plane, np.arange(len(data)), k, j, i, anomaly)
            W = self.up((self.info.basis.table if functions is None else functions)[np.asarray(part)])[0]
            return (W @ cp.ascontiguousarray(V).reshape(len(data), -1)).reshape((len(part),) + V.shape[1:])
        if not self.few:
            return self._native(g, data, plane, part, k, j, i, anomaly)
        name = _key(g.array, g.planes, anomaly, *(cp.asnumpy(x) for x in (k, j, i)))
        return self.kept.nodes(name, lambda states: self._native(g, data, plane, states, k, j, i, anomaly), np.asarray(part), self.few)

    @staticmethod
    def _native(g, data, plane, part, k, j, i, anomaly=False):
        """The samples of a gridded quantity at the saved states ``part``, in order; ``anomaly``: less the mean round
        their parallels."""
        V = None
        for variable, sign in g.planes:
            p = data[int(part[0]):int(part[-1]) + 1, plane[variable]]         # a view, no copy
            if len(part) != len(p):
                p = p[cp.asarray(part - part[0])]
            if k.size != p.shape[1]:
                p = p[:, k]
            p = p[:, :, j]
            p = (_departures(p, p) if anomaly else p)[..., i]
            V = (p if sign > 0 else -p) if V is None else V + sign * p
        return V

    def _setup(self, plan):
        """Device inputs of one plan (taps, latitude tables, phases) and its chunk sizes."""
        q, info = plan.factor or plan.q, self.info
        src, ss, sr, rowbase = self._source(plan.q)
        nB = len(q.bases)                       # coefficient rows per (time, level) sample
        nBo = 2 if q.wind == 3 else 1 if q.wind else nB   # rows the Fourier stage sums
        bkind, brow0, bper = [], [], []
        for kind, fname in q.bases:
            bkind.append({"scalar": 0, "psi": 1, "chi": 2, "static": 3}[kind])
            brow0.append(rowbase.get(fname, -1))
            bper.append(int(info.fields.get(fname, info.fields.get("zeta", {"levels": False}))["levels"]))
        nT = plan.tptr.size - 1
        nK = plan.kptr.size - 1
        nPhi = 1 if plan.lat_fold_w is not None else plan.lat_x.size
        nLam = 1 if plan.lon_fold or plan.lon_avg else plan.lon_rad.size
        MM, nk = self.MM, self.nk
        # a longitude range of a linear quantity: the mean phase z_m of each order is folded into
        # the coefficients and the Legendre sum becomes real GEMMs giving an m = 0-like column
        gemm_avg = plan.lon_avg and q.wind in (0, 1, 2)
        Mc = 1 if plan.lon_fold or gemm_avg else MM     # orders that survive the longitude stage
        per_t = nK * (nB * nk * 8 + nBo * nPhi * Mc * 8) + nK * nPhi * nLam * 8
        up = self.up(plan.tptr, plan.ts, plan.tw, plan.kptr, plan.kl, plan.kw, plan.ksig, plan.kmask,
                     *(np.asarray(x, np.int32) for x in (bkind, brow0, bper)))
        d = dict(zip(("tptr", "ts", "tw", "kptr", "kl", "kw", "ksig", "kmask"), up[:8]), b=up[8:])
        lat_key, tables = self._tables(plan, bool(q.wind))
        ph_key = _key(plan.lon_rad, plan.lon_fold, plan.lon_avg)
        Ph = self.memo.get(("Ph", ph_key))
        if Ph is None:
            Ph = self.memo[("Ph", ph_key)] = self.phases(plan.lon_rad, plan.lon_fold, plan.lon_avg)
        phk = None
        if gemm_avg:                         # per coefficient (l, m): the mean phase of m
            phk = self.memo.get(("Phk", ph_key))
            if phk is None:
                phk = self.memo[("Phk", ph_key)] = cp.ascontiguousarray(Ph[self.tri_m_d, 0])
            Ph = self.memo.get(("Ph0",))
            if Ph is None:
                Ph = self.memo[("Ph0",)] = self.phases(plan.lon_rad, True)
        ckey = _key(q.bases, self.layout, plan.tptr, plan.ts, plan.tw, plan.kptr, plan.kl, plan.kw,
                    np.zeros(0) if plan.band is None else plan.band, self.few, plan.functions)
        rows = _key(q.bases, self.layout, plan.kptr, plan.kl, plan.kw, np.zeros(0) if plan.band is None else plan.band)
        band = self.band_all if plan.band is None else self.up(plan.band)[0]
        return dict(band=band, plan=plan, q=q, src=src, ss=ss, sr=sr, nB=nB, nBo=nBo, nT=nT, nK=nK, nPhi=nPhi, nLam=nLam,
                    gemm_avg=gemm_avg, Mc=Mc, per_t=per_t, d=d, lat_key=lat_key, tables=tables, ph_key=ph_key,
                    Ph=Ph, phk=phk, ckey=ckey, rows=rows, taps=(plan.tptr, plan.ts, plan.tw), functions=plan.functions,
                    fixed=[b for b, kind in enumerate(bkind) if kind == 3],
                    still=all(kind == 3 for kind in bkind))

    def _prepared(self, plan) -> list:
        """The plans the samples of ``plan`` are formed from, set up for :meth:`_samples`."""
        if plan.column is not None:
            from . import columns
            return columns.prepared(self, plan)
        return [self._setup(p) for p in (plan, plan.other, plan.parallel) if p is not None]

    def _samples(self, setups, t0, nt, mark):
        """V[t, k, lat, lon] of the quantity at the saved-state samples t0 .. t0 + nt, before any reduction that is not
        folded: a product of two fields, or a field less its mean round each parallel, is formed here, sample by sample."""
        if "formed" in setups[0]:
            from . import columns
            return columns.samples(self, setups, t0, nt, mark)
        V, plan = self._chunk(setups[0], t0, nt, mark), setups[0]["plan"]
        if plan.other is not None:
            V = V * self._chunk(setups[1], t0, nt, mark)
        elif plan.parallel is not None:
            V = _departures(V, self._chunk(setups[1], t0, nt, mark))
        return V

    def _chunk(self, x, t0, nt, mark):
        """V[t, k, lat, lon] of the saved-state samples t0 .. t0 + nt of a plan set up by _setup,
        before any reduction that is not folded."""
        C = self._coefficients(x, t0, nt)
        mark("prepare")
        return self._synthesis(x, C, (x["ckey"], t0, nt), nt, mark)

    def _coefficients(self, x, t0, nt):
        """The coefficients (sample x level x base, packed (l, m)) of those samples, inside the band."""
        ck = ("C", x["ckey"], t0, nt)
        C = self.memo.get(ck)
        if C is None:
            if self.info.basis is not None and not x["still"]:
                W, D = self._factors(x, t0, nt)
                C = cp.ascontiguousarray(W @ D).view(cp.complex64).reshape(-1, self.nk)
            elif self.few and not x["still"]:
                C = self.kept.coefficients(x, t0, nt, self.few)
            else:
                C = cp.empty((nt * x["nK"] * x["nB"], self.nk), dtype=cp.complex64)
                self._prepare(x, (x["d"]["tptr"], x["d"]["ts"], x["d"]["tw"]), t0, nt, C)
            self.memo[ck] = C                   # chunks too: the LRU bounds the bytes
        return C

    def _factors(self, x, t0, nt):
        """Of a compact file, (samples t0 .. t0 + nt, function) and (function, numbers of a sample) float32, whose product are the coefficients
        of those samples. The second has the sums over levels made, and serves every time."""
        basis, J = self.info.basis, self.info.basis.count
        D = self.memo.get(("F", x["rows"]))
        if D is None:
            D = cp.empty((J * x["nK"] * x["nB"], self.nk), dtype=cp.complex64)
            one = self.up(np.arange(J + 1, dtype=np.int32), np.arange(J, dtype=np.int32), np.ones(J, np.float32))
            self._prepare(x, one, 0, J, D)
            for b in x["fixed"]:                   # what does not change belongs to the constant alone, the first function
                D[x["nK"] * x["nB"] + b::x["nB"]] = 0
            D = self.memo["F", x["rows"]] = D.view(cp.float32).reshape(J, -1)
        W = x.get("functions")
        W = basis.samples(x["taps"][0][t0:t0 + nt + 1], *x["taps"][1:]) if W is None else W[t0:t0 + nt]
        return self.up(W)[0], D

    def _prepare(self, x, taps, t0, nt, C):
        """Fill ``C`` with the coefficients of the samples t0 .. t0 + nt of the saved states ``taps`` names."""
        d, gy, gz = x["d"], *_grid(C.shape[0])
        self.k_prepare(((self.nk + 127) // 128, gy, gz), (128,),
                       (x["src"], np.int64(x["ss"]), np.int64(x["sr"]), *taps, np.int32(t0), np.int32(nt),
                        d["kptr"], d["kl"], d["kw"], np.int32(x["nK"]), *d["b"], np.int32(x["nB"]), self.ilap_d, x["band"],
                        np.int32(self.nk), self.arch.static, C))

    def _synthesis(self, x, C, ck, nt, mark, still=False):
        """V[t, k, lat, lon] of the ``nt`` samples whose coefficients are ``C``; ``ck`` names them in the memo.
        ``still``: they are of a transform in time, which has no constant part."""
        q, d, MM = x["q"], x["d"], self.MM
        nK, nBo, nPhi, nLam, Mc = x["nK"], x["nBo"], x["nPhi"], x["nLam"], x["Mc"]
        p0, p1, p2 = self._parameters(q)
        G = self._orders(x, C, ck, nt)
        mark("legendre")
        V = cp.empty((nt * nK * nPhi, nLam), dtype=cp.float32)
        rows = nt * nK * nPhi
        fargs = (G, x["Ph"], np.int32(MM), np.int32(nLam), np.int64(nt * nK), np.int32(nBo),
                 np.int32(nPhi), np.int32(nK), d["ksig"], d["kmask"], np.int32(q.fn),
                 np.float32(0.0 if still or x["plan"].anomaly else p0), np.float32(p1), np.float32(p2), np.int32(Mc), V)
        if nLam >= 64:
            gy, gz = _grid((rows + 15) // 16)
            bx = 128 if nLam >= 128 else 64
            self.k_fourier(((nLam + bx - 1) // bx, gy, gz), (bx,), fargs, shared_mem=16 * nBo * MM * 8)
        else:                                 # few columns: one thread per (row, lam)
            gx, gy = _flat(rows * nLam, 128)
            self.k_fourier_rows((gx, gy), (128,), fargs)
        mark("fourier")
        return V.reshape(nt, nK, nPhi, nLam)

    def _orders(self, x, C, ck, nt):
        """G[(t, k, base), lat; m]: the sums over degree of the ``nt`` samples whose coefficients are ``C``, the Fourier
        coefficients along longitude at each latitude."""
        q, tables, nk = x["q"], x["tables"], self.nk
        nK, nB, nBo, nPhi, Mc = x["nK"], x["nB"], x["nBo"], x["nPhi"], x["Mc"]
        NR = nt * nK * nB
        gk = ("G", ck, q.wind, x["lat_key"], Mc) + ((x["ph_key"],) if x["gemm_avg"] else ())
        G = self.memo.get(gk)
        if G is None and x["gemm_avg"]:
            phk = x["phk"]
            if not q.wind:                           # Re(z c) . P
                Cr = C.real * phk.real[None, :] - C.imag * phk.imag[None, :]     # (NR, nk)
                G = Cr @ tables[0].T                                             # (NR, nPhi)
            else:   # legendre_wind summed over m with weights z_m (H = dP/dlat, Q = P/cos):
                # u = -Re(z psi) . H - m Im(z chi) . Q,  v = -m Im(z psi) . Q + Re(z chi) . H
                H, Qt = tables
                Cw = C.reshape(-1, 2, nk)
                zr, zi = phk.real[None, :], phk.imag[None, :]
                fm = self.tri_m_d.astype(cp.float32)[None, :]
                a, b = (Cw[:, 0], Cw[:, 1]) if q.wind == 1 else (Cw[:, 1], Cw[:, 0])
                re_a = a.real * zr - a.imag * zi
                im_b = fm * (b.real * zi + b.imag * zr)
                G = ((-re_a if q.wind == 1 else re_a) @ H.T) - (im_b @ Qt.T)
            G = G.reshape(-1, 1).astype(cp.complex64)                            # (rows * nPhi, 1)
            self.memo[gk] = G
        elif G is None:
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
        return G

    def _waves_round(self, x, G, nt, keep, power, constant=None):
        """(t, k, lat, m) of the sums ``G`` over degree: the power of each order, or its complex amplitude, |.| = sqrt(power).

        On a parallel f = sum_m w_m Re(G_m e^{i m lon}), w_0 = 1, w_m = 2, so the mean of f^2 round it is
        G_0^2 + sum_{m > 0} 4 |G_m|^2 / 2 = sum_m w_m |G_m|^2; of ½ (u^2 + v^2) it is half that of both. What the Fourier
        kernel does to the values, a linear map, is done here to their coefficients, the constant to m = 0 alone and
        ``constant`` times, one factor for each sample (None: 1). Orders outside ``keep`` and levels without a value are NaN."""
        q, (p0, p1, p2) = x["q"], self._parameters(x["q"])
        G = G.reshape(nt, x["nK"], x["nBo"], x["nPhi"], self.MM)
        w = cp.where(cp.arange(self.MM) == 0, 1.0, 2.0).astype(cp.float32)
        w = cp.where(self.up(np.asarray(keep))[0], w, cp.nan)
        w = cp.where(x["d"]["kmask"][:, None, None] != 0, cp.nan, w)
        if q.fn == FN_KE:
            return 0.5 * w * (G.real ** 2 + G.imag ** 2).sum(axis=2)
        Z = G[:, :, 0]
        if q.fn in (FN_AFFINE, FN_SUM):
            Z = Z * np.float32(p1)
            if x["nBo"] == 2:
                Z += np.float32(p2) * G[:, :, 1]
            if p0:
                Z[..., 0] += np.float32(p0) if constant is None else self.up((p0 * np.asarray(constant)).astype(np.float32))[0][:, None, None]
        return w * (Z.real ** 2 + Z.imag ** 2) if power else cp.sqrt(w) * Z

    def log_ps(self):
        """(least, greatest, lower bound, upper bound) of ln p_s of each saved state (:meth:`_extremes`)."""
        return tuple(b[:, 0] for b in self._extremes("ln_ps", dict(role="none")))

    def level_geopotential(self):
        """The same of the geopotential of each full level: arrays by saved state and level."""
        return self._extremes("geopotential", dict(role="reduce", op="max"))         # every level its own sample

    def level_bounds(self, kind, sel):
        """(lower, upper) bounds by saved state of what says which levels a surface lies between: ln p_s, or the geopotential by
        level. Of rebuilt states only those that ``sel`` shows are looked at, since they change with every number of frequencies;
        where these are many, no bound at all, and every level is read."""
        if "phases" in sel["time"]:            # of no saved state: every level is read
            return tuple(np.full((1,) if kind == "pressure" else (1, self.info.nlev), v) for v in (-np.inf, np.inf))
        if self.info.basis is not None and sel["time"]["role"] == "fixed" and float(sel["time"]["index"]) % 1:
            # the clocks between two states can go beyond both: every level is read
            shape = (self.info.times.size,) if kind == "pressure" else (self.info.times.size, self.info.nlev)
            return np.full(shape, -np.inf), np.full(shape, np.inf)
        if not self.few:
            return (self.log_ps() if kind == "pressure" else self.level_geopotential())[2:]
        t, S = sel["time"], self.info.times.size
        a, b = (math.floor(t["index"]), math.ceil(t["index"])) if t["role"] == "fixed" else (int(t.get("first", 0)), int(t.get("last", S - 1)))
        shape = (S,) if kind == "pressure" else (S, self.info.nlev)
        if b - a >= BOUNDED:
            return np.full(shape, -np.inf), np.full(shape, np.inf)
        found = (self._extremes("ln_ps", dict(role="none"), (a, b + 1)) if kind == "pressure" else
                 self._extremes("geopotential", dict(role="reduce", op="max"), (a, b + 1)))
        out = np.full((2, *shape), np.nan)
        out[:, a:b + 1] = [v.reshape(b + 1 - a, *shape[1:]) for v in found[2:]]
        return tuple(out)

    def _extremes(self, qid, vertical, states=None):
        """(least, greatest, lower bound, upper bound) of a field by saved state and level: the extremes on a
        grid and what they imply between its nodes (surfaces.field_bounds). Computed once; of some ``states`` (first, end), the last time kept."""
        key, kept = (qid, self.few, states), qid if states is None else "some"
        if self._bounds.get(kept, (None,))[0] != key:
            info, (lat, lon, d) = self.info, surfaces.sampling(self.info.l_max)
            sel = dict(quantity=qid, time=dict(role="fixed", index=0), vertical=vertical,
                       latitude=dict(role="y"), longitude=dict(role="x"))
            first, end = states or (0, info.times.size)
            S = end - first
            plan = replace(make_plan(info, sel, dict(latitude=lat, longitude=lon)), tptr=np.arange(S + 1, dtype=np.int32),
                           ts=np.arange(first, end, dtype=np.int32), tw=np.ones(S, np.float32))
            got = []
            with self.stream:
                x = self._setup(plan)
                chunk = max(1, min(S, self.CHUNK_BYTES // max(x["per_t"], 1)))
                for t0 in range(0, S, chunk):
                    V = self._chunk(x, t0, min(chunk, S - t0), lambda name: None)
                    got.append(cp.stack([V.min(axis=(2, 3)), V.max(axis=(2, 3))]))
                got = cp.concatenate(got, axis=1)
            low, high = self.fetch(got).astype(np.float64)
            self._bounds[kept] = key, (low, high, *surfaces.field_bounds(low, high, info.l_max, d))
        return self._bounds[kept][1]

    def _surface(self, setups, plan, t0, nt, mark):
        """V[t, surface, lat, lon] of the saved-state samples t0 .. t0 + nt of a SurfacePlan."""
        *parts, ps = [self._chunk(x, t0, nt, mark) for x in setups[:len(plan.parts) + 1]]
        nI, nP = ps.shape[2] * ps.shape[3], plan.at.size
        V = cp.empty((nt, nP) + ps.shape[2:], dtype=cp.float32)
        x, at = self.up(np.asarray(plan.x, np.float32), np.asarray(plan.at, np.float32))
        gas = float(self.info.gas_constant or 0.0)
        if plan.phi is not None:
            phi, ground = self._chunk(setups[-2], t0, nt, mark), self._chunk(setups[-1], 0, 1, mark)
            ground = ground * np.float32(self.info.gravity)
            a, b = (parts + [np.uint64(0)] * 2)[:2]
            self.k_height(_flat(V.size, 128), (128,), (
                a, b, phi, ground, ps, np.int64(nt), np.int32(plan.count), np.int32(plan.first), x, np.int32(plan.x.size),
                np.int64(nI), at, np.int32(nP), np.int32(plan.q.fn), np.float32(gas), V))
            mark("interpolate")
            return V
        self.k_pressure(_flat(V.size, 128), (128,), (
            parts[0], parts[1] if len(parts) > 1 else np.uint64(0), ps, np.int64(nt), np.int32(plan.count),
            np.int32(plan.first), x, np.int32(plan.x.size), np.int64(nI), at, np.int32(nP), np.int32(plan.q.fn),
            np.float32(gas), V))
        mark("interpolate")
        return V

    def _evaluate(self, sel, points=None, interpolate_time=False, plan=None, timing=False):
        if plan is None:
            kind = surfaces.surface(sel)
            why = kind and surfaces.refusal(self.info, sel["quantity"], kind)
            if why:                         # before the bounds are computed
                raise SelectionError(f"{QUANTITIES[sel['quantity']].name}: {why}")
            plan = (make_surface_plan(self.info, sel, self.level_bounds(kind, sel),
                                      points, interpolate_time) if kind and not QUANTITIES[sel["quantity"]].formed
                    else make_plan(self.info, sel, points, interpolate_time))
        surface, shown = isinstance(plan, SurfacePlan), plan
        if not surface:
            plan = self._condensed(plan, (plan.other is not None or plan.q.fn == FN_KE) and plan.mass_plan is None and plan.parallel is None
                                   and plan.column is None and all(c.role != "reduce" or c.op == "mean" for c in plan.coords.values()))
        co = plan.coords
        st = self.stream
        marks = []
        mark = (lambda name: marks.append((name, st.record()))) if timing else (lambda name: None)
        horizontal = ("longitude", "latitude")
        with st:
            mark("start")
            setups = ([self._setup(p) for p in (*plan.parts, plan.ps, plan.phi, plan.ground) if p is not None] if surface
                      else self._prepared(plan))
            x = setups[0]
            xp = None if plan.mass_plan is None else self._setup(plan.mass_plan)
            nT = x["nT"]
            per_t = sum(s["per_t"] for s in setups) + (0 if xp is None else xp["per_t"] + x["per_t"])
            if surface:
                per_t += plan.at.size * x["nPhi"] * x["nLam"] * 4
            chunk = max(1, min(nT, self.CHUNK_BYTES // max(per_t, 1)))
            out, acc = None, None
            tco = co["time"]
            reduced = (surface or plan.column is not None and plan.column.kind) and [c for c in co.values() if c.role == "reduce"]
            most = {c: replace(p, op="max") if p.role == "reduce" else p for c, p in co.items()}
            below = None                        # after a reduction: a sample of it was below the ground
            for t0 in range(0, nT, chunk):
                nt = min(chunk, nT - t0)
                V = self._surface(setups, plan, t0, nt, mark) if surface else self._samples(setups, t0, nt, mark)
                if xp is None:
                    if reduced:
                        G = self._spatial((V.view(cp.uint32) == (surfaces.NAN | surfaces.BELOW_GROUND)).astype(cp.float32), most)
                        if tco.role == "reduce":
                            below = self._time_accumulate(below, G, most["time"], t0)
                        else:
                            below = G if below is None else cp.concatenate([below, G])
                    V = self._spatial(V, co)
                else:                           # <p_s X> / <p_s> over the horizontal means
                    P = self._chunk(xp, t0, nt, mark)
                    V = self._spatial(V * P, co, horizontal) / self._spatial(P, co, horizontal)
                    V = self._spatial(V, co, ("vertical",))
                if tco.role == "reduce" and not tco.fold:
                    acc = self._time_accumulate(acc, V, tco, t0)
                elif nt == nT:
                    out = V                     # one chunk: no copy
                else:
                    if out is None:
                        out = cp.empty((nT,) + V.shape[1:], dtype=cp.float32)
                    out[t0:t0 + nt] = V
                mark("reduce")
            if acc is not None:
                out = acc
            if reduced:
                cp.putmask(out.view(cp.uint32), cp.isnan(out) & (below > 0), cp.uint32(surfaces.NAN | surfaces.BELOW_GROUND))
            values = self._arrange(out, sel)
            mark("arrange")
        if timing:
            st.synchronize()
            t = {}
            for (name, ev), (_, prev) in zip(marks[1:], marks[:-1]):
                t[name] = t.get(name, 0.0) + cp.cuda.get_elapsed_time(prev, ev)
            self.timing = t
        return values, shown

    # -- spectra -------------------------------------------------------------------
    def _spectrum(self, sel, interpolate_time=False, plan=None, timing=False):
        """Values over (time, vertical, degree, order) of the stored coefficients, reduced and
        arranged like a grid selection. Power: (y, x) float32 (log10 when plan.log); amplitude:
        (2, y, x), magnitude (log10 when plan.log) and phase in degrees."""
        shown = plan = plan or make_spectral_plan(self.info, sel, interpolate_time)
        t_start = time.perf_counter() if timing else None
        plan = self._condensed_power(plan)
        g, co, sp, info = plan.taps, plan.coords, plan.sp, self.info
        L, nk, st = self.L, self.nk, self.stream
        src, ss, sr, rowbase = self._source(QUANTITIES[sp.of or sp.id])
        fields = sp.fields
        bkind = [0] * len(fields)
        brow0 = [rowbase.get(f, -1) for f in fields]
        bper = [int(info.fields[fields[0]]["levels"])] * len(fields)
        nB, nT, nK = len(fields), g.tptr.size - 1, g.kptr.size - 1
        power = plan.value == "power"
        per_t = nK * (nB * nk * 8 + (L + 1) ** 2 * 8 * 2)
        chunk = max(1, min(nT, self.CHUNK_BYTES // max(per_t, 1)))
        with st:
            up = self.up(g.tptr, g.ts, g.tw, g.kptr, g.kl, g.kw, *(np.asarray(x, np.int32) for x in (bkind, brow0, bper)))
            taken = dict(zip(("tptr", "ts", "tw", "kptr", "kl", "kw"), up[:6]), b=up[6:])
            fac, idx_l, idx_m = self._spectral_factors(sp, plan.keep, power)
            keep_d = self._kept(plan.keep)
            x = dict(src=src, ss=ss, sr=sr, d=taken, nK=nK, nB=nB, band=self.band_all, taps=(g.tptr, g.ts, g.tw), still=False, functions=g.functions, fixed=(),
                     ckey=_key("spectrum", sp.id, self.layout, g.tptr, g.ts, g.tw, g.kptr, g.kl, g.kw, self.few, g.functions),
                     rows=_key("spectrum", sp.id, self.layout, g.kptr, g.kl, g.kw))

            def cube(t0, nt):
                Cb = self._coefficients(x, t0, nt).reshape(nt, nK, nB, nk)[..., keep_d]
                if power:                    # share of the global mean square, per coefficient
                    vals = (Cb.real ** 2 + Cb.imag ** 2).sum(axis=2) * fac
                    tri = cp.full((nt, nK, L + 1, L + 1), cp.nan, dtype=cp.float32)
                else:                        # the coefficient scaled to rms amplitude: |.| = sqrt(power)
                    vals = Cb[:, :, 0] * fac
                    tri = cp.full((nt, nK, L + 1, L + 1), cp.nan + 0j, dtype=cp.complex64)
                tri[:, :, idx_l, idx_m] = vals
                return tri

            return self._coefficients_shown(sel, plan, cube, nT, chunk, t_start), shown

    def _condensed_power(self, plan):
        """A plan of power with its mean over time made of fewer samples (:meth:`_condensed`)."""
        taps = self._condensed(plan.taps, plan.value == "power" and all(c.role != "reduce" or c.op in ("mean", "sum") for c in plan.coords.values()))
        return plan if taps is plan.taps else replace(plan, taps=taps, coords={**plan.coords, "time": taps.coords["time"]})

    def _parallels(self, sel, points=None, interpolate_time=False, plan=None, timing=False):
        """Values over (time, vertical, latitude, order) of the waves round each parallel, reduced and arranged like the
        others; in the same two forms as :meth:`_spectrum`."""
        shown = plan = plan or make_parallel_plan(self.info, sel, points, interpolate_time)
        t_start = time.perf_counter() if timing else None
        plan = self._condensed_power(plan)
        with self.stream:
            x = self._setup(plan.taps)
            nT = x["nT"]
            chunk = max(1, min(nT, self.CHUNK_BYTES // max(x["per_t"] + x["nK"] * x["nPhi"] * self.MM * 16, 1)))

            def cube(t0, nt):
                G = self._orders(x, self._coefficients(x, t0, nt), (x["ckey"], t0, nt), nt)
                return self._waves_round(x, G, nt, plan.keep, plan.value == "power")

            return self._coefficients_shown(sel, plan, cube, nT, chunk, t_start), shown

    def _coefficients_shown(self, sel, plan, cube, nT, chunk, t_start):
        """The values of ``cube(t0, nt)``, (time, vertical, degree or latitude, order), with every reduction made: power, or
        magnitude and phase; ``t_start``: when a timed evaluation began."""
        out, acc, tco = None, None, plan.coords["time"]
        for t0 in range(0, nT, chunk):
            nt = min(chunk, nT - t0)
            V = self._spatial(self._spectral_reduce(cube(t0, nt), plan), plan.coords, ("latitude", "vertical"))
            if tco.role == "reduce" and not tco.fold:
                acc = self._time_accumulate(acc, V, tco, t0)
            elif nt == nT:
                out = V
            else:
                if out is None:
                    out = cp.empty((nT,) + V.shape[1:], dtype=V.dtype)
                out[t0:t0 + nt] = V
        v = self._arrange(out if acc is None else acc, sel)
        power = plan.value == "power"
        mag = v if power else cp.abs(v).astype(cp.float32)
        if plan.log:                          # towards the poles an order vanishes, which is not to be masked
            mag = cp.where(mag >= 0 if "latitude" in plan.coords else mag > 0, cp.log10(cp.maximum(mag, 1e-38)), cp.nan).astype(cp.float32)
        values = mag if power else cp.ascontiguousarray(cp.stack([mag, cp.degrees(cp.angle(v)).astype(cp.float32)]))
        if t_start is not None:
            self.stream.synchronize()
            self.timing = dict(spectrum=(time.perf_counter() - t_start) * 1e3)
        return values

    def _kept(self, keep):
        key = ("kept", keep.tobytes())
        got = self.memo.get(key)
        if got is None:
            got = self.memo[key] = cp.asarray(np.flatnonzero(keep))
        return got

    def _spectral_factors(self, sp, keep, power):
        """Per kept coefficient (l, m): the factor of |c|^2 (power) or of c (amplitude), and its
        (l, m) indices. Orthonormal harmonics, f = sum_l sum_m>=0 w_m Re(c Y), w_0 = 1, w_m = 2:
        mean of f^2 over the sphere = sum w_m |c|^2 / (4 pi) (for m = 0, c is real)."""
        key = ("spf", sp.id, power, keep.tobytes())
        got = self.memo.get(key)
        if got is None:
            _, tl, tm = triangle(self.L)
            k = np.flatnonzero(keep)
            m = tm[k].astype(np.float64)
            f = np.where(m == 0, 1.0, 2.0) / (4 * math.pi)
            if sp.ke:     # u, v from psi = -a^2 zeta / (l (l + 1)) (and chi from delta): (1/2) |grad psi|^2
                f = f * -0.5 * _inverse_laplacian(self.info)[tl[k]]
            if not power:
                f = np.sqrt(f)
            got = (cp.asarray(f.astype(np.float32)), cp.asarray(tl[k].astype(np.int64)), cp.asarray(tm[k].astype(np.int64)))
            self.memo[key] = got
        return got

    @staticmethod
    def _spectral_reduce(tri, plan):
        """Order (axis 3), then degree (axis 2) where there is one: a fixed index, an axis, or a reduction of power
        over the band (a sum over no kept coefficient is NaN)."""
        for c, ax in (("order", 3), ("degree", 2))[:len(plan.index)]:
            p, i = plan.coords[c], plan.index[c]
            if i is not None:
                tri = tri[(slice(None),) * ax + (slice(i, i + 1),)]
            elif p.role == "reduce":
                if p.op == "sum":
                    n = (~cp.isnan(tri)).sum(axis=ax, keepdims=True)
                    tri = cp.where(n > 0, cp.nansum(tri, axis=ax, keepdims=True), cp.nan).astype(tri.dtype)
                else:
                    tri = (fmin_reduce if p.op == "min" else fmax_reduce)(tri, axis=ax, keepdims=True)
        return tri

    def fetch(self, values) -> np.ndarray:
        """Host copy of a result, ordered after the engine's (non-blocking) stream."""
        out = values.get(stream=self.stream)
        self.stream.synchronize()
        return out

    def _parameters(self, q):
        """(p0, p1, p2) of the quantity's pointwise function."""
        info = self.info
        if q.fn == FN_DENSITY:
            return float(info.gas_constant), 0.0, 0.0
        if q.fn == FN_AFFINE:                  # H + phi / g
            return float(info.mean_depth), 1.0 / float(info.gravity), 0.0
        if q.id == "geopotential":             # R sum_j H_kj T_j + g h_s
            return 0.0, float(info.gas_constant), float(info.gravity)
        if q.id == "free_surface_geopotential":     # g H + phi + g h_s
            g = float(info.gravity)
            return g * float(info.mean_depth), 1.0, g
        if q.id in ("ln_ps_x", "ln_ps_y", "terrain_x", "terrain_y"):       # the wind stage gives a times the gradient of its χ / a
            return 0.0, 1.0 / float(info.radius), 0.0
        if q.id in ("thickness", "thickness_x", "thickness_y"):
            return 0.0, float(info.gas_constant) / (float(info.radius) if q.wind else 1.0), 0.0
        if q.id in ("psi", "chi"):             # prepare gives psi / a and chi / a
            return 0.0, float(info.radius), 0.0
        return 0.0, 0.0, 0.0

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

    def _spatial(self, V, co, which=("longitude", "latitude", "vertical")):
        for c, ax in (("longitude", 3), ("latitude", 2), ("vertical", 1)):
            p = co.get(c) if c in which else None
            if p is not None and p.role == "reduce" and not p.fold:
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
        cs = coordinates(sel)
        roles = {c: (sel.get(c) or {"role": "none"})["role"] for c in cs}
        order = {c: i for i, c in enumerate(cs)}
        keep = [c for c in (next((c for c in cs if roles[c] == "y"), None),
                            next((c for c in cs if roles[c] == "x"), None)) if c is not None]
        drop = tuple(order[c] for c in order if c not in keep)
        arr = cp.squeeze(cube, axis=drop) if drop else cube
        if len(keep) == 2 and order[keep[0]] > order[keep[1]]:
            arr = arr.T
        return cp.ascontiguousarray(arr)

    # -- display -----------------------------------------------------------------
    def present(self, values, ix, iy, out, lut, limits=None, signed=False,
                nan_rgba=0xFF505050):
        """``values`` (ny, nx) into ``out`` (ph, pw) RGBA through pixel maps and the device table ``lut``."""
        with self.stream:
            if limits is None:          # per frame, on the device, no host sync
                lo, hi = fmin_reduce(values), fmax_reduce(values)
                if signed:
                    a = cp.maximum(cp.abs(lo), cp.abs(hi))
                    lo, hi = -a, a
                self.lim[0] = lo
                self.lim[1] = hi
                self.lim[2] = 0
            else:
                self.lim[...] = self.up(np.asarray([*limits, 0, 0], dtype=np.float32))[0]
            ph, pw = out.shape
            self.k_present(((pw + 127) // 128, ph), (128,),
                           (values, np.int32(values.shape[-1]), ix, iy, np.int32(pw), np.int32(ph),
                            lut, np.int32(lut.size), self.lim, np.uint32(nan_rgba), out))

    def present_ground(self, values, ix, iy, out, colour):
        """Colour the pixels of a field whose samples lie below the ground."""
        ph, pw = out.shape
        with self.stream:
            self.k_ground(((pw + 127) // 128, ph), (128,), (values, np.int32(values.shape[-1]), ix, iy, np.int32(pw), np.int32(ph),
                          np.uint32(surfaces.NAN | surfaces.BELOW_GROUND), np.uint32(colour), out))

    def _limits(self, values, limits, symmetric=False, line=False, zero=False, pad=0.0, interval=-1.0):
        if limits is None:
            self.lim[0] = fmin_reduce(values)
            self.lim[1] = fmax_reduce(values)
        else:
            self.lim[:2] = self.up(np.asarray(limits, dtype=np.float32))[0]
        self.k_finish_limits((1,), (1,), (self.lim, np.int32(symmetric), np.int32(line), np.int32(zero),
                                          np.float32(pad), np.float32(interval), np.int32(AUTO_BANDS),
                                          np.int32(MAX_LEVELS)))

    def present_contours(self, values, bx, by, out, sheet, lut, limits=None,
                         signed=False, interval=None, nan_rgba=0xFF505050):
        """Filled contours of ``values`` (ny, nx) into ``out``; ``bx``/``by`` are device
        (i0, i1, w) brackets (display.pixel_bracket). ``interval`` None picks a round one.
        The limits and interval used are left in ``self.lim``; ``sheet``, an int32 array of
        contours.sheet_shape, receives the labels (contours.stamp writes them)."""
        with self.stream:
            self._limits(values, limits, symmetric=signed and limits is None, interval=interval or 0.0)
            ph, pw = out.shape
            if self.field is None or self.field.shape != (ph, pw):
                self.field = cp.empty((ph, pw), dtype=cp.float32)
            grid, w, h = ((pw + 127) // 128, ph), np.int32(pw), np.int32(ph)
            self.k_resample(grid, (128,), (values, np.int32(values.shape[-1]), *bx, *by, w, h, self.field))
            self.k_contour_shade(grid, (128,), (self.field, w, h, lut, np.int32(lut.size), self.lim,
                                                np.uint32(nan_rgba), out))
            if sheet is not None:
                self.labels(self.field, self.lim, sheet, lut, nan_rgba=nan_rgba)

    def labels(self, field, lim, sheet, table=None, frame=None, nan_rgba=0):
        """Find the labels of ``field``'s contours and what lies under them: ``frame``, whose lines
        are not drawn yet, or the bands of the colour ``table``."""
        ph, pw = field.shape
        ty, tx, size = sheet.shape
        mx, my = (np.int32(v) for v in LABEL_BOX)
        self.k_contour_labels((tx, ty), (128,), (field, np.int32(pw), np.int32(ph), lim, np.int32(tx), np.int32(ty),
                                                 mx, my, np.int32(size), sheet))
        none = np.uintp(0)
        self.k_label_ground((tx, ty), (128,), (
            none if frame is None else frame, field if frame is None else none, np.int32(pw),
            none if table is None else table, np.int32(0 if table is None else table.size), lim,
            np.uint32(nan_rgba), np.int32(tx), mx, my, np.int32(size), sheet))

    def present_smooth(self, values, bx, by, out, lut, limits=None, signed=False,
                       nan_rgba=0xFF505050):
        """Colour map of ``values`` interpolated per pixel through the brackets ``bx``/``by``
        (display.build's ``smooth``: linear in ln sigma along the vertical, cells elsewhere)."""
        with self.stream:
            self._limits(values, limits, symmetric=signed and limits is None, interval=-1.0)
            ph, pw = out.shape
            if self.field is None or self.field.shape != (ph, pw):
                self.field = cp.empty((ph, pw), dtype=cp.float32)
            grid, w, h = ((pw + 127) // 128, ph), np.int32(pw), np.int32(ph)
            self.k_resample(grid, (128,), (values, np.int32(values.shape[-1]), *bx, *by, w, h, self.field))
            self.k_contour_shade(grid, (128,), (self.field, w, h, lut, np.int32(lut.size), self.lim,
                                                np.uint32(nan_rgba), out))

    def present_line(self, values, geometry, out, profile=False, dots=False, limits=None, signed=False,
                     exact_limits=False, back=0xFF1C1816, ink=0xFFFFC070, behind=(), apart=0, rest=0):
        """A line plot of a 1-D result; ``geometry`` is display.line_geometry on the device.
        The value axis is widened by 5 % unless ``exact_limits``. ``behind`` holds other lines on the
        same axes, (values, ink), drawn first and without dots; the first ``apart`` samples and the last
        ``rest`` are joined to nothing and always have a dot, or off the scale a stroke at its edge."""
        with self.stream:
            self._limits(values, limits, line=not exact_limits, zero=signed, pad=0.05)
            ph, pw = out.shape
            pos, first, last = geometry
            for k, (v, colour) in enumerate((*behind, (values, ink))):
                dot = 2.4 if dots and k == len(behind) else 0.0
                self.k_present_line(((pw + 127) // 128, ph), (128,),
                                    (v, pos, np.int32(v.size), first, last, np.int32(profile), np.float32(dot),
                                     np.float32(2.4 if k == len(behind) else 0.0), np.int32(apart), np.int32(rest), np.int32(k > 0), np.int32(pw), np.int32(ph), self.lim,
                                     np.uint32(back), np.uint32(colour), out))

    def present_phase(self, values, ix, iy, out, hue, back, limits=None, nan_rgba=0xFF505050):
        """Magnitude and phase ``values`` (2, ny, nx) as hue (phase, the table ``hue``) and opacity
        (magnitude) over the light colour ``back``, so that a faint coefficient stays distinct from a masked one."""
        with self.stream:
            self._limits(values[0], limits, interval=-1.0)
            ph, pw = out.shape
            self.k_present_phase(((pw + 127) // 128, ph), (128,),
                                 (values[0], values[1], np.int32(values.shape[-1]), ix, iy, np.int32(pw), np.int32(ph),
                                  hue, np.int32(hue.size), self.lim, np.uint32(back), np.uint32(nan_rgba), out))

    def present_value(self, values, out, back=0xFF1C1816):
        """No plot axis: a blank plot, the value left in ``self.lim[0]``."""
        with self.stream:
            self.lim[...] = 0
            self.lim[:2] = values.reshape(-1)[0]
            out[...] = back


# ----------------------------------------------------------------------------
# Colour maps and PNG
# ----------------------------------------------------------------------------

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
