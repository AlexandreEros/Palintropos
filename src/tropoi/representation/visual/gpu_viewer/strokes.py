"""Contours, arrows and streamlines drawn over a map on the GPU.

Everything becomes coverage (0..255 per pixel) before it becomes colour: contour lines from the
distance to a level, and arrows and streamlines as tapered strokes in pixels, splatted with an
atomic maximum. One layer has one ink; compositing adds a soft halo of the opposite tone, so that
a layer stays legible over any colour map.

Directions follow the map. The wind (u, v) at latitude φ moves a parcel by dλ = u / (a cos φ) and
dφ = v / a, so its image on a latitude x longitude map is (u / cos φ, v) times the pixels per
degree of each axis (``direction`` below, used by every arrow).
"""
from __future__ import annotations

import cupy as cp
import numpy as np

from .engine import LABEL_BOX, SHARED
from .overlays import NORMAL

_SRC = SHARED + r"""
#define DEG 0.017453292519943295f
// x0, y0, x1, y1, half-widths at both ends, opacity, flat (1: a triangle's flat base)
#define NS 8

// The image on the map of a displacement (dlam, dphi) in degrees, as a unit vector in pixels.
// ax = 1: longitude on x. sl, sp: pixels per degree of longitude and latitude.
__device__ __forceinline__ float2 direction(float dlam, float dphi, float sl, float sp, int ax)
{
    float a = dlam * sl, b = dphi * sp, n = sqrtf(a * a + b * b);
    if (!(n > 0.f)) return make_float2(0.f, 0.f);
    return ax ? make_float2(a / n, b / n) : make_float2(b / n, a / n);
}
__device__ __forceinline__ void stroke(float* s, float x0, float y0, float x1, float y1, float w0, float w1,
                                       float alpha, float flat)
{
    s[0] = x0; s[1] = y0; s[2] = x1; s[3] = y1; s[4] = w0; s[5] = w1; s[6] = alpha; s[7] = flat;
}

extern "C" {

__global__ void cover_contours(const float* __restrict__ F, int pw, int ph, float step, float halfwidth,
                               int* __restrict__ cov)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y;
    if (px >= pw || py >= ph) return;
    float k, g, d = contour_distance(F, pw, ph, px, py, 1.f / step, -1e9f, 1e9f, &k, &g);
    float c = fminf(fmaxf(halfwidth + 0.5f - d, 0.f), 1.f);
    if (c > 0.f) atomicMax(&cov[py * pw + px], (int)(255.f * c + 0.5f));
}

// One arrow per tile, on the contour pixel nearest the tile's centre. mode 1: a head along the
// contour, larger F on its right (r x grad F); 2: a short arrow along grad F.
__global__ void contour_arrows(const float* __restrict__ F, int pw, int ph, float step, int tx, int ty,
                               int margin, int mode, float sl, float sp, int ax, float size,
                               float* __restrict__ S)
{
    __shared__ float best[128];
    __shared__ int at[128];
    int bx = blockIdx.x, by = blockIdx.y, id = threadIdx.x;
    int xa = bx * pw / tx + margin, xb = (bx + 1) * pw / tx - margin;
    int ya = by * ph / ty + margin, yb = (by + 1) * ph / ty - margin;
    int w = xb - xa, h = yb - ya, sel = -1;
    float s = 1e30f, inv = 1.f / step, k, g, cx = 0.5f * (xa + xb), cy = 0.5f * (ya + yb);
    if (w > 0 && h > 0)
        for (int i = id; i < w * h; i += 128) {
            int px = xa + i % w, py = ya + i / w;
            float e = (px - cx) * (px - cx) + (py - cy) * (py - cy);
            if (e >= s) continue;
            if (contour_distance(F, pw, ph, px, py, inv, -1e9f, 1e9f, &k, &g) < 0.6f) { s = e; sel = py * pw + px; }
        }
    best[id] = s; at[id] = sel;
    __syncthreads();
    if (id) return;
    int b = 0;
    for (int i = 1; i < 128; ++i) if (best[i] < best[b]) b = i;
    float* o = S + 2 * NS * (by * tx + bx);
    stroke(o, 0, 0, 0, 0, 0, 0, 0, 0);
    stroke(o + NS, 0, 0, 0, 0, 0, 0, 0, 0);
    if (at[b] < 0) return;
    int px = at[b] % pw, py = at[b] / pw;
    int x0 = max(px - 2, 0), x1 = min(px + 2, pw - 1), y0 = max(py - 2, 0), y1 = min(py + 2, ph - 1);
    float gx = (F[py * pw + x1] - F[py * pw + x0]) / (x1 - x0), gy = (F[y1 * pw + px] - F[y0 * pw + px]) / (y1 - y0);
    if (isnan(gx) || isnan(gy)) return;
    float gl = (ax ? gx : gy) * sl, gp = (ax ? gy : gx) * sp;              // per degree
    float lat = ((ax ? py : px) + 0.5f) / sp - 90.f, c = fmaxf(cosf(lat * DEG), 1e-3f);
    float2 d = mode == 1 ? direction(-gp, gl, sl, sp, ax) : direction(gl / (c * c), gp, sl, sp, ax);
    if (d.x == 0.f && d.y == 0.f) return;
    float x = px + 0.5f, y = py + 0.5f;
    if (mode == 1)
        stroke(o, x - 0.5f * size * d.x, y - 0.5f * size * d.y, x + 0.5f * size * d.x, y + 0.5f * size * d.y,
               0.42f * size, 0.f, 1.f, 1.f);
    else {
        float len = 2.f * size, hx = x + (len - size) * d.x, hy = y + (len - size) * d.y;
        stroke(o, x, y, hx, hy, 0.9f, 0.9f, 1.f, 0.f);
        stroke(o + NS, hx, hy, x + len * d.x, y + len * d.y, 0.42f * size, 0.f, 1.f, 1.f);
    }
}

__global__ void splat(const float* __restrict__ S, int n, int pw, int ph, int* __restrict__ cov)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* s = S + (long long)i * NS;
    float alpha = s[6];
    if (!(alpha > 0.003f)) return;
    float ax = s[0], ay = s[1], dx = s[2] - ax, dy = s[3] - ay, r = fmaxf(s[4], s[5]) + 1.f;
    float len = sqrtf(dx * dx + dy * dy);
    if (!(len < 1e4f)) return;                     // NaN: a masked end
    float ux = len > 0.f ? dx / len : 1.f, uy = len > 0.f ? dy / len : 0.f;
    int x0 = max((int)floorf(fminf(ax, s[2]) - r), 0), x1 = min((int)ceilf(fmaxf(ax, s[2]) + r), pw - 1);
    int y0 = max((int)floorf(fminf(ay, s[3]) - r), 0), y1 = min((int)ceilf(fmaxf(ay, s[3]) + r), ph - 1);
    for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x) {
        float qx = x + 0.5f - ax, qy = y + 0.5f - ay;
        float along = qx * ux + qy * uy, t = len > 0.f ? fminf(fmaxf(along / len, 0.f), 1.f) : 0.f;
        float w = s[4] + t * (s[5] - s[4]), c;
        if (s[7] > 0.f) c = fminf(fminf(w + 0.5f - fabsf(qx * uy - qy * ux), along + 0.5f), len - along + 0.5f);
        else c = w + 0.5f - hypotf(qx - t * dx, qy - t * dy);
        c = fminf(fmaxf(c, 0.f), fminf(1.f, 2.f * w + (s[7] > 0.f ? 1.f : 0.f))) * alpha;
        if (c > 0.f) atomicMax(&cov[y * pw + x], (int)(255.f * c + 0.5f));
    }
}

// The layer's ink over a halo (the coverage of the neighbouring pixels, fading with distance).
// adapt = 1: ink and halo change places over a dark background.
__global__ void composite(const int* __restrict__ cov, int pw, int ph, unsigned int ink, unsigned int halo,
                          float strength, int adapt, unsigned int* __restrict__ out)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y;
    if (px >= pw || py >= ph) return;
    int near = 0;
    for (int j = max(py - 2, 0); j <= min(py + 2, ph - 1); ++j)
        for (int i = max(px - 2, 0); i <= min(px + 2, pw - 1); ++i) {
            int c = cov[j * pw + i];
            if (!c) continue;
            int e = (i - px) * (i - px) + (j - py) * (j - py);
            near = max(near, e <= 2 ? c : e <= 5 ? c / 2 : c / 5);
        }
    if (!near) return;
    unsigned int* o = out + (long long)py * pw + px;
    if (adapt) {
        unsigned int c = *o;
        float y = 0.299f * (c & 255u) + 0.587f * ((c >> 8) & 255u) + 0.114f * ((c >> 16) & 255u);
        float t = fminf(fmaxf((y - 70.f) / 60.f, 0.f), 1.f);
        unsigned int a = blend(halo, ink, t);
        halo = blend(ink, halo, t); ink = a;
    }
    *o = blend(blend(*o, halo, strength * near / 255.f), ink, cov[py * pw + px] / 255.f);
}

}
"""

DARK, LIGHT = 0xFF17120F, 0xFFFAF7F2
#: half-width of a contour (pixels), length of an arrow head, pixels per arrow
CONTOUR_WIDTH, HEAD, ARROW_TILE = 0.75, 10.0, (124, 96)


class Overlays:
    """Draws layers over the RGBA frame of one plot size, on an engine's stream."""

    def __init__(self, engine, pw, ph):
        self.eng, self.pw, self.ph = engine, pw, ph
        mod = cp.RawModule(code=_SRC, options=("--std=c++14",))
        for name in ("cover_contours", "contour_arrows", "splat", "composite"):
            setattr(self, "k_" + name, mod.get_function(name))
        self.field = cp.empty((ph, pw), dtype=cp.float32)
        self.cover = cp.empty((ph, pw), dtype=cp.int32)
        self.arrows = None                  # the strokes drawn last, for the checks

    @property
    def grid(self):
        return ((self.pw + 127) // 128, self.ph), (128,)

    def map_axes(self, lay):
        """(pixels per degree of longitude, of latitude, longitude is on x)."""
        lon_on_x = lay["x"]["coordinate"] == "longitude"
        n = (self.pw, self.ph) if lon_on_x else (self.ph, self.pw)
        return n[0] / 360.0, n[1] / 180.0, int(lon_on_x)

    def draw(self, strokes):
        n = strokes.shape[0]
        self.k_splat(((n + 127) // 128,), (128,), (strokes, np.int32(n), np.int32(self.pw), np.int32(self.ph), self.cover))

    def ink(self, rgba, ink, halo, strength, adapt=False):
        self.k_composite(*self.grid, (self.cover, np.int32(self.pw), np.int32(self.ph), np.uint32(ink), np.uint32(halo),
                                      np.float32(strength), np.int32(adapt), rgba))

    def contours(self, values, factor, step, brackets, lay, rgba, tiles, arrows=0):
        """Contours of ``values * factor`` every ``step`` over ``rgba``, dark on light and light on dark;
        ``arrows`` is 0, overlays.TANGENT or overlays.NORMAL. ``tiles`` receives label anchors."""
        e, pw, ph = self.eng, np.int32(self.pw), np.int32(self.ph)
        with e.stream:
            v = values * np.float32(factor)
            e.k_resample(*self.grid, (v, np.int32(v.shape[-1]), *brackets[0], *brackets[1], pw, ph, self.field))
            self.cover.fill(0)
            self.k_cover_contours(*self.grid, (self.field, pw, ph, np.float32(step), np.float32(CONTOUR_WIDTH), self.cover))
            self.arrows = None
            if arrows:
                sl, sp, ax = self.map_axes(lay)
                tx, ty = max(1, self.pw // ARROW_TILE[0]), max(1, self.ph // ARROW_TILE[1])
                self.arrows = S = cp.empty((tx * ty * 2, 8), dtype=cp.float32)
                self.k_contour_arrows((tx, ty), (128,), (
                    self.field, pw, ph, np.float32(step), np.int32(tx), np.int32(ty), np.int32(6), np.int32(arrows),
                    np.float32(sl), np.float32(sp), np.int32(ax), np.float32(HEAD if arrows != NORMAL else 0.9 * HEAD), S))
                self.draw(S)
            self.ink(rgba, DARK, LIGHT, 0.55, adapt=True)
            lim = e.up(np.asarray([-1e8 * step, 1e8 * step, step, 0], dtype=np.float32))[0]
            ty, tx = tiles.shape[:2]
            e.k_contour_labels((tx, ty), (128,), (self.field, pw, ph, lim, np.int32(tx), np.int32(ty),
                                                  np.int32(LABEL_BOX[0]), np.int32(LABEL_BOX[1]), tiles))


__all__ = ["Overlays"]
