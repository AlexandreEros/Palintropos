"""Contours and streamlines drawn over a map on the GPU (what they mean: overlays.py).

Everything becomes coverage (0..255 per pixel) before it becomes colour: contour lines from the
distance to a level, and arrows and streamlines as tapered strokes in pixels, splatted with an
atomic maximum. Lines are light over the dark-to-bright colours of an unsigned quantity and dark over
the white-centred ones of a signed quantity, with a soft halo of the opposite tone (``inks``).

Directions follow the map. The wind (u, v) at latitude φ moves a parcel by dλ = u / (a cos φ) and
dφ = v / a, so its image on a latitude x longitude map is (u / cos φ, v) times the pixels per
degree of each axis (``direction`` below, used by every arrow).
"""
from __future__ import annotations

import cupy as cp
import numpy as np

from . import overlays, surfaces
from .engine import QUANTITIES, SHARED, fmax_reduce, fmin_reduce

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

// One arrow head per tile, on the contour pixel nearest the tile's centre, along the contour with
// larger F on its right (r x grad F).
__global__ void contour_arrows(const float* __restrict__ F, int pw, int ph, float step, int tx, int ty,
                               int margin, float sl, float sp, int ax, float size, float* __restrict__ S)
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
    float* o = S + NS * (by * tx + bx);
    stroke(o, 0, 0, 0, 0, 0, 0, 0, 0);
    if (at[b] < 0) return;
    int px = at[b] % pw, py = at[b] / pw;
    int x0 = max(px - 2, 0), x1 = min(px + 2, pw - 1), y0 = max(py - 2, 0), y1 = min(py + 2, ph - 1);
    float gx = (F[py * pw + x1] - F[py * pw + x0]) / (x1 - x0), gy = (F[y1 * pw + px] - F[y0 * pw + px]) / (y1 - y0);
    if (isnan(gx) || isnan(gy)) return;
    float2 d = direction(-(ax ? gy : gx) * sp, (ax ? gx : gy) * sl, sl, sp, ax);   // gradient per degree
    if (d.x == 0.f && d.y == 0.f) return;
    float x = px + 0.5f, y = py + 0.5f;
    stroke(o, x - 0.5f * size * d.x, y - 0.5f * size * d.y, x + 0.5f * size * d.x, y + 0.5f * size * d.y,
           0.42f * size, 0.f, 1.f, 1.f);
}

// Direction of the wind on the map in degrees, (u / cos, v), of unit length except in calm air, where
// it shrinks with the speed. W: (u, v) on a mesh from pole to pole and once around, linear between nodes.
__device__ __forceinline__ float2 rate(const float2* __restrict__ W, int ny, int nx, float lon, float lat,
                                       float quiet, float* speed)
{
    float y = fminf(fmaxf((lat + 90.f) * (ny - 1) / 180.f, 0.f), ny - 1.001f);
    float x = (lon + 180.f) / 360.f; x = (x - floorf(x)) * nx;
    int j = (int)y, i = (int)x; float fy = y - j, fx = x - i;
    i %= nx; int i1 = (i + 1) % nx;
    float2 a = W[j * nx + i], b = W[j * nx + i1], c = W[(j + 1) * nx + i], d = W[(j + 1) * nx + i1];
    float u = (1 - fy) * ((1 - fx) * a.x + fx * b.x) + fy * ((1 - fx) * c.x + fx * d.x);
    float v = (1 - fy) * ((1 - fx) * a.y + fx * b.y) + fy * ((1 - fx) * c.y + fx * d.y);
    *speed = sqrtf(u * u + v * v);
    u /= fmaxf(cosf(lat * DEG), 1e-3f);
    float n = sqrtf(u * u + v * v) * fmaxf(quiet / *speed, 1.f);
    return n > 0.f ? make_float2(u / n, v / n) : make_float2(0.f, 0.f);
}

// One streamline per seed: STEPS midpoint steps each way through the instantaneous wind, then a head
// on every second line. ``light`` holds where along each line its light is; it moves downstream at a
// pace proportional to the wind at the seed.
__global__ void trace(const float2* __restrict__ W, int ny, int nx, const float2* __restrict__ seeds, int n,
                      float h, float quiet, float pace, float sl, float sp, int ax, float width, float head,
                      float* __restrict__ light, float* __restrict__ S)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    float2 p[2 * STEPS + 1];
    float speed, s;
    int lo = 0, hi = 2 * STEPS;                 // the part of the line inside the map
    p[STEPS] = seeds[id];
    rate(W, ny, nx, p[STEPS].x, p[STEPS].y, quiet, &speed);
    if (isnan(speed)) speed = 0.f;
    for (int way = -1; way <= 1; way += 2) for (int i = 0; i < STEPS; ++i) {
        float2 a = p[STEPS + way * i];
        float2 f = rate(W, ny, nx, a.x, a.y, quiet, &s), r = f;
        r = rate(W, ny, nx, a.x + way * 0.5f * h * r.x, a.y + way * 0.5f * h * r.y, quiet, &s);
        float2 b = make_float2(a.x + way * h * r.x, a.y + way * h * r.y);
        float2 g = rate(W, ny, nx, b.x, b.y, quiet, &s);
        // the line ends at a pole or a masked sample, and where the wind turns back within the step: it
        // has reached the calm point it runs into (or, upstream, came from)
        if (!(fabsf(b.y) < 89.5f) || !(f.x * r.x + f.y * r.y >= 0.f && r.x * g.x + r.y * g.y >= 0.f)) {
            if (way < 0) lo = STEPS - i; else hi = STEPS + i;
            break;
        }
        p[STEPS + way * (i + 1)] = b;
    }
    float at = light[id] + pace * speed;
    light[id] = at -= floorf(at);
    float calm = fminf(speed / quiet, 1.f);
    float* o = S + (long long)id * (2 * STEPS + 1) * NS;
    for (int i = 0; i <= 2 * STEPS; ++i) stroke(o + i * NS, 0, 0, 0, 0, 0, 0, 0, 0);
    for (int i = lo; i < hi; ++i) {
        float t = (i + 0.5f) / (2 * STEPS), behind = at - t;
        behind -= floorf(behind);
        float fade = fminf(fminf(5.f * t, 5.f * (1.f - t)), 1.f) * calm;
        float glow = expf(-6.f * behind), w = width * (0.75f + 0.6f * glow);
        float xa = (p[i].x + 180.f) * sl, ya = (p[i].y + 90.f) * sp;
        float xb = (p[i + 1].x + 180.f) * sl, yb = (p[i + 1].y + 90.f) * sp;
        float a = fade * (0.5f + 0.5f * glow);
        if (ax) stroke(o + i * NS, xa, ya, xb, yb, w, w, a, 0.f);
        else stroke(o + i * NS, ya, xa, yb, xb, w, w, a, 0.f);
    }
    int m = STEPS + 7;
    if (id % 2 == 0 && m > lo && m < hi && calm > 0.5f) {
        float2 d = direction(p[m + 1].x - p[m].x, p[m + 1].y - p[m].y, sl, sp, ax);
        float x = (p[m].x + 180.f) * sl, y = (p[m].y + 90.f) * sp;
        if (!ax) { float q = x; x = y; y = q; }
        stroke(o + 2 * STEPS * NS, x - 0.5f * head * d.x, y - 0.5f * head * d.y,
               x + 0.5f * head * d.x, y + 0.5f * head * d.y, 0.4f * head, 0.f, 0.9f, 1.f);
    }
}

// wrap: the longitude axis (0 x, 1 y), across whose ends a stroke continues.
__global__ void splat(const float* __restrict__ S, int n, int pw, int ph, int wrap, int* __restrict__ cov)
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
    int x0 = (int)floorf(fminf(ax, s[2]) - r), x1 = (int)ceilf(fmaxf(ax, s[2]) + r);
    int y0 = (int)floorf(fminf(ay, s[3]) - r), y1 = (int)ceilf(fmaxf(ay, s[3]) + r);
    if (wrap == 0) { y0 = max(y0, 0); y1 = min(y1, ph - 1); }
    else { x0 = max(x0, 0); x1 = min(x1, pw - 1); }
    for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x) {
        float qx = x + 0.5f - ax, qy = y + 0.5f - ay;
        float along = qx * ux + qy * uy, t = len > 0.f ? fminf(fmaxf(along / len, 0.f), 1.f) : 0.f;
        float w = s[4] + t * (s[5] - s[4]), c;
        if (s[7] > 0.f) c = fminf(fminf(w + 0.5f - fabsf(qx * uy - qy * ux), along + 0.5f), len - along + 0.5f);
        else c = w + 0.5f - hypotf(qx - t * dx, qy - t * dy);
        c = fminf(fmaxf(c, 0.f), fminf(1.f, 2.f * w + (s[7] > 0.f ? 1.f : 0.f))) * alpha;
        if (c > 0.f) atomicMax(&cov[((y % ph + ph) % ph) * pw + (x % pw + pw) % pw], (int)(255.f * c + 0.5f));
    }
}

// The layer's ink over a halo (the coverage of the neighbouring pixels, fading with distance).
__global__ void composite(const int* __restrict__ cov, int pw, int ph, unsigned int ink, unsigned int halo,
                          float strength, unsigned int* __restrict__ out)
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
    *o = blend(blend(*o, halo, strength * near / 255.f), ink, cov[py * pw + px] / 255.f);
}

}
"""

DARK, LIGHT = 0xFF17120F, 0xFFF0F8EE
#: half-width of a contour (pixels), length of an arrow head on it, pixels per arrow
CONTOUR_WIDTH, HEAD, ARROW_TILE = 0.75, 10.0, (124, 96)
#: half-width and arrow head of a streamline (pixels), line lengths its light travels per second in
#: the field's largest wind
FLOW_WIDTH, FLOW_HEAD, PACE = 0.75, 8.0, 0.9
#: mesh of the wind the streamlines are traced through: 1 degree, both poles, once around
MESH = dict(latitude=np.linspace(-90.0, 90.0, 181), longitude=np.arange(-180.0, 180.0))


def inks(quantity):
    """(ink, halo) of the lines over a quantity's colours."""
    return (DARK, LIGHT) if QUANTITIES[quantity].signed else (LIGHT, DARK)


class LineLayer:
    """Draws the lines of ``overlays.LINES`` over the RGBA frame of one plot size. ``scale`` widens
    them for a plot larger than the window's (the clips)."""

    def __init__(self, engine, pw, ph, scale=1.0):
        self.eng, self.pw, self.ph, self.scale = engine, pw, ph, scale
        mod = cp.RawModule(code=_SRC, options=("--std=c++14", f"-DSTEPS={overlays.STEPS}"))
        for name in ("cover_contours", "contour_arrows", "trace", "splat", "composite"):
            setattr(self, "k_" + name, mod.get_function(name))
        self.field = cp.empty((ph, pw), dtype=cp.float32)
        self.cover = cp.empty((ph, pw), dtype=cp.int32)
        xy = overlays.seeds()
        self.seeds = cp.asarray(xy)
        self.light = cp.asarray((np.arange(len(xy)) * overlays.GOLDEN**2 * 7 % 1).astype(np.float32))
        self.scales = {}
        self.strokes = None                 # the last arrows or streamlines, for the checks
        self.brackets = None                # the frame's own axes: (layout, x, y)

    @property
    def grid(self):
        return ((self.pw + 127) // 128, self.ph), (128,)

    def map_axes(self, sel):
        """(pixels per degree of longitude, of latitude, longitude is on x)."""
        lon_on_x = sel["longitude"]["role"] == "x"
        n = (self.pw, self.ph) if lon_on_x else (self.ph, self.pw)
        return np.float32(n[0] / 360.0), np.float32(n[1] / 180.0), np.int32(lon_on_x)

    def extremes(self, sel, q):
        """(low, high) of ``q`` over the saved states (12 of them, coarsely sampled) at the native
        level (or a pressure or height) nearest the selection's. It holds still during playback, and so do the interval and
        the pace; computed once per level."""
        info = self.eng.info
        sel = dict(sel, quantity=q, latitude=dict(role="y"), longitude=dict(role="x"))
        v = sel["vertical"]
        if "sigma" in v:
            near = int(np.argmin(np.abs(np.log(info.full_levels) - np.log(v["sigma"]))))
            sel["vertical"] = dict(role="fixed", level=near)
        elif kind := surfaces.surface(sel):
            typical = (surfaces.typical_ps(*self.eng.log_ps()[:2]) if kind == "pressure" else
                       surfaces.typical_heights(*self.eng.level_geopotential()[:2], info.gravity))
            sel["vertical"] = {"role": "fixed", kind: surfaces.steady(kind, v[kind], typical)}
        moving = sel["time"]["role"] == "fixed"
        key = repr(sorted((k, x) for k, x in sel.items() if k != "time" or not moving))
        if key not in self.scales:
            states = np.unique(np.linspace(0, info.times.size - 1, 12).round())
            sels = [dict(sel, time=dict(role="fixed", index=int(i))) for i in states] if moving else [sel]
            points = dict(latitude=np.linspace(-88.0, 88.0, 45), longitude=np.arange(-180.0, 180.0, 4.0))
            vals = [self.eng.evaluate(one, points)[0] for one in sels]
            with self.eng.stream:
                both = cp.stack([cp.stack([fmin_reduce(x), fmax_reduce(x)]) for x in vals])
            both = self.eng.fetch(both)
            self.scales[key] = ((float(np.nanmin(both[:, 0])), float(np.nanmax(both[:, 1])))
                                if np.isfinite(both).any() else (0.0, 0.0))
        return self.scales[key]

    def draw(self, sel, lay, values, rgba, sheet, interpolate_time=False, dt=0.0):
        """The lines of the map ``sel`` shows, over its colours in ``rgba``. ``values`` is the field the
        colours show. Returns (legend, contour interval or None); ``sheet`` receives the labels."""
        q, info = sel["quantity"], self.eng.info
        if overlays.refusal(q, sel):            # the window's button says why
            return "", None
        lines = overlays.LINES[q]
        if lines.kind == overlays.STREAMLINES:
            speed = float(np.hypot(*(np.abs(self.extremes(sel, c)).max() for c in lines.draws)))
            if not speed > 0:
                return "no wind to follow", None
            flat = dict(sel, latitude=dict(role="y"), longitude=dict(role="x"))
            u, v = (self.eng.evaluate(dict(flat, quantity=c), MESH, interpolate_time)[0] for c in lines.draws)
            self.streamlines(u, v, speed, sel, rgba, dt)
            mean = "mean of the " if "reduce" in (sel["time"]["role"], sel["vertical"]["role"]) else ""
            return f"Streamlines: {mean}{lines.meaning}", None
        lo, hi = self.extremes(sel, lines.draws[0] if lines.draws else q)
        with self.eng.stream:
            if q == "ln_ps":
                lo, hi, values = np.exp(lo), np.exp(hi), cp.exp(values)
        if lines.draws:
            values, _ = self.eng.evaluate(dict(sel, quantity=lines.draws[0]), lay["points"], interpolate_time)
        factor, unit = overlays.contour_unit(q, info, hi)
        step = overlays.interval(lo * factor, hi * factor)
        what = dict(zeta="streamfunction ψ", ln_ps="isobars", pressure="isobars").get(q, "geopotential height Φ/g")
        if not step > 0:
            return f"{what}: uniform, no contours", None
        self.contours(values, factor, step, sel, lay, rgba, sheet, arrows=q == "zeta")
        return f"{what} every {step:g} {unit}" + (f": {lines.meaning}" if lines.meaning else ""), step

    def splat(self, strokes, ax):
        n = strokes.shape[0]
        self.k_splat(((n + 127) // 128,), (128,), (strokes, np.int32(n), np.int32(self.pw), np.int32(self.ph),
                                                   np.int32(0 if ax else 1), self.cover))
        self.strokes = strokes

    def ink(self, rgba, quantity, strength):
        ink, halo = inks(quantity)
        self.k_composite(*self.grid, (self.cover, np.int32(self.pw), np.int32(self.ph), np.uint32(ink), np.uint32(halo),
                                      np.float32(strength), rgba))

    def contours(self, values, factor, step, sel, lay, rgba, sheet, arrows=False):
        """Contours of ``values * factor`` every ``step``."""
        e, pw, ph = self.eng, np.int32(self.pw), np.int32(self.ph)
        if self.brackets is None or self.brackets[0] is not lay:
            self.brackets = (lay, [cp.asarray(b) for b in lay["bx"]], [cp.asarray(b) for b in lay["by"]])
        _, bx, by = self.brackets
        with e.stream:
            v = values * np.float32(factor)
            e.k_resample(*self.grid, (v, np.int32(v.shape[-1]), *bx, *by, pw, ph, self.field))
            self.cover.fill(0)
            self.k_cover_contours(*self.grid, (self.field, pw, ph, np.float32(step), np.float32(CONTOUR_WIDTH * self.scale), self.cover))
            if arrows:
                sl, sp, ax = self.map_axes(sel)
                tx, ty = max(1, self.pw // ARROW_TILE[0]), max(1, self.ph // ARROW_TILE[1])
                S = cp.empty((tx * ty, 8), dtype=cp.float32)
                self.k_contour_arrows((tx, ty), (128,), (self.field, pw, ph, np.float32(step), np.int32(tx), np.int32(ty),
                                                         np.int32(6), sl, sp, ax, np.float32(HEAD * self.scale), S))
                self.splat(S, ax)
            lim = e.up(np.asarray([-1e8 * step, 1e8 * step, step, 0], dtype=np.float32))[0]
            e.labels(self.field, lim, sheet, frame=rgba)
            self.ink(rgba, sel["quantity"], 0.55)

    def streamlines(self, u, v, fastest, sel, rgba, dt=0.0):
        """Streamlines of (u, v) on MESH; their lights advance by ``dt`` seconds."""
        n = self.seeds.shape[0]
        sl, sp, ax = self.map_axes(sel)
        with self.eng.stream:
            W = cp.stack([u, v], -1)
            S = cp.empty((n * (2 * overlays.STEPS + 1), 8), dtype=cp.float32)
            self.k_trace(((n + 63) // 64,), (64,), (
                W, np.int32(W.shape[0]), np.int32(W.shape[1]), self.seeds, np.int32(n), np.float32(overlays.STEP_DEG),
                np.float32(overlays.QUIET * fastest), np.float32(PACE * dt / fastest), sl, sp, ax,
                np.float32(FLOW_WIDTH * self.scale), np.float32(FLOW_HEAD * self.scale), self.light, S))
            self.cover.fill(0)
            self.splat(S, ax)
            self.ink(rgba, sel["quantity"], 0.55)


__all__ = ["LineLayer", "MESH", "inks"]
