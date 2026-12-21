"""Experimental standalone GPU viewer for the archived THAI Ben 2 spectral states.

Every Ben 2 ``states/state-*.npy`` file found under the given roots is loaded
once into one device array of complex64 coefficients, packed to the
triangle 0 <= m <= l <= l_max. A frame is produced entirely on the GPU:

1. blend the bracketing snapshots (time) and full levels (linear in ln sigma)
   in coefficient space -- the transform is linear, so this equals blending
   the grid fields;
2. Legendre sum per output latitude, then the zonal sum per pixel, evaluated
   directly at the display resolution (no grid interpolation);
3. colour map to RGBA8.

Only the finished RGBA image crosses to the host, because CUDA-OpenGL
interop is not available under WSL2; that copy is timed separately. The
window is pyglet/OpenGL; nothing here uses Matplotlib or reconstructs a
field on the CPU. Basis tables (normalized associated Legendre values and
the longitude phases) are built once on the host at start-up.

Coefficient convention (src/tropoi/spatial/CONVENTIONS.md section 2):
orthonormal complex harmonics with the Condon-Shortley phase, synthesis
f = sum_l a_l0 Y_l0 + 2 Re sum_{m>0} a_lm Y_lm. The PE stack is
(3*nlev+1, l_max+1, l_max+1) = (zeta, delta, T, ln ps) with ``a[l, m]``.

Run ``--help`` for the interactive, ``--bench``, ``--verify`` and ``--png``
modes. Not part of the tropoi package; nothing in src/ imports it.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import struct
import sys
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import cupy as cp  # noqa: E402

from tropoi.spatial.sigma_coordinate import SigmaGrid  # noqa: E402  (pure NumPy)

DAY = 86400.0
_STATE = re.compile(r"state-([sd])(\d+)\.npy$")


# ----------------------------------------------------------------------------
# Discovery and loading
# ----------------------------------------------------------------------------

def _sigma_grid(v: dict) -> SigmaGrid:
    kind = v["kind"]
    if kind == "interfaces":
        return SigmaGrid(tuple(v["sigma"]))
    if kind == "uniform":
        return SigmaGrid.uniform(v["nlev"])
    if kind == "frierson":
        return SigmaGrid.frierson(v["nlev"])
    if kind == "stretched":
        return SigmaGrid.stretched(v["nlev"], v["sigma_top"], v.get("linear_scale"))
    raise ValueError(f"unsupported vertical coordinate {kind!r}")


@dataclass
class Run:
    path: Path
    label: str
    config_sha: str
    l_max: int
    nlev: int
    sigma_full: np.ndarray          # (nlev,) top to bottom
    files: list                     # sorted state files, one per distinct time
    days: np.ndarray                # (n,) model time in days
    offset: int = 0                 # first index in the device array
    limits: np.ndarray | None = None  # (nlev, 2) min/max of T over all times
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.files)


def discover(roots, require="ben2") -> list[Run]:
    run_dirs = {}
    for root in roots:
        root = Path(root)
        # states in <run>/states/ (runs) or directly in <run>/ (replay probes)
        files = [root / "states"] if (root / "states").is_dir() else list(root.rglob("state-*.npy"))
        cand = set()
        for f in files:
            d = f.parent.parent if f.parent.name == "states" else f.parent
            if (d / "config.json").is_file():
                cand.add(d)
        for d in sorted(cand):
            run_dirs.setdefault(d.resolve(), d)
    runs, seen = [], {}
    for real, d in run_dirs.items():
        doc = json.loads((d / "config.json").read_text())
        c = doc.get("config")
        if not isinstance(c, dict) or c.get("schema") != "palintropos.radiative.config/1":
            continue
        if require and require not in str(d) and require not in str(c.get("experiment_id")):
            continue
        dt = float(c["dt"])
        times = {}
        sdir = d / "states" if (d / "states").is_dir() else d
        for f in sorted(sdir.glob("state-*.npy")):
            m = _STATE.search(f.name)
            if not m:
                continue
            day = int(m.group(2)) * dt / DAY if m.group(1) == "s" else float(m.group(2))
            key = round(day, 9)
            # a day-named file duplicates the step-named file at the same time
            if key not in times or m.group(1) == "s":
                times[key] = f
        if not times:
            continue
        keys = sorted(times)
        sha = doc.get("config_sha256", "")
        names = tuple(times[k].name for k in keys)
        ident = (sha, names)
        if ident in seen:          # an identical copy elsewhere under runs/
            seen[ident].meta.setdefault("copies", []).append(str(d))
            continue
        sg = _sigma_grid(c["vertical"])
        try:
            rel = d.relative_to(REPO)
        except ValueError:
            rel = d
        r = Run(path=d, label=str(rel), config_sha=sha[:8], l_max=int(c["l_max"]),
                nlev=sg.nlev, sigma_full=np.asarray(sg.full_levels, dtype=np.float64),
                files=[times[k] for k in keys], days=np.asarray(keys, dtype=np.float64),
                meta=dict(experiment=c.get("experiment_id"), dt=dt,
                          vertical=c["vertical"]))
        seen[ident] = r
        runs.append(r)
    runs.sort(key=lambda r: -r.n)
    return runs


class SpectralArchive:
    """All runs' coefficients on the device: (n_states, 3*nlev+1, n_tri) complex64."""

    def __init__(self, runs: list[Run], *, workers: int = 6, log=print):
        if not runs:
            raise SystemExit("no Ben 2 runs with state files found")
        l_max = {r.l_max for r in runs}
        nlev = {r.nlev for r in runs}
        if len(l_max) != 1 or len(nlev) != 1:
            raise SystemExit(f"mixed truncations/levels not supported: {l_max} {nlev}")
        self.runs = runs
        self.l_max = L = l_max.pop()
        self.nlev = nlev.pop()
        self.nf = 3 * self.nlev + 1
        self.M = L + 1
        # m-major triangle: pos(m, l) = off[m] + (l - m)
        self.off = np.zeros(self.M, dtype=np.int32)
        for m in range(1, self.M):
            self.off[m] = self.off[m - 1] + (L + 1 - (m - 1))
        self.nk = int(self.off[-1] + 1)
        ll, mm = [], []
        for m in range(self.M):
            for l in range(m, L + 1):
                ll.append(l)
                mm.append(m)
        self.tri_l = np.asarray(ll)
        self.tri_m = np.asarray(mm)
        total = 0
        for r in runs:
            r.offset = total
            total += r.n
        self.n_states = total
        nbytes = total * self.nf * self.nk * 8
        free, _ = cp.cuda.runtime.memGetInfo()
        log(f"loading {total} states from {len(runs)} runs -> "
            f"{nbytes / 2**20:.1f} MiB complex64 on device ({free / 2**20:.0f} MiB free)")
        if nbytes > 0.85 * free:
            raise SystemExit("archive does not fit in device memory; pass fewer roots")
        t0 = time.perf_counter()
        self.coeffs = cp.empty((total, self.nf, self.nk), dtype=cp.complex64)
        chunk = 64
        pinned = [cp.cuda.alloc_pinned_memory(chunk * self.nf * self.nk * 8) for _ in range(2)]
        stage = [np.frombuffer(p, np.complex64, chunk * self.nf * self.nk)
                 .reshape(chunk, self.nf, self.nk) for p in pinned]
        stream = cp.cuda.Stream(non_blocking=True)
        files = [f for r in runs for f in r.files]
        expect = (self.nf, self.M, self.M)
        tl, tm = self.tri_l, self.tri_m

        def read(f):
            a = np.load(f)
            if a.shape != expect:
                raise SystemExit(f"{f}: shape {a.shape}, expected {expect}")
            return a[:, tl, tm].astype(np.complex64)

        events = [None, None]
        with cf.ThreadPoolExecutor(workers) as ex:
            for b, start in enumerate(range(0, total, chunk)):
                part = files[start:start + chunk]
                buf = b % 2
                if events[buf] is not None:
                    events[buf].synchronize()
                for i, a in enumerate(ex.map(read, part)):
                    stage[buf][i] = a
                self.coeffs[start:start + len(part)].set(stage[buf][:len(part)], stream=stream)
                events[buf] = stream.record()
        stream.synchronize()
        self.load_seconds = time.perf_counter() - t0
        self.bytes_read = sum(f.stat().st_size for f in files)
        log(f"loaded in {self.load_seconds:.1f} s "
            f"({self.bytes_read / 2**30:.2f} GiB of complex128 files read)")

    def temperature_index(self, state: int, level: int) -> int:
        """Flat field index of T at ``level`` (0 = top) in ``state``."""
        return state * self.nf + 2 * self.nlev + level


# ----------------------------------------------------------------------------
# Basis tables
# ----------------------------------------------------------------------------

def normalized_legendre(L: int, mu: np.ndarray) -> np.ndarray:
    """Orthonormal P_l^m(mu) with Condon-Shortley phase -> (len(mu), L+1, L+1) [l, m].

    Y_lm = Pbar_lm(cos theta) e^{i m lambda}, int |Y|^2 dOmega = 1. Standard
    stable recursion of the fully normalized functions, float64.
    """
    mu = np.asarray(mu, dtype=np.float64)
    s = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    P = np.zeros((mu.size, L + 1, L + 1))
    P[:, 0, 0] = 1.0 / math.sqrt(4.0 * math.pi)
    for m in range(1, L + 1):
        P[:, m, m] = -math.sqrt((2 * m + 1) / (2.0 * m)) * s * P[:, m - 1, m - 1]
    for m in range(0, L):
        P[:, m + 1, m] = math.sqrt(2 * m + 3) * mu * P[:, m, m]
    for m in range(0, L + 1):
        for l in range(m + 2, L + 1):
            a = math.sqrt((4 * l * l - 1) / (l * l - m * m))
            b = math.sqrt(((l - 1) ** 2 - m * m) / (4 * (l - 1) ** 2 - 1))
            P[:, l, m] = a * (mu * P[:, l - 1, m] - b * P[:, l - 2, m])
    return P


# ----------------------------------------------------------------------------
# GPU renderer
# ----------------------------------------------------------------------------

_KERNELS = r"""
extern "C" {

// One block per output latitude row, one thread per zonal wavenumber m.
// a_lm = sum_j w_j C[f_j, k]  (4 sources: 2 times x 2 levels)
// G[h, m] = sum_l P[h, k(l,m)] a_lm
__global__ void legendre_rows(const float2* __restrict__ C,
                              const float* __restrict__ P,
                              const int* __restrict__ off,
                              int nk, int M,
                              long long f0, long long f1, long long f2, long long f3,
                              float w0, float w1, float w2, float w3,
                              float2* __restrict__ G, int H)
{
    int h = blockIdx.x;
    int m = threadIdx.x;
    if (h >= H || m >= M) return;
    const float2* c0 = C + f0 * nk;
    const float2* c1 = C + f1 * nk;
    const float2* c2 = C + f2 * nk;
    const float2* c3 = C + f3 * nk;
    const float* p = P + (long long)h * nk;
    float re = 0.f, im = 0.f;
    int k0 = off[m];
    int L = M - 1;
    for (int l = m; l <= L; ++l) {
        int k = k0 + (l - m);
        float2 a0 = c0[k], a1 = c1[k], a2 = c2[k], a3 = c3[k];
        float ar = w0 * a0.x + w1 * a1.x + w2 * a2.x + w3 * a3.x;
        float ai = w0 * a0.y + w1 * a1.y + w2 * a2.y + w3 * a3.y;
        float pv = p[k];
        re += pv * ar;
        im += pv * ai;
    }
    G[h * M + m] = make_float2(re, im);
}

#ifndef MM
#define MM 23
#endif
#define ROWS 16
// One thread per longitude column: its phases e^{i m lambda} stay in registers
// and ROWS latitude rows of G are broadcast from shared memory, so the only
// global traffic is the output. f = Re G0 + 2 sum_{m>0} Re(G_m e^{i m lambda}).
// With map_here the value is colour-mapped directly (fixed limits).
__global__ void zonal_rows(const float2* __restrict__ G,
                           const float2* __restrict__ E,   // (W, MM) cos, sin
                           float* __restrict__ F, unsigned int* __restrict__ out,
                           const unsigned int* __restrict__ lut, int nlut,
                           float lo, float hi, int map_here, int H, int W)
{
    __shared__ float2 g[ROWS * MM];
    int h0 = blockIdx.y * ROWS;
    int nr = min(ROWS, H - h0);
    for (int i = threadIdx.x; i < nr * MM; i += blockDim.x) g[i] = G[h0 * MM + i];
    __syncthreads();
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= W) return;
    float2 e[MM];
    #pragma unroll
    for (int m = 1; m < MM; ++m) e[m] = E[(long long)w * MM + m];
    float scale = (nlut - 1) / fmaxf(hi - lo, 1e-20f);
    for (int r = 0; r < nr; ++r) {
        const float2* gr = g + r * MM;
        float v = 0.f;
        #pragma unroll
        for (int m = 1; m < MM; ++m) v += gr[m].x * e[m].x - gr[m].y * e[m].y;
        v = gr[0].x + 2.f * v;
        long long i = (long long)(h0 + r) * W + w;
        if (map_here) {
            float t = fminf(fmaxf((v - lo) * scale, 0.f), (float)(nlut - 1));
            out[i] = lut[(int)(t + 0.5f)];
        } else {
            F[i] = v;
        }
    }
}

// Colour map; limits from arguments or, if use_lim, from device memory.
__global__ void colormap(const float* __restrict__ F,
                         const unsigned int* __restrict__ lut, int nlut,
                         float lo, float hi, const float* __restrict__ lim, int use_lim,
                         unsigned int* __restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (use_lim) { lo = lim[0]; hi = lim[1]; }
    float t = (F[i] - lo) / fmaxf(hi - lo, 1e-20f);
    t = fminf(fmaxf(t, 0.f), 1.f);
    out[i] = lut[(int)(t * (nlut - 1) + 0.5f)];
}

}
"""


def _lut(n=256) -> np.ndarray:
    """A perceptually ordered dark-blue -> white -> dark-red ramp (RGBA8 packed)."""
    stops = np.array([
        [0.00, 0.020, 0.188, 0.380],
        [0.15, 0.129, 0.400, 0.674],
        [0.30, 0.263, 0.576, 0.765],
        [0.42, 0.573, 0.773, 0.871],
        [0.50, 0.969, 0.969, 0.969],
        [0.58, 0.992, 0.859, 0.780],
        [0.70, 0.957, 0.647, 0.510],
        [0.85, 0.839, 0.376, 0.302],
        [1.00, 0.404, 0.000, 0.122]])
    t = np.linspace(0, 1, n)
    rgb = np.stack([np.interp(t, stops[:, 0], stops[:, i]) for i in (1, 2, 3)], -1)
    rgb8 = np.round(rgb * 255).astype(np.uint32)
    return rgb8[:, 0] | (rgb8[:, 1] << 8) | (rgb8[:, 2] << 16) | (np.uint32(255) << 24)


class Renderer:
    """Produces RGBA8 frames (row 0 = south) at a fixed (H, W) on the device."""

    def __init__(self, archive: SpectralArchive, width: int, height: int,
                 lat=None, lon=None):
        self.ar = archive
        self.W, self.H = width, height
        mod = cp.RawModule(code=_KERNELS, options=(f"-DMM={archive.M}",))
        self._k_leg = mod.get_function("legendre_rows")
        self._k_zon = mod.get_function("zonal_rows")
        self._k_col = mod.get_function("colormap")
        L, M = archive.l_max, archive.M
        if lat is None:   # cell centres, south to north
            lat = -90.0 + (np.arange(height) + 0.5) * 180.0 / height
        if lon is None:   # cell centres, substellar point (0 E) in the middle
            lon = -180.0 + (np.arange(width) + 0.5) * 360.0 / width
        self.lat_deg, self.lon_deg = np.asarray(lat), np.asarray(lon)
        P = normalized_legendre(L, np.sin(np.radians(self.lat_deg)))   # mu = cos(colat)
        self.P = cp.asarray(np.ascontiguousarray(P[:, archive.tri_l, archive.tri_m], dtype=np.float32))
        lam = np.radians(self.lon_deg)[:, None] * np.arange(M)[None, :]
        E = np.stack([np.cos(lam), np.sin(lam)], -1).astype(np.float32)   # (W, M, 2)
        self.E = cp.asarray(np.ascontiguousarray(E))
        self.off = cp.asarray(np.ascontiguousarray(archive.off))
        self.lut_host = _lut()
        self.lut = cp.asarray(self.lut_host)
        self.G = cp.empty((height, M), dtype=cp.complex64)
        self.F = cp.empty((height, width), dtype=cp.float32)
        self.rgba = cp.empty((height, width), dtype=cp.uint32)
        self.lim = cp.empty(2, dtype=cp.float32)
        self.stream = cp.cuda.Stream(non_blocking=True)
        # two pinned host slots so frame N can be uploaded while N+1 is computed
        self._pinned = [cp.cuda.alloc_pinned_memory(height * width * 4 + 8) for _ in range(2)]
        self.hosts = [np.frombuffer(p, np.uint32, height * width).reshape(height, width)
                      for p in self._pinned]
        self.host_lims = [np.frombuffer(p, np.float32, 2, offset=height * width * 4)
                          for p in self._pinned]
        self.host, self.host_lim = self.hosts[0], self.host_lims[0]

    # -- frame selection -----------------------------------------------------
    @staticmethod
    def level_weights(run: Run, sigma: float):
        """Bracketing full levels and weight, linear in ln sigma; clamped."""
        ls = np.log(run.sigma_full)
        x = math.log(min(max(sigma, run.sigma_full[0]), run.sigma_full[-1]))
        k = int(np.searchsorted(ls, x, side="right") - 1)
        k = min(max(k, 0), run.nlev - 2)
        w = (x - ls[k]) / (ls[k + 1] - ls[k])
        w = min(max(w, 0.0), 1.0)
        return k, w

    @staticmethod
    def time_weights(run: Run, t: float, interpolate: bool):
        """``t`` is a fractional snapshot index in [0, n-1]."""
        t = min(max(t, 0.0), run.n - 1)
        if not interpolate or run.n == 1:
            i = int(round(t))
            return i, i, 0.0
        i = min(int(math.floor(t)), run.n - 2)
        return i, i + 1, t - i

    def compute(self, run: Run, t: float, sigma: float, *, interpolate=False,
                limits="level", want_field=False):
        """Enqueue one frame on ``self.stream``; returns (lo, hi) or None (device)."""
        ar = self.ar
        if run.limits is None and limits != "frame":
            compute_limits(ar, [run])
        i0, i1, wt = self.time_weights(run, t, interpolate)
        k, ws = self.level_weights(run, sigma)
        s0, s1 = run.offset + i0, run.offset + i1
        f = [ar.temperature_index(s0, k), ar.temperature_index(s0, k + 1),
             ar.temperature_index(s1, k), ar.temperature_index(s1, k + 1)]
        w = [(1 - wt) * (1 - ws), (1 - wt) * ws, wt * (1 - ws), wt * ws]
        H, W, M = self.H, self.W, ar.M
        with self.stream:
            self._k_leg((H,), (32,),
                        (ar.coeffs, self.P, self.off, np.int32(ar.nk), np.int32(M),
                         np.int64(f[0]), np.int64(f[1]), np.int64(f[2]), np.int64(f[3]),
                         np.float32(w[0]), np.float32(w[1]), np.float32(w[2]), np.float32(w[3]),
                         self.G, np.int32(H)))
            n = H * W
            if limits == "frame" or want_field:
                lo = hi = 0.0
                lims = None
            else:
                tab = run.limits if limits == "level" else np.tile(
                    [run.limits[:, 0].min(), run.limits[:, 1].max()], (run.nlev, 1))
                lo = float((1 - ws) * tab[k, 0] + ws * tab[k + 1, 0])
                hi = float((1 - ws) * tab[k, 1] + ws * tab[k + 1, 1])
                lims = (lo, hi)
            bx = 128
            self._k_zon(((W + bx - 1) // bx, (H + 15) // 16), (bx,),
                        (self.G, self.E, self.F, self.rgba, self.lut, np.int32(self.lut.size),
                         np.float32(lo), np.float32(hi), np.int32(lims is not None),
                         np.int32(H), np.int32(W)))
            if lims is None and not want_field:     # per-frame limits, kept on the device
                self.lim[0] = self.F.min()     # device to device, no host sync
                self.lim[1] = self.F.max()
                self._k_col(((n + 255) // 256,), (256,),
                            (self.F, self.lut, np.int32(self.lut.size), np.float32(0),
                             np.float32(0), self.lim, np.int32(1), self.rgba, np.int32(n)))
        return lims, dict(i0=i0, i1=i1, wt=wt, k=k, ws=ws)

    def readback_async(self, slot=0):
        """Enqueue the RGBA frame (and device limits) copy into pinned slot; returns an event."""
        self.rgba.get(stream=self.stream, out=self.hosts[slot], blocking=False)
        self.lim.get(stream=self.stream, out=self.host_lims[slot], blocking=False)
        return self.stream.record()

    def readback(self, slot=0):
        """Copy the RGBA frame to pinned host memory; blocks."""
        self.readback_async(slot).synchronize()
        return self.hosts[slot]

    def field(self, run, t, sigma, interpolate=False):
        """Float field (H, W) for checks; device copy."""
        self.compute(run, t, sigma, interpolate=interpolate, want_field=True)
        self.stream.synchronize()
        return self.F.copy()


def compute_limits(ar: SpectralArchive, runs=None, log=print, nlat=32, nlon=64):
    """Per run and level, min/max of T over all snapshots on a 32x64 grid (GPU)."""
    t0 = time.perf_counter()
    lat = -90.0 + (np.arange(nlat) + 0.5) * 180.0 / nlat
    lon = np.arange(nlon) * 360.0 / nlon
    P = normalized_legendre(ar.l_max, np.sin(np.radians(lat)))[:, ar.tri_l, ar.tri_m]
    cm = np.where(ar.tri_m == 0, 1.0, 2.0)
    ph = np.exp(1j * np.radians(lon)[:, None] * ar.tri_m[None, :])        # (nlon, nk)
    S = (P[:, None, :] * ph[None, :, :] * cm).reshape(nlat * nlon, ar.nk)  # (pts, nk)
    S = cp.asarray(S.T.astype(np.complex64))                               # (nk, pts)
    runs = ar.runs if runs is None else runs
    for r in runs:
        T = ar.coeffs[r.offset:r.offset + r.n, 2 * ar.nlev:3 * ar.nlev]   # (n, nlev, nk)
        lo = cp.full(ar.nlev, cp.inf, dtype=cp.float32)
        hi = cp.full(ar.nlev, -cp.inf, dtype=cp.float32)
        step = max(1, 4096 // ar.nlev)
        for a in range(0, r.n, step):
            blk = T[a:a + step].reshape(-1, ar.nk)
            g = cp.real(blk @ S).reshape(-1, ar.nlev, nlat * nlon)
            lo = cp.minimum(lo, g.min(axis=(0, 2)))
            hi = cp.maximum(hi, g.max(axis=(0, 2)))
        r.limits = np.stack([cp.asnumpy(lo), cp.asnumpy(hi)], -1).astype(np.float64)
    cp.cuda.Device().synchronize()
    log(f"colour limits for {len(runs)} run(s) in {time.perf_counter() - t0:.1f} s")


# ----------------------------------------------------------------------------
# PNG (no external imaging library)
# ----------------------------------------------------------------------------

def write_png(path, rgba_u32: np.ndarray, flip=True):
    """``rgba_u32`` (H, W) packed RGBA8, row 0 = south; writes north-up PNG."""
    img = rgba_u32[::-1] if flip else rgba_u32
    h, w = img.shape
    raw = np.ascontiguousarray(img).view(np.uint8).reshape(h, w * 4)
    data = b"".join(b"\x00" + raw[i].tobytes() for i in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(data, 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


# ----------------------------------------------------------------------------
# Verification against the repository's float64 transform
# ----------------------------------------------------------------------------

def verify(ar: SpectralArchive, samples: int = 6, seed: int = 1):
    from tropoi.spatial.grids.quadrature import gauss_latitudes
    from tropoi.spatial.transforms.separable_gauss_sh import SeparableGaussSphericalHarmonics
    nlat, nlon = 32, 64
    lat = np.asarray(gauss_latitudes(nlat))           # radians, grid's own order
    sh = SeparableGaussSphericalHarmonics(lat, nlon, ar.l_max)
    lon_deg = np.arange(nlon) * 360.0 / nlon
    rend = Renderer(ar, nlon, nlat, lat=np.degrees(lat), lon=lon_deg)
    rng = np.random.default_rng(seed)
    rows = []
    for r in ar.runs[:3]:
        for _ in range(samples):
            i = int(rng.integers(r.n))
            k = int(rng.integers(r.nlev))
            mine = cp.asnumpy(rend.field(r, float(i), float(r.sigma_full[k])))
            raw = np.load(r.files[i])[2 * ar.nlev + k]          # float64 source, T at level k
            ref = cp.asnumpy(sh.inv_transform(cp.asarray(raw))).reshape(nlat, nlon)
            d = np.abs(mine - ref)
            rows.append(dict(run=r.label, snapshot=i, day=float(r.days[i]), level=k,
                             sigma=float(r.sigma_full[k]), max_abs_K=float(d.max()),
                             rms_K=float(np.sqrt((d ** 2).mean())),
                             T_range_K=[float(ref.min()), float(ref.max())]))
    # interpolated sigma equals the blend of the two level fields (linearity check)
    r = ar.runs[0]
    k = r.nlev // 2
    s = math.exp(0.5 * (math.log(r.sigma_full[k]) + math.log(r.sigma_full[k + 1])))
    mid = cp.asnumpy(rend.field(r, 0.0, s))
    raw = np.load(r.files[0])
    blend = 0.5 * (raw[2 * ar.nlev + k] + raw[2 * ar.nlev + k + 1])
    ref = cp.asnumpy(sh.inv_transform(cp.asarray(blend))).reshape(nlat, nlon)
    rows.append(dict(run=r.label, snapshot=0, check="mid-ln-sigma blend",
                     sigma=s, max_abs_K=float(np.abs(mid - ref).max())))
    # fractional time equals the linear blend of the two snapshots
    i, wt = r.n // 2, 0.3
    got = cp.asnumpy(rend.field(r, i + wt, float(r.sigma_full[k]), interpolate=True))
    blend = (1 - wt) * np.load(r.files[i])[2 * ar.nlev + k] + wt * np.load(r.files[i + 1])[2 * ar.nlev + k]
    ref = cp.asnumpy(sh.inv_transform(cp.asarray(blend))).reshape(nlat, nlon)
    rows.append(dict(run=r.label, snapshot=i + wt, check="time blend w=0.3", level=k,
                     max_abs_K=float(np.abs(got - ref).max())))
    # every colour-limit mode runs and maps the same field
    for mode in ("level", "global", "frame"):
        rend.compute(r, float(i), float(r.sigma_full[k]), limits=mode)
        img = rend.readback()
        rows.append(dict(run=r.label, check=f"limits={mode} renders",
                         distinct_colours=int(np.unique(img).size)))
    return rows


# ----------------------------------------------------------------------------
# Headless timing
# ----------------------------------------------------------------------------

def bench_headless(ar: SpectralArchive, rend: Renderer, frames=600, seed=0):
    """Worst case: new snapshot and new (random, continuous) sigma every frame."""
    rng = np.random.default_rng(seed)
    r = ar.runs[0]
    lo, hi = math.log(r.sigma_full[0]), math.log(r.sigma_full[-1])
    sig = np.exp(rng.uniform(lo, hi, frames))
    ts = rng.uniform(0, r.n - 1, frames)
    for i in range(30):   # warm-up (JIT, caches)
        rend.compute(r, ts[i], sig[i], interpolate=True)
        rend.readback()
    out = {}
    start, end = cp.cuda.Event(), cp.cuda.Event()
    for mode in ("compute", "compute+readback"):
        wall, gpu = [], []
        for i in range(frames):
            t0 = time.perf_counter()
            start.record(rend.stream)
            rend.compute(r, ts[i], sig[i], interpolate=True)
            end.record(rend.stream)
            if mode == "compute":
                end.synchronize()
            else:
                rend.readback()
            wall.append((time.perf_counter() - t0) * 1e3)
            gpu.append(cp.cuda.get_elapsed_time(start, end))
        out[mode] = dict(wall_ms=_stats(wall), gpu_kernel_ms=_stats(gpu))
    # readback alone
    rb = []
    for i in range(frames):
        t0 = time.perf_counter()
        rend.readback()
        rb.append((time.perf_counter() - t0) * 1e3)
    out["readback_only"] = dict(wall_ms=_stats(rb))
    return out


def _stats(x):
    x = np.asarray(x)
    return dict(n=int(x.size), median=float(np.median(x)), p99=float(np.percentile(x, 99)),
                max=float(x.max()), fps_at_median=float(1e3 / np.median(x)),
                frac_over_16_7ms=float((x > 1e3 / 60).mean()))


# ----------------------------------------------------------------------------
# Interactive window
# ----------------------------------------------------------------------------

HELP = ("Space play  Left/Right step  bottom bar: time  Up/Down, wheel, right bar: sigma  "
        "Tab run  I time blend  K limits  +/- speed  S PNG  H help  Esc quit")


def run_window(ar: SpectralArchive, args):
    import pyglet
    from pyglet import gl

    W, H = args.width, args.height
    compute_limits(ar)   # every run, before GL shares the device
    rend = Renderer(ar, W, H)
    bar_h, side_w, top_h = 56, 110, 46
    map_w, map_h = args.window_width, args.window_width // 2
    win = pyglet.window.Window(map_w + side_w, map_h + bar_h + top_h,
                               caption="Ben 2 spectral T viewer (experimental, GPU)",
                               vsync=not args.no_vsync, resizable=False)
    tex = pyglet.image.Texture.create(W, H, internalformat=gl.GL_RGBA8)
    gl.glBindTexture(tex.target, tex.id)
    gl.glTexParameteri(tex.target, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
    gl.glTexParameteri(tex.target, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
    batch = pyglet.graphics.Batch()
    sprite = pyglet.sprite.Sprite(tex, x=0, y=bar_h, batch=batch)
    sprite.scale_x, sprite.scale_y = map_w / W, map_h / H
    # colour bar
    cb = pyglet.image.Texture.create(1, 256, internalformat=gl.GL_RGBA8)
    gl.glBindTexture(cb.target, cb.id)
    lut = np.ascontiguousarray(rend.lut_host.astype(np.uint32))
    gl.glTexSubImage2D(cb.target, 0, 0, 0, 1, 256, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE,
                       lut.ctypes.data)
    cb_x, cb_y, cb_h = map_w + 14, bar_h + 30, map_h - 60
    cbs = pyglet.sprite.Sprite(cb, x=cb_x, y=cb_y, batch=batch)
    cbs.scale_x, cbs.scale_y = 18, cb_h / 256
    # sigma slider (right of the colour bar)
    sx = map_w + 70
    sig_track = pyglet.shapes.Rectangle(sx - 2, cb_y, 4, cb_h, color=(90, 90, 90), batch=batch)
    sig_knob = pyglet.shapes.Rectangle(sx - 9, cb_y, 18, 6, color=(240, 200, 60), batch=batch)
    # time slider
    tr_x, tr_w, tr_y = 20, map_w + side_w - 40, 26
    t_track = pyglet.shapes.Rectangle(tr_x, tr_y - 2, tr_w, 4, color=(90, 90, 90), batch=batch)
    t_knob = pyglet.shapes.Rectangle(tr_x, tr_y - 9, 6, 18, color=(240, 200, 60), batch=batch)
    lab = dict(
        title=pyglet.text.Label("", x=10, y=win.height - 18, font_size=11, batch=batch),
        sub=pyglet.text.Label("", x=10, y=win.height - 38, font_size=10, color=(200, 200, 200, 255), batch=batch),
        hi=pyglet.text.Label("", x=cb_x - 2, y=cb_y + cb_h + 6, font_size=9, batch=batch),
        lo=pyglet.text.Label("", x=cb_x - 2, y=cb_y - 16, font_size=9, batch=batch),
        sig=pyglet.text.Label("sigma", x=sx - 16, y=cb_y + cb_h + 22, font_size=9, batch=batch),
        time=pyglet.text.Label("", x=tr_x, y=tr_y + 12, font_size=9, batch=batch),
        fps=pyglet.text.Label("", x=map_w + side_w - 8, y=win.height - 18, font_size=9,
                              anchor_x="right", batch=batch),
        help=pyglet.text.Label(HELP, x=10, y=6, font_size=8, color=(170, 170, 170, 255), batch=batch),
    )
    st = dict(run=0, t=0.0, play=False, speed=args.speed, interp=False, lim="level",
              sigma=None, drag=None, frames=[], last=time.perf_counter(), bench=args.bench,
              bench_times=[], rng=np.random.default_rng(0), flip_ms=[], draw_ms=[], split=[])
    LIMS = ["level", "global", "frame"]

    def cur():
        return ar.runs[st["run"]]

    def set_run(i):
        st["run"] = i % len(ar.runs)
        r = cur()
        st["t"] = min(st["t"], r.n - 1)
        if st["sigma"] is None:
            st["sigma"] = float(r.sigma_full[r.nlev // 2])
        st["sigma"] = float(min(max(st["sigma"], r.sigma_full[0]), r.sigma_full[-1]))

    set_run(0)
    if args.measure_play:     # ordinary 60 Hz playback with time interpolation
        st.update(play=True, interp=True)

    def sig_frac(r, s):
        lo, hi = math.log(r.sigma_full[0]), math.log(r.sigma_full[-1])
        return (math.log(min(max(s, r.sigma_full[0]), r.sigma_full[-1])) - lo) / (hi - lo)

    def frac_sig(r, f):
        lo, hi = math.log(r.sigma_full[0]), math.log(r.sigma_full[-1])
        return math.exp(lo + min(max(f, 0.0), 1.0) * (hi - lo))

    def advance(dt):
        r = cur()
        if st["bench"]:
            st["t"] = (st["t"] + 1) % r.n
            st["sigma"] = frac_sig(r, float(st["rng"].uniform()))
        elif st["play"]:
            st["t"] += st["speed"] * dt
            if st["t"] > r.n - 1:
                st["t"] = 0.0

    def submit(slot):
        """Enqueue the next frame on the GPU (returns at once)."""
        r = cur()
        lims, sel = rend.compute(r, st["t"], st["sigma"], limits=st["lim"],
                                 interpolate=st["interp"] or bool(st["bench"]))
        ev = rend.readback_async(slot)
        return dict(ev=ev, slot=slot, lims=lims, sel=sel, run=st["run"], t=st["t"],
                    sigma=st["sigma"], lim=st["lim"], submitted=time.perf_counter())

    def set_text(name, text):
        if lab[name].text != text:
            lab[name].text = text

    def show(fr, now):
        """Upload a finished frame to the texture and describe it."""
        t0 = time.perf_counter()
        fr["ev"].synchronize()               # normally already complete
        t1 = time.perf_counter()
        host = rend.hosts[fr["slot"]]
        gl.glBindTexture(tex.target, tex.id)
        gl.glTexSubImage2D(tex.target, 0, 0, 0, W, H, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE,
                           host.ctypes.data)
        t2 = time.perf_counter()
        st["split"] = [(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t1 - fr["submitted"]) * 1e3]
        r, sel = ar.runs[fr["run"]], fr["sel"]
        t_knob.x = tr_x + (fr["t"] / max(r.n - 1, 1)) * (tr_w - 6)
        sig_knob.y = cb_y + (1 - sig_frac(r, fr["sigma"])) * (cb_h - 6)
        # text layout is costly in pyglet: refresh at most ~12 times a second
        if now - st.get("text_at", 0) > 1 / 12 or not (st["play"] or st["bench"]):
            st["text_at"] = now
            lims = fr["lims"] or tuple(float(v) for v in rend.host_lims[fr["slot"]])
            set_text("hi", f"{lims[1]:.1f} K")
            set_text("lo", f"{lims[0]:.1f} K")
            day = (1 - sel["wt"]) * r.days[sel["i0"]] + sel["wt"] * r.days[sel["i1"]]
            k, ws = sel["k"], sel["ws"]
            set_text("title", f"T  at sigma = {fr['sigma']:.3g}   day {day:.2f}   "
                              f"[run {fr['run'] + 1}/{len(ar.runs)}: {r.meta['experiment']} "
                              f"cfg {r.config_sha}, {r.n} snapshots]")
            tdesc = (f"snapshots {sel['i0']}-{sel['i1']} w={sel['wt']:.2f} (linear blend)"
                     if sel["i0"] != sel["i1"] else f"snapshot {sel['i0']} (no interpolation)")
            set_text("sub", f"levels {k + 1}/{k + 2} (sigma {r.sigma_full[k]:.3g}/"
                            f"{r.sigma_full[k + 1]:.3g}), w={ws:.2f} in ln sigma   time: {tdesc}"
                            f"   limits: {fr['lim']}   map: 180W-180E, substellar 0E centred")
            set_text("time", f"{r.days[0]:.1f} - {r.days[-1]:.1f} d   {r.label}")
            if len(st["frames"]) >= 10:
                fps = 1 / np.mean(st["frames"][-30:])
                set_text("fps", f"{fps:.0f} FPS  (waited {st['split'][0]:.1f} ms for GPU)")
        st["split"].append((time.perf_counter() - t2) * 1e3)

    @win.event
    def on_draw():
        # Pipeline: show the frame submitted last time, then submit the next one
        # so the GPU computes it while this one is drawn and presented.
        now = time.perf_counter()
        if "drawn" in st:
            st["flip_ms"].append((now - st["drawn"]) * 1e3)   # flip + event loop
        dt = now - st["last"]
        st["frames"].append(dt)
        st["frames"] = st["frames"][-30:]
        st["last"] = now
        if st.get("pending") is None:
            st["pending"] = submit(0)
        fr = st["pending"]
        show(fr, now)
        advance(dt)
        st["pending"] = submit(1 - fr["slot"])
        t3 = time.perf_counter()
        win.clear()
        batch.draw()
        st["drawn"] = time.perf_counter()
        st["draw_ms"].append((st["drawn"] - t3) * 1e3)
        if st["bench"] or args.measure_play:
            st["bench_times"].append((now, st["split"]))
            if len(st["bench_times"]) >= (st["bench"] or args.measure_play):
                if args.screenshot:     # one deterministic frame for the record
                    st.update(bench=0, t=float(cur().n - 1), sigma=0.5, shot=0)
                else:
                    pyglet.app.exit()
        elif "shot" in st:
            st["shot"] += 1
            if st["shot"] == 3:         # the deterministic frame has been drawn
                pyglet.image.get_buffer_manager().get_color_buffer().save(args.screenshot)
                pyglet.app.exit()

    @win.event
    def on_key_press(sym, mod):
        key = pyglet.window.key
        r = cur()
        if sym == key.SPACE:
            st["play"] = not st["play"]
        elif sym == key.RIGHT:
            st["t"] = min(round(st["t"]) + 1, r.n - 1)
        elif sym == key.LEFT:
            st["t"] = max(round(st["t"]) - 1, 0)
        elif sym in (key.UP, key.DOWN):
            f = sig_frac(r, st["sigma"]) + (-0.01 if sym == key.UP else 0.01)
            st["sigma"] = frac_sig(r, f)
        elif sym == key.TAB:
            set_run(st["run"] + (-1 if mod & key.MOD_SHIFT else 1))
        elif sym == key.I:
            st["interp"] = not st["interp"]
        elif sym == key.K:
            st["lim"] = LIMS[(LIMS.index(st["lim"]) + 1) % len(LIMS)]
        elif sym in (key.PLUS, key.EQUAL, key.NUM_ADD):
            st["speed"] *= 1.5
        elif sym in (key.MINUS, key.NUM_SUBTRACT):
            st["speed"] /= 1.5
        elif sym == key.S:
            name = f"ben2-T-run{st['run'] + 1}-t{st['t']:.2f}-sigma{st['sigma']:.4g}.png"
            write_png(name, rend.host.copy())
            print("saved", name)
        elif sym == key.H:
            lab["help"].visible = not lab["help"].visible
        elif sym == key.ESCAPE:
            pyglet.app.exit()

    def drag_to(x, y):
        r = cur()
        if st["drag"] == "time":
            st["t"] = min(max((x - tr_x) / (tr_w - 6), 0.0), 1.0) * (r.n - 1)
            if not st["interp"]:
                st["t"] = float(round(st["t"]))
        elif st["drag"] == "sigma":
            st["sigma"] = frac_sig(r, 1 - (y - cb_y) / (cb_h - 6))

    @win.event
    def on_mouse_press(x, y, button, mod):
        if y < bar_h - 8 and y > 10:
            st["drag"] = "time"
        elif x > map_w + 40 and cb_y - 10 < y < cb_y + cb_h + 10:
            st["drag"] = "sigma"
        drag_to(x, y)

    @win.event
    def on_mouse_drag(x, y, dx, dy, button, mod):
        drag_to(x, y)

    @win.event
    def on_mouse_release(x, y, button, mod):
        st["drag"] = None

    @win.event
    def on_mouse_scroll(x, y, sx_, sy_):
        r = cur()
        st["sigma"] = frac_sig(r, sig_frac(r, st["sigma"]) - 0.01 * sy_)

    # interval 0 = redraw as fast as the loop allows; otherwise a target rate
    pyglet.app.run(interval=0 if (args.bench or args.fps <= 0) else 1.0 / args.fps)
    if st["bench_times"]:
        t = np.array([b[0] for b in st["bench_times"]])
        dt = np.diff(t)[10:] * 1e3
        sp = np.array([b[1] for b in st["bench_times"]])[10:]
        worst = np.argsort(dt)[::-1][:5]
        res = dict(presented_frame_ms=_stats(dt),
                   worst_frames=[[int(i) + 10, float(dt[i])] for i in worst],
                   parts_ms=dict(wait_for_gpu_frame=_stats(sp[:, 0]),
                                 gl_texture_upload=_stats(sp[:, 1]),
                                 gpu_submit_to_ready=_stats(sp[:, 2]),
                                 ui_update=_stats(sp[:, 3]),
                                 gl_draw=_stats(st["draw_ms"][10:]),
                                 flip_and_event_loop=_stats(st["flip_ms"][10:])),
                   vsync=not args.no_vsync, gl_renderer=gl.gl_info.get_renderer(),
                   window=[win.width, win.height], render=[W, H])
        win.close()
        return res
    win.close()
    return None


# ----------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=HELP)
    p.add_argument("roots", nargs="*", default=[str(REPO / "runs")],
                   help="run directories or roots to search (default: runs/)")
    p.add_argument("--filter", default="ben2", help="substring a run path must contain")
    p.add_argument("--width", type=int, default=1024, help="render width (pixels)")
    p.add_argument("--height", type=int, default=512, help="render height (pixels)")
    p.add_argument("--window-width", type=int, default=1024,
                   help="map width in the window; WSLg present cost grows with window area")
    p.add_argument("--speed", type=float, default=20.0, help="snapshots per second")
    p.add_argument("--no-vsync", action="store_true")
    p.add_argument("--fps", type=float, default=0.0,
                   help="redraw rate target; 0 (default) redraws as fast as the loop allows")
    p.add_argument("--bench", type=int, default=0, metavar="N",
                   help="interactive loop for N frames, new snapshot and sigma each frame")
    p.add_argument("--screenshot", metavar="PNG",
                   help="with --bench: save the window (last snapshot, sigma 0.5) at the end")
    p.add_argument("--measure-play", type=int, default=0, metavar="N",
                   help="play at the normal 60 Hz tick with time interpolation; time N frames")
    p.add_argument("--headless-bench", type=int, default=0, metavar="N")
    p.add_argument("--verify", action="store_true",
                   help="compare with the repository's float64 transform on the 32x64 grid")
    p.add_argument("--png", nargs=3, metavar=("RUN_INDEX", "SNAPSHOT", "SIGMA"),
                   action="append", help="render a frame to PNG headlessly (repeatable)")
    p.add_argument("--out", default=".", help="directory for --png and --json outputs")
    p.add_argument("--json", help="write measurements to this file (in --out)")
    p.add_argument("--list", action="store_true", help="list runs and exit")
    args = p.parse_args(argv)

    runs = discover(args.roots, args.filter)
    if args.list:
        for i, r in enumerate(runs):
            print(f"{i:2d} {r.n:5d} snapshots  days {r.days[0]:.2f}-{r.days[-1]:.2f}  "
                  f"{r.meta['vertical']['kind']:9s} cfg {r.config_sha}  {r.label}")
        return
    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    info = dict(device=props["name"].decode(), cupy=cp.__version__,
                runs=[dict(label=r.label, n=r.n, days=[float(r.days[0]), float(r.days[-1])],
                           config_sha=r.config_sha, copies=r.meta.get("copies", []))
                      for r in runs])
    ar = SpectralArchive(runs)
    info.update(states=ar.n_states, device_bytes=int(ar.coeffs.nbytes),
                load_seconds=ar.load_seconds, bytes_read=ar.bytes_read)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.verify:
        info["verify"] = verify(ar)
        for row in info["verify"]:
            print(json.dumps(row))
    if args.png:
        rend = Renderer(ar, args.width, args.height)
        for ri, si, sg in args.png:
            r = ar.runs[int(ri)]
            rend.compute(r, float(si), float(sg))
            host = rend.readback()
            name = out / f"ben2-T-run{ri}-snap{si}-sigma{float(sg):.4g}.png"
            write_png(name, host.copy())
            print("wrote", name, "day", r.days[int(si)], "limits", r.limits[rend.level_weights(r, float(sg))[0]])
    if args.headless_bench:
        rend = Renderer(ar, args.width, args.height)
        info["headless"] = bench_headless(ar, rend, args.headless_bench)
        info["headless"]["render"] = [args.width, args.height]
        print(json.dumps(info["headless"], indent=1))
    if args.bench or args.measure_play or not (args.verify or args.png or args.headless_bench):
        res = run_window(ar, args)
        if res:
            info["window"] = res
            print(json.dumps(res, indent=1))
    if args.json:
        (out / args.json).write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
