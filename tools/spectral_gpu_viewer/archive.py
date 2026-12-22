"""Saved spectral archives, described by the Viewer's own reader, resident on the GPU.

Any archive that ``tropoi.representation.archive.viewer_manifest`` describes
with spectral state frames (BVE, SWE or PE; canonical capsules or radiative
runs) can be opened. The manifest supplies everything this tool needs: the
frame rows of each stored field, whether a field has levels, the truncation,
the nominal full-level sigmas, the saved times, the radius, gravity, the gas
constant and where the frames are stored. Nothing here is specific to one
experiment.

The coefficients of every saved state are held on the device as complex64
in an m-major packed triangle: ``A[state, row, k(l, m)]`` with
``k(l, m) = off[m] + (l - m)``. The simulation's own files are only read.
"""
from __future__ import annotations

import concurrent.futures as cf
import functools
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tropoi.representation.archive.local_resource import resource  # noqa: E402
from tropoi.representation.archive.viewer_manifest import viewer_manifest  # noqa: E402


def triangle(L: int):
    """m-major packed triangle of degree ``L``: (off[m], l[k], m[k])."""
    off = np.zeros(L + 1, dtype=np.int32)
    for m in range(1, L + 1):
        off[m] = off[m - 1] + (L + 1 - (m - 1))
    ll = np.concatenate([np.arange(m, L + 1) for m in range(L + 1)]).astype(np.int32)
    mm = np.concatenate([np.full(L + 1 - m, m) for m in range(L + 1)]).astype(np.int32)
    return off, ll, mm


@dataclass
class ArchiveInfo:
    """What one archive holds, from its viewer manifest (no frame values read)."""
    root: Path
    label: str
    solver: str
    fmt: str
    l_max: int
    rows: int                      # frame rows R (1 for a BVE frame)
    fields: dict                   # name -> dict(row0, count, levels)
    times: np.ndarray              # saved times (s), the manifest's "snapshots" axis
    full_levels: np.ndarray | None  # nominal full-level sigmas, top to bottom
    interfaces: np.ndarray | None
    radius: float
    gravity: float | None
    gas_constant: float | None
    mean_depth: float | None
    grid: str | None
    nlat: int | None
    nlon: int | None
    run_id: str
    state: dict                    # manifest["resources"]["state"]
    manifest: dict = field(repr=False, default_factory=dict)

    @property
    def nlev(self) -> int:
        return 0 if self.full_levels is None else int(self.full_levels.size)

    @property
    def quadrature(self) -> bool:
        """Gaussian lat-lon state grid: the Viewer's condition for horizontal means."""
        return self.grid == "latlon" and bool(self.nlat) and bool(self.nlon)

    def state_bytes(self) -> int:
        off, _, _ = triangle(self.l_max)
        return int(self.times.size * self.rows * (off[-1] + 1) * 8)


def describe(root) -> ArchiveInfo:
    """Read one archive's viewer manifest; raises ValueError if it has no spectral frames."""
    root = Path(root).resolve()
    m = viewer_manifest(root)
    st = m["resources"].get("state")
    if not st or m["source"].get("solver") not in ("bve", "swe", "pe"):
        raise ValueError(f"{root}: no spectral state frames "
                         f"({m.get('unavailable', {}).get('snapshots', 'not a spectral run')})")
    if st.get("layout") != "unpacked-l-m-nonnegative":
        raise ValueError(f"{root}: unsupported state layout {st.get('layout')}")
    shape = tuple(st["frame_shape"])
    L = int(m["axes"]["support"]["l_max"])
    if shape[-2:] != (L + 1, L + 1):
        raise ValueError(f"{root}: frame shape {shape} does not match l_max {L}")
    rows = 1 if len(shape) == 2 else int(shape[0])
    fields = {}
    for name, f in m["fields"].items():
        if f.get("resource") != "state":
            continue
        r = f.get("rows")
        r0, r1 = (0, 1) if r is None else (int(r[0]), int(r[1]))
        fields[name] = dict(row0=r0, count=r1 - r0, levels=bool(f.get("levels")))
    v = m["axes"].get("vertical") or {}
    full = np.asarray(v["full_levels"], dtype=np.float64) if v.get("full_levels") else None
    faces = np.asarray(v["interfaces"], dtype=np.float64) if v.get("interfaces") else None
    g, p = m["geometry"], m["physics"]
    radius = g.get("dynamical_radius_m") or g.get("reference_radius_m")   # the Viewer's rule
    try:
        label = str(root.relative_to(REPO))
    except ValueError:
        label = str(root)
    return ArchiveInfo(
        root=root, label=label, solver=m["source"]["solver"], fmt=str(m["source"].get("format")),
        l_max=L, rows=rows, fields=fields,
        times=np.asarray(m["time_axes"]["snapshots"]["values"], dtype=np.float64),
        full_levels=full, interfaces=faces, radius=float(radius),
        gravity=p.get("gravity"), gas_constant=p.get("r_dry", p.get("gas_constant")),
        mean_depth=p.get("mean_depth_m"), grid=g.get("grid"), nlat=g.get("nlat"),
        nlon=g.get("nlon"), run_id=str(m["source"].get("run_id") or root.name), state=st,
        manifest=m)


def discover(roots, contains: str | None = None, log=print) -> list[ArchiveInfo]:
    """Every spectral archive under ``roots`` (directories holding config.json or
    manifest.json), deduplicated by run id, time axis and frame shape; largest first."""
    candidates = set()
    for r in roots:
        r = Path(r)
        if (r / "config.json").is_file() or (r / "manifest.json").is_file():
            candidates.add(r.resolve())
            continue
        for name in ("config.json", "manifest.json"):
            for p in r.rglob(name):
                candidates.add(p.parent.resolve())
    out, seen = [], {}
    for c in sorted(candidates):
        if contains and contains not in str(c):
            continue
        try:
            info = describe(c)
        except Exception:      # not an archive the Viewer reads as spectral frames
            continue
        if info.times.size == 0:
            continue
        key = (info.run_id, info.times.size, float(info.times[0]), float(info.times[-1]),
               info.rows, info.l_max)
        if key in seen:        # byte-identical mirrors are listed once
            continue
        seen[key] = info
        out.append(info)
    out.sort(key=lambda a: (-a.times.size, a.label))
    return out


class GpuArchive:
    """All saved states of one archive on the device: ``A[state, row, k]`` complex64."""

    def __init__(self, info: ArchiveInfo, *, workers: int = 6, log=print):
        import cupy as cp
        self.info = info
        L = info.l_max
        self.L = L
        self.off, self.tri_l, self.tri_m = triangle(L)
        self.nk = int(self.off[-1] + 1)
        S, R = info.times.size, info.rows
        nbytes = S * R * self.nk * 8
        free, _ = cp.cuda.runtime.memGetInfo()
        log(f"loading {S} states x {R} rows of {info.label} -> {nbytes / 2**20:.1f} MiB "
            f"complex64 ({free / 2**20:.0f} MiB free)")
        if nbytes > 0.7 * free:
            raise MemoryError(f"{info.label} needs {nbytes / 2**20:.0f} MiB of device memory")
        t0 = time.perf_counter()
        self.A = cp.empty((S, R, self.nk), dtype=cp.complex64)
        st = info.state
        shape = tuple(st["frame_shape"])
        tl, tm = self.tri_l, self.tri_m

        def pack(frame):
            frame = np.asarray(frame)
            if frame.shape != shape or frame.dtype.kind != "c":
                raise ValueError(f"frame shape {frame.shape} / dtype {frame.dtype}, expected {shape}")
            frame = frame.reshape(R, L + 1, L + 1)
            return frame[:, tl, tm].astype(np.complex64)

        chunk = 64
        pinned = [cp.cuda.alloc_pinned_memory(chunk * R * self.nk * 8) for _ in range(2)]
        stage = [np.frombuffer(p, np.complex64, chunk * R * self.nk).reshape(chunk, R, self.nk)
                 for p in pinned]
        stream = cp.cuda.Stream(non_blocking=True)
        events = [None, None]
        if "paths" in st:
            files = [resource(info.root, p) for p in st["paths"]]
            read = lambda i: pack(np.load(files[i], allow_pickle=False))  # noqa: E731
            self.bytes_read = sum(f.stat().st_size for f in files)
        else:
            path = resource(info.root, st["path"])
            data = np.load(path, mmap_mode="r", allow_pickle=False)
            if data.shape[0] != S:
                raise ValueError(f"{path}: {data.shape[0]} frames, time axis has {S}")
            read = lambda i: pack(data[i])  # noqa: E731
            self.bytes_read = path.stat().st_size
        with cf.ThreadPoolExecutor(workers) as ex:
            for b, start in enumerate(range(0, S, chunk)):
                idx = range(start, min(S, start + chunk))
                buf = b % 2
                if events[buf] is not None:
                    events[buf].synchronize()
                for i, a in enumerate(ex.map(read, idx)):
                    stage[buf][i] = a
                self.A[start:start + len(idx)].set(stage[buf][:len(idx)], stream=stream)
                events[buf] = stream.record()
        stream.synchronize()
        self.load_seconds = time.perf_counter() - t0
        log(f"loaded in {self.load_seconds:.2f} s ({self.bytes_read / 2**20:.0f} MiB of files read)")

    def free(self):
        self.A = None


@functools.lru_cache(maxsize=16)
def gauss_nodes(nlat: int, nlon: int):
    """The native Gaussian state grid the Viewer reduces on: latitudes north to
    south (deg), Gauss weights, longitudes 360 j / nlon (deg)."""
    from tropoi.spatial.grids.quadrature import gauss_latitude_nodes
    x, w = gauss_latitude_nodes(nlat)
    lat = np.degrees(np.arcsin(x))
    lon = 360.0 * np.arange(nlon, dtype=np.float64) / nlon
    return lat, w, lon


def fmt_time(seconds: float) -> str:
    """Elapsed time in seconds, labelled in days of 86 400 s (a display unit only)."""
    d = seconds / 86400.0
    return f"{d:.4g} d" if abs(d) >= 1e-3 or d == 0 else f"{seconds:.4g} s"


def sigma_label(s: float) -> str:
    return f"{s:.3g}" if s >= 1e-3 or s == 0 else f"{s:.2e}"


__all__ = ["ArchiveInfo", "GpuArchive", "describe", "discover", "gauss_nodes", "triangle",
           "fmt_time", "sigma_label", "math"]
