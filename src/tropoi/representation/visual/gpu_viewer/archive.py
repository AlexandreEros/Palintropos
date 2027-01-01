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

A compact file (``tropoi compact``, representation/archive/compact.py) has no states. It is held as it is stored, the fields
of a few functions of time, ``A[function, row, k]``, and ``info.basis`` says what each function is at any time: the states a plot
asks for are summed when it asks for them, and never held together.
"""
from __future__ import annotations

import concurrent.futures as cf
import functools
import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from tropoi.representation.archive.compact import is_compact, opened
from tropoi.representation.archive.external import is_external
from tropoi.representation.archive.trop import is_trop
from tropoi.representation.archive.local_resource import resource
from tropoi.representation.archive.viewer_manifest import viewer_manifest

from . import external, periods, surfaces
from .clock import Sky, configuration_of, sky_of
from .figures import surface_unit
from .terrain import Terrain, capsule_terrain, manifest_terrain


def triangle(L: int):
    """m-major packed triangle of degree ``L``: (off[m], l[k], m[k])."""
    off = np.zeros(L + 1, dtype=np.int32)
    for m in range(1, L + 1):
        off[m] = off[m - 1] + (L + 1 - (m - 1))
    ll = np.concatenate([np.arange(m, L + 1) for m in range(L + 1)]).astype(np.int32)
    mm = np.concatenate([np.full(L + 1 - m, m) for m in range(L + 1)]).astype(np.int32)
    return off, ll, mm


@dataclass(frozen=True)
class GridField:
    """One gridded quantity of a capsule: which plane of which array, and its own axes."""
    array: str                     # surface, substrate or radiation
    planes: tuple                  # ((variable index, sign), ...): the value is their signed sum
    times: np.ndarray              # s
    levels: np.ndarray | None      # what its vertical samples are at, top to bottom
    faces: np.ndarray | None       # the bounds of its layers, where it has layers
    vertical: str                  # "σ", "depth" or "level"
    nodes: tuple | None = None     # (latitudes, row weights, longitudes) where they are not the archive's


@dataclass
class ArchiveInfo:
    """What one archive holds, from its viewer manifest (no frame values read)."""
    root: Path
    label: str
    solver: str
    fmt: str
    l_max: int                     # highest degree with values: the retained truncation, if there is one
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
    grids: dict = field(repr=False, default_factory=dict)       # quantity id -> GridField
    vertical: str = "σ"            # what the vertical coordinate is: σ, depth, level, pressure or height
    terrain: Terrain = field(repr=False, default=Terrain("not described", known=False))
    without: dict = field(repr=False, default_factory=dict)     # quantity id -> what the run does not record of it
    gridded: bool = False          # this view describes a GridField: native nodes, no synthesis
    staggered: bool = False        # this view is of a quantity at the layers' interfaces, linear in σ between them
    nodes: tuple | None = field(repr=False, default=None)      # (latitudes, row weights, longitudes) of a grid that is not Gaussian
    sky: Sky = field(repr=False, default=Sky())                 # its rotation, orbit and star, as far as they are recorded
    basis: object = field(repr=False, default=None)             # the functions of time of a compact file; None where states are saved
    left_out: dict = field(repr=False, default_factory=dict)    # and what it lacks of the run it was made from
    stored: int | None = None      # degree of the stored arrays; what lies above l_max is zero, and not loaded

    def on(self, q) -> "ArchiveInfo":
        """The axes quantity ``q`` is saved on: this archive's own for a spectral
        quantity; for a gridded one its times and levels in their place, and the interfaces for the levels of one that is linear in σ between them."""
        if q.faces and self.interfaces is not None:
            if "faces" not in self._views:
                self._views["faces"] = replace(self, full_levels=np.asarray(self.interfaces, dtype=np.float64), staggered=True)
            return self._views["faces"]
        if q.grid is None:
            return self
        view = self._views.get(q.id)
        if view is None:
            g = self.grids[q.id]
            nodes = g.nodes or self.nodes
            view = self._views[q.id] = replace(
                self, times=g.times, full_levels=g.levels, interfaces=g.faces,
                vertical=g.vertical, gridded=True, nodes=nodes,
                **({} if nodes is None else dict(nlat=nodes[0].size, nlon=nodes[2].size)))
        return view

    def on_surfaces(self, kind, typical) -> "ArchiveInfo":
        """This archive with "pressure" or "height" as its vertical coordinate (surfaces.view)."""
        if (kind, typical) not in self._views:
            self._views[kind, typical] = surfaces.view(self, kind, typical)
        return self._views[kind, typical]

    def __post_init__(self):
        self._views = {}

    @property
    def vertical_label(self) -> str:
        if self.vertical == "depth":
            return "Depth (m, native layer centres)"
        if self.vertical == external.LEVEL:
            return "Model level at its mean pressure (hPa)"
        if self.vertical in surfaces.SURFACES:
            unit = surface_unit(self.vertical, self.full_levels[-1])[1]
            return f"Height (geopotential height, {unit})" if self.vertical == "height" else f"Pressure ({unit})"
        return "σ (native interfaces)" if self.gridded or self.staggered else "σ (native full levels)"

    def level_text(self, v: float) -> str:
        if self.vertical == external.LEVEL:
            return f"level near {v:.3g} hPa"
        return f"depth {v:.3g} m" if self.vertical == "depth" else f"σ = {sigma_label(v)}"

    @property
    def nlev(self) -> int:
        return 0 if self.full_levels is None else int(self.full_levels.size)

    @property
    def quadrature(self) -> bool:
        """A lat-lon grid with a weight for each row, which horizontal means need."""
        return self.grid == "latlon" and bool(self.nlat) and bool(self.nlon)

    def state_bytes(self) -> int:
        off, _, _ = triangle(self.l_max)
        return int((self.times.size if self.basis is None else self.basis.count) * self.rows * (off[-1] + 1) * 8)


#: Device memory (bytes) left free beside the states: what a plot of synthesised states may hold (engine).
WORKING = 400 << 20


def retained(l_max: int, truncation) -> int:
    """The highest degree a run's states have: its retained truncation, or the degree of the arrays."""
    return l_max if truncation is None else min(l_max, int(truncation))


def label_of(root: Path) -> str:
    try:
        return str(root.relative_to(Path.cwd()))
    except ValueError:
        return str(root)


def _describe_capsule(path: Path) -> ArchiveInfo:
    """A ``.trop`` capsule from its own metadata (no array is read), or a compact file, of which the functions of time are."""
    with opened(path) as t:
        compact = is_compact(path)
        meta, arrays = t.metadata, t.arrays
        horizontal, vertical, c = meta["horizontal"], meta["vertical"] or {}, meta["constants"]
        L = int(horizontal["l_max"])
        a = arrays["atmosphere"]
        K = a["shape"][2]
        if tuple(a["shape"][3:]) != (L + 1, L + 1):
            raise ValueError(f"{path}: atmosphere {a['shape']} does not match l_max {L}")
        fields = {v["name"]: dict(row0=i * K, count=K, levels=meta["solver"] == "pe")
                  for i, v in enumerate(a["variables"])}
        rows = len(fields) * K
        if t.variable("surface", "ln_ps") is not None:
            fields["ln_ps"] = dict(row0=rows, count=1, levels=False)
            rows += 1
        faces = (np.asarray(vertical["interfaces"], dtype=np.float64)
                 if vertical.get("interfaces") else None)
        full = (np.asarray(vertical["full_levels"], dtype=np.float64)
                if vertical.get("full_levels") else None)
        grids, without = {}, {}
        if horizontal["grid"] == "latlon":
            lat, _, lon = gauss_nodes(horizontal["nlat"], horizontal["nlon"])
            if not (np.allclose(lat, horizontal["latitudes_deg"], rtol=0, atol=1e-9)
                    and np.allclose(lon, horizontal["longitudes_deg"], rtol=0, atol=1e-9)):
                raise ValueError(f"{path}: its latitudes and longitudes are not the Gauss-Legendre "
                                 f"rows and uniform longitudes this viewer draws")
            skin = t.variable("surface", "surface_temperature")
            if skin is not None and arrays["surface"]["shape"][0]:
                grids["surface_temperature"] = GridField(
                    "surface", ((skin[0], 1),), t.times("surface"), None, None, "σ")
            if arrays["substrate"]["shape"][0]:
                ground = meta.get("substrate") or {}
                centres, bounds = (np.asarray(ground.get(k) or (), dtype=np.float64) for k in ("centres", "interfaces"))
                if centres.size == arrays["substrate"]["shape"][2] and bounds.size == centres.size + 1:
                    grids["ground_temperature"] = GridField(
                        "substrate", ((0, 1),), t.times("substrate"), centres, bounds, "depth")
                else:
                    without["ground_temperature"] = "this run does not record the depths of its ground layers"
            if arrays["radiation"]["shape"][0]:
                names = [v["name"] for v in arrays["radiation"]["variables"]]
                axes = (t.times("radiation"), faces, None, "σ")
                for i, name in enumerate(names):
                    grids[name] = GridField("radiation", ((i, 1),), *axes)
                signs = dict(lw_down=1, lw_up=-1, sw_down=1, sw_up=-1)
                if set(signs) <= set(names):
                    grids["net_down"] = GridField(
                        "radiation", tuple((names.index(n), s) for n, s in signs.items()), *axes)
        return ArchiveInfo(
            root=path, label=label_of(path), solver=meta["solver"], fmt=meta["format"],
            l_max=retained(L, horizontal["retained_truncation"]), stored=L,
            rows=rows, fields=fields, times=t.times("atmosphere"), full_levels=full,
            interfaces=faces, radius=float(c["radius_m"]), gravity=c["gravity_m_s2"],
            gas_constant=c["gas_constant_j_kg_k"], mean_depth=c["mean_depth_m"],
            grid=horizontal["grid"], nlat=horizontal["nlat"], nlon=horizontal["nlon"],
            run_id=str(meta["run_id"] or path.stem), state={},
            manifest={"axes": {"support": {"l_max": L, "retained_truncation":
                                           horizontal["retained_truncation"]}}}, grids=grids, without=without,
            terrain=capsule_terrain(t, meta["solver"], meta["configuration"], horizontal),
            sky=sky_of(meta["configuration"]), basis=t.basis if compact else None,
            left_out=dict(meta["left_out"], parent=meta["parent"]) if compact else {})


def describe(root) -> ArchiveInfo:
    """One archive from its metadata: a ``.trop`` capsule, or the directory of a run that is
    not finished or predates capsules. Raises ValueError if it has no spectral frames."""
    root = Path(root).resolve()
    if is_external(root):
        return external.describe_external(root)
    if is_trop(root):
        return _describe_capsule(root)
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
    return ArchiveInfo(
        root=root, label=label_of(root), solver=m["source"]["solver"], fmt=str(m["source"].get("format")),
        l_max=retained(L, m["axes"]["support"].get("retained_truncation")), stored=L, rows=rows, fields=fields,
        times=np.asarray(m["time_axes"]["snapshots"]["values"], dtype=np.float64),
        full_levels=full, interfaces=faces, radius=float(radius),
        gravity=p.get("gravity"), gas_constant=p.get("r_dry", p.get("gas_constant")),
        mean_depth=p.get("mean_depth_m"), grid=g.get("grid"), nlat=g.get("nlat"),
        nlon=g.get("nlon"), run_id=str(m["source"].get("run_id") or root.name), state=st,
        manifest=m, terrain=manifest_terrain(root, m), sky=sky_of(configuration_of(root, g)))


def is_run(path) -> bool:
    return is_trop(path) or is_external(path) or any((Path(path) / name).is_file() for name in ("config.json", "manifest.json"))


def candidates(roots) -> list[Path]:
    """Capsules, and directories holding config.json or manifest.json, at or below ``roots``,
    the most recently written first; hidden directories are skipped, and so is the kept
    directory of a run whose capsule is beside it. Whether one holds spectral frames is not known yet."""
    found = {}
    for r in map(Path, roots):
        one = is_trop(r) or is_external(r)
        for p in [r] if one else [*r.rglob("*.trop"), *r.rglob("*.gcm")]:
            if (is_trop(p) or is_external(p)) and not any(d.startswith(".") for d in p.relative_to(r).parts):
                found[p.resolve()] = p.stat().st_mtime
        if one:
            continue
        files = ([r / "config.json", r / "manifest.json"] if is_run(r)
                 else [p for name in ("config.json", "manifest.json") for p in r.rglob(name)
                       if not any(d.startswith(".") for d in p.relative_to(r).parts)])
        for p in files:
            if p.is_file():
                d = p.parent.resolve()
                if d.with_name(d.name + ".trop") in found:
                    continue
                found[d] = max(found.get(d, 0.0), p.stat().st_mtime)
    return sorted(found, key=lambda d: (-found[d], str(d)))


class Search:
    """Describes candidate directories on threads: reading every manifest of a large
    ``runs/`` takes tens of seconds, and a window can list what is found meanwhile.

    ``poll`` appends the archives read since the last call to ``infos`` (entries never
    move) and returns whether anything changed. Directories that are not spectral
    archives are skipped, and identical copies are listed once.
    """

    def __init__(self, paths, workers=4):
        self.infos, self.total, self.checked = [], len(paths), 0
        self._seen = set()
        self._pool = cf.ThreadPoolExecutor(workers)
        self._pending = [self._pool.submit(self._read, p) for p in paths]

    @staticmethod
    def _read(path):
        try:
            return describe(path)
        except Exception:      # not an archive the Viewer reads as spectral frames
            return None

    @property
    def done(self) -> bool:
        return not self._pending

    def poll(self) -> bool:
        ready = [f for f in self._pending if f.done()]
        self._pending = [f for f in self._pending if f not in ready]
        for f in ready:
            a = f.result()
            if a is None or a.times.size == 0:
                continue
            key = (a.run_id, a.times.size, float(a.times[0]), float(a.times[-1]), a.rows, a.l_max, a.basis is None)
            if key not in self._seen:
                self._seen.add(key)
                self.infos.append(a)
        self.checked += len(ready)
        return bool(ready)

    def wait(self):
        """Every archive, once all candidates are read."""
        cf.wait(self._pending)
        self.poll()
        return self.infos

    def stop(self):
        self._pool.shutdown(wait=False, cancel_futures=True)


def discover(roots, contains: str | None = None) -> list[ArchiveInfo]:
    """Every spectral archive under ``roots``, largest first."""
    search = Search([c for c in candidates(roots) if not contains or contains in str(c)])
    out = sorted(search.wait(), key=lambda a: (-a.times.size, a.label))
    search.stop()
    return out


class GpuArchive:
    """All saved states of one archive on the device: ``A[state, row, k]`` complex64."""

    def __init__(self, info: ArchiveInfo, *, workers: int = 6, log=print):
        import cupy as cp
        self.info = info
        L = info.l_max
        self.L = L
        self.stored = L if info.stored is None else info.stored
        self.off, self.tri_l, self.tri_m = triangle(L)
        self.nk = int(self.off[-1] + 1)
        S, R = info.times.size if info.basis is None else info.basis.count, info.rows
        nbytes = S * R * self.nk * 8
        free, _ = cp.cuda.runtime.memGetInfo()
        if info.solver != external.SOLVER:
            log(f"loading {S} {'states' if info.basis is None else 'functions of time'} x {R} rows of {info.label} -> {nbytes / 2**20:.1f} MiB "
                f"complex64 ({free / 2**20:.0f} MiB free)")
        off = periods.left_out(info.times)
        if off.size and info.basis is None:
            log(f"frequencies use {S - off.size} of {S} saved states, {periods.step(info.times):.10g} s apart; left out, being off that interval or past a gap: "
                f"{periods.states_text(off)}")
        if free - nbytes < min(0.3 * free, WORKING):
            raise MemoryError(f"{info.label} needs {nbytes / 2**20:.0f} MiB of device memory, and room to draw")
        t0 = time.perf_counter()
        self.A = cp.empty((S, R, self.nk), dtype=cp.complex64)
        # the static row beside the states: surface elevation (m), zero where it is flat or unknown
        lm = info.terrain.coefficients(L)
        self.static = cp.asarray(lm[self.tri_l, self.tri_m].astype(np.complex64))
        if info.solver == external.SOLVER:     # values on the model's own grid, read when they are shown
            self.grids = external.ExternalGrids(info, log)
            self.load_seconds, self.bytes_read = time.perf_counter() - t0, 0
            return
        if info.basis is not None:
            with opened(info.root) as t:
                self.A.set(t.fields())
            self.grids = _Later(info, log)
            self.load_seconds, self.bytes_read = time.perf_counter() - t0, info.root.stat().st_size
            log(f"loaded in {self.load_seconds:.2f} s ({self.bytes_read / 2**20:.1f} MiB file)")
            return
        self.grids = {}                    # capsule array -> (time, plane, level, lat, lon) float32
        st = info.state
        N = self.stored
        shape = tuple(st.get("frame_shape", (R, N + 1, N + 1)))
        tl, tm = self.tri_l, self.tri_m
        capsule = opened(info.root) if is_trop(info.root) else None

        def pack(frame):
            frame = np.asarray(frame)
            if frame.shape != shape or frame.dtype.kind != "c":
                raise ValueError(f"frame shape {frame.shape} / dtype {frame.dtype}, expected {shape}")
            frame = frame.reshape(R, N + 1, N + 1)
            self._zero_above(frame)
            return frame[:, tl, tm].astype(np.complex64)

        chunk = 64
        pinned = [cp.cuda.alloc_pinned_memory(chunk * R * self.nk * 8) for _ in range(2)]
        stage = [np.frombuffer(p, np.complex64, chunk * R * self.nk).reshape(chunk, R, self.nk)
                 for p in pinned]
        stream = cp.cuda.Stream(non_blocking=True)
        events = [None, None]
        if capsule is not None:
            rows = capsule.states(tl, tm)
            read = lambda i: next(rows).astype(np.complex64)  # noqa: E731
            self.bytes_read = info.root.stat().st_size
            workers = 1                    # a compressed member is read in order
        elif "paths" in st:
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
        if capsule is not None:
            self._load_grids(capsule, log)
            capsule.close()
        self.load_seconds = time.perf_counter() - t0
        log(f"loaded in {self.load_seconds:.2f} s ({self.bytes_read / 2**20:.0f} MiB of files read)")

    def _zero_above(self, frame):
        """Refuse a frame with values above the degree that is loaded: they would be lost."""
        if frame[:, self.L + 1:].any():
            raise ValueError(f"{self.info.label}: a state has values above degree {self.L}, "
                             "the retained truncation its run recorded")

    def _load_grids(self, capsule, log):
        """The gridded arrays as float32 values (stored + offset). One that does not fit is
        left out: its quantities then say so, and the rest of the archive opens."""
        import cupy as cp
        for name in dict.fromkeys(g.array for g in self.info.grids.values()):
            spec = capsule.arrays[name]
            planes = [i for i, v in enumerate(spec["variables"]) if v["representation"] == "grid"]
            offset = np.array([spec["variables"][i]["offset"] for i in planes]).reshape(-1, 1, 1, 1)
            ny, nx = self.info.nlat, self.info.nlon
            S, levels = spec["shape"][0], spec["shape"][2]
            nbytes = S * len(planes) * levels * ny * nx * 4
            free, _ = cp.cuda.runtime.memGetInfo()
            if nbytes > 0.5 * free:
                log(f"{name}: {nbytes / 2**20:.0f} MiB do not fit beside the state "
                    f"({free / 2**20:.0f} MiB free); not loaded")
                self.grids[name] = None
                continue
            out = cp.empty((S, len(planes), levels, ny, nx), dtype=cp.float32)
            chunk = max(1, (16 << 20) // max(nbytes // max(S, 1), 1))
            batch, start = [], 0
            for frame in capsule.frames(name):
                batch.append((frame[planes][..., :ny, :nx].real + offset).astype(np.float32))
                if len(batch) == chunk or start + len(batch) == S:
                    out[start:start + len(batch)] = cp.asarray(np.stack(batch))
                    start, batch = start + len(batch), []
            self.grids[name] = (out, {i: k for k, i in enumerate(planes)})
            log(f"{name}: {S} samples, {nbytes / 2**20:.1f} MiB float32")
        cp.cuda.Device().synchronize()

    def states(self, row, first=0, end=None, functions=None) -> np.ndarray:
        """(state, coefficient) of one row of the saved states ``first`` to ``end``, in the computer's memory. Of a compact file also of states
        that were not saved, by their ``functions`` of time (state, function)."""
        if self.info.basis is None:
            return self.A[first:end, row].get()
        F = np.ascontiguousarray(self.A[:, row].get())
        table = self.info.basis.table[first:end] if functions is None else np.asarray(functions, dtype=np.float32)
        return (table @ F.view(np.float32)).view(np.complex64)

    @property
    def nbytes(self) -> int:
        return self.A.nbytes + sum(g[0].nbytes for g in self.grids.values() if g is not None)

    def free(self):
        self.A, self.grids = None, {}


class _Later:
    """The gridded arrays of a compact file on the device, each read when it is first shown: by name (values, place of each variable),
    the values (function or sample, variable, level, latitude, longitude)."""

    def __init__(self, info, log=print):
        self.info, self.log, self.held = info, log, {}
        self.timeless = {}                     # array -> its samples are on the functions of time

    def get(self, name):
        import cupy as cp
        if name not in self.held:
            with opened(self.info.root) as t:
                self.timeless[name], values = t.grid(name)
                places = {i: k for k, i in enumerate(t.metadata["members"][name]["variables"])}
            free = cp.cuda.runtime.memGetInfo()[0]
            if values.nbytes > 0.5 * free:
                self.log(f"{name}: {values.nbytes / 2**20:.0f} MiB do not fit ({free / 2**20:.0f} MiB free)")
                return None
            self.held[name] = cp.asarray(values), places
            cp.cuda.Device().synchronize()
            self.log(f"{name}: {values.nbytes / 2**20:.1f} MiB float32")
        return self.held[name]

    def values(self):
        return self.held.values()


@functools.lru_cache(maxsize=16)
def gauss_nodes(nlat: int, nlon: int):
    """The native Gaussian state grid the Viewer reduces on: latitudes north to
    south (deg), Gauss weights, longitudes 360 j / nlon (deg)."""
    from tropoi.spatial.grids.quadrature import gauss_latitude_nodes
    x, w = gauss_latitude_nodes(nlat)
    lat = np.degrees(np.arcsin(x))
    lon = 360.0 * np.arange(nlon, dtype=np.float64) / nlon
    return lat, w, lon


def grid_nodes(info):
    """(latitudes, row weights, longitudes) of an archive's grid: Gaussian, or the archive's own."""
    return info.nodes if info.nodes is not None else gauss_nodes(info.nlat, info.nlon)


def native_nodes(info):
    """(latitudes, longitudes) of the saved grid in plotting order: south to north and from
    -180 eastward, each with the stored index of every node."""
    lat, _, lon = grid_nodes(info)
    east = (lon + 180.0) % 360.0 - 180.0
    i, j = np.argsort(lat), np.argsort(east)
    return (lat[i], i), (east[j], j)


def nearest_node(info, c, degrees) -> tuple:
    """(stored index, its place in degrees, -180 to 180 for a longitude) of the saved node
    nearest to a latitude or longitude: the one a gridded quantity is read at."""
    lat, _, lon = grid_nodes(info)
    if c == "latitude":
        i = int(np.argmin(np.abs(lat - degrees)))
        return i, float(lat[i])
    i = int(np.argmin(np.abs((lon - degrees + 180.0) % 360.0 - 180.0)))
    return i, float((lon[i] + 180.0) % 360.0 - 180.0)


def sigma_label(s: float) -> str:
    return f"{s:.3g}" if s >= 1e-3 or s == 0 else f"{s:.2e}"


__all__ = ["ArchiveInfo", "GridField", "GpuArchive", "Search", "candidates", "describe", "discover", "is_run", "gauss_nodes", "grid_nodes",
           "label_of", "nearest_node",
           "native_nodes", "triangle",
           "sigma_label", "math"]
