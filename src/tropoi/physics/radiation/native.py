"""Execution of the radiative transfer by the native (C++) implementation.

The canonical implementation is the C++ in ``tropoi/physics/native``
(``pt/physics/radiation``: the two-stream layer formulas, adding, the
correlated-k and Planck lookups; ``drivers/radiation_column.h``: their
composition for one column and spectral point) on the numerics of
``tropoi/numerics/native`` (lookup, the canonical spectral sum). This module
maps the configured optics providers to that code and launches it:

* **GPU** (CuPy arrays): ``drivers/radiation_cuda.cu`` compiled by NVRTC
  through CuPy for the column's layer count. Per stream, one launch prepares
  the point-independent data, one solves every (column, spectral point) and
  adds each block of 16 points in warp shuffles, and one adds the blocks.
  The table-bounds count of both streams is read back once per call.
* **CPU** (NumPy arrays): the library ``tropoi.physics._radiation_native``
  built at installation from the same headers (``setup.py``), called through
  a plain C ABI; refused if stale (``tropoi.numerics.native.build``).

Supported providers: :class:`~tropoi.physics.radiation.kdist.
CorrelatedKLongwave` / ``CorrelatedKShortwave`` (scalar or profile mass
fractions; the tables are evaluated natively), :class:`~tropoi.physics.
radiation.gray.GrayLongwave` / ``GrayShortwave`` (their optical-depth
profiles stay the Python definitions and reach the transfer as arrays), and
stellar providers with ``analytic_fluxes`` (closed forms, evaluated by the
provider; owner decision E). Anything else, including a subclass that
overrides a method the native code replaces, is refused when the
:class:`~tropoi.physics.radiation.scheme.Radiation` is built: there is no
fallback.

Nothing here defines physics; see the headers. The table data are prepared
by the providers' own NumPy expressions.
"""
from __future__ import annotations

import ctypes

import numpy as np

from tropoi.numerics.native.build import NativeLibraryError
from tropoi.physics.native.library import LIBRARY

__all__ = ["NativeTransfer", "describe", "host_library"]

CLOSURE = {"eddington": 0, "quadrature": 1, "hemispheric": 2}
SOURCE = {"isothermal": 0, "linear": 1, "layer-linear": 2}
#: the spectral summation block (numerics/native/pt/numerics/summation.h)
PAIRWISE_BLOCK = 16
#: optics kinds of radiation_column.h
TABLES, ARRAYS = 0, 1
_BLOCK = 128            # CUDA threads per block


# -- providers -> native descriptions (once, at construction) ----------------------------------

def _overrides(prov, base, names) -> list:
    return [n for n in names if getattr(type(prov), n) is not getattr(base, n)]


def _describe(prov, stream: str):
    """The native description of a provider (host data only), or raise."""
    from tropoi.physics.radiation.gray import GrayLongwave, GrayShortwave
    from tropoi.physics.radiation.kdist import CorrelatedKLongwave, CorrelatedKShortwave
    if prov is None:
        return None
    if stream == "shortwave" and getattr(prov, "analytic_fluxes", None) is not None:
        return {"prov": prov, "kind": "analytic"}
    name = type(prov).__name__
    d = {"prov": prov}
    if stream == "longwave" and isinstance(prov, CorrelatedKLongwave):
        changed = _overrides(prov, CorrelatedKLongwave, ("optical_properties", "planck"))
    elif stream == "shortwave" and isinstance(prov, CorrelatedKShortwave):
        changed = _overrides(prov, CorrelatedKShortwave,
                             ("optical_properties", "stellar_fractions"))
    elif stream == "longwave" and isinstance(prov, GrayLongwave):
        # optical_properties is called (the gray profile is its definition)
        changed = _overrides(prov, GrayLongwave, ("planck",))
    elif stream == "shortwave" and isinstance(prov, GrayShortwave):
        changed = _overrides(prov, GrayShortwave, ("stellar_fractions",))
    else:
        raise NotImplementedError(
            f"the radiative transfer has no native form of the {stream} provider {name}; "
            "supported: CorrelatedKLongwave, CorrelatedKShortwave, GrayLongwave, "
            "GrayShortwave and stellar providers with analytic_fluxes")
    if changed:
        raise NotImplementedError(
            f"{name} overrides {', '.join(changed)}, which the native radiative transfer "
            "evaluates itself; give the change a native form")
    d["n"] = int(prov.n_points)
    if isinstance(prov, (CorrelatedKLongwave, CorrelatedKShortwave)):
        if len(prov.tables) > 4:
            raise NotImplementedError(f"{name} has {len(prov.tables)} k-tables; the native "
                                      "transfer combines at most 4")
        parts, meta, off = [], [len(prov.tables)], 0
        profiles = []
        for t in prov.tables:
            # the expressions of _CorrelatedK._table_dev
            lnk = np.log(np.maximum(
                t.k.reshape(t.pressure.size, t.temperature.size, -1)[:, :, prov._active],
                1e-300))
            offsets = []
            for a in (np.log(t.pressure), t.temperature, lnk):
                offsets.append(off)
                parts.append(np.ascontiguousarray(a, dtype=np.float64).ravel())
                off += parts[-1].size
            q = prov.mass_fractions[t.species]
            meta += [t.pressure.size, t.temperature.size, *offsets,
                     len(profiles) if callable(q) else -1]
            if callable(q):
                profiles.append(q)
        d.update(kind=TABLES, tables=np.concatenate(parts), meta=np.asarray(meta, np.int32),
                 q=np.asarray([0.0 if callable(prov.mass_fractions[t.species])
                               else float(prov.mass_fractions[t.species])
                               for t in prov.tables] + [0.0]),
                 profiles=profiles, gravity=float(prov.gravity))
        if stream == "longwave":
            d.update(planck_tabulated=1, planck_table=np.ascontiguousarray(prov._fraction),
                     t0=float(prov._t_grid[0]), x_max=prov._t_grid.size - 1.000001,
                     diffusivity=float(prov.diffusivity))
        else:
            d.update(weights=np.ascontiguousarray(prov.stellar_fractions(), dtype=np.float64),
                     closure=prov.closure, scale=prov.delta_scale,
                     diffuse=prov.diffuse_incidence)
        return d
    if isinstance(prov, GrayLongwave):
        d.update(kind=ARRAYS, planck_tabulated=0, diffusivity=float(prov.diffusivity),
                 t0=0.0, x_max=0.0)
    else:
        d.update(kind=ARRAYS, weights=np.ascontiguousarray(prov.stellar_fractions(),
                                                           dtype=np.float64),
                 closure=prov.closure, scale=prov.delta_scale, diffuse=prov.diffuse_incidence)
    if d.get("closure", "quadrature") not in CLOSURE:
        raise ValueError(f"unknown closure {d['closure']!r}")
    return d


def _scalars(d, sigma, emissivity=1.0, albedo=0.0):
    """pt sc: [d, 0.5 d, r3, 0.5 r3, planck t0, planck x_max, sigma,
    emissivity, 1 - emissivity, stellar albedo], each in the Python
    arithmetic of the reference."""
    r3 = 3.0 ** 0.5
    dd = d.get("diffusivity", 0.0)
    return np.array([dd, 0.5 * dd, r3, 0.5 * r3, d.get("t0", 0.0), d.get("x_max", 0.0),
                     sigma, emissivity, 1.0 - emissivity, albedo])


# -- the CPU library ----------------------------------------------------------------------------

_HOST = None


def host_library():
    """The verified CPU library (loaded once); NativeLibraryError otherwise."""
    global _HOST
    if _HOST is None:
        lib = LIBRARY.load((("pt_radiation_layer_capacity", ctypes.c_int),
                            ("pt_radiation_max_tables", ctypes.c_int),
                            ("pt_radiation_thermal", ctypes.c_longlong),
                            ("pt_radiation_stellar", ctypes.c_longlong)))
        lib.layer_capacity = lib.pt_radiation_layer_capacity()
        _HOST = lib
    return _HOST


# -- the GPU module -----------------------------------------------------------------------------

_MODULES: dict = {}
_DIGESTS: dict = {}


def _digest(device: bool) -> str:
    if device not in _DIGESTS:
        _DIGESTS[device] = LIBRARY.digest(device=device)
    return _DIGESTS[device]


def _module(cap: int):
    """The module for layer capacity ``cap`` (exact K). Plain extern "C"
    entries, so CuPy caches it on disk; the key is this source (with the
    digest of the driver's include closure) and the options."""
    import cupy as cp
    key = (cap, _digest(True))
    if key not in _MODULES:
        entries = "".join(
            f'extern "C" __global__ void pt_rad_{s}_{v}(PT_{s.upper()}_PARAMS{extra}) '
            f"{{ {s}_{v}<{cap}>(PT_{s.upper()}_ARGS{arg}); }}\n"
            for s in ("thermal", "stellar")
            for v, extra, arg in (("prepare", "", ""), ("per_point", "", ""),
                                  ("blocks", ", const int seg", ", seg")))
        code = f"// pt radiation sources {key[1]}\n" + LIBRARY.device.read_text() + "\n" + entries
        _MODULES[key] = cp.RawModule(code=code, options=LIBRARY.device_options())
    return _MODULES[key]


def _segment(n: int) -> int:
    """Lanes per block of points: a power of two >= min(n, 16)."""
    seg = 1
    while seg < min(n, PAIRWISE_BLOCK):
        seg *= 2
    return seg


class NativeTransfer:
    """The thermal and stellar streams of a :class:`~tropoi.physics.
    radiation.scheme.Radiation`, natively. Built once per Radiation; device
    copies of the tables are made on first use per backend."""

    def __init__(self, longwave, shortwave, source: str, sigma: float):
        self.lw = _describe(longwave, "longwave")
        self.sw = _describe(shortwave, "shortwave")
        self.source = source
        self.sigma = float(sigma)
        self._dev: dict = {}
        #: per-point fluxes of the last call (gate mode only)
        self.per_point: dict = {}

    # -- inputs -------------------------------------------------------------------------
    def _on(self, xp, d):
        """Device copies of a description's constant arrays."""
        key = (xp.__name__, id(d))
        if key not in self._dev:
            self._dev[key] = {k: xp.asarray(d[k]) for k in
                              ("tables", "meta", "q", "planck_table", "weights") if k in d}
        return self._dev[key]

    def _optics(self, xp, d, column):
        """(tau, ssa, asym, q_profiles) inputs of a stream: provider arrays for
        ARRAYS optics, mass-fraction profiles for TABLES optics."""
        K, ncol = column.nlay, column.ncol
        if d["kind"] == TABLES:
            prof = None
            if d["profiles"]:
                p_mid = column.layer_pressure
                prof = xp.ascontiguousarray(xp.stack(
                    [xp.broadcast_to(xp.asarray(q(p_mid), dtype=xp.float64), (K, ncol))
                     for q in d["profiles"]]))
            return None, None, None, prof
        tau, ssa, asym = d["prov"].optical_properties(column, slice(0, d["n"]))
        f = lambda a: None if a is None else xp.ascontiguousarray(      # noqa: E731
            xp.broadcast_to(xp.asarray(a, dtype=xp.float64), (K, ncol, d["n"])))
        return f(tau), f(ssa), f(asym), None

    # -- the streams ------------------------------------------------------------------------
    def fluxes(self, column, boundary, toa_flux, mu0, xp, *, per_point: bool = False):
        """(sw_up, sw_down, sw_direct, lw_up, lw_down), each (K + 1, ncol), in
        the composition of the former Python transfer: stellar first; the
        stellar flux absorbed at a closed bottom feeds the thermal stream.
        ``per_point`` (GPU, migration gates): also keep every point's fluxes
        in :attr:`per_point`."""
        if per_point and xp is np:
            raise ValueError("per-point fluxes are a GPU migration gate")
        run = _Cuda(self, xp, column, per_point) if xp is not np else _Host(self, column)
        zeros = xp.zeros_like(column.pressure_interfaces)
        sw, lw = self.sw, self.lw
        albedo = 0.0 if boundary.kind == "closed" else boundary.albedo
        if sw is None or toa_flux is None:
            sw_up, sw_down, sw_dir = zeros, zeros.copy(), zeros.copy()
        elif sw["kind"] == "analytic":
            sw_up, sw_down, sw_dir = sw["prov"].analytic_fluxes(column, toa_flux, mu0, albedo)
        else:
            if mu0 is None and not sw["diffuse"]:
                raise ValueError(f"{type(sw['prov']).__name__} has a direct beam: mu0 is needed")
            sw_up, sw_down, sw_dir = run.stellar(sw, toa_flux, mu0, albedo)
        absorbed_bottom = sw_down[-1] - sw_up[-1]
        if lw is None:
            lw_up, lw_down = zeros.copy(), zeros.copy()
        else:
            lw_up, lw_down = run.thermal(lw, boundary, absorbed_bottom)
        run.check_tables()
        return sw_up, sw_down, sw_dir, lw_up, lw_down

    def _check_tables(self, counts, column):
        """Refuse (bounds="error") or count (bounds="clamp") layer states
        outside the k-tables. The stellar stream is checked first, as the
        reference evaluated it first. A clamped state is counted once per
        block of 16 points, as the reference counted it once per chunk."""
        for d, n_out in ((self.sw, counts[0]), (self.lw, counts[1])):
            if d is None or d["kind"] != TABLES or not n_out:
                continue
            prov = d["prov"]
            if prov.bounds == "error":
                prov.refuse_outside(column)
            prov.clamped_layers += int(n_out) * (-(-d["n"] // PAIRWISE_BLOCK))


class _Cuda:
    """One call on the GPU."""

    def __init__(self, nt, xp, column, per_point):
        self.nt, self.cp, self.column, self.per_point = nt, xp, column, per_point
        cp = xp
        self.K, self.ncol = column.nlay, column.ncol
        self.p_int = cp.ascontiguousarray(column.pressure_interfaces, dtype=cp.float64)
        self.temp = cp.ascontiguousarray(column.temperature, dtype=cp.float64)
        self.counts = None
        self.dummy = cp.zeros(1)
        self.dummy_i = cp.zeros(1, dtype=cp.int32)
        self.module = _module(self.K)

    def _counts(self):
        if self.counts is None:
            self.counts = self.cp.zeros(2, dtype=self.cp.int32)
        return self.counts

    def _arguments(self, d, sc, which, tail):
        """args(outs): the kernel arguments (PT_RAD_COMMON, then the stream's
        own ``tail``) for output arrays ``outs`` (three, null if unused)."""
        cp, K, ncol = self.cp, self.K, self.ncol
        dev = self.nt._on(cp, d)
        tau, ssa, asym, prof = self.nt._optics(cp, d, self.column)
        null = np.uint64(0)
        head = (np.int32(K), np.int32(ncol), np.int32(d["n"]), self.p_int, self.temp,
                np.int32(d["kind"]), dev.get("meta", self.dummy_i), dev.get("tables", self.dummy),
                dev.get("q", self.dummy), self.dummy if prof is None else prof,
                np.float64(d.get("gravity", 0.0)), self.dummy if tau is None else tau,
                null if ssa is None else ssa, null if asym is None else asym, sc,
                *self._prep(d))
        counts = self._counts()[which:which + 1] if d["kind"] == TABLES else self.dummy_i
        return lambda outs: head + tuple(outs) + (counts,) + tail

    def _prep(self, d):
        cp, K, ncol = self.cp, self.K, self.ncol
        nt = max(int(d["meta"][0]) if d["kind"] == TABLES else 0, 1)
        return (cp.empty((nt, K, ncol), dtype=cp.int64), cp.empty((nt, 4, K, ncol)),
                cp.empty((nt, K, ncol)), cp.empty((2 * K + 2, ncol), dtype=cp.int64),
                cp.empty((2 * K + 2, ncol)), cp.empty((2 * K + 2, ncol)))

    def _run(self, name, d, args, n_out, prepare):
        """Launch a stream (prepare, transfer, block sum); ``args(outs)`` builds
        the argument tuple for output arrays ``outs``."""
        cp, K, ncol, n = self.cp, self.K, self.ncol, d["n"]
        null = np.uint64(0)
        m = self.module
        if prepare:
            locs = (2 * K + 2) * ncol if name == "thermal" else K * ncol
            m.get_function(f"pt_rad_{name}_prepare")(((locs + _BLOCK - 1) // _BLOCK,),
                                                     (_BLOCK,), args((null, null, null)))
        plane = (K + 1) * ncol
        if self.per_point:
            bufs = [cp.empty(plane * n) for _ in range(n_out)]
            m.get_function(f"pt_rad_{name}_per_point")(
                ((ncol * n + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
                args(tuple(bufs) + (null,) * (3 - n_out)))
            self.nt.per_point[name] = bufs
        seg = _segment(n)
        n_blocks = -(-n // PAIRWISE_BLOCK)
        blocks = cp.empty((n_out, n_blocks, K + 1, ncol))
        outs = tuple(blocks[i] for i in range(n_out)) + (null,) * (3 - n_out)
        threads = ncol * n_blocks * seg
        m.get_function(f"pt_rad_{name}_blocks")(((threads + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
                                                args(outs) + (np.int32(seg),))
        total = cp.empty((n_out, K + 1, ncol))
        m.get_function("pt_rad_sum_blocks")(((plane * n_out + 255) // 256,), (256,),
                                            (np.int64(plane), np.int32(n_blocks),
                                             np.int32(n_out), blocks, total))
        return [total[i] for i in range(n_out)]

    def stellar(self, d, toa_flux, mu0, albedo):
        cp = self.cp
        scalar_albedo = isinstance(albedo, (int, float))
        sc = cp.asarray(_scalars(d, self.nt.sigma, albedo=float(albedo) if scalar_albedo else 0.0))
        dev = self.nt._on(cp, d)
        null = np.uint64(0)
        tail = (cp.ascontiguousarray(toa_flux, dtype=cp.float64),
                null if mu0 is None else cp.ascontiguousarray(mu0, dtype=cp.float64),
                dev["weights"],
                null if scalar_albedo else cp.ascontiguousarray(
                    cp.broadcast_to(cp.asarray(albedo, dtype=cp.float64), (self.ncol,))),
                np.int32(CLOSURE[d["closure"]]), np.int32(bool(d["scale"])),
                np.int32(bool(d["diffuse"])))
        args = self._arguments(d, sc, 0, tail)
        return self._run("stellar", d, args, 3, prepare=d["kind"] == TABLES)

    def thermal(self, d, boundary, absorbed_bottom):
        cp, ncol = self.cp, self.ncol
        closed = boundary.kind == "closed"
        if closed:
            # the reference's normalization of the re-emitted bottom flux
            # (CuPy's reduction of all points), until stage R3
            share_total = d["prov"].planck(self.temp[-1], slice(0, d["n"])).sum(axis=-1)
            ts, emis = self.dummy, 1.0
        else:
            share_total = self.dummy
            ts = cp.ascontiguousarray(cp.broadcast_to(
                cp.asarray(boundary.temperature, dtype=cp.float64), (ncol,)))
            emis = float(boundary.emissivity)
        sc = cp.asarray(_scalars(d, self.nt.sigma, emissivity=emis))
        dev = self.nt._on(cp, d)
        tail = (np.int32(SOURCE[self.nt.source]), np.int32(d["planck_tabulated"]),
                dev.get("planck_table", self.dummy), np.int32(closed), ts,
                cp.ascontiguousarray(absorbed_bottom, dtype=cp.float64) if closed else self.dummy,
                cp.ascontiguousarray(share_total, dtype=cp.float64))
        args = self._arguments(d, sc, 1, tail)
        return self._run("thermal", d, args, 2, prepare=True)

    def check_tables(self):
        if self.counts is not None:
            self.nt._check_tables(self.counts.get(), self.column)


class _Host:
    """One call on the CPU."""

    def __init__(self, nt, column):
        self.nt, self.column = nt, column
        self.lib = host_library()
        self.K, self.ncol = column.nlay, column.ncol
        if self.K > self.lib.layer_capacity:
            raise ValueError(f"the CPU radiation library supports at most "
                             f"{self.lib.layer_capacity} layers; this column has {self.K} "
                             "(it is never truncated)")
        self.p_int = np.ascontiguousarray(column.pressure_interfaces, dtype=np.float64)
        self.temp = np.ascontiguousarray(column.temperature, dtype=np.float64)
        self.counts = [0, 0]
        self._keep = []

    def _p(self, a):
        if a is None:
            return None
        self._keep.append(a)
        return ctypes.c_void_p(a.ctypes.data)

    def _common(self, d, sc):
        tau, ssa, asym, prof = self.nt._optics(np, d, self.column)
        dev = self.nt._on(np, d)
        return (ctypes.c_int(self.K), ctypes.c_int(self.ncol), ctypes.c_int(d["n"]),
                self._p(self.p_int), self._p(self.temp), ctypes.c_int(d["kind"]),
                self._p(dev.get("meta")), self._p(dev.get("tables")), self._p(dev.get("q")),
                self._p(prof), ctypes.c_double(d.get("gravity", 0.0)), self._p(tau),
                self._p(ssa), self._p(asym), self._p(sc))

    def _status(self, status, which):
        if status < 0:
            raise NativeLibraryError(f"the CPU radiation library rejected the column ({status})")
        self.counts[which] = int(status)

    def stellar(self, d, toa_flux, mu0, albedo):
        scalar_albedo = isinstance(albedo, (int, float))
        sc = _scalars(d, self.nt.sigma, albedo=float(albedo) if scalar_albedo else 0.0)
        out = np.empty((3, self.K + 1, self.ncol))
        f = lambda a: np.ascontiguousarray(a, dtype=np.float64)        # noqa: E731
        status = self.lib.pt_radiation_stellar(
            *self._common(d, sc), self._p(f(toa_flux)), self._p(None if mu0 is None else f(mu0)),
            self._p(self.nt._on(np, d)["weights"]),
            self._p(None if scalar_albedo else f(np.broadcast_to(albedo, (self.ncol,)))),
            ctypes.c_int(CLOSURE[d["closure"]]), ctypes.c_int(bool(d["scale"])),
            ctypes.c_int(bool(d["diffuse"])), self._p(out))
        self._status(status, 0)
        return out[0], out[1], out[2]

    def thermal(self, d, boundary, absorbed_bottom):
        closed = boundary.kind == "closed"
        f = lambda a: np.ascontiguousarray(a, dtype=np.float64)        # noqa: E731
        if closed:
            # the reference's normalization of the re-emitted bottom flux, until stage R3
            share_total = f(d["prov"].planck(self.temp[-1], slice(0, d["n"])).sum(axis=-1))
            ts, emis = None, 1.0
        else:
            share_total = None
            ts = f(np.broadcast_to(np.asarray(boundary.temperature, dtype=np.float64),
                                   (self.ncol,)))
            emis = float(boundary.emissivity)
        sc = _scalars(d, self.nt.sigma, emissivity=emis)
        out = np.empty((2, self.K + 1, self.ncol))
        status = self.lib.pt_radiation_thermal(
            *self._common(d, sc), ctypes.c_int(SOURCE[self.nt.source]),
            ctypes.c_int(d["planck_tabulated"]), self._p(self.nt._on(np, d).get("planck_table")),
            ctypes.c_int(closed), self._p(ts),
            self._p(f(absorbed_bottom) if closed else None), self._p(share_total),
            self._p(out))
        self._status(status, 1)
        return out[0], out[1]

    def check_tables(self):
        self.nt._check_tables(self.counts, self.column)


def describe(backend: str) -> dict:
    """Provenance of the radiative-transfer implementation, without compiling."""
    out = {"implementation": "native C++ (tropoi pt headers): two-stream adding, "
                             "correlated-k and Planck lookups, blocked pairwise spectral sum; "
                             "FP64, no FMA contraction",
           "source_digest_host": _digest(False), "source_digest_device": _digest(True),
           "backend": backend}
    if backend == "cupy":
        try:
            import cupy as cp
            out["nvrtc_version"] = list(cp.cuda.nvrtc.getVersion())
        except Exception as exc:                                    # noqa: BLE001
            out["nvrtc_version"] = f"unavailable: {exc!r}"
    else:
        try:
            lib = host_library()
            out.update(host_library=lib.origin, host_build=lib.flags,
                       host_layer_capacity=lib.layer_capacity)
        except NativeLibraryError as exc:
            out["host_library"] = f"unavailable: {exc}"
    return out
