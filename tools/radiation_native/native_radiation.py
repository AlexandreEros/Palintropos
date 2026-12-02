"""Prototype glue of the native radiative transfer (CUDA through CuPy/NVRTC).

Not production code. It maps a configured :class:`~tropoi.physics.radiation.
scheme.Radiation` (its optics providers, source and chunk) to the C++ in
``tools/radiation_native/native`` and evaluates ``Radiation.fluxes`` with it:

* the stellar stream and the thermal stream are each ONE kernel launch, one
  thread per (column, spectral point), holding optics (correlated-k table
  interpolation or provider arrays), Planck sources, layer properties, the
  direct beam and the adding sweeps;
* ``mode="bitwise"``: the per-point fluxes are written in the reference's
  chunk layout and summed by the reference's own CuPy expressions (``up +=
  u.sum(axis=-1)`` per chunk), so the result can be compared bit for bit;
* ``mode="fused"``: the per-point fluxes are summed by one native kernel per
  output, sequentially in point order (a different summation order).

Nothing here defines physics; it only prepares the tables the Python
providers already prepare (same NumPy expressions) and launches.
"""
from __future__ import annotations

import hashlib
import math
import pathlib

import numpy as np

from tropoi.physics.radiation import scheme as _scheme
from tropoi.physics.radiation.gray import GrayLongwave, GrayShortwave
from tropoi.physics.radiation.kdist import CorrelatedKLongwave, CorrelatedKShortwave

HERE = pathlib.Path(__file__).resolve().parent
NATIVE = HERE / "native"
TROPOI = HERE.parents[1] / "src" / "tropoi"
INCLUDE_DIRS = (TROPOI / "numerics" / "native", NATIVE / "numerics", NATIVE / "physics",
                NATIVE / "drivers")
DEVICE_OPTIONS = ("--std=c++14",)
CLOSURE = {"eddington": 0, "quadrature": 1, "hemispheric": 2}
SOURCE = {"isothermal": 0, "linear": 1, "layer-linear": 2}


def source_files():
    files = [TROPOI / "numerics" / "native" / "pt" / "portable.h"]
    files += sorted(p for d in INCLUDE_DIRS[1:] for p in d.rglob("*") if p.suffix in (".h", ".cu"))
    return files


def digest() -> str:
    h = hashlib.sha256()
    for p in source_files():
        h.update(str(p.name).encode() + b"\0" + p.read_bytes() + b"\0")
    h.update("\0".join(DEVICE_OPTIONS).encode())
    return h.hexdigest()


_MODULES: dict = {}


def module(cap: int):
    """The compiled module for layer capacity ``cap`` (exact K), cached on
    disk by CuPy through a plain extern "C" source."""
    import cupy as cp
    key = (cap, digest())
    if key not in _MODULES:
        code = (f"// pt radiation sources {key[1]}\n"
                + (NATIVE / "drivers" / "radiation_cuda.cu").read_text()
                + f'\nextern "C" __global__ void pt_rad_thermal(PT_THERMAL_PARAMS) '
                  f'{{ thermal_kernel<{cap}>(PT_THERMAL_ARGS); }}\n'
                + f'extern "C" __global__ void pt_rad_stellar(PT_STELLAR_PARAMS) '
                  f'{{ stellar_kernel<{cap}>(PT_STELLAR_ARGS); }}\n')
        options = tuple(f"-I{d}" for d in INCLUDE_DIRS) + DEVICE_OPTIONS
        _MODULES[key] = cp.RawModule(code=code, options=options)
    return _MODULES[key]


class NativeRadiation:
    """``Radiation.fluxes`` evaluated by the native kernels. Supported
    providers: CorrelatedKLongwave/Shortwave with scalar mass fractions (fused
    optics), GrayLongwave and GrayShortwave (optics by the provider, transfer
    native). Anything else raises (a prototype, not a fallback)."""

    def __init__(self, radiation, *, mode: str = "bitwise", block: int = 128):
        import cupy as cp
        if mode not in ("bitwise", "fused"):
            raise ValueError(mode)
        self.r = radiation
        self.mode = mode
        self.block = int(block)
        self.cp = cp
        self._lw = self._prepare(radiation.longwave, "longwave")
        self._sw = self._prepare(radiation.shortwave, "shortwave")
        self.launches = 0

    # -- preparation (once) ---------------------------------------------------------
    def _prepare(self, prov, stream):
        cp = self.cp
        if prov is None:
            return None
        d = {"prov": prov, "n": int(prov.n_points)}
        if isinstance(prov, (CorrelatedKLongwave, CorrelatedKShortwave)):
            parts, meta, q = [], [len(prov.tables)], []
            off = 0
            for i, t in enumerate(prov.tables):
                # the same expressions as _CorrelatedK._table_dev
                lnk = np.log(np.maximum(
                    t.k.reshape(t.pressure.size, t.temperature.size, -1)[:, :, prov._active],
                    1e-300))
                arrs = [np.log(t.pressure), t.temperature, np.ascontiguousarray(lnk)]
                offs = []
                for a in arrs:
                    offs.append(off)
                    parts.append(np.ascontiguousarray(a, dtype=np.float64).ravel())
                    off += parts[-1].size
                meta += [t.pressure.size, t.temperature.size, *offs]
                fr = prov.mass_fractions[t.species]
                if callable(fr):
                    raise NotImplementedError("prototype: mass-fraction profiles")
                q.append(float(fr))
            d.update(kind=0, tables=cp.asarray(np.concatenate(parts)),
                     meta=cp.asarray(np.asarray(meta, dtype=np.int32)),
                     q=cp.asarray(np.asarray(q + [0.0], dtype=np.float64)),
                     gravity=float(prov.gravity), n_tables=len(prov.tables))
            if stream == "longwave":
                d.update(planck_tabulated=1, planck_table=cp.ascontiguousarray(cp.asarray(prov._fraction)),
                         t0=float(prov._t_grid[0]), x_max=prov._t_grid.size - 1.000001,
                         diffusivity=float(prov.diffusivity))
            else:
                d.update(weights=cp.asarray(np.asarray(prov.stellar_fractions(),
                                                       dtype=np.float64)),
                         closure=prov.closure, scale=prov.delta_scale,
                         diffuse=prov.diffuse_incidence)
            return d
        if isinstance(prov, GrayLongwave):
            d.update(kind=1, planck_tabulated=0, diffusivity=float(prov.diffusivity),
                     t0=0.0, x_max=0.0)
            return d
        if isinstance(prov, GrayShortwave):
            d.update(kind=1, weights=cp.asarray(np.asarray(prov.stellar_fractions(),
                                                           dtype=np.float64)),
                     closure=prov.closure, scale=prov.delta_scale,
                     diffuse=prov.diffuse_incidence)
            return d
        raise NotImplementedError(f"prototype: no native form of {type(prov).__name__}")

    # -- evaluation ----------------------------------------------------------------
    def _scalars(self, d, emissivity=1.0, albedo=0.0):
        r3 = 3.0 ** 0.5
        dd = d.get("diffusivity", 0.0)
        return self.cp.asarray(np.array([dd, 0.5 * dd, r3, 0.5 * r3, d.get("t0", 0.0),
                                         d.get("x_max", 0.0), _scheme.STEFAN_BOLTZMANN,
                                         emissivity, 1.0 - emissivity, albedo]))

    def _optics_arrays(self, d, column):
        """Provider optics for kind 1 (gray): (tau, ssa, asym) as the
        reference computes them, contiguous (K, ncol, n)."""
        cp = self.cp
        if d["kind"] == 0:
            return self._dummy, self._dummy, self._dummy, 0, 0
        tau, ssa, asym = d["prov"].optical_properties(column, slice(0, d["n"]))
        f = lambda a: None if a is None else cp.ascontiguousarray(a, dtype=cp.float64)  # noqa
        tau, ssa, asym = f(tau), f(ssa), f(asym)
        return (tau, self._dummy if ssa is None else ssa, self._dummy if asym is None else asym,
                int(ssa is not None), int(asym is not None))

    def _sum(self, per_point, K, ncol, n, chunk):
        """The per-chunk reference sum (bitwise mode) or the native sum."""
        cp = self.cp
        if self.mode == "fused":
            out = cp.empty((K + 1, ncol))
            m = module(K)
            fn = m.get_function("pt_rad_sum_points")
            total = (K + 1) * ncol
            fn(((total + 255) // 256,), (256,),
               (np.int32(K), np.int32(ncol), np.int32(n), np.int32(chunk), per_point, out))
            self.launches += 1
            return out
        acc = cp.zeros((K + 1, ncol))
        for start in range(0, n, chunk):
            width = min(chunk, n - start)
            slab = per_point[start * (K + 1) * ncol:(start + width) * (K + 1) * ncol]
            acc += slab.reshape(K + 1, ncol, width).sum(axis=-1)
        return acc

    def fluxes(self, column, boundary, *, toa_flux=None, mu0=None):
        cp = self.cp
        K, ncol = column.nlay, column.ncol
        self._dummy = getattr(self, "_dummy", None)
        if self._dummy is None:
            self._dummy = cp.zeros(1)
        m = module(K)
        chunk = self.r.chunk
        p_int = cp.ascontiguousarray(column.pressure_interfaces, dtype=cp.float64)
        temp = cp.ascontiguousarray(column.temperature, dtype=cp.float64)
        counts = cp.zeros(2, dtype=cp.int32)
        zeros = cp.zeros_like(p_int)

        # stellar ---------------------------------------------------------------
        sw = self._sw
        if sw is None or toa_flux is None:
            sw_up, sw_down, sw_dir = zeros, zeros.copy(), zeros.copy()
        else:
            if getattr(sw["prov"], "analytic_fluxes", None) is not None:
                raise NotImplementedError("analytic stellar providers stay in Python")
            n = sw["n"]
            albedo = 0.0 if boundary.kind == "closed" else boundary.albedo
            scalar_albedo = isinstance(albedo, (int, float))
            albedo_col = self._dummy if scalar_albedo else cp.ascontiguousarray(albedo)
            size = (K + 1) * ncol * n
            up, dn, dr = cp.empty(size), cp.empty(size), cp.empty(size)
            tau, ssa, asym, has_ssa, has_asym = self._optics_arrays(sw, column)
            fn = m.get_function("pt_rad_stellar")
            toa = cp.ascontiguousarray(toa_flux, dtype=cp.float64)
            mu = self._dummy if mu0 is None else cp.ascontiguousarray(mu0, dtype=cp.float64)
            threads = ncol * n
            fn(((threads + self.block - 1) // self.block,), (self.block,),
               (np.int32(K), np.int32(ncol), np.int32(n), np.int32(chunk), p_int, temp,
                np.int32(sw["kind"]), sw.get("meta", self._dummy_i()), sw.get("tables", self._dummy),
                sw.get("q", self._dummy), np.float64(sw.get("gravity", 0.0)), tau,
                ssa if has_ssa else _null(), asym if has_asym else _null(),
                self._scalars(sw, albedo=float(albedo) if scalar_albedo else 0.0),
                up, dn, dr, counts[0:1],
                toa, mu if mu0 is not None else _null(), sw["weights"],
                albedo_col if not scalar_albedo else _null(),
                np.int32(CLOSURE[sw["closure"]]), np.int32(bool(sw["scale"])),
                np.int32(bool(sw["diffuse"]))))
            self.launches += 1
            sw_up = self._sum(up, K, ncol, n, chunk)
            sw_down = self._sum(dn, K, ncol, n, chunk)
            sw_dir = self._sum(dr, K, ncol, n, chunk)
            self._per_point_sw = (up, dn, dr)
        absorbed_bottom = sw_down[-1] - sw_up[-1]

        # thermal ---------------------------------------------------------------
        lw = self._lw
        if lw is None:
            lw_up, lw_down = zeros.copy(), zeros.copy()
        else:
            n = lw["n"]
            closed = boundary.kind == "closed"
            if closed:
                share_total = lw["prov"].planck(temp[-1], slice(0, n)).sum(axis=-1)
                ts, emis = self._dummy, 1.0
            else:
                share_total = self._dummy
                ts = cp.ascontiguousarray(cp.broadcast_to(
                    cp.asarray(boundary.temperature, dtype=cp.float64), (ncol,)))
                emis = float(boundary.emissivity)
            size = (K + 1) * ncol * n
            up, dn = cp.empty(size), cp.empty(size)
            tau, ssa, asym, has_ssa, has_asym = self._optics_arrays(lw, column)
            fn = m.get_function("pt_rad_thermal")
            threads = ncol * n
            fn(((threads + self.block - 1) // self.block,), (self.block,),
               (np.int32(K), np.int32(ncol), np.int32(n), np.int32(chunk), p_int, temp,
                np.int32(lw["kind"]), lw.get("meta", self._dummy_i()), lw.get("tables", self._dummy),
                lw.get("q", self._dummy), np.float64(lw.get("gravity", 0.0)), tau,
                ssa if has_ssa else _null(), asym if has_asym else _null(),
                self._scalars(lw, emissivity=emis), up, dn, _null(), counts[1:2],
                np.int32(SOURCE[self.r.source]), np.int32(lw["planck_tabulated"]),
                lw.get("planck_table", self._dummy), np.int32(closed), ts,
                cp.ascontiguousarray(absorbed_bottom) if closed else self._dummy,
                share_total))
            self.launches += 1
            lw_up = self._sum(up, K, ncol, n, chunk)
            lw_down = self._sum(dn, K, ncol, n, chunk)
            self._per_point_lw = (up, dn)

        # table bounds: one read-back for both streams ------------------------------
        if (sw is not None and sw["kind"] == 0) or (lw is not None and lw["kind"] == 0):
            c = counts.get()
            for d, n_out in ((sw, int(c[0])), (lw, int(c[1]))):
                if d is None or d["kind"] != 0 or not n_out:
                    continue
                prov = d["prov"]
                if prov.bounds == "error":
                    raise ValueError(f"{n_out} layer states lie outside a k-table "
                                     f"({type(prov).__name__}); bounds='error'")
                prov.clamped_layers += n_out * len(range(0, d["n"], chunk))
        net = lw_down - lw_up + sw_down - sw_up
        heating = _scheme.heating_rate(net, column.pressure_interfaces, column.gravity,
                                       column.cp)
        return _scheme.RadiativeFluxes(lw_up=lw_up, lw_down=lw_down, sw_up=sw_up,
                                       sw_down=sw_down, heating=heating, sw_down_direct=sw_dir)

    def _dummy_i(self):
        if not hasattr(self, "_di"):
            self._di = self.cp.zeros(1, dtype=self.cp.int32)
        return self._di


def _null():
    """A null device pointer argument (CuPy passes it as 8 bytes)."""
    return np.uint64(0)
