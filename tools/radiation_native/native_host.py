"""Prototype CPU glue: the native radiative transfer on NumPy arrays.

Builds ``native/drivers/radiation_host.cpp`` (the same headers as the CUDA
driver) into a shared library with the substrate's host flags and calls it
through ctypes. The compiler is $CXX, or ``python -m ziglang c++`` (the
development machine has no system compiler). Not production code: the
production build would be the install-time extension of decision U7.

    PYTHONPATH=src:tools/radiation_native python tools/radiation_native/native_host.py CAPTURE [--json OUT]

compares, on the CPU, the native host result with the NumPy reference
(``Radiation.fluxes`` on NumPy arrays) and, when CuPy is present, with the
native CUDA result.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import pathlib
import shlex
import subprocess
import sys

import numpy as np

from tropoi.physics.radiation import scheme as _scheme
from tropoi.physics.radiation.gray import GrayLongwave, GrayShortwave
from tropoi.physics.radiation.kdist import CorrelatedKLongwave, CorrelatedKShortwave

HERE = pathlib.Path(__file__).resolve().parent
NATIVE = HERE / "native"
TROPOI = HERE.parents[1] / "src" / "tropoi"
INCLUDES = (TROPOI / "numerics" / "native", NATIVE / "numerics", NATIVE / "physics",
            NATIVE / "drivers")
HOST_FLAGS = ("-O2", "-std=c++14", "-ffp-contract=off", "-fno-fast-math")
CLOSURE = {"eddington": 0, "quadrature": 1, "hemispheric": 2}
SOURCE = {"isothermal": 0, "linear": 1, "layer-linear": 2}
_LIB = None


def compiler():
    cxx = os.environ.get("CXX")
    return shlex.split(cxx) if cxx else [sys.executable, "-m", "ziglang", "c++"]


def library():
    global _LIB
    if _LIB is not None:
        return _LIB
    files = [TROPOI / "numerics" / "native" / "pt" / "portable.h"] + sorted(
        p for d in INCLUDES[1:] for p in d.rglob("*") if p.suffix in (".h", ".cpp"))
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode() + p.read_bytes())
    cxx = compiler()
    h.update(" ".join(cxx + list(HOST_FLAGS)).encode())
    out = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / f"libptrad-{h.hexdigest()[:16]}.so"
    if not out.exists():
        cmd = cxx + list(HOST_FLAGS) + ["-shared", "-fPIC"] + [f"-I{d}" for d in INCLUDES] + [
            str(NATIVE / "drivers" / "radiation_host.cpp"), "-o", str(out)]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(out))
    lib.pt_rad_thermal_host.restype = ctypes.c_longlong
    lib.pt_rad_stellar_host.restype = ctypes.c_longlong
    lib.path = str(out)
    lib.compiler = subprocess.run(cxx + ["--version"], capture_output=True,
                                  text=True).stdout.splitlines()[0]
    _LIB = lib
    return lib


def _p(a):
    return None if a is None else ctypes.c_void_p(a.ctypes.data)


def _c(a, dtype=np.float64):
    return np.ascontiguousarray(a, dtype=dtype)


class HostRadiation:
    """``Radiation.fluxes`` by the native CPU driver (NumPy arrays)."""

    def __init__(self, radiation):
        self.r = radiation
        self.lib = library()
        self._lw = self._prepare(radiation.longwave, "longwave")
        self._sw = self._prepare(radiation.shortwave, "shortwave")

    def _prepare(self, prov, stream):
        if prov is None:
            return None
        if stream == "shortwave" and getattr(prov, "analytic_fluxes", None) is not None:
            # closed forms of a few array operations: they stay the single
            # (Python) definition, called exactly as Radiation._stellar does
            return {"prov": prov, "kind": "analytic"}
        d = {"prov": prov, "n": int(prov.n_points)}
        if isinstance(prov, (CorrelatedKLongwave, CorrelatedKShortwave)):
            parts, meta, q, off = [], [len(prov.tables)], [], 0
            for t in prov.tables:
                lnk = np.log(np.maximum(
                    t.k.reshape(t.pressure.size, t.temperature.size, -1)[:, :, prov._active],
                    1e-300))
                offs = []
                for a in (np.log(t.pressure), t.temperature, lnk):
                    offs.append(off)
                    parts.append(_c(a).ravel())
                    off += parts[-1].size
                meta += [t.pressure.size, t.temperature.size, *offs]
                fr = prov.mass_fractions[t.species]
                if callable(fr):
                    raise NotImplementedError("prototype: mass-fraction profiles")
                q.append(float(fr))
            d.update(kind=0, tables=np.concatenate(parts), meta=_c(meta, np.int32),
                     q=_c(q + [0.0]), gravity=float(prov.gravity))
            if stream == "longwave":
                d.update(planck_tabulated=1, planck_table=_c(prov._fraction),
                         t0=float(prov._t_grid[0]), x_max=prov._t_grid.size - 1.000001,
                         diffusivity=float(prov.diffusivity))
            else:
                d.update(weights=_c(prov.stellar_fractions()), closure=prov.closure,
                         scale=prov.delta_scale, diffuse=prov.diffuse_incidence)
            return d
        if isinstance(prov, GrayLongwave):
            d.update(kind=1, planck_tabulated=0, diffusivity=float(prov.diffusivity), t0=0.0,
                     x_max=0.0)
            return d
        if isinstance(prov, GrayShortwave):
            d.update(kind=1, weights=_c(prov.stellar_fractions()), closure=prov.closure,
                     scale=prov.delta_scale, diffuse=prov.diffuse_incidence)
            return d
        if stream == "shortwave" and getattr(prov, "analytic_fluxes", None) is not None:
            # closed forms of a few array operations: they stay the single
            # (Python) definition, called exactly as Radiation._stellar does
            d.update(kind="analytic")
            return d
        raise NotImplementedError(f"prototype: no native form of {type(prov).__name__}")

    @staticmethod
    def _scalars(d, emissivity=1.0, albedo=0.0):
        r3 = 3.0 ** 0.5
        dd = d.get("diffusivity", 0.0)
        return np.array([dd, 0.5 * dd, r3, 0.5 * r3, d.get("t0", 0.0), d.get("x_max", 0.0),
                         _scheme.STEFAN_BOLTZMANN, emissivity, 1.0 - emissivity, albedo])

    def _optics(self, d, column):
        if d["kind"] == 0:
            return None, None, None
        tau, ssa, asym = d["prov"].optical_properties(column, slice(0, d["n"]))
        return _c(tau), None if ssa is None else _c(ssa), None if asym is None else _c(asym)

    def fluxes(self, column, boundary, *, toa_flux=None, mu0=None):
        lib, chunk = self.lib, self.r.chunk
        K, ncol = column.nlay, column.ncol
        p_int, temp = _c(column.pressure_interfaces), _c(column.temperature)
        zeros = np.zeros_like(p_int)
        i32, f64 = ctypes.c_int, ctypes.c_double
        sw = self._sw
        if sw is None or toa_flux is None:
            sw_up, sw_down, sw_dir = zeros, zeros.copy(), zeros.copy()
        elif sw["kind"] == "analytic":
            albedo = 0.0 if boundary.kind == "closed" else boundary.albedo
            sw_up, sw_down, sw_dir = sw["prov"].analytic_fluxes(column, toa_flux, mu0, albedo)
        else:
            albedo = 0.0 if boundary.kind == "closed" else boundary.albedo
            scalar = isinstance(albedo, (int, float))
            tau, ssa, asym = self._optics(sw, column)
            out = np.empty((3, K + 1, ncol))
            # every array passed by pointer is bound to a name for the call
            sc = self._scalars(sw, albedo=float(albedo) if scalar else 0.0)
            toa_a = _c(toa_flux)
            mu_a = None if mu0 is None else _c(mu0)
            alb_a = None if scalar else _c(albedo)
            n_out = lib.pt_rad_stellar_host(
                i32(K), i32(ncol), i32(sw["n"]), i32(chunk), _p(p_int), _p(temp), i32(sw["kind"]),
                _p(sw.get("meta")), _p(sw.get("tables")), _p(sw.get("q")),
                f64(sw.get("gravity", 0.0)), _p(tau), _p(ssa), _p(asym),
                _p(sc), _p(toa_a), _p(mu_a), _p(sw["weights"]),
                _p(alb_a), i32(CLOSURE[sw["closure"]]),
                i32(bool(sw["scale"])), i32(bool(sw["diffuse"])), _p(out))
            self._check(sw, n_out, column)
            sw_up, sw_down, sw_dir = out
        absorbed_bottom = sw_down[-1] - sw_up[-1]
        lw = self._lw
        if lw is None:
            lw_up, lw_down = zeros.copy(), zeros.copy()
        else:
            n = lw["n"]
            closed = boundary.kind == "closed"
            if closed:
                share = _c(lw["prov"].planck(temp[-1], slice(0, n)).sum(axis=-1))
                ts, emis = None, 1.0
            else:
                share = None
                ts = _c(np.broadcast_to(np.asarray(boundary.temperature, dtype=np.float64),
                                        (ncol,)))
                emis = float(boundary.emissivity)
            tau, ssa, asym = self._optics(lw, column)
            out = np.empty((2, K + 1, ncol))
            sc = self._scalars(lw, emissivity=emis)
            ab_a = _c(absorbed_bottom) if closed else None
            n_out = lib.pt_rad_thermal_host(
                i32(K), i32(ncol), i32(n), i32(chunk), _p(p_int), _p(temp), i32(lw["kind"]),
                _p(lw.get("meta")), _p(lw.get("tables")), _p(lw.get("q")),
                f64(lw.get("gravity", 0.0)), _p(tau), _p(ssa), _p(asym),
                _p(sc), i32(SOURCE[self.r.source]),
                i32(lw["planck_tabulated"]), _p(lw.get("planck_table")), i32(closed), _p(ts),
                _p(ab_a), _p(share), _p(out))
            self._check(lw, n_out, column)
            lw_up, lw_down = out
        net = lw_down - lw_up + sw_down - sw_up
        heating = _scheme.heating_rate(net, column.pressure_interfaces, column.gravity, column.cp)
        return _scheme.RadiativeFluxes(lw_up=lw_up, lw_down=lw_down, sw_up=sw_up,
                                       sw_down=sw_down, heating=heating, sw_down_direct=sw_dir)

    def _check(self, d, n_out, column):
        if n_out < 0:
            raise ValueError(f"the CPU radiation library supports at most "
                             f"{self.lib.pt_rad_host_capacity()} layers and chunks of <= 64")
        if n_out and d["kind"] == 0:
            prov = d["prov"]
            if prov.bounds == "error":
                ln_p = np.log(column.layer_pressure)
                t = column.temperature
                for table in prov.tables:
                    lg, tg = np.log(table.pressure), table.temperature
                    k = int(((ln_p < lg[0]) | (ln_p > lg[-1]) | (t < tg[0]) | (t > tg[-1])).sum())
                    if k:
                        raise ValueError(
                            f"{k} layer states lie outside the k-table of {table.species!r} "
                            f"(valid: p in [{table.pressure[0]:.3g}, {table.pressure[-1]:.3g}] "
                            f"Pa, T in [{table.temperature[0]:.4g}, {table.temperature[-1]:.4g}]"
                            f" K; asked: p in [{float(np.exp(ln_p.min())):.3g}, "
                            f"{float(np.exp(ln_p.max())):.3g}] Pa, T in [{float(t.min()):.4g}, "
                            f"{float(t.max()):.4g}] K). Extend the table or pass "
                            "bounds='clamp' to hold the edge value.")
            prov.clamped_layers += int(n_out) * len(range(0, d["n"], self.r.chunk))


def main(argv=None) -> int:
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("--source")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    import gate
    from tropoi.physics.radiation.scheme import Column, LowerBoundary
    from tropoi.run.radiative.config import RadiativeConfig
    from tropoi.run.radiative.model import build_radiation
    z = np.load(a.capture)
    info = json.loads(str(z["info"]))
    cfg = RadiativeConfig.from_dict(info["config"])
    if a.source:
        cfg = cfg.with_(thermal_source=a.source)
    rad = build_radiation(cfg)
    g = lambda k: z[k] if k in z.files else None                         # noqa: E731
    column = Column(g("pressure_interfaces"), g("temperature"), info["gravity"], info["cp"],
                    latitude=g("latitude"))
    boundary = (LowerBoundary("closed") if info["boundary"] == "closed" else
                LowerBoundary("surface", temperature=g("surface_temperature"),
                              emissivity=info["emissivity"], albedo=info["albedo"]))
    toa, mu0 = g("toa_flux"), g("mu0")
    t = time.perf_counter()
    ref = rad.fluxes(column, boundary, toa_flux=toa, mu0=mu0)
    t_ref = time.perf_counter() - t
    host = HostRadiation(rad)
    t = time.perf_counter()
    new = host.fluxes(column, boundary, toa_flux=toa, mu0=mu0)
    t_host = time.perf_counter() - t
    names = ("lw_up", "lw_down", "sw_up", "sw_down", "sw_down_direct", "heating")
    res = {"capture": a.capture, "source": rad.source, "compiler": host.lib.compiler,
           "flags": list(HOST_FLAGS), "numpy": np.__version__,
           "seconds": {"numpy_reference": t_ref, "native_host_single_thread": t_host},
           "host_vs_numpy": {k: gate.compare(getattr(ref, k), getattr(new, k), scale_axis=0)
                             for k in names}}
    try:
        import cupy as cp
        from native_radiation import NativeRadiation
        ccol = Column(cp.asarray(column.pressure_interfaces), cp.asarray(column.temperature),
                      column.gravity, column.cp, latitude=cp.asarray(column.latitude))
        cb = (LowerBoundary("closed") if info["boundary"] == "closed" else
              LowerBoundary("surface", temperature=cp.asarray(boundary.temperature),
                            emissivity=boundary.emissivity, albedo=boundary.albedo))
        dev = NativeRadiation(rad, mode="fused").fluxes(ccol, cb, toa_flux=cp.asarray(toa),
                                                        mu0=cp.asarray(mu0))
        res["device"] = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
        res["host_vs_cuda"] = {k: gate.compare(cp.asnumpy(getattr(dev, k)), getattr(new, k),
                                               scale_axis=0) for k in names}
    except ImportError:
        pass
    res["provenance"] = gate.provenance()
    print(json.dumps(res, indent=1))
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
