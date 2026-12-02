"""Gate the native radiative transfer against the production CuPy path on
captured inputs (``capture_inputs.py``), on one device, in one process.

    PYTHONPATH=src:tools/radiation_native python tools/radiation_native/gate.py \
        CAPTURE.npz [--source linear|layer-linear|isothermal] [--mode per_point|fused] [--json OUT]

Bitwise means byte-identical (int64 views of the doubles). Compares (1)
every chunk's per-point fluxes, as the reference's two-stream
calls return them, with the native per-point fluxes, and (2) the complete
RadiativeFluxes. Reports bitwise-equal fractions and, where values differ,
the largest difference in units in the last place and relative to the
column's largest magnitude.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def provenance() -> dict:
    """Commit, dirty flag of the prototype and src, device and library versions."""
    import pathlib
    import subprocess
    root = pathlib.Path(__file__).resolve().parents[2]
    run = lambda *c: subprocess.run(c, cwd=root, capture_output=True, text=True).stdout.strip()  # noqa
    out = {"commit": run("git", "rev-parse", "HEAD"),
           "dirty": bool(run("git", "status", "--porcelain", "--", "src", "tools/radiation_native"))}
    try:
        import cupy as cp
        out.update(device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                   cupy=cp.__version__, nvrtc=list(cp.cuda.nvrtc.getVersion()))
    except Exception as exc:                                    # noqa: BLE001
        out["device"] = f"none ({type(exc).__name__})"
    out["numpy"] = np.__version__
    return out


def ulps(a, b):
    a = np.ascontiguousarray(a, dtype=np.float64).view(np.int64)
    b = np.ascontiguousarray(b, dtype=np.float64).view(np.int64)
    a = np.where(a < 0, np.int64(-0x8000000000000000) - a, a)
    b = np.where(b < 0, np.int64(-0x8000000000000000) - b, b)
    return np.abs(a - b)


def compare(ref, new, scale_axis=None):
    ref = np.ascontiguousarray(ref, dtype=np.float64)
    new = np.ascontiguousarray(new, dtype=np.float64)
    # bitwise means the same 64 bits: +0.0 and -0.0 differ, NaN payloads count
    eq = ref.view(np.int64) == new.view(np.int64)
    out = {"n": int(ref.size), "bitwise_fraction": float(eq.mean()),
           "bitwise": bool(eq.all())}
    if not eq.all():
        d = np.abs(ref - new)
        scale = np.max(np.abs(ref), axis=0, keepdims=True) if scale_axis == 0 else np.abs(ref)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(scale > 0, d / scale, d)
        out.update(max_abs=float(d.max()), max_rel_column_scale=float(np.nanmax(rel)),
                   max_ulps=int(ulps(ref, new).max()))
    return out


def load(path, source=None):
    import cupy as cp
    from tropoi.physics.radiation.scheme import Column, LowerBoundary
    from tropoi.run.radiative.config import RadiativeConfig
    from tropoi.run.radiative.model import build_radiation
    z = np.load(path)
    info = json.loads(str(z["info"]))
    cfg = RadiativeConfig.from_dict(info["config"])
    if source:
        cfg = cfg.with_(thermal_source=source)
    rad = build_radiation(cfg)
    g = lambda k: cp.asarray(z[k]) if k in z.files else None            # noqa: E731
    column = Column(g("pressure_interfaces"), g("temperature"), info["gravity"], info["cp"],
                    latitude=g("latitude"))
    if info["boundary"] == "closed":
        boundary = LowerBoundary("closed")
    else:
        boundary = LowerBoundary("surface", temperature=g("surface_temperature"),
                                 emissivity=info["emissivity"], albedo=info["albedo"])
    return info, cfg, rad, column, boundary, g("toa_flux"), g("mu0")


def reference(rad, column, boundary, toa, mu0):
    """The production fluxes, with each chunk's two-stream result recorded."""
    import cupy as cp
    from tropoi.physics.radiation import twostream
    rec = {"thermal": [], "stellar": []}
    orig_t, orig_s = twostream.thermal_fluxes, twostream.stellar_fluxes

    def thermal(*a, **k):
        out = orig_t(*a, **k)
        rec["thermal"].append(tuple(cp.asnumpy(x) for x in out))
        return out

    def stellar(*a, **k):
        out = orig_s(*a, **k)
        rec["stellar"].append(tuple(cp.asnumpy(x) for x in out))
        return out

    twostream.thermal_fluxes, twostream.stellar_fluxes = thermal, stellar
    try:
        f = rad.fluxes(column, boundary, toa_flux=toa, mu0=mu0)
    finally:
        twostream.thermal_fluxes, twostream.stellar_fluxes = orig_t, orig_s
    return f, rec


def chunks(per_point, K, ncol, n, chunk):
    import cupy as cp
    a = cp.asnumpy(per_point)
    out = []
    for start in range(0, n, chunk):
        w = min(chunk, n - start)
        out.append(a[start * (K + 1) * ncol:(start + w) * (K + 1) * ncol].reshape(K + 1, ncol, w))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("--source", default=None)
    ap.add_argument("--mode", default="per_point", choices=("per_point", "fused"))
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    import cupy as cp
    from native_radiation import NativeRadiation
    info, cfg, rad, column, boundary, toa, mu0 = load(a.capture, a.source)
    f_ref, rec = reference(rad, column, boundary, toa, mu0)
    nat = NativeRadiation(rad, mode=a.mode)
    f_new = nat.fluxes(column, boundary, toa_flux=toa, mu0=mu0)
    K, ncol = column.nlay, column.ncol
    res = {"capture": a.capture, "source": rad.source, "mode": a.mode,
           "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
           "cupy": cp.__version__, "per_point": {}, "fluxes": {}}
    if a.mode == "per_point" and nat._sw is not None and rec["stellar"]:
        n = nat._sw["n"]
        names = ("sw_up", "sw_down", "sw_direct")
        for name, pp, idx in zip(names, nat._per_point_sw, range(3)):
            got = chunks(pp, K, ncol, n, rad.chunk)
            res["per_point"][name] = compare(np.concatenate([r[idx].ravel() for r in rec["stellar"]]),
                                             np.concatenate([g.ravel() for g in got]))
    if a.mode == "per_point" and nat._lw is not None:
        n = nat._lw["n"]
        for name, pp, idx in zip(("lw_up", "lw_down"), nat._per_point_lw, range(2)):
            got = chunks(pp, K, ncol, n, rad.chunk)
            res["per_point"][name] = compare(np.concatenate([r[idx].ravel() for r in rec["thermal"]]),
                                             np.concatenate([g.ravel() for g in got]))
    for name in ("lw_up", "lw_down", "sw_up", "sw_down", "sw_down_direct", "heating"):
        res["fluxes"][name] = compare(cp.asnumpy(getattr(f_ref, name)),
                                      cp.asnumpy(getattr(f_new, name)), scale_axis=0)
    res["launches_native"] = nat.launches
    res["provenance"] = provenance()
    print(json.dumps(res, indent=1))
    if a.json:
        open(a.json, "w").write(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
