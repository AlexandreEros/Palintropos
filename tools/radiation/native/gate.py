"""Gate the native radiative transfer against its Python reference
(``tropoi.physics.radiation._reference``) on captured inputs
(``capture_inputs.py``), on one device, in one process.

    PYTHONPATH=src:tools/radiation/native python tools/radiation/native/gate.py \
        CAPTURE.npz [--source linear|layer-linear|isothermal] [--json OUT]

On the GPU (CuPy arrays), bitwise means byte-identical (int64 views of the
doubles), compared:
1. per spectral point: every chunk's fluxes as the reference's two-stream
   calls return them, against the native per-point fluxes (gate mode);
2. in every output of ``Radiation.fluxes`` (the production path).
Where values differ, the largest difference is reported in units in the last
place and relative to the column's largest magnitude.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

OUTPUTS = ("lw_up", "lw_down", "sw_up", "sw_down", "sw_down_direct", "heating")


def provenance() -> dict:
    """Commit, dirty flag, device and library versions, native digests."""
    import pathlib
    import subprocess
    root = pathlib.Path(__file__).resolve().parents[3]
    run = lambda *c: subprocess.run(c, cwd=root, capture_output=True, text=True).stdout.strip()  # noqa
    out = {"commit": run("git", "rev-parse", "HEAD"),
           "dirty": bool(run("git", "status", "--porcelain", "--", "src", "tools/radiation/native"))}
    try:
        import cupy as cp
        out.update(device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                   cupy=cp.__version__, nvrtc=list(cp.cuda.nvrtc.getVersion()))
    except Exception as exc:                                    # noqa: BLE001
        out["device"] = f"none ({type(exc).__name__})"
    from tropoi.physics.radiation import native
    out["radiation_native"] = native.describe("cupy" if "none" not in out["device"] else "numpy")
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
    out = {"n": int(ref.size), "bitwise_fraction": float(eq.mean()), "bitwise": bool(eq.all())}
    if not eq.all():
        d = np.abs(ref - new)
        scale = np.max(np.abs(ref), axis=0, keepdims=True) if scale_axis == 0 else np.abs(ref)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(scale > 0, d / scale, d)
        out.update(max_abs=float(np.nanmax(d)), max_rel_column_scale=float(np.nanmax(rel)),
                   max_ulps=int(ulps(ref, new).max()))
    return out


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def load(path, source=None, xp=None, columns=None):
    """(info, cfg, radiation, column, boundary, toa_flux, mu0) of a capture,
    on CuPy (default) or NumPy arrays; ``columns``: every k-th column only
    (k = ncol // columns), for a small GPU's launch watchdog."""
    if xp is None:
        import cupy as xp
    from tropoi.physics.radiation.scheme import Column, LowerBoundary
    from tropoi.run.radiative.config import RadiativeConfig
    from tropoi.run.radiative.model import build_radiation
    z = np.load(path)
    info = json.loads(str(z["info"]))
    cfg = RadiativeConfig.from_dict(info["config"])
    if source:
        cfg = cfg.with_(thermal_source=source)
    rad = build_radiation(cfg)
    ncol = z["temperature"].shape[1]
    step = max(ncol // columns, 1) if columns else 1

    def g(k):
        if k not in z.files:
            return None
        a = z[k]
        return xp.asarray(a[..., ::step] if a.ndim and a.shape[-1] == ncol else a)
    column = Column(g("pressure_interfaces"), g("temperature"), info["gravity"], info["cp"],
                    latitude=g("latitude"))
    if info["boundary"] == "closed":
        boundary = LowerBoundary("closed")
    else:
        boundary = LowerBoundary("surface", temperature=g("surface_temperature"),
                                 emissivity=info["emissivity"], albedo=info["albedo"])
    return info, cfg, rad, column, boundary, g("toa_flux"), g("mu0")


def blocks(per_point, K, ncol, n):
    """The native per-point layout as the reference's chunks (K + 1, ncol, w)."""
    from tropoi.physics.radiation._reference import CHUNK
    a = _host(per_point)
    return [a[s * (K + 1) * ncol:(s + min(CHUNK, n - s)) * (K + 1) * ncol]
            .reshape(K + 1, ncol, min(CHUNK, n - s)) for s in range(0, n, CHUNK)]


def gate(rad, column, boundary, toa, mu0) -> dict:
    """Per-point and output comparison of native and reference (GPU)."""
    import cupy as cp
    from tropoi.physics.radiation._reference import reference_fluxes
    class ToHost(list):           # each chunk's fluxes leave the device as recorded
        def append(self, item):
            super().append((item[0], tuple(_host(a) for a in item[1])))

    record = ToHost()
    f_ref = reference_fluxes(rad, column, boundary, toa_flux=toa, mu0=mu0, record=record)
    nt = rad._native
    nt.fluxes(column, boundary, toa, mu0, cp, per_point=True)
    f_new = rad.fluxes(column, boundary, toa_flux=toa, mu0=mu0)
    K, ncol = column.nlay, column.ncol
    res = {"per_point": {}, "fluxes": {}}
    for stream, names, d in (("stellar", ("sw_up", "sw_down", "sw_direct"), nt.sw),
                             ("thermal", ("lw_up", "lw_down"), nt.lw)):
        rec = [r for s, r in record if s == stream]
        if not rec or stream not in nt.per_point:
            continue
        for idx, name in enumerate(names):
            got = blocks(nt.per_point[stream][idx], K, ncol, d["n"])
            res["per_point"][name] = compare(np.concatenate([r[idx].ravel() for r in rec]),
                                             np.concatenate([g.ravel() for g in got]))
    for name in OUTPUTS:
        res["fluxes"][name] = compare(_host(getattr(f_ref, name)), _host(getattr(f_new, name)),
                                      scale_axis=0)
    res["bitwise"] = all(v["bitwise"] for s in ("per_point", "fluxes") for v in res[s].values())
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("--source", default=None)
    ap.add_argument("--columns", type=int, default=None,
                    help="every k-th column only (local GPUs with a launch watchdog)")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    info, cfg, rad, column, boundary, toa, mu0 = load(a.capture, a.source, columns=a.columns)
    res = {"capture": a.capture, "source": rad.source, "columns": column.ncol, **gate(rad, column, boundary, toa, mu0),
           "provenance": provenance()}
    print(json.dumps({k: res[k] for k in ("capture", "source", "bitwise")}))
    if a.json:
        open(a.json, "w").write(json.dumps(res, indent=1))
    return 0 if res["bitwise"] else 1


if __name__ == "__main__":
    sys.exit(main())
