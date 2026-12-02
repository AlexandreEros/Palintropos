"""Characterize the spectral summation: the reference's reduction order
against a sequential native sum, both against the exact sum.

The per-point fluxes of the native kernels are bitwise those of the reference
(gate.py), so the only difference between the bitwise and the fused modes is
how the spectral points are summed:

* reference: per chunk of 16 points, CuPy's ``sum(axis=-1)`` (CUB segmented
  reduction), then ``acc += chunk_sum`` in chunk order;
* fused (native): pt::blocked_pairwise_sum, the reference's order;
* sequential: one running sum over all points in point order (the first
  fused candidate, kept for comparison);
* exact: ``math.fsum`` of the same per-point doubles (correctly rounded).

Reports, per flux, the distribution of each order's error against the exact
sum (in units of the exact value's last place) and the resulting heating
differences in K/day.

    PYTHONPATH=src:tools/radiation_native python tools/radiation_native/summation.py CAPTURE [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np


def exact_sum(per_point_slabs):
    """fsum over points of (K+1, ncol, w) slabs, (K+1, ncol)."""
    a = np.concatenate(per_point_slabs, axis=-1)
    flat = a.reshape(-1, a.shape[-1])
    return np.array([math.fsum(r) for r in flat]).reshape(a.shape[:-1])


def ulp_error(x, exact):
    sp = np.spacing(np.abs(exact))
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.where(exact != 0, np.abs(x - exact) / sp, np.abs(x - exact))
    return e


def stats(e):
    e = e.ravel()
    return {"exact_fraction": float((e == 0).mean()), "mean_ulp": float(e.mean()),
            "p99_ulp": float(np.percentile(e, 99)), "max_ulp": float(e.max())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("--source", default=None)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    import cupy as cp
    import gate
    from native_radiation import NativeRadiation
    from tropoi.physics.radiation.scheme import heating_rate
    info, cfg, rad, column, boundary, toa, mu0 = gate.load(a.capture, a.source)
    K, ncol = column.nlay, column.ncol
    nat = NativeRadiation(rad, mode="per_point")
    ref = nat.fluxes(column, boundary, toa_flux=toa, mu0=mu0)          # reference sums
    fused = NativeRadiation(rad, mode="fused").fluxes(column, boundary, toa_flux=toa, mu0=mu0)
    out = {"capture": a.capture, "source": rad.source,
           "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "fluxes": {}}
    exact = {}
    for name, pp, n in (("lw_up", nat._per_point_lw[0], nat._lw["n"]),
                        ("lw_down", nat._per_point_lw[1], nat._lw["n"]),
                        ("sw_up", nat._per_point_sw[0], nat._sw["n"]),
                        ("sw_down", nat._per_point_sw[1], nat._sw["n"])):
        slabs = gate.chunks(pp, K, ncol, n, rad.chunk)
        ex = exact_sum(slabs)
        exact[name] = ex
        r = cp.asnumpy(getattr(ref, name))
        f = cp.asnumpy(getattr(fused, name))
        allp = np.concatenate(slabs, axis=-1)
        seq = np.zeros(allp.shape[:-1])
        for i in range(allp.shape[-1]):
            seq = seq + allp[..., i]
        out["fluxes"][name] = {"n_points": n, "reference_order": stats(ulp_error(r, ex)),
                               "native_fused_order": stats(ulp_error(f, ex)),
                               "fused_equals_reference": bool(np.array_equal(f.view(np.int64), r.view(np.int64))),
                               "sequential_order": stats(ulp_error(seq, ex))}
    p = cp.asnumpy(column.pressure_interfaces)
    net_ex = exact["lw_down"] - exact["lw_up"] + exact["sw_down"] - exact["sw_up"]
    h_ex = heating_rate(net_ex, p, column.gravity, column.cp)
    day = 86400.0
    h_ref, h_f = cp.asnumpy(ref.heating), cp.asnumpy(fused.heating)
    out["heating_K_per_day"] = {
        "max_abs": float(np.abs(h_ref).max() * day),
        "reference_minus_exactsum_max": float(np.abs(h_ref - h_ex).max() * day),
        "fused_minus_exactsum_max": float(np.abs(h_f - h_ex).max() * day),
        "fused_minus_reference_max": float(np.abs(h_f - h_ref).max() * day)}
    out["provenance"] = gate.provenance()
    print(json.dumps(out, indent=1))
    if a.json:
        open(a.json, "w").write(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
