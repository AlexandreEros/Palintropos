"""Branch coverage of the native radiative transfer against the CuPy path.

The THAI states exercise one configuration (correlated-k, absorbing
quadrature stellar stream, a surface). These synthetic cases drive the
branches they do not reach, each compared bitwise (bitwise mode) in every
per-point flux and every output:

* gray thermal with scattering (ssa, asym from the provider) for the thermal
  closure with ssa > 0;
* gray stellar with scattering under every closure, with and without delta
  scaling, with diffuse incidence, and with per-column albedo;
* optically thin layers (tau (g1 + g2) < 1e-4, the mean-source switch);
* incidence cosines on the removable singularity k mu0 = 1;
* night columns (mu0 <= 0) and grazing incidence;
* the closed lower boundary (no surface) and a surface of emissivity < 1;
* correlated-k with states outside the tables under bounds="clamp" (the
  clamp count must match) and under bounds="error" (both must refuse).

    PYTHONPATH=src:tools/radiation_native python tools/radiation_native/coverage.py [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def _columns(cp, K=30, ncol=257, *, top=0.0, ps=1.0e5, seed=3):
    """Sigma-like columns with a varied temperature profile (some alternating)."""
    from tropoi.physics.radiation.scheme import Column
    rng = np.random.default_rng(seed)
    s = np.linspace(0.0, 1.0, K + 1) ** 2
    p = top + (ps * (0.6 + 0.4 * rng.random(ncol)) - top)[None, :] * s[:, None]
    p[0] = top
    t = 180.0 + 120.0 * s[1:, None] + 15.0 * rng.standard_normal((K, ncol))
    t[::2, :40] += 25.0                              # alternating profiles
    lat = np.linspace(-1.5, 1.5, ncol)
    return Column(cp.asarray(p), cp.asarray(t), 9.81, 1004.0, latitude=cp.asarray(lat))


def _mu(cp, ncol, r3):
    mu = np.linspace(-0.3, 1.0, ncol)
    mu[5:15] = 1.0 / r3                              # k mu0 = 1 for ssa = 0, quadrature
    mu[15:20] = 1e-6                                 # grazing
    return cp.asarray(mu)


class ScatteringGrayLongwave:
    """A gray thermal provider with scattering (no such provider ships; the
    native thermal path must still reproduce twostream's closure)."""

    def __new__(cls, profile, ssa, asym, diffusivity):
        from tropoi.physics.radiation.gray import GrayLongwave

        class _P(GrayLongwave):
            def optical_properties(self, column, points):
                tau = self.profile.layers(column)[..., None]
                return tau, ssa + 0.0 * tau, asym + 0.0 * tau
        return _P(profile, diffusivity=diffusivity)


def cases(cp):
    from tropoi.physics.radiation.gray import (GrayLongwave, GrayShortwave,
                                               OpticalDepthProfile, frierson_longwave)
    from tropoi.physics.radiation.scheme import LowerBoundary, Radiation
    r3 = 3.0 ** 0.5
    col = _columns(cp)
    ncol = col.ncol
    toa = cp.asarray(np.linspace(0.0, 1360.0, ncol))
    mu = _mu(cp, ncol, r3)
    surf = LowerBoundary("surface", temperature=cp.asarray(np.linspace(200, 320, ncol)),
                         emissivity=0.85, albedo=0.25)
    surf_col_albedo = LowerBoundary("surface", temperature=cp.asarray(np.linspace(200, 320, ncol)),
                                    emissivity=1.0, albedo=cp.asarray(np.linspace(0.0, 0.9, ncol)))
    closed = LowerBoundary("closed")
    prof = OpticalDepthProfile([(0.1, 1.0), (0.9, 4.0)], equator=6.0, pole=1.5)
    thin = OpticalDepthProfile([(1.0, 8.0)], equator=1e-3)        # tiny tau near the top
    out = []
    for source in ("linear", "layer-linear", "isothermal"):
        out.append((f"gray-frierson-{source}-surface-eps0.85",
                    Radiation(frierson_longwave(), None, source=source), col, surf, None, None))
    out.append(("gray-thin-linear-closed", Radiation(GrayLongwave(thin, diffusivity=1.66), None),
                col, closed, None, None))
    out.append(("gray-scattering-thermal",
                Radiation(ScatteringGrayLongwave(prof, 0.6, 0.4, 1.66), None, source="linear"),
                col, surf, None, None))
    for closure in ("eddington", "quadrature", "hemispheric"):
        for scale in (False, True):
            sw = GrayShortwave(prof, ssa=0.8, asym=0.6, closure=closure, delta_scale=scale)
            out.append((f"gray-sw-{closure}-delta{int(scale)}", Radiation(None, sw), col, surf,
                        toa, mu))
        sw = GrayShortwave(prof, ssa=0.8, asym=0.6, closure=closure, diffuse_incidence=True)
        out.append((f"gray-sw-{closure}-diffuse", Radiation(None, sw), col, surf, toa, None))
    sw0 = GrayShortwave(prof, ssa=0.0, asym=0.0, closure="quadrature")
    out.append(("gray-sw-absorbing-kmu1", Radiation(None, sw0), col, surf, toa, mu))
    out.append(("gray-sw-per-column-albedo", Radiation(None, GrayShortwave(prof, ssa=0.5, asym=0.3)),
                col, surf_col_albedo, toa, mu))
    from tropoi.physics.radiation.gray import (SemiInfiniteScatteringShortwave,
                                               VerticalPathShortwave)
    jup_lw = GrayLongwave(OpticalDepthProfile([(1.0, 2.0)], equator=80.0, reference=3.0e5))
    out.append(("mixed-jupiter-like-analytic-sw-closed",
                Radiation(jup_lw, SemiInfiniteScatteringShortwave(
                    OpticalDepthProfile([(1.0, 1.0)], equator=3.0), ssa=0.9, asym=0.1)),
                col, closed, toa, None))
    mars_lw = GrayLongwave(OpticalDepthProfile([(1.0, 1.0)], equator=0.2))
    out.append(("mixed-mars-like-vertical-path-sw-surface",
                Radiation(mars_lw, VerticalPathShortwave(
                    OpticalDepthProfile([(1.0, 4.0)], equator=0.2))), col, surf, toa, mu))
    out.append(("gray-both-closed", Radiation(frierson_longwave(), GrayShortwave(prof, ssa=0.3)),
                col, closed, toa, mu))
    return out


def kdist_cases(cp, capture):
    """THAI correlated-k on the captured state, with a closed bottom, and with
    temperatures pushed outside the tables (clamp and error)."""
    import gate
    info, cfg, rad, column, boundary, toa, mu0 = gate.load(capture)
    from tropoi.physics.radiation.scheme import Column, LowerBoundary
    out = [("kdist-closed-bottom", rad, column, LowerBoundary("closed"), toa, mu0)]
    t = column.temperature.copy()
    t[0, :50] = 5.0                                     # far below any table
    t[-1, 50:80] = 5000.0                               # far above
    hot = Column(column.pressure_interfaces, t, column.gravity, column.cp,
                 latitude=column.latitude)
    out.append(("kdist-outside-clamp", "clamp", hot, boundary, toa, mu0))
    out.append(("kdist-outside-error", "error", hot, boundary, toa, mu0))
    return out, cfg


def run_case(cp, name, rad, column, boundary, toa, mu0, mode="per_point"):
    import gate
    from native_radiation import NativeRadiation
    f_ref, rec = gate.reference(rad, column, boundary, toa, mu0)
    nat = NativeRadiation(rad, mode=mode)
    f_new = nat.fluxes(column, boundary, toa_flux=toa, mu0=mu0)
    res = {"per_point": {}, "fluxes": {}}
    K, ncol = column.nlay, column.ncol
    if mode == "per_point" and rad.shortwave is not None and rec["stellar"]:
        for idx, nm in enumerate(("sw_up", "sw_down", "sw_direct")):
            got = gate.chunks(nat._per_point_sw[idx], K, ncol, nat._sw["n"], rad.chunk)
            res["per_point"][nm] = gate.compare(
                np.concatenate([r[idx].ravel() for r in rec["stellar"]]),
                np.concatenate([g.ravel() for g in got]))
    if mode == "per_point" and rad.longwave is not None:
        for idx, nm in enumerate(("lw_up", "lw_down")):
            got = gate.chunks(nat._per_point_lw[idx], K, ncol, nat._lw["n"], rad.chunk)
            res["per_point"][nm] = gate.compare(
                np.concatenate([r[idx].ravel() for r in rec["thermal"]]),
                np.concatenate([g.ravel() for g in got]))
    for nm in ("lw_up", "lw_down", "sw_up", "sw_down", "sw_down_direct", "heating"):
        res["fluxes"][nm] = gate.compare(cp.asnumpy(getattr(f_ref, nm)),
                                         cp.asnumpy(getattr(f_new, nm)))
    res["bitwise"] = all(v["bitwise"] for s in ("per_point", "fluxes") for v in res[s].values())
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", default="/home/user/.cache/rad-captures/thai-ben2-uniform-d760.npz")
    ap.add_argument("--json")
    ap.add_argument("--mode", default="per_point", choices=("per_point", "fused"))
    a = ap.parse_args(argv)
    import cupy as cp
    import gate
    from native_radiation import NativeRadiation
    from tropoi.run.radiative.model import build_radiation
    results = {}
    for name, rad, column, boundary, toa, mu0 in cases(cp):
        results[name] = run_case(cp, name, rad, column, boundary, toa, mu0, a.mode)
    kcases, cfg = kdist_cases(cp, a.capture)
    for name, rad, column, boundary, toa, mu0 in kcases:
        if isinstance(rad, str):
            bounds = rad
            lw = dict(cfg.longwave, bounds=bounds)
            sw = dict(cfg.shortwave, bounds=bounds)
            mk = lambda: build_radiation(cfg.with_(longwave=lw, shortwave=sw))   # noqa: E731
            ref, nat = mk(), mk()
            r = {}
            for label, runner in (("reference", lambda: ref.fluxes(column, boundary,
                                                                   toa_flux=toa, mu0=mu0)),
                                  ("native", lambda: NativeRadiation(nat, mode=a.mode).fluxes(
                                      column, boundary, toa_flux=toa, mu0=mu0))):
                try:
                    r[label] = runner()
                except ValueError as exc:
                    r[label] = exc
            if bounds == "error":
                ok = isinstance(r["reference"], ValueError) and isinstance(r["native"], ValueError)
                results[name] = {"bitwise": ok, "both_refused": ok,
                                 "reference": str(r["reference"])[:120],
                                 "native": str(r["native"])[:120]}
            else:
                same = {nm: gate.compare(cp.asnumpy(getattr(r["reference"], nm)),
                                         cp.asnumpy(getattr(r["native"], nm)))
                        for nm in ("lw_up", "lw_down", "sw_up", "sw_down", "heating")}
                counts = {"reference": [ref.longwave.clamped_layers, ref.shortwave.clamped_layers],
                          "native": [nat.longwave.clamped_layers, nat.shortwave.clamped_layers]}
                ok = all(v["bitwise"] for v in same.values()) and \
                    counts["reference"] == counts["native"]
                results[name] = {"bitwise": ok, "fluxes": same, "clamped_layers": counts}
            continue
        results[name] = run_case(cp, name, rad, column, boundary, toa, mu0, a.mode)
    summary = {k: v["bitwise"] for k, v in results.items()}
    print(json.dumps(summary, indent=1))
    for k, v in results.items():
        if not v["bitwise"]:
            print(k, json.dumps(v, indent=1)[:2000])
    if a.json:
        doc = {"provenance": gate.provenance(), "mode": a.mode, "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
               "cupy": cp.__version__, "summary": summary, "cases": results}
        open(a.json, "w").write(json.dumps(doc, indent=1, default=str))
    return 0 if all(summary.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
