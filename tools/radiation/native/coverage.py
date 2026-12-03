"""Branch coverage of the native radiative transfer against its Python
reference (tropoi.physics.radiation._reference).

The THAI states exercise one configuration (correlated-k, absorbing
quadrature stellar stream, a surface). These synthetic cases drive the
branches they do not reach:

* gray thermal with scattering (ssa, asym from the provider) for the thermal
  closure with ssa > 0;
* gray stellar with scattering under every closure, with and without delta
  scaling, with diffuse incidence, and with per-column albedo;
* optically thin layers (tau (g1 + g2) < 1e-4, the mean-source switch);
* incidence cosines on the removable singularity k mu0 = 1;
* night columns (mu0 <= 0) and grazing incidence;
* the closed lower boundary (no surface) and a surface of emissivity < 1;
* analytic stellar providers (Python) with the native thermal stream
  (the Jupiter-like and Mars-like presets);
* correlated-k on a captured THAI state: a closed bottom; a mass-fraction
  profile; states outside the tables under bounds="clamp" (the clamp count
  must match) and under bounds="error" (both must refuse, with the same
  message).

GPU (default): bitwise in every per-point flux and every output.
CPU (--backend numpy): the native host build against the NumPy reference,
characterized (owner decision A: the CPU follows the canonical summation, so
it is not expected to reproduce NumPy's reduction bit for bit), and against
the native CUDA result when a GPU is present.

    PYTHONPATH=src:tools/radiation/native python tools/radiation/native/coverage.py \
        [--backend cupy|numpy] [--capture THAI.npz] [--columns N] [--json OUT]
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


def profile_case(xp, capture, columns):
    """THAI correlated-k with the H2O mass fraction given as a profile of
    pressure (scalar fractions for the other absorbers)."""
    import gate
    from tropoi.physics.radiation.kdist import CorrelatedKLongwave, CorrelatedKShortwave
    from tropoi.physics.radiation.scheme import Radiation
    info, cfg, rad, column, boundary, toa, mu0 = gate.load(capture, xp=xp, columns=columns)
    lw, sw = rad.longwave, rad.shortwave
    species = lw.tables[0].species

    def profile(p, q0=lw.mass_fractions[species]):
        return q0 * (0.25 + 0.75 * (p / 1.0e5) ** 1.5)

    fr = dict(lw.mass_fractions, **{species: profile})
    new_lw = CorrelatedKLongwave(lw.tables, fr, gravity=lw.gravity, bounds=lw.bounds,
                                 diffusivity=lw.diffusivity)
    new_sw = CorrelatedKShortwave(sw.tables, dict(sw.mass_fractions, **{species: profile}),
                                  gravity=sw.gravity, bounds=sw.bounds,
                                  stellar_temperature=sw.stellar_temperature)
    new_sw._fractions = sw._fractions      # the configured stellar spectrum
    return ("kdist-mass-fraction-profile", Radiation(new_lw, new_sw, source=rad.source),
            column, boundary, toa, mu0)


def kdist_cases(xp, capture, columns):
    """THAI correlated-k on the captured state, with a closed bottom, a
    mass-fraction profile, and temperatures pushed outside the tables."""
    import gate
    info, cfg, rad, column, boundary, toa, mu0 = gate.load(capture, xp=xp, columns=columns)
    from tropoi.physics.radiation.scheme import Column, LowerBoundary
    out = [("kdist-closed-bottom", rad, column, LowerBoundary("closed"), toa, mu0),
           profile_case(xp, capture, columns)]
    t = column.temperature.copy()
    t[0, : column.ncol // 5] = 5.0                       # far below any table
    t[-1, column.ncol // 5: column.ncol // 3] = 5000.0   # far above
    hot = Column(column.pressure_interfaces, t, column.gravity, column.cp,
                 latitude=column.latitude)
    out.append(("kdist-outside-clamp", "clamp", hot, boundary, toa, mu0))
    out.append(("kdist-outside-error", "error", hot, boundary, toa, mu0))
    return out, cfg


def bounds_case(xp, cfg, bounds, column, boundary, toa, mu0, compare):
    """Reference and native under bounds; both refuse with the same message,
    or both clamp with the same count and (GPU) bitwise outputs."""
    from tropoi.physics.radiation._reference import reference_fluxes
    from tropoi.run.radiative.model import build_radiation
    lw = dict(cfg.longwave, bounds=bounds)
    sw = dict(cfg.shortwave, bounds=bounds)
    ref, nat = (build_radiation(cfg.with_(longwave=lw, shortwave=sw)) for _ in range(2))
    r = {}
    for label, fn in (("reference", lambda: reference_fluxes(ref, column, boundary,
                                                               toa_flux=toa, mu0=mu0)),
                      ("native", lambda: nat.fluxes(column, boundary, toa_flux=toa, mu0=mu0))):
        try:
            r[label] = fn()
        except ValueError as exc:
            r[label] = exc
    if bounds == "error":
        ok = (isinstance(r["reference"], ValueError) and isinstance(r["native"], ValueError)
              and str(r["reference"]) == str(r["native"]))
        return {"ok": ok, "both_refused_identically": ok, "message": str(r["native"])[:160]}
    counts = {"reference": [ref.longwave.clamped_layers, ref.shortwave.clamped_layers],
              "native": [nat.longwave.clamped_layers, nat.shortwave.clamped_layers]}
    same = {nm: compare(getattr(r["reference"], nm), getattr(r["native"], nm))
            for nm in ("lw_up", "lw_down", "sw_up", "sw_down", "heating")}
    return {"ok": counts["reference"] == counts["native"], "clamped_layers": counts,
            "fluxes": same}


def characterize(a, b):
    """Largest differences of b from a: ulps, and relative to each column's
    largest magnitude."""
    import gate
    a, b = gate._host(a), gate._host(b)
    out = gate.compare(a, b, scale_axis=0)
    return {k: out[k] for k in ("bitwise", "bitwise_fraction", "max_ulps",
                                "max_rel_column_scale") if k in out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="cupy", choices=("cupy", "numpy"))
    ap.add_argument("--capture",
                    default="/home/user/.cache/rad-captures/thai-ben2-uniform-d760.npz")
    ap.add_argument("--columns", type=int, default=None)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    import gate
    from tropoi.physics.radiation._reference import reference_fluxes
    on_gpu = a.backend == "cupy"
    xp = __import__(a.backend)
    try:
        import cupy as cp
        has_gpu = cp.cuda.runtime.getDeviceCount() > 0
    except Exception:                                           # noqa: BLE001
        cp, has_gpu = None, False
    results = {}
    synthetic = cases(xp)
    kcases, cfg = kdist_cases(xp, a.capture, a.columns)
    for name, rad, column, boundary, toa, mu0 in synthetic + kcases:
        if isinstance(rad, str):
            cmp = (lambda r, n: gate.compare(gate._host(r), gate._host(n), scale_axis=0)) \
                if on_gpu else characterize
            res = bounds_case(xp, cfg, rad, column, boundary, toa, mu0, cmp)
            if on_gpu and rad == "clamp":
                res["ok"] = res["ok"] and all(v["bitwise"] for v in res["fluxes"].values())
            results[name] = res
            continue
        if on_gpu:
            res = gate.gate(rad, column, boundary, toa, mu0)
            res["ok"] = res["bitwise"]
        else:
            ref = reference_fluxes(rad, column, boundary, toa_flux=toa, mu0=mu0)
            new = rad.fluxes(column, boundary, toa_flux=toa, mu0=mu0)
            res = {"host_vs_numpy_reference": {nm: characterize(getattr(ref, nm),
                                                                getattr(new, nm))
                                               for nm in gate.OUTPUTS}}
            if has_gpu:
                g = lambda v: v if v is None or isinstance(v, (int, float)) else cp.asarray(v)  # noqa
                from tropoi.physics.radiation.scheme import Column, LowerBoundary
                col = Column(g(column.pressure_interfaces), g(column.temperature),
                             column.gravity, column.cp, latitude=g(column.latitude))
                bd = LowerBoundary(boundary.kind, g(boundary.temperature), boundary.emissivity,
                                   g(boundary.albedo))
                dev = rad.fluxes(col, bd, toa_flux=g(toa), mu0=g(mu0))
                res["host_vs_cuda_native"] = {nm: characterize(getattr(dev, nm), getattr(new, nm))
                                              for nm in gate.OUTPUTS}
            res["ok"] = all(np.isfinite(gate._host(getattr(new, nm))).all()
                            or not np.isfinite(gate._host(getattr(ref, nm))).all()
                            for nm in gate.OUTPUTS)
        results[name] = res
    summary = {k: v["ok"] for k, v in results.items()}
    print(json.dumps(summary, indent=1))
    if a.json:
        doc = {"provenance": gate.provenance(), "backend": a.backend, "columns": a.columns,
               "summary": summary, "cases": results}
        open(a.json, "w").write(json.dumps(doc, indent=1, default=str))
    return 0 if all(summary.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
