"""Compact comparison of the matched runs' daily states.

    python compare.py '{"dt600": RUN_DIR, ...}' OUT_DIR

For every run and every saved day: the runner's own daily diagnostics
(tropoi.run.held_suarez.experiment.daily_sample: zonal means of u, v, T and
eddy covariances, kinetic-energy spectrum, extrema). For every pair of runs
and every day both reached: mass- and area-weighted RMS differences of T,
of the horizontal wind vector and of surface pressure, per level and in
total, and the same for the skin temperature. Writes OUT_DIR/compare.npz
and OUT_DIR/compare.json (the scalar part).
"""
import itertools
import json
import pathlib
import sys

import numpy as np

runs = {k: pathlib.Path(v) for k, v in json.loads(sys.argv[1]).items() if v}
out = pathlib.Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

import cupy as cp  # noqa: E402
from tropoi.run.held_suarez.experiment import daily_sample  # noqa: E402
from tropoi.run.radiative.config import RadiativeConfig  # noqa: E402
from tropoi.run.radiative.model import build_model  # noqa: E402
from tropoi.spatial.states.primitive_equations import PrimitiveEquationsState  # noqa: E402

model = None
fields, zonal, scalars = {}, {}, {}
for name, rd in runs.items():
    cfg = RadiativeConfig.from_dict(json.loads((rd / "config.json").read_text())["config"])
    if model is None:
        model = build_model(cfg)
        grid = model.grid
        K, nlat, nlon = model.nlev, grid.nlat, grid.nlon
        w = np.asarray(grid._gl_weights, dtype=np.float64) / 2.0
        dsig = model.sigma.thickness_array()
    fields[name], zonal[name], scalars[name] = {}, {}, {}
    for f in sorted((rd / "states").glob("state-d*.npy")):
        day = int(f.stem.split("-d")[1])
        coeffs = cp.asarray(np.load(f))
        st = PrimitiveEquationsState(coeffs)
        u, v = model.wind_on_state_grid(st)
        T = model.temperature_on_state_grid(st)
        ps = np.exp(cp.asnumpy(model.sh.inv_transform(st.ln_ps).real).reshape(nlat, nlon))
        skin = np.load(rd / "states" / f"surface-d{day:05d}.npy").reshape(nlat, nlon)
        fields[name][day] = {"u": cp.asnumpy(u).reshape(K, nlat, nlon),
                             "v": cp.asnumpy(v).reshape(K, nlat, nlon),
                             "T": cp.asnumpy(T).reshape(K, nlat, nlon), "ps": ps, "skin": skin}
        s = daily_sample(model, coeffs, None)
        zonal[name][day] = {k: s[k] for k in ("u", "v", "T", "usus", "TsTs", "usvs", "vsTs",
                                              "ke_spectrum")}
        scalars[name][day] = {k: s[k] for k in ("mean_ps", "mean_T", "ke", "max_abs_u",
                                                "t_min", "t_max")}


def area(f2d):
    return float((f2d.mean(axis=-1) * w).sum(axis=-1))


def level_rms(a):                       # (K, nlat, nlon) -> (K,)
    return np.sqrt(((a * a).mean(axis=2) * w[None, :]).sum(axis=1))


arrays, summary = {}, {"runs": {k: str(v) for k, v in runs.items()}, "pairs": {},
                       "scalars": scalars}
for name in zonal:
    days = sorted(zonal[name])
    arrays[f"{name}/days"] = np.array(days)
    for k in ("u", "v", "T", "usus", "TsTs", "usvs", "vsTs", "ke_spectrum"):
        arrays[f"{name}/{k}"] = np.array([zonal[name][d][k] for d in days])
for a, b in itertools.combinations(sorted(fields), 2):
    days = sorted(set(fields[a]) & set(fields[b]))
    rec = {"days": days, "T_rms": [], "wind_rms": [], "ps_rms": [], "skin_rms": [],
           "T_rms_level": [], "wind_rms_level": []}
    for d in days:
        fa, fb = fields[a][d], fields[b][d]
        dT = fa["T"] - fb["T"]
        dV2 = (fa["u"] - fb["u"]) ** 2 + (fa["v"] - fb["v"]) ** 2
        rec["T_rms_level"].append(level_rms(dT).tolist())
        rec["wind_rms_level"].append(np.sqrt(((dV2.mean(axis=2)) * w[None, :]).sum(axis=1)).tolist())
        rec["T_rms"].append(float(np.sqrt(area((dT * dT * dsig[:, None, None]).sum(axis=0)))))
        rec["wind_rms"].append(float(np.sqrt(area((dV2 * dsig[:, None, None]).sum(axis=0)))))
        rec["ps_rms"].append(float(np.sqrt(area((fa["ps"] - fb["ps"]) ** 2))))
        rec["skin_rms"].append(float(np.sqrt(area((fa["skin"] - fb["skin"]) ** 2))))
    summary["pairs"][f"{a}~{b}"] = rec
# each run's own day-to-day change, the scale its differences are read against
for name in fields:
    days = sorted(fields[name])
    ch = {"days": days[1:], "T_rms": [], "wind_rms": []}
    for d0, d1 in zip(days, days[1:]):
        f0, f1 = fields[name][d0], fields[name][d1]
        dT = f1["T"] - f0["T"]
        dV2 = (f1["u"] - f0["u"]) ** 2 + (f1["v"] - f0["v"]) ** 2
        ch["T_rms"].append(float(np.sqrt(area((dT * dT * dsig[:, None, None]).sum(axis=0)))))
        ch["wind_rms"].append(float(np.sqrt(area((dV2 * dsig[:, None, None]).sum(axis=0)))))
    summary.setdefault("day_to_day", {})[name] = ch
arrays["lat"] = np.degrees(np.asarray(grid._latitudes_np))
arrays["sigma"] = model.sigma.full_levels_array()
arrays["dsig"] = dsig
arrays["gauss_weights"] = w
np.savez_compressed(out / "compare.npz", **arrays)
(out / "compare.json").write_text(json.dumps(summary, indent=1))
print("compared", {k: len(v) for k, v in fields.items()})
