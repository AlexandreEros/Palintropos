"""Compact reduction of a long run's snapshots, small enough to bring back.

    python reduce.py RUN_DIR OUT_DIR

For every snapshot states/state-s<step>.npy (and its surface and substrate
files): the runner's own diagnostics (tropoi.run.held_suarez.experiment.
daily_sample: zonal means of u, v, T, eddy covariances, kinetic-energy
spectrum, extrema), the skin temperature map, and the substrate's
area-mean temperature profile. Arrays are float32. Writes
OUT_DIR/snapshots.npz, a smaller OUT_DIR/snapshots-light.npz, and copies the run's small records (series.json,
events.jsonl, config.json, invocations.jsonl, experiment.json) to OUT_DIR.
Re-running it skips nothing and overwrites OUT_DIR's files.
"""
import json
import pathlib
import shutil
import sys

import numpy as np

rd, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

import cupy as cp  # noqa: E402
from tropoi.run.held_suarez.experiment import daily_sample  # noqa: E402
from tropoi.run.radiative.config import RadiativeConfig  # noqa: E402
from tropoi.run.radiative.model import build_model  # noqa: E402

cfg = RadiativeConfig.from_dict(json.loads((rd / "config.json").read_text())["config"])
model = build_model(cfg)
grid = model.grid
nlat, nlon = grid.nlat, grid.nlon
w = np.asarray(grid._gl_weights, dtype=np.float64) / 2.0

steps, rec = [], {}
for f in sorted((rd / "states").glob("state-s*.npy")):
    step = int(f.stem.split("-s")[1])
    s = daily_sample(model, cp.asarray(np.load(f)), None)
    skin = np.load(rd / "states" / f"surface-s{step:07d}.npy").reshape(nlat, nlon)
    sub_f = rd / "states" / f"substrate-s{step:07d}.npy"
    steps.append(step)
    row = {k: np.asarray(s[k], dtype=np.float32) for k in
           ("u", "v", "T", "usus", "TsTs", "usvs", "vsTs", "ke_spectrum")}
    row.update({k: np.float64(s[k]) for k in ("mean_ps", "mean_T", "ke", "max_abs_u",
                                               "t_min", "t_max")})
    row["skin"] = skin.astype(np.float32)
    row["skin_area_mean"] = np.float64((skin.mean(axis=1) * w).sum())
    if sub_f.exists():
        sub = np.load(sub_f)
        sub = sub.reshape(-1, nlat, nlon) if sub.size % (nlat * nlon) == 0 else sub
        if sub.ndim == 3:
            row["substrate_area_mean"] = (sub.mean(axis=2) * w[None, :]).sum(axis=1)
    for k, v in row.items():
        rec.setdefault(k, []).append(v)

arrays = {k: np.stack(v) for k, v in rec.items()}
arrays["step"] = np.array(steps)
arrays["seconds"] = np.array(steps, dtype=np.float64) * cfg.dt
arrays["lat"] = np.degrees(np.asarray(grid._latitudes_np))
arrays["sigma"] = model.sigma.full_levels_array()
arrays["gauss_weights"] = w
np.savez_compressed(out / "snapshots.npz", **arrays)
# the light file: zonal-mean u and T, KE spectra, scalars, the skin's zonal
# mean, and the skin map once per orbit (every 6th snapshot)
light = {k: arrays[k] for k in ("u", "T", "ke_spectrum", "mean_ps", "mean_T", "ke",
                                "max_abs_u", "t_min", "t_max", "skin_area_mean", "step",
                                "seconds", "lat", "sigma", "gauss_weights")}
if "substrate_area_mean" in arrays:
    light["substrate_area_mean"] = arrays["substrate_area_mean"]
light["skin_zonal"] = arrays["skin"].mean(axis=2)
light["skin_map_every6"] = arrays["skin"][5::6]
light["skin_map_every6_step"] = arrays["step"][5::6]
np.savez_compressed(out / "snapshots-light.npz", **light)
for name in ("series.json", "events.jsonl", "config.json", "invocations.jsonl",
             "experiment.json"):
    if (rd / name).exists():
        shutil.copy2(rd / name, out / name)
print("reduced", len(steps), "snapshots;", (out / "snapshots.npz").stat().st_size, "and",
      (out / "snapshots-light.npz").stat().st_size, "bytes")
