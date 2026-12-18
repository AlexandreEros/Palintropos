"""Replay the failed run from its last checkpoint one step at a time, with
the runner's daily diagnostics after every step, until it fails again.

    python fail_replay.py RUN_DIR OUT_JSON
"""
import json
import pathlib
import shutil
import sys

import os
sys.path.insert(0, "/content/Palintropos/src")
os.environ["TROPOI_OPACITY_PATH"] = "/content/Palintropos/opacity_cache/tables"
import cupy as cp
from tropoi.run.held_suarez.checkpoint import list_checkpoints
from tropoi.run.held_suarez.experiment import daily_sample
from tropoi.run.radiative.config import RadiativeConfig
from tropoi.run.radiative.experiment import RadiativeRun

run_dir = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "/content/replay30/replay-dt1200.json")
out.parent.mkdir(parents=True, exist_ok=True)
doc = json.loads((run_dir / "config.json").read_text())
cfg = RadiativeConfig.from_dict(doc["config"])
step, ckpt = list_checkpoints(run_dir / "checkpoints")[-1]
pdir = out.parent / "replay-run"
(pdir / "checkpoints").mkdir(parents=True)
shutil.copy2(run_dir / "config.json", pdir / "config.json")
shutil.copy2(ckpt, pdir / "checkpoints" / ckpt.name)
run = RadiativeRun(cfg, pdir, log=print)
K = run.model.nlev
rows, error = [], None
while run.step < cfg.total_steps:
    try:
        run.stepper.step()
    except Exception as exc:          # the failure being located
        error = {"step": run.step + 1, "error": repr(exc)[:600]}
        break
    s = daily_sample(run.model, run.stepper.state, run.stepper.x_prev)
    T = s["T"]                        # (nlat, K) zonal means
    rows.append({"step": run.step, "day": run.step * cfg.dt / 86400.0,
                 "comp_mode": s["comp_mode"], "max_abs_u": s["max_abs_u"],
                 "t_min": s["t_min"], "t_max": s["t_max"],
                 "ke_top4": float(sum(s["ke_spectrum"][-4:]))})
    if not bool(cp.isfinite(run.stepper.state).all()):
        error = {"step": run.step, "error": "non-finite state"}
        break
out.write_text(json.dumps({"start_step": step, "dt": cfg.dt, "rows": rows,
                           "failure": error}, indent=1))
shutil.rmtree(pdir)
print(json.dumps({"start_step": step, "failure": error, "steps": len(rows)}))
