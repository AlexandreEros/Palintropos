"""Skin-temperature probe: replay one model day of a finished run from its
checkpoint, recording the skin and top-cell temperatures after every step.

    python probe.py RUN_DIR OUT_DIR DAY

Copies RUN_DIR's config.json and its checkpoint at the end of DAY into
OUT_DIR/run, resumes it with RadiativeRun (exact resume, as the runner's
own), steps the stepper to the end of DAY + 1 and compares the final state,
skin and substrate with the run's own states/*-d<DAY+1>.npy bitwise, which
shows the probe replayed the recorded trajectory. Writes OUT_DIR/skin.npz
and OUT_DIR/probe.json.
"""
import json
import pathlib
import shutil
import sys

import numpy as np

run_dir, out, day = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3])

import cupy as cp  # noqa: E402
from tropoi.run.held_suarez.checkpoint import checkpoint_name  # noqa: E402
from tropoi.run.radiative.config import DAY_SECONDS, RadiativeConfig  # noqa: E402
from tropoi.run.radiative.experiment import RadiativeRun  # noqa: E402

doc = json.loads((run_dir / "config.json").read_text())
cfg = RadiativeConfig.from_dict(doc["config"])
assert cfg.sha256() == doc["config_sha256"], "config does not reproduce its hash"
start, end = cfg.step_at(day * DAY_SECONDS), cfg.step_at((day + 1) * DAY_SECONDS)
ckpt = run_dir / "checkpoints" / checkpoint_name(start)
pdir = out / "run"
(pdir / "checkpoints").mkdir(parents=True, exist_ok=False)
shutil.copy2(run_dir / "config.json", pdir / "config.json")
shutil.copy2(ckpt, pdir / "checkpoints" / ckpt.name)

run = RadiativeRun(cfg, pdir, log=print)
assert run.step == start, (run.step, start)
coupling = run.coupling
substrate = coupling.physics.surface.substrate


def snapshot():
    cells = substrate.temperature(coupling.substrate_state)
    return (cp.asnumpy(coupling.surface_temperature), cp.asnumpy(cells[0]),
            int(coupling.physics.held_state()["calls"]))


skin, top, calls, steps = [], [], [], []
s, t, c = snapshot()
skin.append(s); top.append(t); calls.append(c); steps.append(run.step)
while run.step < end:
    run.stepper.step()
    s, t, c = snapshot()
    skin.append(s); top.append(t); calls.append(c); steps.append(run.step)

states = run_dir / "states"
tag = f"d{day + 1:05d}"
same = {
    "state": bool(np.array_equal(cp.asnumpy(run.stepper.state),
                                 np.load(states / f"state-{tag}.npy"))),
    "surface": bool(np.array_equal(cp.asnumpy(coupling.surface_temperature),
                                   np.load(states / f"surface-{tag}.npy"))),
    "substrate": bool(np.array_equal(cp.asnumpy(substrate.temperature(coupling.substrate_state)),
                                     np.load(states / f"substrate-{tag}.npy"))),
}
grid = run.model.grid
lat = np.degrees(np.asarray(grid._latitudes_np))
np.savez_compressed(out / "skin.npz", skin=np.array(skin), top_cell=np.array(top),
                    calls=np.array(calls), steps=np.array(steps), dt=cfg.dt,
                    radiation_interval=cfg.radiation_interval, lat=lat,
                    nlon=int(cfg.nlon), weights=cp.asnumpy(coupling.weights))
rec = {"run_dir": str(run_dir), "config_sha256": doc["config_sha256"], "day": day,
       "start_step": start, "end_step": end, "bitwise_equal_to_run": same,
       "dt": cfg.dt, "radiation_interval": cfg.radiation_interval}
(out / "probe.json").write_text(json.dumps(rec, indent=1))
shutil.rmtree(pdir)
print(json.dumps(rec))
sys.exit(0 if all(same.values()) else 5)
