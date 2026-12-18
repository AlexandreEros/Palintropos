"""Top-of-atmosphere and surface radiative fluxes of a run's saved states, recomputed after the fact.

    python radflux.py RUN_DIR OUT.npz

The integration does not store flux maps for its snapshots. It refreshes the
radiation every ``radiation_interval`` steps from the RAW-filtered previous
level X^{n-1} and holds the result in between; only the 14 checkpoints keep
those held fields. This script produces three clearly separate kinds of field:

* ``recomputed_snapshot``: radiation evaluated on each saved snapshot
  (state X^S, skin T_s^S, model time S dt). The integration never evaluated
  radiation on exactly these inputs: it is a diagnostic of the saved state.
* ``held_checkpoint``: the fluxes the integration actually held at each
  checkpoint, read from the checkpoint (``radiation_*`` arrays). They were
  computed at the last refresh call before the checkpoint.
* ``reconstructed_next``: radiation evaluated on each checkpoint's own
  continuation inputs (filtered X^{S-1}, skin T_s^S, time (S-1) dt). These are
  exactly the inputs of the integration's next refresh call (call index S is a
  multiple of the interval at every checkpoint), so this reconstructs the flux
  the integration used for steps S+1..S+interval. It is recomputed here, on
  this machine, so it is not guaranteed bitwise equal to the integration's.

All three go through ``ColumnPhysics.compute``, the integration's own code
path, with the configuration recorded in RUN_DIR/config.json.
"""
import json, pathlib, sys
import numpy as np, cupy as cp
from tropoi.run.radiative.config import RadiativeConfig
from tropoi.run.radiative.model import build_model, build_physics
from tropoi.temporal.column_coupling import ColumnPhysicsCoupling
from tropoi.physics.radiation.scheme import RadiativeFluxes
from tropoi.run.held_suarez.checkpoint import read_checkpoint

rd, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
rec = json.loads((rd / "config.json").read_text())
cfg = RadiativeConfig.from_dict(rec["config"])
model = build_model(cfg); physics = build_physics(cfg)
coupling = ColumnPhysicsCoupling(model, physics, cfg.dt)
dt = float(cfg.dt); interval = int(cfg.radiation_interval)
FIELDS = ("olr", "absorbed_stellar", "toa_net_down", "bottom_net_down")


def summary(f: RadiativeFluxes) -> dict:
    d = {k: cp.asnumpy(getattr(f, k)) for k in FIELDS}
    d["toa_incident"] = cp.asnumpy(f.sw_down[0])
    d["surface_lw_down"] = cp.asnumpy(f.lw_down[-1])
    d["surface_sw_down"] = cp.asnumpy(f.sw_down[-1])
    return d


def evaluate(coeffs, skin, t: float) -> dict:
    p_int, temperature = coupling.columns(cp.asarray(coeffs))
    physics.reset()
    o = physics.compute(p_int, temperature, t, latitude=coupling.latitude,
                        longitude=coupling.longitude, surface_temperature=cp.asarray(skin))
    return summary(o.fluxes)


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


res = {"lat": np.degrees(cp.asnumpy(coupling.latitude)), "lon": np.degrees(cp.asnumpy(coupling.longitude)),
       "nlat": model.grid.nlat, "nlon": model.grid.nlon, "dt": dt, "radiation_interval": interval}

# 1. every snapshot
steps, rows = [], []
for f in sorted((rd / "states").glob("state-s*.npy")):
    s = int(f.stem[-7:])
    skin = np.load(rd / "states" / f"surface-s{s:07d}.npy")
    rows.append(evaluate(np.load(f), skin, s * dt)); steps.append(s)
res["snapshot_step"] = np.array(steps)
res.update({f"recomputed_snapshot_{k}": v for k, v in stack(rows).items()})

# 2./3. every checkpoint: what was held, and the next refresh reconstructed
steps, held, nxt = [], [], []
for f in sorted((rd / "checkpoints").glob("checkpoint-s*.npz")):
    arrays, meta = read_checkpoint(f)
    s = int(meta["sample_step"]); calls = int(meta["coupling"]["radiation_calls"])
    if calls % interval:
        raise SystemExit(f"{f.name}: radiation_calls {calls} is not a refresh call")
    fl = RadiativeFluxes(**{k: cp.asarray(arrays[f"radiation_{k}"]) for k in physics.HELD_FIELDS})
    held.append(summary(fl))
    nxt.append(evaluate(arrays["x_prev"], arrays["surface_temperature"], (s - 1) * dt))
    steps.append(s)
res["checkpoint_step"] = np.array(steps)
res.update({f"held_checkpoint_{k}": v for k, v in stack(held).items()})
res.update({f"reconstructed_next_{k}": v for k, v in stack(nxt).items()})
np.savez(out, **res)
print(f"{len(res['snapshot_step'])} snapshots, {len(steps)} checkpoints -> {out}")
