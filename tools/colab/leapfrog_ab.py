"""The native leapfrog step against its reference form, from a saved state.

    python tools/colab/leapfrog_ab.py OUT.json ben2 CHECKPOINT ARGV.json [--steps 600]
    python tools/colab/leapfrog_ab.py OUT.json hs CHECKPOINT [--steps 600]

``ben2`` forks a radiative run with all its physics from CHECKPOINT; ARGV.json
holds the ``tropoi run`` arguments of the experiment. ``hs`` starts the
``hs-T42L20-prod-002`` configuration from one of its checkpoints. Three runs
start from the same arrays in one process:

* ``native``: the stepper as production runs use it;
* ``reference``: the array form of ``SemiImplicitLeapfrogStepper``;
* ``rounding``: the reference form from a start in which every coefficient is
  changed by at most one unit of rounding. Its distance from ``reference`` is
  what rounding alone does to this trajectory.

Recorded: the RMS distance from ``reference`` of T and ln p_s (and the ground's
surface temperature) after some numbers of steps, the relative change of mass
and energy of each run, and the step time of ``native`` and ``reference``,
alternated in blocks and synchronized at the ends of the blocks. It judges nothing.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time

sys.path[:0] = ["src", "."]
MARKS = (1, 10, 60, 120, 300, 600, 1200, 3600)


def _ben2(checkpoint, argv, folder):
    from tropoi.run.experiment.catalog import resolve
    from tropoi.run.radiative.experiment import RadiativeRun
    a = json.loads(pathlib.Path(argv).read_text())
    _, r = resolve(a[1], [a[i + 1] for i in range(len(a)) if a[i] == "--set"])
    return RadiativeRun(r.config, folder, allow_dirty=True, log=lambda s: None,
                        fork_from=checkpoint)


def _hs(checkpoint, argv, folder):
    import cupy as cp
    import numpy as np
    from tropoi.run.held_suarez.config import production_config
    from tropoi.run.held_suarez.experiment import HeldSuarezRun
    cfg = dataclasses.replace(production_config("hs-T42L20-prod-002", dt=720.0),
                              damping_scheme="centred")
    run = HeldSuarezRun(cfg, folder, allow_dirty=True, log=lambda s: None)
    with np.load(checkpoint) as z:
        run.stepper._x_prev, run.stepper._x_curr = cp.asarray(z["x_prev"]), cp.asarray(z["x_curr"])
    run.stepper._n, run.stepper._t = 1, run.stepper.dt
    return run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("case", choices=("ben2", "hs"))
    ap.add_argument("checkpoint")
    ap.add_argument("argv", nargs="?")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--block", type=int, default=30, help="a multiple of the radiation interval")
    args = ap.parse_args(argv)
    import cupy as cp
    from tropoi.temporal.column_coupling import global_energy
    sync = cp.cuda.Device().synchronize
    build = {"ben2": _ben2, "hs": _hs}[args.case]
    with tempfile.TemporaryDirectory() as tmp:
        runs = {n: build(args.checkpoint, args.argv, pathlib.Path(tmp) / n)
                for n in ("native", "reference", "rounding")}
        for n in ("reference", "rounding"):
            runs[n].stepper._native = None
        assert runs["native"].stepper._native is not None
        st = runs["rounding"].stepper
        rng = cp.random.default_rng(0)
        for name in ("_x_prev", "_x_curr"):
            x = getattr(st, name)
            setattr(st, name, x * (1.0 + 2.0 ** -53 * rng.integers(-1, 2, x.shape) * 1.0000001))
        model = runs["native"].model
        K = model.nlev
        weight = cp.asarray(model.sigma.thickness_array())[:, None, None]
        twice = cp.where(cp.arange(model.l_max + 1) > 0, 2.0, 1.0)[None, None, :] / (4 * cp.pi)

        def distance(a, b):
            d = cp.abs(a.stepper.state - b.stepper.state) ** 2 * twice
            out = {"T_K": float(cp.sqrt((weight * d[2 * K:3 * K]).sum())),
                   "ln_ps": float(cp.sqrt(d[3 * K].sum()))}
            ground = [getattr(getattr(r, "coupling", None), "surface_temperature", None)
                      for r in (a, b)]
            if ground[0] is not None:
                out["ground_max_K"] = float(cp.abs(ground[0] - ground[1]).max())
            return out

        gravity = float(runs["native"].cfg.gravity)
        start = {n: global_energy(r.model, r.stepper.state, gravity) for n, r in runs.items()}
        distances = {"native": {}, "rounding": {}}
        done = 0
        for mark in [m for m in MARKS if m <= args.steps]:
            for r in runs.values():
                for _ in range(mark - done):
                    r.stepper.step()
            done = mark
            for n in distances:
                distances[n][mark] = distance(runs[n], runs["reference"])
            print(mark, {n: distances[n][mark] for n in distances}, flush=True)
        change = {}
        for n, r in runs.items():
            end = global_energy(r.model, r.stepper.state, gravity)
            change[n] = {k: end[k] / start[n][k] - 1.0 for k in ("mean_surface_pressure", "total")}
        rows = []
        for i in range(args.rounds):
            row = {}
            for n in ("native", "reference")[:: 1 if i % 2 else -1]:
                sync()
                t = time.perf_counter()
                for _ in range(args.block):
                    runs[n].stepper.step()
                sync()
                row[n] = 1e3 * (time.perf_counter() - t) / args.block
            rows.append(row)
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        doc = {"case": args.case, "commit": sha.stdout.strip(), "cupy": cp.__version__,
               "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
               "experiment_id": runs["native"].cfg.experiment_id, "levels": K,
               "retained": model.retained_truncation, "dt": runs["native"].stepper.dt,
               "distance_from_reference": distances, "relative_change": change,
               "steps_per_block": args.block, "ms_per_step": rows,
               "median_ms": {n: statistics.median(r[n] for r in rows) for n in rows[0]},
               "median_ms_saved": statistics.median(r["reference"] - r["native"] for r in rows)}
    args.out.write_text(json.dumps(doc, indent=1))
    print({k: doc[k] for k in ("relative_change", "median_ms", "median_ms_saved")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
