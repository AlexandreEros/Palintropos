"""The precisions of the native leapfrog step against each other, from a saved state.

    python tools/colab/precision_ab.py OUT.json hs CHECKPOINT [--parts ...]
    python tools/colab/precision_ab.py OUT.json ben2 CHECKPOINT ARGV.json [--parts ...]

Starts as ``leapfrog_ab.py`` does (``hs``: hs-T42L20-prod-002; ``ben2``: a fork with all
its physics, ARGV.json holding the ``tropoi run`` arguments). In one process:

* ``double``, ``mixed``, ``single``: ``integration.precision``;
* ``control``: the anomaly form of ``mixed`` evaluated in FP64. Its distance from
  ``double`` is that of the formulation, without FP32;
* ``start``: ``double`` from the state rounded to FP32 anomalies, once.

The Ben 2 runs all set the ground's Newton limit to 51 instead of 50, so that every one
is a modified fork and restarts the same held fluxes and budgets. Parts:

``step``      error of one step (the same levels and physics tendencies given to each)
``distance``  RMS distance from ``double`` with time, and change of mass and energy
``free``      mass, energy and axial angular momentum without forcing or damping
``time``      ms per step of whole models, alternated in synchronized blocks, and of the
              native step alone
``sustained`` each model alone for 16 s, in 2 s windows, with the GPU's clock and power
``trace``     12 steps of the native step of ``--mode`` alone inside a profiler range,
              for ``nsys profile --capture-range=cudaProfilerApi``; not in the default parts

It judges nothing.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path[:0] = ["src", "."]
MARKS = (1, 10, 60, 120, 300, 600, 1200, 2400, 3600)
MODES = ("double", "control", "mixed", "single")
Y00 = math.sqrt(4.0 * math.pi)


def _ben2(args, mode, folder):
    from tropoi.run.experiment.catalog import resolve
    from tropoi.run.radiative.experiment import RadiativeRun
    a = json.loads(pathlib.Path(args.argv).read_text())
    _, r = resolve(a[1], [a[i + 1] for i in range(len(a)) if a[i] == "--set"])
    cfg = r.config.with_(surface={**r.config.surface, "max_iterations": 51}, precision=mode)
    return RadiativeRun(cfg, folder, allow_dirty=True, log=lambda s: None,
                        fork_from=args.checkpoint)


def _hs(args, mode, folder):
    import cupy as cp
    from tropoi.run.held_suarez.config import production_config
    from tropoi.run.held_suarez.experiment import HeldSuarezRun
    cfg = production_config("hs-T42L20-prod-002", dt=720.0).with_(damping_scheme="centred",
                                                                  precision=mode)
    run = HeldSuarezRun(cfg, folder, allow_dirty=True, log=lambda s: None)
    with np.load(args.checkpoint) as z:
        run.stepper._x_prev, run.stepper._x_curr = cp.asarray(z["x_prev"]), cp.asarray(z["x_curr"])
    run.stepper._n, run.stepper._t = 1, run.stepper.dt
    return run


def build(args, name, folder):
    """The run of one name; the configurations have no "control"."""
    make = {"ben2": _ben2, "hs": _hs}[args.case]
    run = make(args, name if name in ("mixed", "single") else "double", folder / name)
    if name == "control":
        run.stepper._use_native(run.model, "control")
        run.stepper.precision = "control"
    return run


def rms(x, K):
    """Global RMS of each block of a state difference (a real field from m >= 0)."""
    p = abs(x) ** 2
    p = (p[..., 0].sum(axis=1) + 2.0 * p[..., 1:].sum(axis=(1, 2))) / (4.0 * math.pi)
    out = {b: math.sqrt(float(p[r].mean())) for b, r in (
        ("zeta", slice(0, K)), ("delta", slice(K, 2 * K)), ("T_K", slice(2 * K, 3 * K)),
        ("ln_ps", slice(3 * K, None)))}
    mean = abs(x[2 * K:, 0, 0].real) / Y00
    return {**out, "mean_T_K": math.sqrt(float((mean[:K] ** 2).mean())),
            "mean_ln_ps": float(mean[K])}


def integrals(model, coeffs):
    """Global mass, total energy and axial angular momentum (up to 1 / g)."""
    import cupy as cp
    from tropoi.spatial.states.primitive_equations import PrimitiveEquationsState
    st = PrimitiveEquationsState(coeffs)
    g, K = model.grid, model.nlev
    w = np.repeat(np.asarray(g._gl_weights) / (2.0 * g.nlon), g.nlon)
    dsig = model.sigma.thickness_array()[:, None]
    u, v = (cp.asnumpy(a).reshape(K, -1) for a in model.wind_on_state_grid(st))
    T = cp.asnumpy(model.temperature_on_state_grid(st)).reshape(K, -1)
    ps = np.exp(cp.asnumpy(model.sh.inv_transform(st.ln_ps).real).ravel())
    c = np.cos(cp.asnumpy(g.point_latitudes))
    energy = (dsig * (model.cp_dry * T + 0.5 * (u * u + v * v))).sum(axis=0)
    momentum = (dsig * (u + model.Omega * model.R * c)).sum(axis=0) * c * model.R
    return {"mass": math.fsum(w * ps), "energy": math.fsum(w * ps * energy),
            "angular_momentum": math.fsum(w * ps * momentum)}


def step_error(args, runs):
    driver = runs["double"]
    native, given = driver.stepper._native, {}
    original = native.step

    def capture(x_prev, x_curr, extra=None):
        given.update(levels=(x_prev, x_curr), extra=extra)
        return original(x_prev, x_curr, extra)
    native.step = capture
    K, total = driver.model.nlev, {}
    for _ in range(args.samples):
        for _ in range(args.apart):
            driver.stepper.step()
        new = driver.stepper.state
        rows = {"change": new - given["levels"][0]}
        for n in ("control", "mixed", "single"):
            out = runs[n].stepper._native.step(*given["levels"], given["extra"])[1]
            rows[n] = getattr(out, "full", out) - new
        for n, d in rows.items():
            for k, v in rms(d, K).items():
                total.setdefault(n, {}).setdefault(k, []).append(v * v)
    native.step = original
    return {"samples": args.samples, "steps_apart": args.apart,
            "rms": {n: {k: math.sqrt(statistics.fmean(v)) for k, v in d.items()}
                    for n, d in total.items()}}


def distance(args, runs):
    import cupy as cp
    ref, K = runs["double"], runs["double"].model.nlev

    def ground(run):
        return getattr(getattr(run, "coupling", None), "surface_temperature", None)
    start = {n: integrals(ref.model, r.stepper.state) for n, r in runs.items()}
    out, done = {n: {} for n in runs if n != "double"}, 0
    for mark in [m for m in MARKS if m <= args.steps]:
        for r in runs.values():
            for _ in range(mark - done):
                r.stepper.step()
        done = mark
        for n, rows in out.items():
            rows[mark] = rms(runs[n].stepper.state - ref.stepper.state, K)
            if ground(ref) is not None:
                rows[mark]["ground_max_K"] = float(cp.abs(ground(runs[n]) - ground(ref)).max())
        print(mark, {n: rows[mark]["T_K"] for n, rows in out.items()}, flush=True)
    change = {}
    for n, r in runs.items():
        end = integrals(ref.model, r.stepper.state)
        change[n] = {k: end[k] / start[n][k] - 1.0 for k in end}
    return {"from_double": out, "steps": done, "relative_change": change}


def free(args, runs):
    """The same model and state without explicit terms, dampers or physics."""
    import cupy as cp
    from tropoi.temporal.semi_implicit import SemiImplicitLeapfrogStepper, SemiImplicitOperator
    run = runs["double"]
    model, st = run.model, run.stepper
    out = {}
    for n in MODES:
        s = SemiImplicitLeapfrogStepper(
            model.tendency, SemiImplicitOperator.from_model(model, t_ref=run.cfg.t_ref), st.dt,
            raw_nu=st.raw_nu, raw_alpha=st.raw_alpha, startup_substeps=1, model=model, precision=n)
        s._x_prev, s._x_curr, s._t, s._n = st.x_prev, st.state, st.dt, 1
        rows = [integrals(model, s.state)]
        for _ in range(args.free_steps // args.free_every):
            for _ in range(args.free_every):
                s.step()
            if not bool(cp.isfinite(s.state).all()):
                break
            rows.append(integrals(model, s.state))
        out[n] = {"rows": rows, "relative_change": {
            k: rows[-1][k] / rows[0][k] - 1.0 for k in rows[0]}}
        print("free", n, len(rows) - 1, out[n]["relative_change"], flush=True)
    return {"steps": args.free_steps, "steps_between_rows": args.free_every, "runs": out}


def timing(args, runs):
    import cupy as cp
    sync = cp.cuda.Device().synchronize
    names = [n for n in MODES if n != "control"]

    def alternate(rounds, count, call):
        rows = []
        for i in range(rounds + 1):
            k, row = i % len(names), {}
            for n in names[k:] + names[:k]:
                sync()
                t = time.perf_counter()
                for _ in range(count):
                    call(n)
                sync()
                row[n] = 1e3 * (time.perf_counter() - t) / count
            rows.append(row)
        rows = rows[1:]                     # the first round warms the caches and clocks
        return {"steps_per_block": count, "ms_per_step": rows, "summary": {
            n: {"median": statistics.median(v), "least": min(v),
                "quartiles": statistics.quantiles(v, n=4)[::2]}
            for n in names for v in [[r[n] for r in rows]]}}
    for n in names:                         # "single" rounds the checkpoint's levels here, once
        runs[n].stepper.step()
    levels = {n: (runs[n].stepper._x_prev, runs[n].stepper._x_curr) for n in names}
    extra = (None if args.case == "hs" else
             cp.zeros(runs["double"].stepper.state.shape, cp.complex128))
    out = {"model": alternate(args.rounds, args.block, lambda n: runs[n].stepper.step()),
           "native_step_alone": alternate(args.rounds, 100, lambda n: runs[n].stepper._native.step(
               *levels[n], extra))}
    for part, doc in out.items():
        print(part, {n: round(v["median"], 3) for n, v in doc["summary"].items()}, flush=True)
    return out


def sustained(args, runs):
    import cupy as cp
    query = ["nvidia-smi", "--query-gpu=clocks.sm,power.draw,utilization.gpu",
             "--format=csv,noheader,nounits"]
    out = {}
    for n in (n for n in MODES if n in runs):
        rows = []
        for _ in range(8):
            count, t = 0, time.perf_counter()
            while time.perf_counter() - t < 2.0:
                for _ in range(args.block):
                    runs[n].stepper.step()
                cp.cuda.Device().synchronize()
                count += args.block
            ms = 1e3 * (time.perf_counter() - t) / count
            gpu = subprocess.run(query, capture_output=True, text=True).stdout.strip()
            rows.append({"ms": ms, "clock_MHz_power_W_utilization": gpu})
        out[n] = {"windows": rows, "median_ms": statistics.median(r["ms"] for r in rows[1:])}
        print("sustained", n, out[n]["median_ms"], flush=True)
    return out


def trace(args, runs):
    import cupy as cp
    import cupyx.profiler
    st = runs[args.mode].stepper
    extra = None if args.case == "hs" else cp.zeros(st.state.shape, cp.complex128)
    st.step()                               # "single" rounds the checkpoint's levels here, once
    levels = st._x_prev, st._x_curr
    t = time.perf_counter()
    while time.perf_counter() - t < 5.0:            # bring the GPU to its running clocks
        for _ in range(20):
            st._native.step(*levels, extra)
        cp.cuda.Device().synchronize()
    with cupyx.profiler.profile():
        for _ in range(12):
            st._native.step(*levels, extra)
        cp.cuda.Device().synchronize()
    return {"mode": args.mode, "steps": 12}


PARTS = {"step": step_error, "distance": distance, "free": free, "time": timing,
         "sustained": sustained, "trace": trace}
#: the runs each part builds
NEEDS = {"distance": (*MODES, "start"), "time": ("double", "mixed", "single"),
         "sustained": ("double", "mixed", "single")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("case", choices=("ben2", "hs"))
    ap.add_argument("checkpoint")
    ap.add_argument("argv", nargs="?")
    ap.add_argument("--parts", default="step,distance,free,time,sustained")
    ap.add_argument("--mode", default="double", choices=MODES)
    ap.add_argument("--steps", type=int, default=600, help="distance: length")
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--apart", type=int, default=40)
    ap.add_argument("--free-steps", type=int, default=1200)
    ap.add_argument("--free-every", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--block", type=int, default=30, help="a multiple of the radiation interval")
    args = ap.parse_args(argv)
    import cupy as cp
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    doc = {"case": args.case, "commit": sha.stdout.strip(), "cupy": cp.__version__,
           "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
           "command": sys.argv, "parts": {}}
    for part in args.parts.split(","):
        # each part starts again from the checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            t = time.perf_counter()
            names = (args.mode,) if part == "trace" else NEEDS.get(part, MODES)
            runs = {n: build(args, n, pathlib.Path(tmp)) for n in names}
            first = next(iter(runs.values()))
            doc.update(experiment_id=first.cfg.experiment_id, levels=first.model.nlev,
                       retained=first.model.retained_truncation, dt=first.stepper.dt)
            if "start" in runs:
                from tropoi.temporal.leapfrog_native import Anomalies
                st = runs["start"].stepper
                mean = cp.asarray(st._x_curr[2 * first.model.nlev:, 0, 0].real)
                st._x_prev, st._x_curr = (Anomalies.of(x, mean).full.copy()
                                          for x in (st._x_prev, st._x_curr))
            doc["parts"][part] = {**PARTS[part](args, runs),
                                  "seconds": round(time.perf_counter() - t, 1)}
            args.out.write_text(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
