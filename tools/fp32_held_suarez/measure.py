"""Measurements of the precision study. From the repository root:

    PYTHONPATH=src:. python -m tools.fp32_held_suarez.measure WHAT OUT.json [options]

``budget``      size of the prognostic fields with and without each reference
``steperror``   error of one step against FP64, from states of a spun-up run
``divergence``  distance from an FP64 trajectory, with a perturbed FP64 control
``adiabatic``   mass, energy and angular momentum without forcing or damping
``climate``     the 1200-day experiment through the production driver
``bench``       whole-step time, the steppers alternated in one process
``sustained``   whole-step time of ``--variant`` alone, with the GPU clock
``trace``       12 steps of ``--variant`` inside a profiler range (for nsys)

All but ``climate`` start from ``--checkpoint``, a checkpoint of
hs-T42L20-prod-002 (day 1200). Diagnostics are computed in FP64 by production
code from the full fields.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import statistics
import subprocess
import time

import cupy as cp
import numpy as np

from tools.fp32_held_suarez.common import load_levels, make_stepper, production_run

VARIANTS = ("cast32", "32/32/none", "32/32/constant", "32/32/profile", "64/32/none",
            "64/32/profile")
BLOCKS = ("zeta", "delta", "T", "lnps")


def block_rms(x, K):
    """Global RMS of each prognostic block (a real field from m >= 0 modes)."""
    p = cp.abs(x) ** 2
    p = (p[..., 0].sum(axis=1) + 2.0 * p[..., 1:].sum(axis=(1, 2))) / (4.0 * math.pi)
    rows = (slice(0, K), slice(K, 2 * K), slice(2 * K, 3 * K), slice(3 * K, 3 * K + 1))
    return {b: math.sqrt(float(p[r].mean())) for b, r in zip(BLOCKS, rows)}


def budget(run, args):
    from tropoi.temporal.tendencies.held_suarez import equilibrium_temperature
    from tools.fp32_held_suarez.solver import REFERENCES, reference
    K, x = run.cfg.nlev, run.stepper.state
    root = math.sqrt(4.0 * math.pi)
    T = cp.asnumpy(run.model.sh.inv_transform_batch(x[2 * K:3 * K])) if hasattr(
        run.model.sh, "inv_transform_batch") else cp.asnumpy(
        cp.stack([run.model.sh.inv_transform(c).real for c in x[2 * K:3 * K]]))
    q = cp.asnumpy(run.model.sh.inv_transform(x[3 * K]).real)
    mean_t, mean_q = (cp.asnumpy(x[r, 0, 0].real) / root for r in (slice(2 * K, 3 * K), 3 * K))
    dt2 = cp.asnumpy(cp.abs(run.stepper.state - run.stepper.x_prev)[2 * K:, 0, 0]) / root
    out = {"step_change_of_global_mean": {"T_K_median": float(np.median(dt2[:K])),
                                          "lnps": float(dt2[K])}}
    for name in REFERENCES:
        tb, qb = reference(run, name)
        out[name] = {
            "max_abs_T": float(np.abs(T - tb[:, None]).max()),
            "max_abs_lnps": float(np.abs(q - qb).max()),
            "fp32_spacing_of_mean_T_K_median": float(np.median(
                np.spacing(np.abs((mean_t - tb) * root).astype(np.float32)) / root)),
            "fp32_spacing_of_mean_lnps": float(np.spacing(np.float32(abs((mean_q - qb) * root)))
                                               / root)}
    lat = np.asarray(run.model.grid.point_latitudes.get())
    sig = np.asarray(run.model.sigma.full_levels_array())
    teq = equilibrium_temperature(lat[None], sig[:, None] * 1e5, run.cfg.forcing)
    out["T_eq(lat, sigma), not implemented"] = {"max_abs_T": float(np.abs(T - teq).max())}
    return out


def steperror(run, args):
    """RMS over ``--samples`` starting states, 40 steps apart, of
    X_variant - X_fp64 after one step, and of the FP64 change over that step."""
    K, ref = run.cfg.nlev, make_stepper(run, "64/64/profile")
    others = {n: make_stepper(run, n) for n in ("64/64/none", *VARIANTS)}
    total = {n: {b: 0.0 for b in BLOCKS} for n in ("change", "production", *others)}
    mean = {n: {"T_K": 0.0, "lnps": 0.0} for n in ("production", *others)}
    degree = {n: 0.0 for n in ("change", *others)}
    for _ in range(args.samples):
        for _ in range(40):
            ref.step()
        prev, curr = ref.x_prev, ref.state
        run.stepper._x_prev, run.stepper._x_curr = prev, curr
        ref.step()
        run.stepper.step()
        new = ref.state

        def add(name, d):
            for b, v in block_rms(d, K).items():
                total[name][b] += v * v
            if name in degree:
                p = cp.abs(d) ** 2
                degree[name] = degree[name] + cp.asnumpy(
                    p[..., 0] + 2.0 * p[..., 1:].sum(axis=-1)).reshape(3 * K + 1, -1)
            if name in mean:
                m = cp.asnumpy(d[2 * K:, 0, 0].real) / math.sqrt(4.0 * math.pi)
                mean[name]["T_K"] += float((m[:K] ** 2).mean())
                mean[name]["lnps"] += float(m[K] ** 2)
        add("change", new - prev)
        add("production", run.stepper.state - new)
        for name, st in others.items():
            st.set_levels(prev, curr)
            st.step()
            add(name, st.state - new)
    rms = {n: {b: math.sqrt(v / args.samples) for b, v in d.items()} for n, d in total.items()}
    means = {n: {b: math.sqrt(v / args.samples) for b, v in d.items()} for n, d in mean.items()}
    spectra = {n: {b: np.sqrt(p[r].mean(axis=0) / args.samples / (4 * math.pi)).tolist()
                   for b, r in (("zeta", slice(0, K)), ("delta", slice(K, 2 * K)),
                                ("T", slice(2 * K, 3 * K)), ("lnps", slice(3 * K, 3 * K + 1)))}
               for n, p in degree.items()}
    return {"samples": args.samples, "rms": rms, "rms_of_global_mean": means,
            "rms_by_degree": spectra}


def divergence(run, args):
    """RMS distance from the FP64 trajectory. Controls: FP64 started from the
    same state rounded to FP32 anomalies, and the production code itself."""
    K, spd = run.cfg.nlev, run.cfg.steps_per_day
    ref = make_stepper(run, "64/64/profile")
    others = {n: make_stepper(run, n) for n in VARIANTS}
    control = others["64/64 from the rounded state"] = make_stepper(run, "64/64/profile")
    rounded = others["32/32/profile"]
    control.set_levels(rounded.x_prev, rounded.state)
    others["production"] = run.stepper
    every = spd // 4
    out = {"hours": [], "distance": {n: [] for n in others}}
    for i in range(1, args.days * spd + 1):
        ref.step()
        for st in others.values():
            st.step()
        if i in (1, 5, 15) or i % every == 0:
            x = ref.state
            out["hours"].append(i * 24 / spd)
            for n, st in others.items():
                out["distance"][n].append(block_rms(st.state - x, K))
    zonal = ref.state
    out["fp64_rms_at_end"] = block_rms(zonal, K)
    return out


def integrals(model, coeffs):
    """Global mass, total energy and axial angular momentum per unit area."""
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
    return {"ps_Pa": math.fsum(w * ps), "energy": math.fsum(w * ps * energy) / 9.8,
            "angular_momentum": math.fsum(w * ps * momentum) / 9.8}


def adiabatic(run, args):
    """The same state continued without forcing, drag or hyperdiffusion."""
    f = dataclasses.replace(run.cfg.forcing, k_f=0.0, k_a=0.0, k_s=0.0)
    free = production_run(forcing=f, hyperdiffusion_efold_days=1e15)
    free.stepper._x_prev, free.stepper._x_curr = run.stepper.x_prev, run.stepper.state
    free.stepper._n = 1
    names = ("64/64/profile", *VARIANTS)
    sts = {"production": free.stepper, **{n: make_stepper(free, n) for n in names}}
    out = {n: [integrals(run.model, s.state)] for n, s in sts.items()}
    for _ in range(args.days * 4):
        for n, st in sts.items():
            for _ in range(run.cfg.steps_per_day // 4):
                st.step()
            out[n].append(integrals(run.model, st.state))
    return {"days_between_rows": 0.25, "series": out}


def climate(args):
    from tropoi.spatial.states.primitive_equations import PrimitiveEquationsStateError
    out = pathlib.Path(args.out).with_suffix("")
    run = production_run(out, state_every_days=100, checkpoint_every_days=200, keep_checkpoints=1)
    run.stepper.step()                              # the FP64 starting step
    run.stepper = make_stepper(run, args.variant)
    cp.cuda.Device().synchronize()
    t = time.perf_counter()
    doc = {"variant": args.variant, "failure": None}
    try:
        doc["result"] = run.run(until_day=args.days)
    except PrimitiveEquationsStateError as exc:
        doc["failure"] = str(exc)
    doc.update(wall_seconds=time.perf_counter() - t, step=run.step, config=run.config_sha256)
    return doc


def bench(run, args):
    names = args.variants.split(",")
    sts = {n: make_stepper(run, n) for n in names}

    def block(st, steps):
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        for _ in range(steps):
            st.step()
        cp.cuda.Device().synchronize()
        return (time.perf_counter() - t) / steps * 1e3
    for st in sts.values():
        block(st, 10)
    ms = {n: [] for n in names}
    for r in range(args.rounds):
        k = r % len(names)
        for n in names[k:] + names[:k]:
            ms[n].append(block(sts[n], args.block))
    launch = {}
    for n, st in sts.items():                       # host time to enqueue one step
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        for _ in range(5):
            st.step()
        launch[n] = (time.perf_counter() - t) / 5 * 1e3
        cp.cuda.Device().synchronize()
    return {"grid": args.grid, "block_steps": args.block, "ms_per_step": ms, "enqueue_ms": launch,
            "median_ms": {n: statistics.median(v) for n, v in ms.items()}}


def sustained(run, args):
    """One stepper alone: ms per step over consecutive 2 s windows, with the
    GPU clock and power read after each."""
    st = make_stepper(run, args.variant)
    query = ["nvidia-smi", "--query-gpu=clocks.sm,power.draw,utilization.gpu",
             "--format=csv,noheader,nounits"]
    rows = []
    for _ in range(8):
        n, t = 0, time.perf_counter()
        while time.perf_counter() - t < 2.0:
            for _ in range(50):
                st.step()
            cp.cuda.Device().synchronize()
            n += 50
        ms = (time.perf_counter() - t) / n * 1e3
        gpu = subprocess.run(query, capture_output=True, text=True).stdout.strip()
        rows.append({"ms": ms, "clock_MHz_power_W_utilization": gpu})
    return {"variant": args.variant, "windows": rows,
            "median_ms": statistics.median(r["ms"] for r in rows[1:])}


def trace(run, args):
    import cupyx.profiler
    st = make_stepper(run, args.variant)
    t = time.perf_counter()                         # bring the GPU to its running clocks
    while time.perf_counter() - t < 5.0:
        for _ in range(20):
            st.step()
        cp.cuda.Device().synchronize()
    with cupyx.profiler.profile():
        for _ in range(12):
            st.step()
        cp.cuda.Device().synchronize()
    return {"variant": args.variant, "steps": 12}


GRIDS = {"T42L20": {}, "T85L20": dict(l_max=86, retained_truncation=85, nlat=128, nlon=256),
         "T127L20": dict(l_max=128, retained_truncation=127, nlat=192, nlon=384)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("budget", "steperror", "divergence", "adiabatic", "climate",
                                     "bench", "sustained", "trace"))
    ap.add_argument("out")
    ap.add_argument("--checkpoint")
    ap.add_argument("--variant")
    ap.add_argument("--variants", default="production,cast32,64/64/profile,32/32/profile,64/32/profile")
    ap.add_argument("--days", type=int, default=20)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--block", type=int, default=60)
    ap.add_argument("--grid", default="T42L20", choices=GRIDS)
    args = ap.parse_args()
    t = time.perf_counter()
    if args.what == "climate":
        doc = climate(args)
    else:
        run = production_run(**GRIDS[args.grid])
        if args.grid == "T42L20":
            load_levels(run, args.checkpoint)
        else:
            run.stepper.step()
        doc = globals()[args.what](run, args)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    doc = {"what": args.what, "commit": head, "cupy": cp.__version__,
           "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
           "seconds": time.perf_counter() - t, **doc}
    pathlib.Path(args.out).write_text(json.dumps(doc, indent=1))
    print(args.what, args.variant or "", f"{doc['seconds']:.0f} s")


if __name__ == "__main__":
    main()
