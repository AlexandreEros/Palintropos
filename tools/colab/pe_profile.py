"""Post-R2 performance baseline of the primitive-equation solver (T4).

Measures, for representative primitive-equation runs, where a step's time
goes: spectral transforms, dynamics, physics, kernel launches,
synchronizations, pool allocations, reductions and Python orchestration.
It changes nothing in the package; run it from the repository root of a
clean checkout with ``PYTHONPATH=src:.``.

    python tools/colab/pe_profile.py OUT MODE CASE

MODE (one process per mode, so that no instrumentation leaks into a
timing):

* ``throughput``: uninstrumented. Bare ``stepper.step()`` over 3 repeats of
  ``--steps`` steps (synchronized at the ends only); then the same steps
  synchronized one by one (per-step distribution; radiation and
  non-radiation steps of THAI separated); then the production loop
  (``run.run``) over whole days, which adds the runner's sampling and
  checkpoints.
* ``sync``: component attribution, each labelled call bracketed by device
  synchronizations (tools/colab/radiative_pilot.py's Recorder), plus CuPy
  memory-pool allocations per label. Serializes the stream: attribution
  only, never a throughput.
* ``reductions``: every CuPy reduction call site (``sum``, ``max``, ...)
  per step, with its array shape, found with ``sys.setprofile``.
* ``nvtx``: NVTX ranges, with the CUDA profiler started and stopped around
  the measured steps only; run under
  ``nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi``.
* ``cprofile``: host time per Python function.

CASE: ``hs-t42l20`` (Held–Suarez run 002 configuration), ``hs-t21l20``,
``hs-t85l20`` (dynamical-core resolution sweep), ``earth-t21``,
``earth-t42`` (gray, heated), ``thai-ck-t21`` (correlated-k, boundary
layer; needs TROPOI_OPACITY_PATH).
"""
from __future__ import annotations

import collections
import dataclasses
import importlib.util
import json
import os
import pathlib
import sys
import time

sys.path[:0] = ["src", "."]
_spec = importlib.util.spec_from_file_location("rp", "tools/colab/radiative_pilot.py")
rp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp)

STEPS = {"hs": 40, "earth": 36, "thai": 36}


def _hs(l_max, nlat, nlon, dt):
    """Run 002's composition (docs/validation/held-suarez-public/
    RECONSTRUCTED-INVOCATION.json) on the general PE driver, with the
    current default transform evaluator, at a profiling resolution."""
    from tropoi.cli.compose import expand, to_config
    doc = json.loads(pathlib.Path("docs/validation/held-suarez-public/"
                                  "RECONSTRUCTED-INVOCATION.json").read_text())
    cfg = dataclasses.replace(to_config(*expand(doc["argv"])),
                              experiment_id="hs-T42L20-prod-002", transform_backend="separable")
    if l_max != 43:
        cfg = dataclasses.replace(cfg, experiment_id=f"hs-profile-l{l_max}", l_max=l_max,
                                  retained_truncation=l_max - 1, nlat=nlat, nlon=nlon, dt=dt,
                                  hyperdiffusion_reference_degree=l_max - 1)
    return cfg


def build(case: str, run_dir: pathlib.Path):
    """(run, kind) for a case, on a scratch run directory."""
    if case.startswith("hs-"):
        from tropoi.run.radiative.experiment import RadiativeRun
        cfg = {"hs-t42l20": lambda: _hs(43, 64, 128, 720.0),
               "hs-t21l20": lambda: _hs(22, 32, 64, 1200.0),
               "hs-t85l20": lambda: _hs(86, 128, 256, 360.0)}[case]()
        return RadiativeRun(cfg, run_dir, allow_dirty=True, log=lambda s: None), "hs"
    from tropoi.run.radiative.experiment import RadiativeRun
    from tropoi.run.radiative.config import PRESETS
    if case.startswith("earth-"):
        cfg = rp.config("earth", case.split("-")[1])
        kind = "earth"
    elif case == "thai-ck-t21":
        cfg = PRESETS["dev-thai-ben2-ck"]()
        kind = "thai"
    else:
        raise SystemExit(f"unknown case {case}")
    return RadiativeRun(cfg, run_dir, allow_dirty=True, log=lambda s: None), kind


def sync():
    import cupy as cp
    cp.cuda.Device().synchronize()


def describe(run, case) -> dict:
    cfg = run.cfg
    return {"case": case, "experiment_id": cfg.experiment_id, "config_sha256": cfg.sha256(),
            "l_max": cfg.l_max, "retained": getattr(cfg, "retained_truncation", None),
            "nlat": cfg.nlat, "nlon": cfg.nlon, "nlev": run.model.nlev, "dt": cfg.dt,
            "steps_per_day": cfg.steps_per_day, "code": run.code, "device": rp.device()}


def radiation_flag(run):
    """A list that records, per call of Radiation.fluxes, that it ran."""
    calls = []
    rad = getattr(getattr(getattr(run, "coupling", None), "physics", None), "radiation", None)
    if rad is not None:
        fn = rad.fluxes

        def fluxes(*a, **k):
            calls.append(1)
            return fn(*a, **k)
        rad.fluxes = fluxes
    return calls


# -------------------------------------------------------------- throughput
def throughput(run, kind, steps, fresh=None) -> dict:
    import cupy as cp
    st = run.stepper
    for _ in range(6):
        st.step()
    sync()
    repeats = []
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(steps):
            st.step()
        sync()
        repeats.append((time.perf_counter() - t) / steps)
    flags = radiation_flag(run)
    per_step, with_rad = [], []
    for _ in range(steps):
        n = len(flags)
        sync()
        t = time.perf_counter()
        st.step()
        sync()
        per_step.append(time.perf_counter() - t)
        with_rad.append(len(flags) > n)
    out = {"bare_seconds_per_step_repeats": repeats,
           "bare_seconds_per_step": sorted(repeats)[1],
           "synced_per_step_seconds": per_step,
           "memory_pool_total_bytes": int(cp.get_default_memory_pool().total_bytes()),
           "memory_pool_used_bytes": int(cp.get_default_memory_pool().used_bytes())}
    if any(with_rad):
        r = [t for t, f in zip(per_step, with_rad) if f]
        n = [t for t, f in zip(per_step, with_rad) if not f]
        out["synced_radiation_steps"] = {"count": len(r), "mean_seconds": sum(r) / len(r)}
        out["synced_other_steps"] = {"count": len(n), "mean_seconds": sum(n) / max(len(n), 1)}
    # production loop: whole days through the runner (samples, checkpoints),
    # on a fresh run whose first day (through run.run) is the warm-up
    prod = fresh()
    spd = prod.cfg.steps_per_day
    prod.run(until_day=1)
    sync()
    days = 1 if spd >= 60 else 2
    t = time.perf_counter()
    prod.run(until_day=1 + days)
    sync()
    out["production_loop"] = {"days": days, "steps": days * spd,
                              "seconds_per_step": (time.perf_counter() - t) / (days * spd)}
    return out


# ------------------------------------------------------------- sync + allocs
class AllocHook:
    """CuPy memory-pool allocations (and real cudaMallocs) per open label."""

    def __init__(self, rec):
        import cupy
        rec_ = rec

        class Hook(cupy.cuda.MemoryHook):
            name = "pe_profile_alloc"

            def __init__(self):
                self.by = collections.defaultdict(lambda: [0, 0, 0])

            def malloc_preprocess(self, **kw):        # a pool allocation
                row = self.by[rec_.names[-1] if rec_.names else "top"]
                row[0] += 1
                row[1] += kw["mem_size"]

            def alloc_preprocess(self, **kw):         # a real cudaMalloc
                self.by[rec_.names[-1] if rec_.names else "top"][2] += 1

        self.hook = Hook()


def instrument(run, rec) -> list:
    model, stepper = run.model, run.stepper
    done = []
    spaces = {id(model.sh): model.sh}
    ps = getattr(model, "_ps", None)
    if ps is not None and getattr(ps, "sh", None) is not None:
        spaces[id(ps.sh)] = ps.sh
    for sh in spaces.values():
        for name, label in (("transform", "transform.analysis.scalar"),
                            ("transform_batch", "transform.analysis.batch"),
                            ("inv_transform", "transform.synthesis.scalar"),
                            ("inv_transform_batch", "transform.synthesis.batch")):
            if rec.patch(sh, name, label, by_caller=True):
                done.append(f"{type(sh).__name__}.{name}")
    if rec.patch(model.so, "vector_curl_div_spectral_batch", "transform.vector_curl_div",
                 by_caller=True):
        done.append("so.vector_curl_div_spectral_batch")
    rec.patch(stepper, "tendency", "dynamics.tendency")
    rec.patch(stepper.solver, "advance", "dynamics.implicit_solve")
    coupling = getattr(run, "coupling", None)
    if coupling is not None:
        rec.patch(coupling.physics, "compute", "physics.radiation_and_boundary")
        rec.patch(coupling.physics, "adjust", "physics.convection")
        rec.patch(coupling.physics.radiation, "fluxes", "physics.radiation.fluxes")
        import tropoi.temporal.tendencies.boundary_layer as tbl
        for name in ("implicit_column_diffusion", "monin_obukhov_diffusivity_profile",
                     "boundary_layer_depth", "diffusivity_profile", "exchange_coefficient"):
            if hasattr(tbl, name):
                setattr(tbl, name, rec.wrap("bl." + name, getattr(tbl, name)))

    def label(t, i, what):
        try:
            return f"{what}." + t.signature()["kind"]
        except Exception:                                       # noqa: BLE001
            return f"{what}.{type(t).__name__}{i}"
    for attr in ("lagged_terms", "explicit_terms"):
        terms = getattr(stepper, attr, ())
        setattr(stepper, attr, tuple(rp._Term(t, rec.wrap(label(t, i, "term"), t.__call__))
                                     for i, t in enumerate(terms)))
    dampers = getattr(stepper, "dampers", None)
    if dampers:
        try:
            stepper.dampers = tuple(rp._Term(d, rec.wrap(label(d, i, "damper"), d.__call__))
                                    for i, d in enumerate(dampers))
        except AttributeError:
            pass
    rec.patch(stepper, "step", "step")
    if os.environ.get("PE_PROFILE_FINE"):
        # finer labels inside the dynamics tendency (and the drag heating,
        # which shares the spectral derivatives); module functions are
        # patched where the tendency module looks them up
        import tropoi.temporal.tendencies.primitive_equations as tpe
        for name in ("column_mass_tendency", "interface_sigma_dot", "omega_over_p",
                     "vertical_advection", "hydrostatic_geopotential"):
            if hasattr(tpe, name):
                setattr(tpe, name, rec.wrap("sigma." + name, getattr(tpe, name)))
                done.append("sigma." + name)
        # the native column operators (candidate 2), looked up on their module
        try:
            import tropoi.spatial.sigma_native as native
        except ImportError:
            native = None
        if native is not None:
            for name in ("grid_operators", "hydrostatic_geopotential"):
                setattr(native, name, rec.wrap("sigma.native_" + name, getattr(native, name)))
                done.append("sigma.native_" + name)
        for name in ("_stack_derivs", "_inv_laplacian"):
            if rec.patch(model, name, "tendency." + name):
                done.append("tendency." + name)
    return done


def component_profile(run, kind, steps) -> dict:
    import cupy as cp
    rec = rp.Recorder("sync")
    done = instrument(run, rec)
    for _ in range(6):
        run.stepper.step()
    hook = AllocHook(rec).hook
    rec.enabled = True
    sync()
    t0 = time.perf_counter()
    with hook:
        for _ in range(steps):
            run.stepper.step()
    sync()
    wall = time.perf_counter() - t0
    rec.enabled = False
    step = rec.stats.get("step", [1, 1.0, 1.0])
    labels = {k: {"calls_per_step": c / steps, "inclusive_ms_per_step": 1e3 * inc / steps,
                  "exclusive_ms_per_step": 1e3 * exc / steps,
                  "exclusive_fraction_of_step": exc / step[1]}
              for k, (c, inc, exc) in sorted(rec.stats.items(), key=lambda kv: -kv[1][2])}
    allocs = {k: {"pool_allocations_per_step": v[0] / steps,
                  "pool_bytes_per_step": v[1] / steps, "cuda_mallocs": v[2]}
              for k, v in sorted(hook.by.items(), key=lambda kv: -kv[1][0])}
    doc = {"instrumented": done, "labels": labels, "allocations": allocs,
           "synchronized_seconds_per_step": step[1] / step[0], "wall_seconds": wall,
           "transforms_by_caller": rp.transforms_by_caller(
               {k: {"calls_per_step": v["calls_per_step"],
                    "inclusive_ms_per_step": v["inclusive_ms_per_step"]}
                for k, v in labels.items()})}
    doc["text"] = rp.table({"labels": {k: {"calls_per_step": v["calls_per_step"],
                                           "inclusive_ms_per_step": v["inclusive_ms_per_step"],
                                           "exclusive_ms_per_step": v["exclusive_ms_per_step"]}
                                       for k, v in labels.items()},
                            "transforms_by_caller": doc["transforms_by_caller"],
                            "synchronised_seconds_per_step": doc["synchronized_seconds_per_step"]})
    return doc


# --------------------------------------------------------------- reductions
REDUCTIONS = {"sum", "max", "min", "mean", "any", "all", "prod", "argmax", "argmin",
              "cumsum", "var", "std", "nansum", "dot", "vdot", "einsum", "matmul",
              "tensordot", "inner", "searchsorted"}


def reduction_sites(run, kind, steps) -> dict:
    import cupy as cp
    for _ in range(6):
        run.stepper.step()
    sites = collections.Counter()
    shapes = {}
    root = str(pathlib.Path("src").resolve())

    def prof(frame, event, arg):
        if event != "c_call":
            return
        name = getattr(arg, "__name__", "")
        if name not in REDUCTIONS:
            return
        obj = getattr(arg, "__self__", None)
        if not (isinstance(obj, cp.ndarray)
                or str(getattr(arg, "__module__", "") or "").startswith("cupy")
                or type(obj).__module__.startswith("cupy")):
            return
        f = frame
        while f is not None and not f.f_code.co_filename.startswith(root):
            f = f.f_back
        where = "?" if f is None else f"{f.f_code.co_filename[len(root) + 1:]}:{f.f_lineno}"
        key = f"{where} .{name}"
        sites[key] += 1
        shapes.setdefault(key, list(obj.shape) if isinstance(obj, cp.ndarray) else None)
    sys.setprofile(prof)
    try:
        for _ in range(steps):
            run.stepper.step()
    finally:
        sys.setprofile(None)
    sync()
    return {"method_reductions_per_step": [
        {"site": k, "calls_per_step": n / steps, "first_shape": shapes[k]}
        for k, n in sites.most_common()]}


# ----------------------------------------------------------------- nvtx
def nvtx(run, kind, steps) -> dict:
    import cupy as cp
    rec = rp.Recorder("nvtx")
    instrument(run, rec)
    for _ in range(6):
        run.stepper.step()
    sync()
    rec.enabled = True
    cp.cuda.profiler.start()
    t = time.perf_counter()
    for _ in range(steps):
        run.stepper.step()
    sync()
    cp.cuda.profiler.stop()
    return {"captured_steps": steps, "wall_seconds_instrumented": time.perf_counter() - t}


def cprofile(run, kind, steps) -> dict:
    import cProfile
    import io
    import pstats
    for _ in range(6):
        run.stepper.step()
    sync()
    prof = cProfile.Profile()
    t = time.perf_counter()
    prof.enable()
    for _ in range(steps):
        run.stepper.step()
    sync()
    prof.disable()
    out = {"wall_seconds": time.perf_counter() - t}
    for key in ("tottime", "cumulative"):
        buf = io.StringIO()
        pstats.Stats(prof, stream=buf).sort_stats(key).print_stats(50)
        out[key] = buf.getvalue()
    return out


MODES = {"throughput": throughput, "sync": component_profile, "reductions": reduction_sites,
         "nvtx": nvtx, "cprofile": cprofile}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out, mode, case = pathlib.Path(argv[0]), argv[1], argv[2]
    out.mkdir(parents=True, exist_ok=True)
    run, kind = build(case, out / "scratch" / f"{case}-{mode}-{int(time.time())}")
    steps = int(os.environ.get("PE_PROFILE_STEPS", STEPS[kind]))   # override: smoke tests
    doc = {"mode": mode, **describe(run, case), "steps": steps}
    extra = {}
    if mode == "throughput":
        extra["fresh"] = lambda: build(case, out / "scratch" / f"{case}-production-{int(time.time())}")[0]
    doc.update(MODES[mode](run, kind, steps, **extra))
    (out / f"{case}-{mode}.json").write_text(json.dumps(doc, indent=1, sort_keys=True))
    if "text" in doc:
        (out / f"{case}-{mode}.txt").write_text(doc["text"] + "\n")
    for key in ("tottime", "cumulative"):
        if key in doc:
            (out / f"{case}-{mode}-{key}.txt").write_text(doc[key])
    print(json.dumps({k: v for k, v in doc.items()
                      if k not in ("text", "tottime", "cumulative", "labels", "allocations",
                                   "synced_per_step_seconds", "method_reductions_per_step",
                                   "transforms_by_caller")}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
