"""Post-#100 performance baseline and CUDA-graph feasibility probe (T4).

Measurements only: nothing in ``src/`` is changed, and no measured path is
modified except by the wrappers this tool installs on its own scratch runs.
Run from the repository root with ``PYTHONPATH=src:.``, one process per
(mode, case), so that no instrumentation leaks into a timing:

    python tools/colab/post100_baseline.py OUT MODE CASE

MODE

* ``bare``: ``stepper.step()`` alone, warmed, 3 repeats synchronized at their
  ends, then the same steps synchronized one by one (radiation and other steps
  separated). Delegates to ``pe_profile.throughput`` without its production
  loop.
* ``experiment``: experiment throughput through the runner's own ``run()``
  loop, which adds what an experiment does besides stepping: the per-day
  finiteness check and state validation, daily statistics, saved states and
  checkpoints. Two passes on fresh scratch runs:

  1. **uninstrumented**, at the configuration's own output cadence: wall
     time per step and per simulated day (the figure a user waits for);
  2. **attributed**, with saved states and checkpoints forced every day so
     that each event is measured: each runner phase is bracketed by device
     synchronizations. The cost of any other cadence follows from the
     per-event figures. Attribution only, never a throughput.

* ``sync``, ``nvtx``, ``cprofile``, ``reductions``: ``pe_profile``'s modes on
  this tool's cases (``PE_PROFILE_FINE=1`` adds labels inside the tendency).
* ``graph``: the CUDA-graph feasibility probe (see ``graph_probe``).

CASE

=================  =========================================================
``hs-t21l20``      Held–Suarez run-002 configuration, T21 (32 x 64), dt 1200 s
``hs-t42l20``      the same at T42 (64 x 128), dt 720 s
``hs-t85l20``      the same at T85 (128 x 256), dt 360 s
``earth-t21``      ``earth-gray-dry`` heated, T21L25, dt 1200 s
``earth-t42``      the same at T42, dt 600 s
``earth-t85``      the same at T85 (128 x 256), dt 300 s
``mars-bl-t21``    ``dev-mars-gray-flat-bl``: gray radiation and the FHZ06
                   boundary layer, no k-tables needed, T21, dt 600 s
``mars-bl-t42``    the same at T42, dt 300 s
``thai-ck-t21``    ``dev-thai-ben2-ck``: correlated-k and the boundary layer,
                   T21L40 (needs ``TROPOI_OPACITY_PATH``)
=================  =========================================================
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import linecache
import os
import pathlib
import sys
import time
import traceback

sys.path[:0] = ["src", "."]
_spec = importlib.util.spec_from_file_location("pe_profile", "tools/colab/pe_profile.py")
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)
rp = pp.rp

T85 = {"l_max": 86, "retained_truncation": 85, "nlat": 128, "nlon": 256}
T42 = {"l_max": 43, "retained_truncation": 42, "nlat": 64, "nlon": 128}
STEPS = {"hs": 40, "earth": 36, "mars": 36, "thai": 36}


def config(case: str, **cadence):
    """(kind, config) of a case; ``cadence`` overrides the output cadence."""
    if case.startswith("hs-"):
        res = {"hs-t21l20": (22, 32, 64, 1200.0), "hs-t42l20": (43, 64, 128, 720.0),
               "hs-t85l20": (86, 128, 256, 360.0)}[case]
        cfg = pp._hs(*res)
        cad = {k: v for k, v in cadence.items() if hasattr(cfg, k)}
        return "hs", dataclasses.replace(cfg, **cad)
    from tropoi.run.radiative.config import PRESETS
    if case.startswith("earth-"):
        kind, res = "earth", case.split("-")[1]
        cfg = rp.config("earth", "t21")
        if res == "t42":
            cfg = cfg.with_(experiment_id=cfg.experiment_id + "-t42", dt=600.0, **T42)
        elif res == "t85":
            cfg = cfg.with_(experiment_id=cfg.experiment_id + "-t85", dt=300.0, **T85)
    elif case.startswith("mars-bl-"):
        kind, res = "mars", case.split("-")[2]
        cfg = PRESETS["dev-mars-gray-flat-bl"]()
        if res == "t42":
            cfg = cfg.with_(experiment_id=cfg.experiment_id + "-t42", dt=300.0, **T42)
    elif case == "thai-ck-t21":
        kind, cfg = "thai", PRESETS["dev-thai-ben2-ck"]()
    else:
        raise SystemExit(f"unknown case {case}")
    if cadence:
        cfg = cfg.with_(**cadence)
    return kind, cfg


def build(case: str, run_dir: pathlib.Path, **cadence):
    kind, cfg = config(case, **cadence)
    if kind == "hs":
        from tropoi.run.held_suarez.experiment import HeldSuarezRun
        run = HeldSuarezRun(cfg, run_dir, allow_dirty=True, log=lambda s: None)
        run.coupling = None
    else:
        from tropoi.run.radiative.experiment import RadiativeRun
        run = RadiativeRun(cfg, run_dir, allow_dirty=True, log=lambda s: None)
    return run, kind


def scratch(out: pathlib.Path, case: str, what: str) -> pathlib.Path:
    return out / "scratch" / f"{case}-{what}-{time.time_ns()}"


def sync():
    pp.sync()


# ------------------------------------------------------------------ bare
def _bare(run, steps) -> dict:
    """pe_profile.throughput without its production loop."""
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
    flags = pp.radiation_flag(run)
    per, rad = [], []
    for _ in range(steps):
        n = len(flags)
        sync()
        t = time.perf_counter()
        st.step()
        sync()
        per.append(time.perf_counter() - t)
        rad.append(len(flags) > n)
    out = {"bare_seconds_per_step_repeats": repeats, "bare_seconds_per_step": sorted(repeats)[1],
           "synced_per_step_seconds": per,
           "memory_pool_total_bytes": int(cp.get_default_memory_pool().total_bytes())}
    if any(rad):
        r = [t for t, f in zip(per, rad) if f]
        o = [t for t, f in zip(per, rad) if not f]
        out["synced_radiation_steps"] = {"count": len(r), "mean_seconds": sum(r) / len(r)}
        out["synced_other_steps"] = {"count": len(o), "mean_seconds": sum(o) / max(len(o), 1)}
    return out


# ------------------------------------------------------------ experiment
def _days(spd: int, minimum_steps: int = 144) -> int:
    return max(1, -(-minimum_steps // spd))


def experiment(out, case, steps) -> dict:
    # 1. uninstrumented, the configuration's own cadence
    run, kind = build(case, scratch(out, case, "experiment"))
    doc = pp.describe(run, case)
    spd = run.cfg.steps_per_day
    days = _days(spd)
    doc["cadence"] = {k: getattr(run.cfg, k, None)
                      for k in ("state_every_days", "checkpoint_every_days")}
    run.run(until_day=1)                                   # warm-up day
    sync()
    t = time.perf_counter()
    run.run(until_day=1 + days)
    sync()
    wall = time.perf_counter() - t
    doc["uninstrumented"] = {"days": days, "steps": days * spd,
                             "seconds_per_step": wall / (days * spd),
                             "seconds_per_simulated_day": wall / days,
                             "simulated_days_per_wall_hour": 3600.0 * days / wall}

    # 2. attributed: every event every day, each phase bracketed by syncs
    run2, _ = build(case, scratch(out, case, "experiment-attributed"),
                    state_every_days=1, checkpoint_every_days=1)
    run2.run(until_day=1)
    sync()
    acc: dict[str, list] = {}
    depth = [0]

    def wrap(obj, name, label):
        """Time the outermost wrapped call only (a checkpoint's own file
        writes are part of the checkpoint, not saved-state writes)."""
        fn = getattr(obj, name)

        def timed(*a, **k):
            if depth[0]:
                return fn(*a, **k)
            depth[0] += 1
            sync()
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                sync()
                depth[0] -= 1
                row = acc.setdefault(label, [0, 0.0])
                row[0] += 1
                row[1] += time.perf_counter() - t0
        setattr(obj, name, timed)

    wrap(run2.stepper, "step", "step")
    wrap(run2, "_sample", "daily_sample")
    wrap(run2, "_write_checkpoint", "checkpoint")
    wrap(run2.model, "validate_state", "validate_state")
    mod = sys.modules[type(run2).__module__]
    if hasattr(mod, "atomic_write_bytes"):
        wrap(mod, "atomic_write_bytes", "saved_state_write")
    sync()
    t = time.perf_counter()
    run2.run(until_day=1 + days)
    sync()
    wall2 = time.perf_counter() - t
    phases = {k: {"calls": c, "total_seconds": s, "mean_seconds": s / c,
                  "seconds_per_simulated_day": s / days} for k, (c, s) in acc.items()}
    accounted = sum(s for _, s in acc.values())
    doc["attributed"] = {"days": days, "wall_seconds": wall2, "phases": phases,
                         "unattributed_seconds_per_simulated_day": (wall2 - accounted) / days,
                         "note": "every phase synchronized; saved states and checkpoints "
                                 "forced daily; attribution only"}
    return doc


# --------------------------------------------------------------- graph
SYNC_NAMES = {"get", "item", "asnumpy", "tolist", "float", "bool", "int", "synchronize"}


def sync_census(run, steps: int = 3) -> dict:
    """Call sites in ``src/`` that may force a device-to-host transfer during
    a step: CuPy ``get``/``item``/``asnumpy``/``tolist`` and builtin
    ``float``/``bool``/``int`` on lines that mention CuPy arrays. Heuristic: a
    builtin call cannot be tied to its argument, so every site is listed with
    its source line for review."""
    root = str(pathlib.Path("src").resolve())
    sites: dict[str, int] = {}

    def prof(frame, event, arg):
        if event != "c_call" or getattr(arg, "__name__", "") not in SYNC_NAMES:
            return
        f = frame
        while f is not None and not f.f_code.co_filename.startswith(root):
            f = f.f_back
        if f is None:
            return
        key = f"{f.f_code.co_filename[len(root) + 1:]}:{f.f_lineno} {arg.__name__}"
        sites[key] = sites.get(key, 0) + 1
    sys.setprofile(prof)
    try:
        for _ in range(steps):
            run.stepper.step()
    finally:
        sys.setprofile(None)
    sync()
    out = []
    for key, n in sorted(sites.items(), key=lambda kv: -kv[1]):
        path, rest = key.split(":", 1)
        line = linecache.getline(str(pathlib.Path(root) / path), int(rest.split()[0])).strip()
        out.append({"site": key, "calls_per_step": n / steps, "source": line})
    return {"steps": steps, "candidate_sites": out}


def _state(run) -> dict:
    """Every evolving array this tool knows of, as device copies."""
    st = run.stepper
    s = {"x_prev": st._x_prev.copy(), "x_curr": st._x_curr.copy()}
    c = getattr(run, "coupling", None)
    if c is not None and getattr(c, "surface_temperature", None) is not None:
        s["surface_temperature"] = c.surface_temperature.copy()
    return s


def _load(run, state: dict, t: float, n: int) -> None:
    st = run.stepper
    st._x_prev = state["x_prev"].copy()
    st._x_curr = state["x_curr"].copy()
    st._t, st._n = t, n
    if "surface_temperature" in state:
        run.coupling.surface_temperature = state["surface_temperature"].copy()


def _compare(a: dict, b: dict) -> dict:
    import cupy as cp
    out = {}
    for k in a:
        x, y = a[k], b[k]
        diff = cp.abs(x - y)
        scale = float(cp.abs(x).max()) or 1.0
        out[k] = {"bitwise_equal": bool(cp.array_equal(x, y)),
                  "values_differing": int((x != y).sum()), "values": int(x.size),
                  "max_abs_difference": float(diff.max()),
                  "max_abs_difference_over_max_abs": float(diff.max()) / scale}
    return out


def graph_probe(out, case, steps) -> dict:
    """Can one leapfrog step be captured as a CUDA graph and replayed so that
    the *simulation* advances correctly?

    1. A sync census of three eager steps (``sync_census``).
    2. Capture of one step on a non-blocking stream, inside a private memory
       pool that was pre-filled by one eager step under the same pool, so the
       capture should need no ``cudaMalloc``. The step's two state buffers are
       rebound to static input buffers before capture, and the capture ends
       with copies of the step's outputs back into those buffers, so that each
       replay reads the previous replay's result (ping-pong by copy). A failed
       capture records the exception and the ``src/`` frame where it arose.
    3. Equivalence: from one recorded state, ``steps`` eager steps against
       ``steps`` replays, every evolving array compared (bitwise and as a
       relative difference), plus a check that every replay changed the state
       (a replay that rewrote the same input would not). The host clock
       (``t``, step count) is advanced by the tool after each replay; a step
       that reads ``t`` on the device side has it frozen at capture time, so a
       time-dependent input shows up here as a difference.
    4. Timing: the same steps eager and replayed, synchronized at the ends.

    Restrictions recorded, not resolved: physics state the tool does not
    know of (held fluxes, schedule counters, budget accumulators), schedules
    with an interval > 1 (one graph per phase would be needed) and host-side
    diagnostics inside a step.
    """
    import cupy as cp
    run, kind = build(case, scratch(out, case, "graph"))
    doc = pp.describe(run, case)
    st = run.stepper
    for _ in range(6):
        st.step()
    sync()
    doc["census"] = sync_census(run)
    coupling = getattr(run, "coupling", None)
    doc["restrictions"] = {
        "lagged_terms": [type(t).__name__ for t in getattr(st, "lagged_terms", ())],
        "radiation_interval": getattr(run.cfg, "radiation_interval", None),
        "coupling_state_known_to_probe": ["surface_temperature"] if coupling is not None else [],
        "coupling_attributes": sorted(k for k in vars(coupling)) if coupling is not None else []}

    start, t0, n0 = _state(run), st._t, st._n
    # eager timing, then the eager reference (per-step checks), from one state
    sync()
    t = time.perf_counter()
    for _ in range(steps):
        st.step()
    sync()
    eager_seconds = time.perf_counter() - t
    _load(run, start, t0, n0)
    seq_eager = []
    for _ in range(steps):
        st.step()
        seq_eager.append(float(cp.abs(st._x_curr).sum()))
    sync()
    eager_end, eager_t = _state(run), st._t
    doc["eager"] = {"seconds_per_step": eager_seconds / steps, "t_end": eager_t}

    # capture
    _load(run, start, t0, n0)
    pool = cp.cuda.MemoryPool()
    stream = cp.cuda.Stream(non_blocking=True)
    cap = {"captured": False}
    malloc_during_capture = [0]

    class Hook(cp.cuda.MemoryHook):
        name = "graph_probe"

        def alloc_preprocess(self, **kw):
            malloc_during_capture[0] += 1
    try:
        with cp.cuda.using_allocator(pool.malloc), stream:
            P, C = st._x_prev, st._x_curr                 # static inputs (fresh copies)
            st.step()                                     # pre-fill the private pool, eager
            stream.synchronize()
            _load(run, start, t0, n0)
            cp.copyto(P, start["x_prev"])
            cp.copyto(C, start["x_curr"])
            st._x_prev, st._x_curr = P, C
            stream.synchronize()
            with Hook():
                stream.begin_capture()
                try:
                    st.step()
                    cp.copyto(P, st._x_prev)
                    cp.copyto(C, st._x_curr)
                finally:
                    graph = stream.end_capture()
        cap.update(captured=True, malloc_during_capture=malloc_during_capture[0])
    except Exception as exc:                               # noqa: BLE001
        tb = traceback.extract_tb(exc.__traceback__)
        root = str(pathlib.Path("src").resolve())
        frames = [f"{f.filename[len(root) + 1:]}:{f.lineno} {f.line}"
                  for f in tb if f.filename.startswith(root)]
        cap.update(error=repr(exc), src_frames=frames[-6:])
        doc["capture"] = cap
        return doc
    doc["capture"] = cap

    # replay from the same start
    _load(run, start, t0, n0)
    cp.copyto(P, start["x_prev"])
    cp.copyto(C, start["x_curr"])
    if "surface_temperature" in start:
        run.coupling.surface_temperature = start["surface_temperature"].copy()
    st._x_prev, st._x_curr = P, C
    unchanged, seq_graph = 0, []
    stream.synchronize()
    with stream:
        for _ in range(steps):
            before = C.copy()
            graph.launch(stream)
            st._t += st.dt
            st._n += 1
            if bool(cp.array_equal(before, C)):
                unchanged += 1
            seq_graph.append(float(cp.abs(C).sum()))
    stream.synchronize()
    graph_end = {"x_prev": P.copy(), "x_curr": C.copy()}
    if "surface_temperature" in start:
        graph_end["surface_temperature"] = run.coupling.surface_temperature.copy()
    doc["equivalence"] = {
        "steps": steps, "replays_that_left_the_state_unchanged": unchanged,
        "per_step_abs_sum_equal": [a == b for a, b in zip(seq_eager, seq_graph)].count(True),
        "first_differing_step": next((i for i, (a, b) in enumerate(zip(seq_eager, seq_graph))
                                      if a != b), None),
        "end_state": _compare(eager_end, graph_end), "t_end": st._t,
        "t_matches_eager": st._t == eager_t,
        "note": "surface_temperature is rebound by the coupling outside the captured "
                "buffers; a graph that advances it would need it in a static buffer too"}

    # timing (no per-replay checks)
    stream.synchronize()
    t = time.perf_counter()
    with stream:
        for _ in range(steps):
            graph.launch(stream)
    stream.synchronize()
    doc["replay"] = {"seconds_per_step": (time.perf_counter() - t) / steps,
                     "private_pool_bytes": int(pool.total_bytes())}
    doc["speedup_eager_over_replay"] = doc["eager"]["seconds_per_step"] / doc["replay"]["seconds_per_step"]
    return doc


# ------------------------------------------------------------------ main
def _pe_mode(mode):
    def run_mode(out, case, steps):
        run, kind = build(case, scratch(out, case, mode))
        doc = pp.describe(run, case)
        doc.update(pp.MODES[mode](run, kind, steps))
        return doc
    return run_mode


def bare(out, case, steps) -> dict:
    run, _ = build(case, scratch(out, case, "bare"))
    return {**pp.describe(run, case), **_bare(run, steps)}


MODES = {"bare": bare, "experiment": experiment, "graph": graph_probe,
         **{m: _pe_mode(m) for m in ("sync", "nvtx", "cprofile", "reductions")}}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out, mode, case = pathlib.Path(argv[0]), argv[1], argv[2]
    out.mkdir(parents=True, exist_ok=True)
    kind = case.split("-")[0]
    steps = int(os.environ.get("PE_PROFILE_STEPS", STEPS[kind]))
    t = time.perf_counter()
    doc = {"mode": mode, "steps": steps, **MODES[mode](out, case, steps)}
    doc["tool_wall_seconds"] = time.perf_counter() - t
    (out / f"{case}-{mode}.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str))
    for key in ("text", "tottime", "cumulative"):
        if key in doc:
            (out / f"{case}-{mode}-{key}.txt").write_text(doc[key])
    print(json.dumps({k: v for k, v in doc.items()
                      if k in ("case", "mode", "bare_seconds_per_step", "uninstrumented",
                               "capture", "equivalence", "replay", "speedup_eager_over_replay",
                               "synchronized_seconds_per_step")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
