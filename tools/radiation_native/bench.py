"""Performance of the native radiative transfer against the CuPy path.

    PYTHONPATH=src:tools/radiation_native python tools/radiation_native/bench.py fluxes CAPTURE [--source S] [--repeats N] [--json OUT]
    PYTHONPATH=src:tools/radiation_native python tools/radiation_native/bench.py compile [--json OUT]
    PYTHONPATH=src:tools/radiation_native python tools/radiation_native/bench.py step PRESET [--steps N] [--json OUT]
    PYTHONPATH=src:tools/radiation_native nsys profile -t cuda,nvtx -o R python tools/radiation_native/bench.py nvtx CAPTURE IMPL N

* ``fluxes``: one complete ``Radiation.fluxes`` call (reference, native
  bitwise mode, native fused mode), synchronized, median of ``--repeats``
  after two warm calls; each native kernel timed alone with CUDA events; the
  memory pool after a call from an empty pool.
* ``compile``: the native module's cold NVRTC compile (an empty CuPy cache
  in a subprocess) and a warm load (a second subprocess on that cache).
* ``step``: the complete primitive-equation step of a preset, uninstrumented,
  with the reference radiation and with the native fused radiation
  substituted for ``Radiation.fluxes``, from the same initial state; the end
  states are compared bit for bit.
* ``nvtx``: N calls of one implementation inside NVTX ranges, for Nsight
  Systems (kernel launches and synchronizations per call by differencing two
  values of N, as the P3 protocol does).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time


def _sync(cp):
    cp.cuda.Device().synchronize()


def _time(cp, fn, repeats):
    fn()
    fn()
    _sync(cp)
    out = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        _sync(cp)
        out.append(time.perf_counter() - t)
    return {"median_s": statistics.median(out), "min_s": min(out), "max_s": max(out),
            "n": repeats}


def _pool_after(cp, fn):
    pool = cp.get_default_memory_pool()
    _sync(cp)
    pool.free_all_blocks()
    base = pool.total_bytes()
    fn()
    _sync(cp)
    return pool.total_bytes() - base


def cmd_fluxes(a):
    import cupy as cp
    import gate
    from native_radiation import NativeRadiation
    info, cfg, rad, column, boundary, toa, mu0 = gate.load(a.capture, a.source)
    nat_b = NativeRadiation(rad, mode="per_point")
    nat_f = NativeRadiation(rad, mode="fused")
    calls = {"reference": lambda: rad.fluxes(column, boundary, toa_flux=toa, mu0=mu0),
             "native_per_point_mode": lambda: nat_b.fluxes(column, boundary, toa_flux=toa, mu0=mu0),
             "native_fused_mode": lambda: nat_f.fluxes(column, boundary, toa_flux=toa, mu0=mu0)}
    res = {"capture": a.capture, "source": rad.source,
           "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
           "cupy": cp.__version__, "columns": column.ncol, "layers": column.nlay,
           "lw_points": rad.longwave.n_points if rad.longwave else 0,
           "sw_points": rad.shortwave.n_points if rad.shortwave else 0, "fluxes_call": {},
           "memory_pool_bytes": {}}
    calls = {k: v for k, v in calls.items() if k in a.impls.split(",")}
    for name, fn in calls.items():
        res["fluxes_call"][name] = _time(cp, fn, a.repeats)
        res["memory_pool_bytes"][name] = _pool_after(cp, fn)
    # isolated kernels: wrap each RawKernel call with events
    import native_radiation as nr
    times: dict = {}
    real_module = nr.module

    class Timed:
        def __init__(self, fn, name):
            self.fn, self.name = fn, name

        def __call__(self, *args, **kw):
            s, e = cp.cuda.Event(), cp.cuda.Event()
            s.record()
            self.fn(*args, **kw)
            e.record()
            e.synchronize()
            times.setdefault(self.name, []).append(cp.cuda.get_elapsed_time(s, e) * 1e-3)

    class TimedModule:
        def __init__(self, m):
            self.m = m

        def get_function(self, name):
            return Timed(self.m.get_function(name), name)

    nr.module = lambda cap: TimedModule(real_module(cap))
    try:
        for _ in range(a.repeats + 2):
            nat_f.fluxes(column, boundary, toa_flux=toa, mu0=mu0)
    finally:
        nr.module = real_module
    res["kernels_fused_mode"] = {k: {"median_s": statistics.median(v[2 * (len(v) // (a.repeats + 2)):]),
                                     "calls_per_fluxes": len(v) // (a.repeats + 2)}
                                 for k, v in times.items()}
    print(json.dumps(res, indent=1))
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(res, indent=1))


_COMPILE_CHILD = r"""
import json, sys, time
t = time.perf_counter()
import cupy as cp
import native_radiation as nr
m = nr.module(int(sys.argv[1]))
for f in ("pt_rad_thermal", "pt_rad_stellar", "pt_rad_sum_points"):
    m.get_function(f)
cp.cuda.Device().synchronize()
print(json.dumps({"seconds": time.perf_counter() - t}))
"""


def cmd_compile(a):
    import cupy as cp
    out = {"device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
           "cupy": cp.__version__, "nvrtc": list(cp.cuda.nvrtc.getVersion()), "runs": []}
    env = dict(os.environ)
    with tempfile.TemporaryDirectory() as cache:
        env["CUPY_CACHE_DIR"] = cache
        base = subprocess.run([sys.executable, "-c", "import cupy, time"], env=env,
                              capture_output=True, text=True)
        for label in ("cold", "warm", "warm"):
            r = subprocess.run([sys.executable, "-c", _COMPILE_CHILD, str(a.layers)], env=env,
                               capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(r.stderr)
            out["runs"].append({label: json.loads(r.stdout.strip().splitlines()[-1])["seconds"]})
        del base
    out["note"] = ("seconds from the start of the child (import of cupy and the glue "
                   "included) to the three kernels being loaded; cold = empty CuPy cache")
    print(json.dumps(out, indent=1))
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(out, indent=1))


def _state_hash(run):
    import hashlib
    import cupy as cp
    sd = run.stepper.state_dict()
    h = hashlib.sha256()
    for k in ("x_curr", "x_prev"):
        v = sd.get(k)
        if v is not None:
            h.update(cp.asnumpy(v).tobytes())
    ts = run.coupling.surface_temperature
    if ts is not None:
        h.update(cp.asnumpy(ts).tobytes())
    return h.hexdigest()


def cmd_step(a):
    import cupy as cp
    from native_radiation import NativeRadiation
    from tropoi.run.radiative.config import PRESETS
    from tropoi.run.radiative.experiment import RadiativeRun
    cfg = PRESETS[a.preset]()
    if json.loads(a.set):
        cfg = cfg.with_(**json.loads(a.set))
    res = {"preset": a.preset, "overrides": json.loads(a.set), "config_sha256": cfg.sha256(),
           "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
           "cupy": cp.__version__, "steps": a.steps, "warm": a.warm, "runs": {}}
    for impl in ("reference", "native", "reference", "native"):
        with tempfile.TemporaryDirectory() as tmp:
            run = RadiativeRun(cfg, pathlib.Path(tmp) / "run", allow_dirty=True,
                               log=lambda s: None)
            if impl == "native":
                rad = run.coupling.physics.radiation
                rad.fluxes = NativeRadiation(rad, mode="fused").fluxes
            for _ in range(a.warm):
                run.stepper.step()
            _sync(cp)
            t = time.perf_counter()
            for _ in range(a.steps):
                run.stepper.step()
            _sync(cp)
            dt = (time.perf_counter() - t) / a.steps
            pool = cp.get_default_memory_pool().total_bytes()
            entry = res["runs"].setdefault(impl, {"s_per_step": [], "state_sha256": set(),
                                                  "pool_bytes": []})
            entry["s_per_step"].append(dt)
            entry["state_sha256"].add(_state_hash(run))
            entry["pool_bytes"].append(pool)
            del run
            cp.get_default_memory_pool().free_all_blocks()
    for v in res["runs"].values():
        v["state_sha256"] = sorted(v["state_sha256"])
    res["end_state_bitwise"] = (res["runs"]["reference"]["state_sha256"]
                                == res["runs"]["native"]["state_sha256"]
                                and len(res["runs"]["native"]["state_sha256"]) == 1)
    print(json.dumps(res, indent=1))
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(res, indent=1))


def cmd_nvtx(a):
    import cupy as cp
    from cupyx.profiler import time_range
    import gate
    from native_radiation import NativeRadiation
    info, cfg, rad, column, boundary, toa, mu0 = gate.load(a.capture)
    fn = rad.fluxes if a.impl == "reference" else NativeRadiation(rad, mode=a.impl).fluxes
    for _ in range(3):
        fn(column, boundary, toa_flux=toa, mu0=mu0)
    _sync(cp)
    with time_range(f"{a.impl}-x{a.n}"):
        for _ in range(a.n):
            with time_range("fluxes"):
                fn(column, boundary, toa_flux=toa, mu0=mu0)
        _sync(cp)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fluxes")
    f.add_argument("capture")
    f.add_argument("--source")
    f.add_argument("--repeats", type=int, default=7)
    f.add_argument("--impls", default="reference,native_per_point_mode,native_fused_mode")
    f.add_argument("--json")
    c = sub.add_parser("compile")
    c.add_argument("--layers", type=int, default=40)
    c.add_argument("--json")
    s = sub.add_parser("step")
    s.add_argument("preset")
    s.add_argument("--steps", type=int, default=36)
    s.add_argument("--warm", type=int, default=6)
    s.add_argument("--set", default="{}", help="JSON configuration overrides")
    s.add_argument("--json")
    n = sub.add_parser("nvtx")
    n.add_argument("capture")
    n.add_argument("impl", choices=("reference", "per_point", "fused"))
    n.add_argument("n", type=int)
    a = ap.parse_args(argv)
    {"fluxes": cmd_fluxes, "compile": cmd_compile, "step": cmd_step, "nvtx": cmd_nvtx}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
