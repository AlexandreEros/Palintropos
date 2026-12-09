"""Whole-step trajectory hashes of primitive-equation runs (bitwise gates).

Builds a case, takes ``--warm`` steps, then ``--steps`` more, and writes the
SHA-256 of the stepper's two time levels (and of every array in the column
coupling's state, when there is one) after each phase. Running it on two
checkouts in the same environment (same GPU, same CuPy) and comparing the
hashes is the bitwise trajectory gate of a change that must not alter the
arithmetic. It imports only what is on ``main``; run it from the repository
root of the checkout under test with ``PYTHONPATH=src:.``:

    python tools/colab/pe_trajectory.py OUT.json CASE [--warm 6] [--steps 72]

CASE: ``hs-t42l20`` (Held–Suarez run 002 configuration, centred damping),
``earth-t21`` (gray dry, heated, frictional heating on), ``thai-ck-t21``
(correlated-k, boundary layer; needs TROPOI_OPACITY_PATH).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys
import tempfile
import time

sys.path[:0] = ["src", "."]


def _pilot():
    spec = importlib.util.spec_from_file_location("rp", "tools/colab/radiative_pilot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(case: str, run_dir: pathlib.Path):
    if case == "hs-t42l20":
        from tropoi.run.held_suarez.config import production_config
        from tropoi.run.held_suarez.experiment import HeldSuarezRun
        cfg = dataclasses.replace(production_config("hs-T42L20-prod-002", dt=720.0),
                                  damping_scheme="centred")
        run = HeldSuarezRun(cfg, run_dir, allow_dirty=True, log=lambda s: None)
        run.coupling = None
        return run
    from tropoi.run.radiative.experiment import RadiativeRun
    from tropoi.run.radiative.config import PRESETS
    if case == "earth-t21":
        cfg = _pilot().config("earth", "t21")
    elif case == "thai-ck-t21":
        cfg = PRESETS["dev-thai-ben2-ck"]()
    else:
        raise SystemExit(f"unknown case {case}")
    return RadiativeRun(cfg, run_dir, allow_dirty=True, log=lambda s: None)


def _arrays(obj, prefix=""):
    """(name, array) for every NumPy/CuPy array in a nested state dict."""
    if isinstance(obj, dict):
        for k in sorted(obj):
            yield from _arrays(obj[k], f"{prefix}{k}/")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _arrays(v, f"{prefix}{i}/")
    elif hasattr(obj, "dtype") and hasattr(obj, "shape"):
        yield prefix.rstrip("/"), obj


def digest(run) -> dict:
    import numpy as np
    st = run.stepper
    out = {"step": st.step_count}
    parts = {"x_prev": st.x_prev, "x_curr": st.state}
    coupling = getattr(run, "coupling", None)
    if coupling is not None and hasattr(coupling, "state_dict"):
        for name, a in _arrays(coupling.state_dict()):
            parts[f"coupling/{name}"] = a
    total = hashlib.sha256()
    for name in sorted(parts):
        a = parts[name]
        a = a.get() if hasattr(a, "get") else np.asarray(a)
        h = hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
        out[name] = h
        # The held radiative fluxes entered the coupling state with #99.
        # They get their own entries but stay out of "all", so "all" keeps
        # one meaning across trees from before and after that change.
        if not name.startswith("coupling/radiation/"):
            total.update(name.encode() + h.encode())
    out["all"] = total.hexdigest()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("case")
    ap.add_argument("--warm", type=int, default=6)
    ap.add_argument("--steps", type=int, default=72)
    args = ap.parse_args(argv)
    import cupy as cp
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True).stdout.strip())
    with tempfile.TemporaryDirectory() as tmp:
        run = build(args.case, pathlib.Path(tmp) / "run")
        t = time.perf_counter()
        for _ in range(args.warm):
            run.stepper.step()
        warm = digest(run)
        for _ in range(args.steps):
            run.stepper.step()
        cp.cuda.Device().synchronize()
        doc = {"case": args.case, "head": head, "dirty": dirty, "config_sha256": run.cfg.sha256(),
               "cupy": cp.__version__,
               "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
               "warm": args.warm, "steps": args.steps,
               "after_warm": warm, "after_steps": digest(run),
               "seconds": time.perf_counter() - t}
    pathlib.Path(args.out).write_text(json.dumps(doc, indent=1))
    print(json.dumps({"case": args.case, "head": head[:7],
                      "after_steps": doc["after_steps"]["all"][:16]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
