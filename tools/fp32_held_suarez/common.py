"""Builds the Held-Suarez T42L20 run (configuration of hs-T42L20-prod-002) and
its steppers for the precision study."""
from __future__ import annotations

import dataclasses
import pathlib
import tempfile

import cupy as cp
import numpy as np


def production_run(run_dir=None, days: int = 1200, **changes):
    from tropoi.run.held_suarez.config import production_config
    from tropoi.run.held_suarez.experiment import HeldSuarezRun
    cfg = dataclasses.replace(production_config("hs-T42L20-prod-002", dt=720.0),
                              damping_scheme="centred", days=days, **changes)
    run_dir = run_dir or pathlib.Path(tempfile.mkdtemp()) / "run"
    return HeldSuarezRun(cfg, run_dir, allow_dirty=True, log=lambda s: None)


def load_levels(run, checkpoint):
    """Put both time levels of a checkpoint of this configuration into the stepper."""
    with np.load(checkpoint) as z:
        prev, curr = z["x_prev"], z["x_curr"]
    st = run.stepper
    st._x_prev, st._x_curr = cp.asarray(prev), cp.asarray(curr)
    st._n, st._t = max(st._n, 1), max(st._t, st.dt)


def make_stepper(run, name: str):
    """``production``; ``cast32`` (the production step's own code in FP32); or
    ``STATE/GRID/REFERENCE``, for example ``32/32/profile``."""
    if name == "production":
        return run.stepper
    if name == "cast32":
        from tools.fp32_held_suarez.cast import CastStepper
        return CastStepper(run)
    from tools.fp32_held_suarez.solver import PrecisionStepper
    s, g, ref = name.split("/")
    return PrecisionStepper(run, state=f"float{s}", grid=f"float{g}", ref=ref)
