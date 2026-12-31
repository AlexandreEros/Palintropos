"""Where a radiative run spends its step, from a checkpoint of that run.

    python tools/mars_precision/profile_step.py CHECKPOINT OUT.json --mode MODE [--precision P] [--steps N] [--without PART]

Run from the repository root with ``PYTHONPATH=src:.``. CHECKPOINT is a kept
checkpoint of a radiative run, with its run directory around it. Modes (one
process each, so that no instrumentation leaks into a timing):

* ``bare``: ms per step, three repeats of N steps, synchronized at the ends only.
  ``--without convection|boundary_layer`` leaves that part out: the difference
  from the full step is its cost with nothing synchronized inside.
* ``sync``: every labelled call between device synchronizations. Attribution
  only: it serializes the stream, and the labels include their own launches.
* ``host``: cProfile of the host.

The labels are those of tools/colab/pe_profile.py, plus the parts of the
coupling, the ground and the boundary layer.
"""
from __future__ import annotations

import argparse
import cProfile
import importlib.util
import inspect
import io
import json
import pathlib
import pstats
import sys
import tempfile
import time

sys.path[:0] = ["src", "."]


def _module(path):
    spec = importlib.util.spec_from_file_location(pathlib.Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(checkpoint: pathlib.Path, scratch: str, precision, without):
    from tropoi.run.radiative.config import RadiativeConfig
    from tropoi.run.radiative.experiment import RadiativeRun
    parent = checkpoint.parents[1]
    cfg = RadiativeConfig.from_dict(json.loads((parent / "config.json").read_text())["config"])
    changes = {"hold_mass": True, "precision": precision}
    if without:
        changes[without] = None
    options = dict(allow_dirty=True, log=lambda s: None, fork_from=checkpoint)
    if "terrain" in inspect.signature(RadiativeRun.__init__).parameters:
        options["terrain"] = parent / "terrain"
    return RadiativeRun(cfg.with_(**changes), pathlib.Path(scratch) / "run", **options)


def fine_labels(pp):
    """Extend pe_profile's instrumentation with the parts of the physics."""
    import tropoi.spatial.sigma_coordinate as sigma
    import tropoi.temporal.column_coupling as coupling
    base = pp.instrument

    def instrument(run, rec):
        done = base(run, rec)
        c = run.coupling
        rec.patch(c, "columns", "coupling.columns")
        rec.patch(c, "_lowest_wind_speed", "coupling.lowest_wind")
        if c.exchange is not None:
            rec.patch(c.exchange, "step", "coupling.ground")
            rec.patch(c.exchange._stepper, "step", "coupling.ground.substrate")
        coupling.accumulate_substrate_budget = rec.wrap(
            "coupling.substrate_budget", coupling.accumulate_substrate_budget)
        sigma.hydrostatic_geopotential = rec.wrap("bl.hydrostatic", sigma.hydrostatic_geopotential)
        if run.boundary_layer is not None:
            rec.patch(run.boundary_layer, "_winds", "bl.winds")
        rec.patch(run.model, "_truncate", "truncate", by_caller=True)
        if getattr(run.stepper, "_mass", None) is not None:
            rec.patch(run.stepper._mass, "apply", "mass_fixer")
        return done
    pp.instrument = instrument


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--mode", choices=("bare", "sync", "host"), required=True)
    ap.add_argument("--precision", choices=("double", "mixed", "single"), default="double")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--without", choices=("convection", "boundary_layer"))
    a = ap.parse_args(argv)
    pp = _module("tools/colab/pe_profile.py")
    with tempfile.TemporaryDirectory(dir=a.out.parent) as scratch:
        run = build(a.checkpoint.resolve(), scratch, a.precision, a.without)
        doc = {"mode": a.mode, "steps": a.steps, "without": a.without, "precision": a.precision,
               **pp.describe(run, a.checkpoint.name)}
        if a.mode == "sync":
            fine_labels(pp)
            doc.update(pp.component_profile(run, "radiative", a.steps))
            print(doc["text"])
        else:
            for _ in range(6):
                run.stepper.step()
            pp.sync()
        if a.mode == "bare":
            times = []
            for _ in range(3):
                t = time.perf_counter()
                for _ in range(a.steps):
                    run.stepper.step()
                pp.sync()
                times.append(1e3 * (time.perf_counter() - t) / a.steps)
            doc["ms_per_step"] = times
            print(a.precision, "without", a.without, "ms/step", [round(t, 2) for t in times])
        if a.mode == "host":
            profile = cProfile.Profile()
            profile.enable()
            for _ in range(a.steps):
                run.stepper.step()
            pp.sync()
            profile.disable()
            text = io.StringIO()
            pstats.Stats(profile, stream=text).sort_stats("tottime").print_stats(40)
            doc["text"] = text.getvalue()
            print(doc["text"][:6000])
        a.out.write_text(json.dumps(doc, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
