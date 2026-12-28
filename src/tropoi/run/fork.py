"""Forking a new run from another run's checkpoint.

``tropoi run EXPERIMENT ... --fork-from PARENT/checkpoints/checkpoint-sN.npz``
starts a *new trajectory* from the complete restart state of another run:
both leapfrog levels, the ground, the held fluxes and their schedule, the
accumulators, the daily series and the counters. It claims nothing about the
parent's later trajectory, compares nothing with it, and may run on another
commit, in another environment and past the parent's end. Reproducing the
parent bit for bit is ``--continue-from`` (:mod:`tropoi.run.continuation`),
whose conditions do not apply here and are not changed by it.

What is still required is that the state means what it says. The integrity
checks are the ones of a continuation
(:class:`~tropoi.run.continuation.ParentCheckpoint`). The configuration may
differ, except in what the saved arrays are laid out on or spaced by
(:data:`STATE_FIELDS` and the ground's cells): a leapfrog state is two levels
one ``dt`` apart, so ``dt`` is one of those. The spherical-harmonic evaluator
may differ too: both use the same coefficients.

What describes the parent's experiment and not its state is dropped when it no
longer applies, and the record lists it (``restarted``): the held fluxes and
the budgets since the last sample when the physics or the numerics changed,
the time means when those or their window changed. Everything else must be found
unchanged in the fork's first checkpoint. Quantities this code tracks and
the parent's did not start from their defaults and are listed as well.

``fork.json`` in the run directory, copied into the capsule and its
metadata, classifies the run. The directory's name ends in
``-fork-<first 8 digits of the checkpoint's SHA-256>``, so that a fork never
shares a directory or a capsule with the run that starts at time zero.
"""
from __future__ import annotations

import json
import pathlib
from typing import Optional

from tropoi.run.continuation import (_TRAJECTORY_META, ContinuationError, ParentCheckpoint,
                                     _file_sha256, _same_array, environment_difference,
                                     numerical_difference)

__all__ = ["FORK_RECORD", "STATE_FIELDS", "ForkCheckpoint", "checkpoint_sha256", "fork_directory", "load_fork",
           "require_same_fork"]

FORK_RECORD = "fork.json"
FORK_SCHEMA = "palintropos.run-fork/1"

#: Configuration fields a restart state cannot be separated from: the basis
#: and the grids its arrays are on, and the spacing of its two time levels.
STATE_FIELDS = ("schema", "l_max", "retained_truncation", "nlat", "nlon", "vertical", "dt")
#: Fields that decide how a run ends or began, not how a state evolves.
_WINDOW_FIELDS = frozenset({"days", "mean_last_days", "stop"})
_INITIAL_FIELDS = frozenset({"initial", "perturbation_wind", "perturbation_lmax", "seed"})
HELD_FLUXES = "held radiative fluxes"


def _ground(config: dict):
    """What the saved ground arrays are laid out on: no surface, a slab, or
    the cells of a conductive ground (its materials may change)."""
    surface = config.get("surface")
    if surface is None:
        return None
    if surface.get("kind") != "conductive":
        return "slab"
    return ["conductive", surface.get("mesh"), [s.get("bottom") for s in surface["strata"]]]


def checkpoint_sha256(checkpoint) -> str:
    checkpoint = pathlib.Path(checkpoint)
    if not checkpoint.is_file():
        raise ContinuationError(f"{checkpoint}: no such checkpoint")
    return _file_sha256(checkpoint)


def fork_directory(run_dir, checkpoint) -> pathlib.Path:
    """The directory of the fork of ``run_dir``'s experiment from ``checkpoint``."""
    run_dir = pathlib.Path(run_dir)
    return run_dir.with_name(f"{run_dir.name}-fork-{checkpoint_sha256(checkpoint)[:8]}")


def require_same_fork(capsule, checkpoint) -> None:
    """Refuse an existing capsule that was forked from another checkpoint
    (the digits in its name are never trusted alone)."""
    from tropoi.representation.archive.trop import Trop
    with Trop(capsule) as trop:
        recorded = (trop.metadata.get("fork") or {}).get("checkpoint_sha256")
    if recorded != checkpoint_sha256(checkpoint):
        raise ContinuationError(f"{capsule} holds another run (forked from {recorded}); "
                                "choose another --out, or move it aside")


def load_fork(run_dir) -> Optional[dict]:
    """The fork record of a run directory, or None for any other run."""
    path = pathlib.Path(run_dir) / FORK_RECORD
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _added(mine, parent, where: str) -> list[str]:
    """The entries of ``mine`` that ``parent`` lacks. Any other difference,
    at any depth of nested dictionaries, is an error."""
    if isinstance(mine, dict) and isinstance(parent, dict):
        lost = sorted(set(parent) - set(mine))
        if lost:
            raise ContinuationError(f"the fork lost the parent's {where}: {lost}")
        out = [f"{where}/{k}" for k in sorted(set(mine) - set(parent))]
        for k in sorted(parent):
            out += _added(mine[k], parent[k], f"{where}/{k}")
        return out
    if json.dumps(mine, sort_keys=True) != json.dumps(parent, sort_keys=True):
        raise ContinuationError(f"the fork does not start from the parent's {where}")
    return []


class ForkCheckpoint(ParentCheckpoint):
    """A parent checkpoint whose integrity and configuration were verified,
    to start a new trajectory from. Nothing is written."""

    def _check_config(self, config: dict) -> None:
        mine, parent = json.loads(json.dumps(config)), json.loads(json.dumps(self.config))
        fixed = [k for k in STATE_FIELDS if mine.get(k) != parent.get(k)]
        if fixed or _ground(mine) != _ground(parent):
            what = [f"{k} ({parent.get(k)!r} -> {mine.get(k)!r})" for k in fixed]
            if _ground(mine) != _ground(parent):
                what.append(f"the ground's cells ({_ground(parent)} -> {_ground(mine)})")
            raise ContinuationError("the saved state cannot be used on another grid or with "
                                    "another step; these differ: " + ", ".join(what))
        differ = numerical_difference(mine, parent)
        self.config_differences = {k: [parent.get(k), mine.get(k)] for k in differ}
        #: whether the equations or the numerics changed, not only the length
        self.modified = bool(set(differ) - _WINDOW_FIELDS - _INITIAL_FIELDS)
        self.new_means = self.modified or bool(set(differ) & _WINDOW_FIELDS)
        self.restarted = [*([HELD_FLUXES, "budgets since the last sample"]
                            if self.modified else []),
                          *(["time means"] if self.new_means else [])]

    def _admit(self, code: dict, environment: dict) -> str:
        self.code, self.environment = dict(code), dict(environment)
        return "fork"

    @property
    def radiation_first_state(self) -> int:
        return max(self.step - 1, 0) if self.modified else super().radiation_first_state

    def start_arrays(self) -> dict:
        """The parent's arrays that the fork starts from."""
        return {k: v for k, v in self.arrays.items()
                if not (self.modified and k.startswith("radiation_"))
                and not (self.new_means and k.startswith("sum_"))}

    def check_start(self, arrays: dict, meta: dict) -> list[str]:
        """Require the fork's first checkpoint to hold the parent's whole
        restart state, less what was restarted; returns the metadata entries
        the parent lacks."""
        expected = self.start_arrays()
        if set(arrays) != set(expected):
            raise ContinuationError(f"the fork's first checkpoint holds {sorted(arrays)}, "
                                    f"it should hold {sorted(expected)}")
        for name in sorted(arrays):
            problem = _same_array(arrays[name], self.arrays[name])
            if problem:
                raise ContinuationError(f"the fork does not start from the parent's {name}: "
                                        f"{problem}")
        out = []
        for part in ("scheme", "dt", "t", "step"):
            if part in self.meta["stepper"]:
                _added(meta["stepper"].get(part), self.meta["stepper"][part], f"stepper/{part}")
        # the rest of "stepper" and "transform" name the numerics, not the
        # state; the record carries both runs'
        skip = {"stepper", "transform"}
        if self.new_means:
            skip |= {"count"}
        if self.modified:
            skip |= {"coupling", "boundary_layer", "energy_prev", "substrate_prev",
                     "sample_step"}
        for key in _TRAJECTORY_META:
            if key in skip:
                continue
            if key in self.meta:
                out += _added(meta.get(key), self.meta[key], key)
            elif meta.get(key) is not None:
                out.append(key)
        return out

    def record(self) -> dict:
        doc = super().record()
        del doc["reference"]           # nothing is compared with the parent
        return dict(
            doc, schema=FORK_SCHEMA, classification="new trajectory (fork)",
            verified_replay=False, config_differences=self.config_differences,
            restarted=self.restarted, parent_code=doc.pop("code"),
            parent_environment=doc.pop("environment"), code=self.code,
            environment=self.environment,
            environment_differences=environment_difference(self.parent_environment,
                                                           self.environment),
            note="A new trajectory from the parent's restart state. It is not a replay and "
                 "was not compared with the parent's later outputs. The daily series before "
                 "this step are the parent's, and so is what the time means had accumulated "
                 "by then unless 'restarted' lists them.")
