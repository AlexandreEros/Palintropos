"""Forking a new run from another run's checkpoint.

``tropoi run EXPERIMENT ... --fork-from PARENT/checkpoints/checkpoint-sN.npz``
starts a *new trajectory* from the complete restart state of another run:
both leapfrog levels, the ground, the held fluxes and their schedule, the
accumulators, the daily series and the counters. It claims nothing about the
parent's later trajectory, compares nothing with it, and may run on another
commit, in another environment and past the parent's end. Reproducing the
parent bit for bit is ``--continue-from`` (:mod:`tropoi.run.continuation`),
whose conditions do not apply here and are not changed by it.

What is still required is that the state means what it says: the integrity
checks and the equality of the numerical configuration are the ones of a
continuation (:class:`~tropoi.run.continuation.ParentCheckpoint`), and the
fork's first checkpoint must hold every array and every piece of trajectory
metadata of the parent's, unchanged. Quantities this code tracks and the
parent's did not start from their defaults and are listed in the record.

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
                                     _file_sha256, _same_array, environment_difference)

__all__ = ["FORK_RECORD", "ForkCheckpoint", "checkpoint_sha256", "fork_directory", "load_fork",
           "require_same_fork"]

FORK_RECORD = "fork.json"
FORK_SCHEMA = "palintropos.run-fork/1"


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

    def _admit(self, code: dict, environment: dict) -> str:
        self.code, self.environment = dict(code), dict(environment)
        return "fork"

    def check_start(self, arrays: dict, meta: dict) -> list[str]:
        """Require the fork's first checkpoint to hold the parent's whole
        restart state; returns the metadata entries the parent lacks."""
        if set(arrays) != set(self.arrays):
            raise ContinuationError(f"the fork's first checkpoint holds {sorted(arrays)}, "
                                    f"its parent's {sorted(self.arrays)}")
        for name in sorted(arrays):
            problem = _same_array(arrays[name], self.arrays[name])
            if problem:
                raise ContinuationError(f"the fork does not start from the parent's {name}: "
                                        f"{problem}")
        out = []
        for key in _TRAJECTORY_META:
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
            verified_replay=False, parent_code=doc.pop("code"),
            parent_environment=doc.pop("environment"), code=self.code,
            environment=self.environment,
            environment_differences=environment_difference(self.parent_environment,
                                                           self.environment),
            note="A new trajectory from the parent's restart state. It is not a replay and "
                 "was not compared with the parent's later outputs. The daily series before "
                 "this step, and what the time means had accumulated by then, are the "
                 "parent's.")
