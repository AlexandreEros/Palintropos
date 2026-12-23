"""Continuing a checkpointed run from another run's checkpoint.

``tropoi run EXPERIMENT ... --continue-from PARENT/checkpoints/checkpoint-sN.npz``
starts a new run directory from a checkpoint of another run and continues
it exactly. PARENT is a run directory or the ``.trop`` capsule of a finished run
(:mod:`tropoi.run.parent_files`). The parent's configuration and checkpoint are never modified.

What has to agree, and why
--------------------------
* **Integrity.** The checkpoint is read with
  :func:`~tropoi.run.held_suarez.checkpoint.read_checkpoint`, which verifies
  its schema, the SHA-256 of every array and ``meta_sha256``. The parent's
  ``config.json`` must hash to its recorded ``config_sha256``, which must be
  the checkpoint's.
* **Numerics.** The new configuration must equal the parent's once the
  observation fields (:data:`OBSERVATION_FIELDS`) and the name are left
  out. Observation fields decide what is written and when; the step never
  reads them. Any field not listed counts as numerical, so a missing
  entry can only cause a refusal. ``config_sha256`` itself is unchanged and
  is recorded as provenance.
* **Code.** The same commit continues as a resume would, but only when both
  sides are identified: a recorded commit and a tree known to be clean, and
  only while it stays so: resuming such a continuation with modified or
  other code is refused (it may start a new continuation instead). Any
  other case (another commit, a modified tree, or code whose commit or
  state is unknown) is admitted only as a *verified replay* (owner ruling,
  16 Dec 2026). The checkpoint's recorded computational environment must
  equal the current one, when the replay starts and again whenever it is
  resumed. The run must not go past the parent's last checkpoint. Every
  array the two runs both write, every parent checkpoint in the interval
  included, must be identical bit for bit; the replay writes a checkpoint
  at each of the parent's, whatever its own checkpoint cadence. The first difference stops the
  run. Such a replay establishes equivalence for that trajectory and
  interval only, not between the two commits in general.
* **Reference inventory.** At admission ``parent.json`` records which
  parent outputs a verified replay must be compared with: the SHA-256 of
  each parent checkpoint after the start, and the names of the parent's
  state files, sample files (native ground fields, radiative fluxes) and
  whole-run files. A required reference that is missing or
  changed later is a failure, never a skipped comparison.

Whatever the basis, every coincident output is compared with the parent's
(:class:`ReferenceComparison`), and the evidence is kept in
``verification.json`` next to ``parent.json``.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Optional

import numpy as np

from tropoi.representation.archive.trop import SUFFIX, is_trop
from tropoi.run.parent_files import (DirectoryFiles, ParentFilesError, parent_files,
                                     run_of)

__all__ = ["OBSERVATION_FIELDS", "ContinuationError", "ParentCheckpoint", "numerical_difference",
           "environment_difference", "ReferenceComparison", "PARENT_RECORD",
           "VERIFICATION_RECORD", "FINAL_FILES"]

PARENT_RECORD = "parent.json"
VERIFICATION_RECORD = "verification.json"
PARENT_SCHEMA = "palintropos.run-parent/1"

#: Configuration fields that only choose what is written and when, per
#: configuration schema. Audited for the radiative runner at the commit
#: that introduced this module: ``model.py`` and ``column_coupling.py``
#: read none of them, and ``experiment.py`` reads them only to schedule
#: writes and to prune. ``tests/test_continuation.py`` continues a run
#: with all four changed at once and requires the parent's bits.
OBSERVATION_FIELDS: dict[str, frozenset] = {
    "palintropos.radiative.config/1": frozenset(
        {"state_every_days", "state_every_steps", "radiation_every_steps",
         "checkpoint_every_days", "keep_checkpoints"}),
}
_NAME_FIELDS = frozenset({"experiment_id"})

#: Checkpoint metadata that describes the trajectory and must therefore be
#: identical in a replay. The rest (configuration hash, code, environment,
#: the array manifest and its digest) legitimately differ.
_TRAJECTORY_META = ("day", "stepper", "coupling", "sample_step", "boundary_layer", "count",
                    "series", "energy_prev", "substrate_prev", "transform", "rng_state")


class ContinuationError(RuntimeError):
    """A continuation that cannot be admitted, or a replay that diverged."""


#: Whole-run files compared when a continuation reaches its parent's end.
FINAL_FILES = ("series.json", "means.npz")


def _identified(code: dict) -> bool:
    """Whether ``code`` names a commit and a tree known to be clean. Only
    then can two identities establish that the code is the same."""
    return bool(code.get("git_commit")) and code.get("git_dirty") is False


def _describe(code: dict) -> str:
    if not code.get("git_commit"):
        return "an unidentified source"
    dirty = code.get("git_dirty")
    tag = " (modified)" if dirty else (" (state unknown)" if dirty is None else "")
    return f"commit {code['git_commit']}{tag}"


def environment_difference(recorded: dict, current: dict) -> list[str]:
    """The environment keys whose values differ (sorted)."""
    keys = sorted(set(recorded) | set(current))
    return [k for k in keys if recorded.get(k) != current.get(k)]


def _canonical_sha256(config: dict) -> str:
    text = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _open(run):
    try:
        return parent_files(run)
    except ParentFilesError as exc:
        raise ContinuationError(str(exc)) from None


def checkpoint_bytes(path) -> bytes:
    """A checkpoint file, from a run directory or from inside a capsule."""
    path = pathlib.Path(path).resolve()
    if is_trop(path):
        found = _open(path).checkpoints()
        raise ContinuationError(
            f"{path}: name one of its checkpoints, {path}/checkpoints/checkpoint-s<step>.npz; "
            f"it holds steps {', '.join(str(s) for s, _ in found)}" if found else
            f"{path} holds no checkpoints: it was made before capsules kept them. Name one in "
            "the run's directory, if that was kept")
    if is_trop(run_of(path)):
        files, name = _open(run_of(path)), f"{path.parent.name}/{path.name}"
        if not files.has(name):
            raise ContinuationError(f"{path}: no such checkpoint; {files.root.name} holds steps "
                                    f"{', '.join(str(s) for s, _ in files.checkpoints())}")
        try:
            return files.read(name)
        except ParentFilesError as exc:
            raise ContinuationError(str(exc)) from None
    if not path.is_file():
        raise ContinuationError(f"{path}: no such checkpoint")
    return path.read_bytes()


def numerical_difference(mine: dict, parent: dict) -> list[str]:
    """The fields, other than observation fields and the name, whose values
    differ between two configuration dictionaries (sorted). Both are
    compared as JSON values, as the parent's was stored (a tuple equals the
    list it is written as)."""
    mine, parent = json.loads(json.dumps(mine)), json.loads(json.dumps(parent))
    schema = mine.get("schema")
    if schema != parent.get("schema"):
        return ["schema"]
    if schema not in OBSERVATION_FIELDS:
        raise ContinuationError(f"no observation fields are declared for {schema!r}; "
                                "continuation is not supported for this model")
    skip = OBSERVATION_FIELDS[schema] | _NAME_FIELDS
    keys = (set(mine) | set(parent)) - skip
    return sorted(k for k in keys if mine.get(k, None) != parent.get(k, None)
                  or (k in mine) != (k in parent))


class ParentCheckpoint:
    """A verified parent checkpoint and the basis on which it may be continued.

    Construction checks integrity, the parent's configuration and the
    numerics; :attr:`basis` is ``"same-commit"`` or ``"verified-replay"``.
    Nothing is written."""

    def __init__(self, path, config: dict, *, physics: bool, code: dict,
                 environment: dict, allow_dirty: bool = False) -> None:
        from tropoi.run.held_suarez.checkpoint import CheckpointError, read_checkpoint
        self.path = pathlib.Path(path).resolve()
        data = checkpoint_bytes(self.path)
        self.sha256 = hashlib.sha256(data).hexdigest()
        try:
            self.arrays, self.meta = read_checkpoint(self.path, data)
        except CheckpointError as exc:
            raise ContinuationError(str(exc)) from None
        self.run_dir = run_of(self.path)        # a directory or a capsule
        self.files = _open(self.run_dir)
        cfg_file = self.run_dir / "config.json"
        if self.path.parent.name != "checkpoints" or not self.files.has("config.json"):
            raise ContinuationError(
                f"{self.path} is not inside a run directory "
                "(<run>/checkpoints/checkpoint-s*.npz next to <run>/config.json)")
        doc = json.loads(self.files.read("config.json"))
        self.config = doc["config"]
        self.config_sha256 = doc["config_sha256"]
        if _canonical_sha256(self.config) != self.config_sha256:
            raise ContinuationError(f"{cfg_file}: its configuration does not hash to its "
                                    f"recorded config_sha256 {self.config_sha256}")
        if self.meta.get("config_sha256") != self.config_sha256:
            raise ContinuationError(f"{self.path}: checkpoint belongs to configuration "
                                    f"{self.meta.get('config_sha256')}, its run directory "
                                    f"records {self.config_sha256}")
        if doc.get("physics") != physics:
            raise ContinuationError(f"{self.run_dir}: physics={doc.get('physics')}, "
                                    f"this run physics={physics}")
        self._check_config(config)
        self.step = int(self.meta["stepper"]["step"])
        self.parent_code = dict(self.meta.get("code") or {})
        self.parent_environment = dict(self.meta.get("environment") or {})
        if self.parent_code.get("git_dirty") and not allow_dirty:
            raise ContinuationError(f"{self.path} was written from a modified source tree "
                                    "(pass allow_dirty for development runs)")
        self.basis = self._admit(code, environment)
        own = [s for s, _ in self.files.checkpoints()]
        self.last_step = max(own) if own else self.step

    def _check_config(self, config: dict) -> None:
        """Refuse a configuration this checkpoint cannot be used with."""
        differ = numerical_difference(config, self.config)
        if differ:
            raise ContinuationError(
                "the parent run is a different numerical experiment; these fields differ: "
                + ", ".join(f"{k} ({self.config.get(k)!r} -> {config.get(k)!r})"
                            for k in differ))

    @property
    def radiation_first_state(self) -> int:
        """The earliest step whose state this run's fluxes can come from: the
        one before the checkpoint when it holds no fluxes, so that the first
        step computes them whatever the interval; otherwise the parent's."""
        held = (self.meta.get("coupling") or {}).get("radiation_held")
        return (max(self.step - 1, 0) if held is None
                else int(self.meta.get("radiation_first_state", 0)))

    def _admit(self, code: dict, environment: dict) -> str:
        """The basis on which this code may continue the checkpoint."""
        # A modified tree, or code whose commit or state is unknown, is not
        # identified by its commit: it is held to the replay conditions even
        # when the two commits read the same (None == None included).
        if (_identified(self.parent_code) and _identified(code)
                and self.parent_code["git_commit"] == code["git_commit"]):
            return "same-commit"
        env_diff = environment_difference(self.parent_environment, environment)
        if env_diff:
            raise ContinuationError(
                f"{self.path} was written by {_describe(self.parent_code)}; this code "
                f"is {_describe(code)}. A replay across commits, from a modified tree "
                "or from unidentified code is admitted only in the computational "
                "environment that wrote the checkpoint, and these differ: "
                + ", ".join(f"{k} ({self.parent_environment.get(k)!r} -> "
                            f"{environment.get(k)!r})" for k in env_diff))
        return "verified-replay"

    def inventory(self) -> dict:
        """The parent outputs a verified replay must be compared with: the
        SHA-256 of each checkpoint after the start, and the names of the
        state, sample and whole-run files present at admission."""
        checkpoints = {str(s): hashlib.sha256(self.files.read(n)).hexdigest()
                       for s, n in self.files.checkpoints() if s > self.step}
        states, samples = (self.files.samples(folder) for folder in ("states", "samples"))
        finals = [n for n in FINAL_FILES if self.files.has(n)]
        return {"checkpoints": checkpoints, "states": states, "samples": samples,
                "finals": finals}

    def record(self) -> dict:
        experiment = {}
        if self.files.has("experiment.json"):
            rec = self.files.read("experiment.json")
            doc = json.loads(rec)
            experiment = {"name": doc.get("name"),
                          "execution_sha256": doc.get("execution_sha256"),
                          "record_sha256": hashlib.sha256(rec).hexdigest()}
        return {"schema": PARENT_SCHEMA, "run_dir": str(self.run_dir),
                "run_name": self.run_dir.name.removesuffix(SUFFIX),
                "experiment": experiment,
                "checkpoint": str(self.path), "checkpoint_sha256": self.sha256,
                "meta_sha256": self.meta["meta_sha256"], "step": self.step,
                "day": self.meta.get("day"), "config_sha256": self.config_sha256,
                "code": self.parent_code, "environment": self.parent_environment,
                "radiation_first_state": self.radiation_first_state,
                "basis": self.basis, "last_checkpoint_step": self.last_step,
                "reference": self.inventory()}


def _same_array(a: np.ndarray, b: np.ndarray) -> Optional[str]:
    if a.dtype != b.dtype or a.shape != b.shape:
        return f"dtype/shape {a.dtype}{a.shape} vs parent {b.dtype}{b.shape}"
    if np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes():
        return None
    with np.errstate(all="ignore"):
        d = np.abs(a.astype(np.complex128) - b.astype(np.complex128))
    return (f"{int(np.count_nonzero(a != b))} of {a.size} values differ, "
            f"max |difference| {float(np.nanmax(d)):.3e}")


class ReferenceComparison:
    """Compares a continuation's outputs with its parent's, bit for bit.

    ``required``: a verified replay. Refuse unless every parent checkpoint
    after the start, up to the last step reached, has been compared. Which
    references are required comes from the inventory recorded at admission
    (``parent["reference"]``), never from the files that remain: a required
    reference that is missing, or a checkpoint whose SHA-256 has changed, is
    a failure. Every method raises :class:`ContinuationError` at the first
    difference, after writing it to ``verification.json``."""

    def __init__(self, run_dir, parent: dict, *, required: bool,
                 state: Optional[dict] = None) -> None:
        self.run_dir = pathlib.Path(run_dir)
        try:
            self.files_of_parent = parent_files(parent["run_dir"])
        except ParentFilesError as exc:
            if required:
                raise ContinuationError(str(exc)) from None
            # a same-commit continuation needs no reference; one that is
            # gone is compared with nothing, like a deleted directory
            self.files_of_parent = DirectoryFiles(parent["run_dir"])
        self.start = int(parent["step"])
        self.last = int(parent["last_checkpoint_step"])
        self.required = required
        state = state or {}
        self.checkpoints: list[int] = list(state.get("checkpoints", []))
        self.files: list[str] = list(state.get("files", []))
        self.finals: list[str] = list(state.get("finals", []))
        self.parent = parent
        inventory = parent.get("reference")
        if required and not isinstance(inventory, dict):
            raise ContinuationError(
                f"{self.run_dir / PARENT_RECORD} records no inventory of the parent's "
                "outputs, so a verified replay cannot know which references it must "
                "compare; start the replay again in a new directory")
        inventory = inventory or {}
        self.required_checkpoints: dict[int, str] = {
            int(k): v for k, v in (inventory.get("checkpoints") or {}).items()}
        self.required_files = frozenset((inventory.get("states") or [])
                                        + (inventory.get("samples") or []))
        self.required_finals = frozenset(inventory.get("finals") or ())

    def check_environment(self, environment: dict) -> None:
        """Before a verified replay is resumed: the current environment must
        still be the one that wrote the parent checkpoint, as at admission."""
        if not self.required:
            return
        recorded = dict(self.parent.get("environment") or {})
        diff = environment_difference(recorded, environment)
        if diff:
            raise ContinuationError(
                f"{self.run_dir} is a replay across commits, admitted only in the "
                "computational environment that wrote its parent checkpoint; it cannot be "
                "resumed here, because these differ: "
                + ", ".join(f"{k} ({recorded.get(k)!r} -> {environment.get(k)!r})"
                            for k in diff))

    def check_code(self, code: dict) -> None:
        """Before a same-commit continuation is resumed: the code must still
        be the clean tree at the parent's commit, which is what admitted it
        on that basis. Modified or other code would otherwise run on without
        the conditions :class:`ParentCheckpoint` imposes on such code at
        admission; it must start a new continuation, which is admitted on
        the basis its code allows."""
        if self.parent.get("basis") != "same-commit":
            return
        parent_code = dict(self.parent.get("code") or {})
        if not (_identified(code) and code.get("git_commit") == parent_code.get("git_commit")):
            raise ContinuationError(
                f"{self.run_dir} was admitted as a continuation on the same commit "
                f"({_describe(parent_code)}); this code is {_describe(code)}, so it cannot be "
                "resumed on that basis. Continue from its last checkpoint into a new "
                "directory with --continue-from instead.")

    def requires_checkpoint(self, step: int) -> bool:
        """Whether a verified replay must write a checkpoint at ``step``, to
        compare it with the parent's there, whatever its own cadence."""
        return self.required and step in self.required_checkpoints

    def _missing(self, what: str) -> None:
        self._fail(what, "a required parent reference is missing; it was present when the "
                         "replay was admitted")

    @classmethod
    def load(cls, run_dir) -> Optional["ReferenceComparison"]:
        """The comparison of a continuation directory, or None for an
        ordinary run (no ``parent.json``)."""
        run_dir = pathlib.Path(run_dir)
        rec = run_dir / PARENT_RECORD
        if not rec.is_file():
            return None
        parent = json.loads(rec.read_text(encoding="utf-8"))
        ver = run_dir / VERIFICATION_RECORD
        state = json.loads(ver.read_text(encoding="utf-8")) if ver.is_file() else {}
        if state.get("status") == "mismatch":
            raise ContinuationError(f"{ver}: this continuation already diverged from its "
                                    f"parent ({state.get('first_mismatch')}); it cannot "
                                    "be resumed")
        return cls(run_dir, parent, required=parent["basis"] == "verified-replay",
                   state=state)

    # -- bookkeeping ---------------------------------------------------
    def _save(self, status: str, mismatch: Optional[dict] = None) -> None:
        from tropoi.run.held_suarez.checkpoint import atomic_write_bytes
        doc = {"basis": self.parent["basis"], "parent_checkpoint": self.parent["checkpoint"],
               "start_step": self.start, "status": status, "checkpoints": self.checkpoints,
               "files": self.files, "finals": self.finals}
        if mismatch is not None:
            doc["first_mismatch"] = mismatch
        atomic_write_bytes(self.run_dir / VERIFICATION_RECORD,
                           json.dumps(doc, indent=1, sort_keys=True).encode("utf-8"))

    def _fail(self, what: str, detail: str) -> None:
        self._save("mismatch", {"what": what, "detail": detail})
        raise ContinuationError(f"diverged from the parent run at {what}: {detail}")

    def check_end(self, end_step: int) -> None:
        """A verified replay may not run past the parent's last checkpoint."""
        if self.required and end_step > self.last:
            raise ContinuationError(
                f"a replay across commits must stay within its parent's trajectory; this "
                f"run would reach step {end_step}, the parent's last checkpoint is step "
                f"{self.last}. Stop earlier with --until.")

    # -- comparisons ---------------------------------------------------
    def _parent(self, read, name: str):
        """``read(name)``; a damaged reference stops the run."""
        try:
            return read(name)
        except ParentFilesError as exc:
            self._fail(name, str(exc))

    def file(self, relative: str, array: np.ndarray) -> None:
        """Compare one written array file (e.g. ``states/state-s0111630.npy``)
        with the parent's, when the parent has it."""
        if not self.files_of_parent.has(relative):
            if self.required and relative in self.required_files:
                self._missing(relative)
            return
        problem = _same_array(np.asarray(array), self._parent(self.files_of_parent.array, relative))
        if problem:
            self._fail(relative, problem)
        self.files.append(relative)

    def checkpoint(self, step: int, arrays: dict, meta: dict) -> None:
        """Compare a checkpoint about to be written with the parent's at the
        same step, then check that no parent checkpoint was skipped."""
        from tropoi.run.held_suarez.checkpoint import checkpoint_name, read_checkpoint
        ref = pathlib.PurePosixPath("checkpoints") / checkpoint_name(step)
        held = self.files_of_parent.has(str(ref))
        data = self._parent(self.files_of_parent.read, str(ref)) if held else b""
        if self.required and step in self.required_checkpoints:
            if not held:
                self._missing(ref.name)
            if hashlib.sha256(data).hexdigest() != self.required_checkpoints[step]:
                self._fail(ref.name, "the parent checkpoint changed after the replay was "
                                     "admitted (SHA-256 differs from parent.json)")
        if held:
            ref_arrays, ref_meta = read_checkpoint(ref, data)
            if set(ref_arrays) != set(arrays):
                self._fail(ref.name, f"arrays {sorted(arrays)} vs parent {sorted(ref_arrays)}")
            for name in sorted(arrays):
                problem = _same_array(np.asarray(arrays[name]), ref_arrays[name])
                if problem:
                    self._fail(f"{ref.name}:{name}", problem)
            for key in _TRAJECTORY_META:
                a, b = meta.get(key), ref_meta.get(key)
                if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
                    self._fail(f"{ref.name}:{key}", "metadata differs")
            if step not in self.checkpoints:
                self.checkpoints.append(step)
        if self.required:
            missed = [s for s in sorted(self.required_checkpoints)
                      if self.start < s <= step and s not in self.checkpoints]
            if missed:
                self._fail(f"step {step}",
                           f"parent checkpoints {missed} were not compared: a replay "
                           "across commits must write a checkpoint at each of them")
        self._save("ok")

    def final(self, name: str, data: bytes) -> None:
        """Compare a whole-run file (``series.json``, ``means.npz``) with the
        parent's; called only when this run stands at the parent's last step."""
        if not self.files_of_parent.has(name):
            if self.required and name in self.required_finals:
                self._missing(name)
            return
        ref = self._parent(self.files_of_parent.read, name)
        if name.endswith(".npz"):
            import io
            with np.load(io.BytesIO(data), allow_pickle=False) as a, \
                    np.load(io.BytesIO(ref), allow_pickle=False) as b:
                if set(a.files) != set(b.files):
                    self._fail(name, f"members {sorted(a.files)} vs {sorted(b.files)}")
                for k in sorted(a.files):
                    problem = _same_array(a[k], b[k])
                    if problem:
                        self._fail(f"{name}:{k}", problem)
        elif data != ref:
            # both written by json.dumps(sort_keys=True): equal values are
            # equal bytes, and NaN compares equal to itself here
            self._fail(name, "contents differ")
        if name not in self.finals:
            self.finals.append(name)
        self._save("ok")
