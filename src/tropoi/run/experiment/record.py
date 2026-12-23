"""What a run directory keeps of the experiment that made it, and when an
existing directory may be reused.

Four things identify a run, and they are kept apart:

* the **name** (:attr:`Resolved.experiment_id`): the document's ``id``, or
  the definition's name. A label, and the prefix of the run directory.
* the **document fingerprint** (:meth:`Resolved.document_fingerprint`): the
  SHA-256 of the merged document as written, overrides included. It is
  provenance and follows the spelling (``"20 min"`` and ``"1200 s"``
  differ).
* the **execution fingerprint** (:meth:`Resolved.execution_fingerprint`):
  the SHA-256 of what the run computes, that is, the model, the resolved
  configuration without its name, and the execution specification held
  outside the configuration (:attr:`Resolved.execution`). Equivalent
  spellings give the same fingerprint, and stopping controls
  (``--until``, ``--max-wall-hours``), workers and the output location are
  not part of it. Its first 8 hex digits name the run directory.
* the **provenance of the run**: ``experiment.json``, written once when
  the run is created (the name, both fingerprints, the merged document as
  a standalone document, its sources and overrides, and the execution
  specification), and ``invocations.jsonl``, one line per invocation
  (the exact command line, time, code, document fingerprint, sources, overrides and the run
  controls that invocation used).

A directory is reused only when its ``experiment.json`` holds the same
full execution fingerprint: the 8 hex digits of the name are never trusted
alone. A non-empty directory with no ``experiment.json`` is refused, and a
record is never written over another experiment's. Historical run
capsules are not touched: these files are written only into run
directories this code creates.
"""
from __future__ import annotations

import datetime as _dt
import json
import pathlib
from typing import Optional

from tropoi.run.invocation import invocation

__all__ = ["RECORD", "INVOCATIONS", "RunDirectoryError", "prepare_run_directory",
           "standalone_document", "experiment_record", "invocation_record", "write_record"]

RECORD = "experiment.json"
INVOCATIONS = "invocations.jsonl"
RECORD_SCHEMA = "palintropos.run-experiment/1"


class RunDirectoryError(RuntimeError):
    """An existing run directory that belongs to another experiment, or to
    no recorded experiment."""


def prepare_run_directory(resolved, base, control) -> tuple[pathlib.Path, str]:
    """``(run_dir, "new" | "resume")`` for ``resolved`` under ``base``
    (``control.out`` when given). Raises :class:`RunDirectoryError` when the
    directory exists, is not empty, and does not record this execution
    fingerprint in full. Reads only; creates nothing."""
    run_dir = resolved.run_directory(control.out or base)
    if control.fork_from is not None:
        from tropoi.run.continuation import ContinuationError
        from tropoi.run.fork import fork_directory, require_same_fork
        from tropoi.run.finalize import capsule_path
        try:
            run_dir = fork_directory(run_dir, control.fork_from)
            if capsule_path(run_dir).is_file():
                require_same_fork(capsule_path(run_dir), control.fork_from)
        except ContinuationError as exc:
            raise RunDirectoryError(str(exc)) from None
    if control.continue_from is not None:
        from tropoi.run.finalize import capsule_path
        from tropoi.run.parent_files import run_of
        if run_of(control.continue_from) == capsule_path(run_dir).resolve():
            raise RunDirectoryError(
                f"{control.continue_from} is in the capsule this run would itself end as; "
                "choose another --out")
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return run_dir, "new"
    _check(run_dir, resolved.execution_fingerprint())
    return run_dir, "resume"


def _check(run_dir: pathlib.Path, fingerprint: str) -> None:
    path = run_dir / RECORD
    if not path.is_file():
        raise RunDirectoryError(
            f"{run_dir} is not empty and holds no {RECORD}: it was not created by "
            f"`tropoi run` for this experiment. Choose another --out, or move it aside.")
    try:
        recorded = json.loads(path.read_text(encoding="utf-8")).get("execution_sha256")
    except (OSError, ValueError, AttributeError) as exc:
        raise RunDirectoryError(f"{path} is unreadable: {exc}") from None
    if recorded != fingerprint:
        raise RunDirectoryError(
            f"{run_dir} holds another experiment: its execution fingerprint is "
            f"{recorded}, this one is {fingerprint}. Choose another --out, or move it aside.")


def standalone_document(resolved) -> dict:
    """The merged document, overrides applied, as a document of its own:
    no ``extends``, and the run's name as its ``id``. Resolving it by path
    gives the same name and execution fingerprint."""
    content = {k: v for k, v in resolved.document.content.items() if k != "extends"}
    content["id"] = resolved.experiment_id
    return content


def experiment_record(resolved) -> dict:
    document = resolved.document
    return {"schema": RECORD_SCHEMA, "name": resolved.experiment_id,
            "model": resolved.model,
            "execution_sha256": resolved.execution_fingerprint(),
            "execution": resolved.execution,
            "document_sha256": resolved.document_fingerprint(),
            "document": standalone_document(resolved),
            "definition": document.name,
            "sources": list(document.sources),
            "overrides": list(document.overrides)}


def invocation_record(resolved, control, code: Optional[dict]) -> dict:
    document = resolved.document
    return {"time": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **invocation(),
            "code": code,
            "document_sha256": resolved.document_fingerprint(),
            "definition": document.name,
            "sources": list(document.sources),
            "overrides": list(document.overrides),
            "control": {"until": control.until, "max_wall_hours": control.max_wall_hours,
                        "workers": control.workers, "allow_dirty": control.allow_dirty,
                        "out": control.out,
                        "continue_from": getattr(control, "continue_from", None),
                        "fork_from": getattr(control, "fork_from", None),
                        "keep_intermediates": getattr(control, "keep_intermediates", False)}}


def write_record(run_dir, resolved, control, code: Optional[dict]) -> None:
    """Record one invocation in ``run_dir``: write ``experiment.json`` if the
    run is new (atomically), refuse if it records another execution, and
    append to ``invocations.jsonl``."""
    from tropoi.representation.archive.writer import atomic_write_text
    run_dir = pathlib.Path(run_dir)
    if (run_dir / RECORD).exists():
        _check(run_dir, resolved.execution_fingerprint())
    else:
        atomic_write_text(run_dir / RECORD,
                          json.dumps(experiment_record(resolved), indent=1, sort_keys=True))
    with open(run_dir / INVOCATIONS, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(invocation_record(resolved, control, code), sort_keys=True) + "\n")
