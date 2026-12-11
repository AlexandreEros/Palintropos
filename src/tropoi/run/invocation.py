"""The archived canonical invocation of a run (reproducibility policy, §7).

``invocation.json`` is written once, when the driver has accepted a new run
directory, and never rewritten. It holds the canonical argument list exactly as it was
executed, both as a lossless JSON array and as an executable command line,
with the source revision, the source-tree identity and the environment. Each
invocation, the first included, appends one line to ``invocations.jsonl``:
the arguments as given, the run controls, the time, and the source and
environment it ran with.

A directory whose ``invocation.json`` records a different canonical
invocation is refused: the scientific arguments of an experiment never
change, however it is resumed. Run controls (output directory, stopping
early, the wall-clock limit) may differ between invocations.
"""
from __future__ import annotations

import json
import pathlib
import shlex
from typing import Any

__all__ = ["INVOCATION", "INVOCATIONS", "InvocationError", "check_invocation",
           "command_line", "record_invocation"]

INVOCATION = "invocation.json"
INVOCATIONS = "invocations.jsonl"
SCHEMA = "palintropos.invocation/1"


class InvocationError(RuntimeError):
    """The run directory holds a different experiment."""


def command_line(argv: list[str]) -> str:
    """The human-readable, executable form of ``tropoi run ARGV``."""
    return shlex.join(["tropoi", "run", *argv])


def check_invocation(run_dir, canonical: list[str]) -> bool:
    """Refuse a directory that holds another experiment, before anything is
    written. True when the directory is new (no record and empty)."""
    run_dir = pathlib.Path(run_dir)
    path = run_dir / INVOCATION
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored.get("argv") != list(canonical):
            raise InvocationError(
                f"{run_dir} was created by another invocation:\n  {stored.get('command')}\n"
                f"this one is:\n  {command_line(canonical)}\nchoose another --name or --out")
        return False
    if run_dir.exists() and any(run_dir.iterdir()):
        raise InvocationError(f"{run_dir} is not empty and has no {INVOCATION}; refusing "
                              "to mix runs")
    return True


def record_invocation(run_dir, canonical: list[str], given: list[str],
                      controls: dict[str, Any], *, new: bool) -> None:
    """Write the record once the driver has accepted the directory; append
    this invocation to the log. ``new``: what :func:`check_invocation` said."""
    from tropoi.representation.archive.writer import atomic_write_text
    from tropoi.run.provenance import (code_identity, environment_identity, now,
                                       source_identity)
    run_dir = pathlib.Path(run_dir)
    source = {**code_identity(), **source_identity()}
    environment = environment_identity()
    if new:
        run_dir.mkdir(parents=True, exist_ok=True)
        doc = {"schema": SCHEMA, "argv": list(canonical), "command": command_line(canonical),
               "created": now(), "source": source, "environment": environment,
               "datasets": []}
        atomic_write_text(run_dir / INVOCATION, json.dumps(doc, indent=1) + "\n")
    with open(run_dir / INVOCATIONS, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": now(), "given": list(given), "controls": controls,
                             "source": source, "environment": environment},
                            sort_keys=True) + "\n")
