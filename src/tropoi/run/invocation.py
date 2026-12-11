"""The archived canonical invocation of a run (reproducibility policy, §7).

``invocation.json`` is written once, when the run directory is created, and
never rewritten. It holds the canonical argument list exactly as it was
executed, both as a lossless JSON array and as an executable command line,
with the source revision, the source-tree identity and the environment. Each
invocation, the first included, appends one line to ``invocations.jsonl``:
the arguments as given, the run controls and the time.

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

__all__ = ["INVOCATION", "INVOCATIONS", "InvocationError", "command_line",
           "record_invocation"]

INVOCATION = "invocation.json"
INVOCATIONS = "invocations.jsonl"
SCHEMA = "palintropos.invocation/1"


class InvocationError(RuntimeError):
    """The run directory holds a different experiment."""


def command_line(argv: list[str]) -> str:
    """The human-readable, executable form of ``tropoi run ARGV``."""
    return shlex.join(["tropoi", "run", *argv])


def record_invocation(run_dir, canonical: list[str], given: list[str],
                      controls: dict[str, Any]) -> None:
    from tropoi.representation.archive.writer import atomic_write_text
    from tropoi.run.provenance import (code_identity, environment_identity, now,
                                       source_identity)
    run_dir = pathlib.Path(run_dir)
    path = run_dir / INVOCATION
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored.get("argv") != list(canonical):
            raise InvocationError(
                f"{run_dir} was created by another invocation:\n  {stored.get('command')}\n"
                f"this one is:\n  {command_line(canonical)}\nchoose another --name or --out")
    else:
        if run_dir.exists() and any(run_dir.iterdir()):
            raise InvocationError(f"{run_dir} is not empty and has no {INVOCATION}; refusing "
                                  "to mix runs")
        run_dir.mkdir(parents=True, exist_ok=True)
        doc = {"schema": SCHEMA, "argv": list(canonical), "command": command_line(canonical),
               "created": now(), "source": {**code_identity(), **source_identity()},
               "environment": environment_identity(), "datasets": []}
        atomic_write_text(path, json.dumps(doc, indent=1) + "\n")
    with open(run_dir / INVOCATIONS, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": now(), "given": list(given), "controls": controls},
                            sort_keys=True) + "\n")
