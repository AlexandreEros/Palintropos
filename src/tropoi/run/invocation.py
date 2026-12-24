"""The command line that started this process's run, as the user gave it.

The entry points set it before anything is resolved; whatever creates a run
stores it (``config.json``, ``manifest.json``, ``invocations.jsonl``), so it
is written once, at the start, and never reconstructed. A run started from
Python has none, and its record says so.
"""
from __future__ import annotations

import contextlib
import shlex
from contextvars import ContextVar
from typing import Optional, Sequence

__all__ = ["command_line", "invocation"]

_ARGV: ContextVar[Optional[tuple]] = ContextVar("tropoi_invocation", default=None)


@contextlib.contextmanager
def command_line(argv: Sequence[str]):
    """Within this block, runs are recorded as started by ``argv``."""
    token = _ARGV.set(tuple(map(str, argv)))
    try:
        yield
    finally:
        _ARGV.reset(token)


def invocation() -> dict:
    """``{"argv": [...], "command": "..."}``: the ordered arguments, and the
    same as a shell command; both None, with the reason, without one."""
    argv = _ARGV.get()
    if argv is None:
        return {"argv": None, "command": None,
                "reason": "started from Python, not from a command line"}
    return {"argv": list(argv), "command": shlex.join(argv)}
