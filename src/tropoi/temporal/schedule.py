"""When a fixed-step integration reports: events due at a model time.

A run that advances by a fixed ``dt`` reports at times that need not be
multiples of ``dt`` (a day of 86400 s at 110 s steps, say). The rule shared
by the runner that writes the reports and by the readers that place them in
time: an event due at model time T happens after the first step that
reaches it, step ``ceil(T / dt)``, at model time ``step_at(T, dt) * dt``.

Periodic reports (one every ``period`` seconds) are counted by
:func:`last_report`. A step longer than the period can complete several of
them at once; they then describe one state at one model time, so a writer
records that step once, under the last period it completed, and the time of
every record is ``step_at(k * period, dt) * dt`` for its period ``k``.
"""
from __future__ import annotations

import math

__all__ = ["step_at", "last_report", "report_time"]


def step_at(seconds: float, dt: float) -> int:
    """The first step n with ``n * dt >= seconds``. A ratio within 1e-9 of
    an integer counts as that integer, so an exact schedule is not pushed a
    step late by rounding."""
    ratio = seconds / dt
    nearest = round(ratio)
    if abs(ratio - nearest) <= 1e-9 * max(1.0, abs(ratio)):
        return int(nearest)
    return int(math.ceil(ratio))


def last_report(step: int, dt: float, period: float, start: int = 0) -> int:
    """The last periodic report k due by ``step`` (``step_at(k * period, dt)
    <= step``), searching up from ``start``, a report already known to be
    due."""
    k = start
    while step_at((k + 1) * period, dt) <= step:
        k += 1
    return k


def report_time(k: int, dt: float, period: float) -> float:
    """Model time (s) of periodic report ``k``: the step that made it."""
    return step_at(k * period, dt) * dt
