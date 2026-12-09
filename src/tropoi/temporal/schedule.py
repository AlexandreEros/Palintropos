"""When a fixed-step integration reports: events due at a model time.

A run that advances by a fixed ``dt`` reports at times that need not be
multiples of ``dt`` (a day of 86400 s at 110 s steps, say). Two times are
kept apart: the *requested* time T of an event, and the *accepted-state*
time at which it is recorded. The rule shared by the runner that writes the
reports and by the readers that place them in time: an event requested at
T happens after the first step that reaches it, step ``step_at(T, dt)``,
and is recorded at that step's model time ``step_at(T, dt) * dt``, which
is never earlier than T beyond floating-point rounding and is later than T
by less than one step.

Periodic reports (one every ``period`` seconds) are counted by
:func:`last_report`. A step longer than the period can complete several of
them at once; they then describe one state at one model time, so a writer
records that step once, under the last period it completed, and the time of
every record is ``step_at(k * period, dt) * dt`` for its period ``k``.
"""
from __future__ import annotations

import math

__all__ = ["step_at", "last_report", "report_time"]


#: How far below T a step's time ``n * dt`` may fall and still count as
#: reaching T: rounding of the products and of T itself, in units in the
#: last place of the larger of the two. A fixed number of ulps is a fixed
#: relative error, so the slack never grows into a fraction of a step at
#: large step indices: with the rounding of the product n * dt itself, a
#: step counts as reaching T when it falls short by less than 1e-15 * T.
ROUNDING_ULPS = 4


def _reaches(t: float, target: float) -> bool:
    return t >= target - ROUNDING_ULPS * math.ulp(max(abs(t), abs(target)))


def step_at(seconds: float, dt: float) -> int:
    """The first step n whose time ``n * dt`` reaches ``seconds``.

    A step whose time falls short of ``seconds`` only by floating-point
    rounding (``ROUNDING_ULPS``) counts as reaching it, so an exact schedule
    (a day in steps of 86400/7 s) is not pushed a step late. The slack is
    relative to T (below 1e-15 * T: a millionth of a step at a billion
    steps), not to the step index, so a nonintegral ratio is not rounded
    down. The answer is settled on the products ``n * dt``, not on the
    rounded quotient."""
    n = max(0, math.ceil(seconds / dt))
    while n > 0 and _reaches((n - 1) * dt, seconds):
        n -= 1
    while not _reaches(n * dt, seconds):
        n += 1
    return n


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
