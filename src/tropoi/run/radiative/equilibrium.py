"""Ending a radiative run at the end of an orbit.

``time.stop`` of an experiment document, looked at when an orbit completes.
Either rule also records the mean energy budget of every orbit.

``{kind = "orbits", orbits = 110}`` ends the run with that orbit, counted
from the start of the experiment. An orbit need not be a whole number of days.

``{kind = "toa_balance", limit_w_m2 = 1.0, hold_orbits = 10, block_orbits = 3,
blocks = 10, confidence = 0.95}`` ends it once the top of the atmosphere is in
balance, judged on multi-orbit means of its global net flux. The last
``blocks`` x ``block_orbits`` orbits are averaged in blocks, and a line is
fitted to the block means by least squares. The run ends when both

* the mean over the whole window, and
* the mean the line gives for the next ``hold_orbits`` orbits together

lie inside +-``limit_w_m2`` by their one-sided ``confidence`` margin on either
side (Student's t with ``blocks`` - 2 degrees of freedom). This is an
equivalence test (two one-sided tests): scatter widens the margins, so a noisy
or short history cannot pass by being uncertain, and a drift that would leave
the band during the next orbits does not pass either.

Why blocks. The net flux averaged over an orbit is, but for the small error of
the energy budget, the change of the stored energy over it. A swing of the
stored energy lasting a few orbits therefore gives successive orbit means of
opposite sign, which cancel in a longer mean. Treating single orbits as
independent overstates the error of that mean several times, enough that a
balanced run with such swings never passes. Blocks take the scatter at the
length over which it matters. Two limits remain: fluctuations much longer than
a block enter as if they were trend, and looking after every orbit gives the
rule more than one chance to pass.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

__all__ = ["BALANCE", "ORBITS", "SUPERSEDED", "balance", "check_stop", "settled"]

BALANCE = "toa_balance"
ORBITS = "orbits"
#: A rule that treated single orbits as independent. Read in the records of
#: finished runs; it starts no new one.
SUPERSEDED = "toa_equilibrium"
_KEYS = {BALANCE: {"kind", "limit", "hold_orbits", "block_orbits", "blocks", "confidence"},
         ORBITS: {"kind", "orbits"},
         SUPERSEDED: {"kind", "limit", "hold_orbits", "window_orbits", "confidence"}}


def check_stop(stop: dict, insolation: Optional[dict]) -> None:
    """Refuse a stopping rule that cannot be evaluated (ValueError)."""
    kind = stop.get("kind")
    if kind not in _KEYS or set(stop) != _KEYS[kind]:
        known = {k: sorted(v) for k, v in _KEYS.items() if k != SUPERSEDED}
        raise ValueError(f"stop: one of {known}, got {stop}")
    if kind == ORBITS:
        if stop["orbits"] < 1:
            raise ValueError("stop: orbits must be >= 1")
    elif kind == BALANCE:
        if not (math.isfinite(stop["limit"]) and stop["limit"] > 0):
            raise ValueError("stop: the limit must be finite and > 0")
        if stop["hold_orbits"] < 1 or stop["block_orbits"] < 1 or stop["blocks"] < 3:
            raise ValueError("stop: hold_orbits and block_orbits must be >= 1 and blocks >= 3 "
                             "(a line and its scatter)")
        if not 0.5 < stop["confidence"] < 1.0:
            raise ValueError("stop: confidence must lie between 0.5 and 1")
    period = (insolation or {}).get("period")
    if not period or not math.isfinite(period):
        raise ValueError("stop: orbits need an insolation with a finite orbital period")


def balance(means: Sequence[float], stop: dict) -> Optional[dict]:
    """The two means the ``toa_balance`` rule judges and the margin of each,
    from the orbit means so far; None while they are fewer than its window."""
    from scipy.special import stdtrit
    b, n, hold = int(stop["block_orbits"]), int(stop["blocks"]), int(stop["hold_orbits"])
    if len(means) < b * n:
        return None
    y = np.asarray(means[-b * n:], dtype=np.float64).reshape(n, b).mean(axis=1)
    x = b * (np.arange(n) - 0.5 * (n - 1))          # orbits from the window's middle
    sxx = float(x @ x)
    mean, slope = float(y.mean()), float(x @ y) / sxx
    left = y - mean - slope * x
    s = math.sqrt(float(left @ left) / (n - 2))
    quantile = float(stdtrit(n - 2, stop["confidence"]))
    ahead = 0.5 * (b * n + hold)
    return {"window_mean": mean, "window_margin": quantile * s / math.sqrt(n),
            "trend_per_orbit": slope, "block_scatter": s,
            "next_mean": mean + slope * ahead,
            "next_margin": quantile * s * math.sqrt(b / hold + 1.0 / n + ahead ** 2 / sxx)}


def settled(result: Optional[dict], stop: dict) -> bool:
    """Whether both means lie inside the limits by their margins."""
    return result is not None and all(
        abs(result[f"{k}_mean"]) + result[f"{k}_margin"] < stop["limit"]
        for k in ("window", "next"))
