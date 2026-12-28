"""Stopping a radiative run once the top of the atmosphere has settled.

``time.stop`` of an experiment document, evaluated at the end of every orbit
on the orbit means of the global net flux at the top of the atmosphere:

    {kind = "toa_equilibrium", limit_w_m2 = 1.0, hold_orbits = 10,
     window_orbits = 10, confidence = 0.95}

A straight line is fitted by least squares to the last ``window_orbits``
means. The run stops when the prediction intervals of the next
``hold_orbits`` means all lie inside +-``limit_w_m2``. The intervals hold
jointly with ``confidence`` (Student's t, Bonferroni over the orbits), if
the scatter about the line is independent and normal. They widen with that
scatter, with the distance ahead and with the uncertainty of the slope, so a
history that is still drifting or is noisy does not pass.

On an approach that slows down, as radiative settling does, the line runs
ahead of the means: it errs towards leaving the band on the far side, not
towards staying in it. It is a forecast from the recent history, not a
proof, and a drift slower than the scatter shows is outside its reach.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

__all__ = ["KIND", "check_stop", "forecast", "settled"]

KIND = "toa_equilibrium"
_KEYS = {"kind", "limit", "hold_orbits", "window_orbits", "confidence"}


def check_stop(stop: dict, insolation: Optional[dict]) -> None:
    """Refuse a stopping rule that cannot be evaluated (ValueError)."""
    if set(stop) != _KEYS or stop["kind"] != KIND:
        raise ValueError(f"stop: {KIND!r} needs exactly {sorted(_KEYS)}, got {stop}")
    if not (math.isfinite(stop["limit"]) and stop["limit"] > 0):
        raise ValueError("stop: the limit must be finite and > 0")
    if stop["hold_orbits"] < 1 or stop["window_orbits"] < 3:
        raise ValueError("stop: hold_orbits must be >= 1 and window_orbits >= 3 "
                         "(a line and its scatter)")
    if not 0.0 < stop["confidence"] < 1.0:
        raise ValueError("stop: confidence must lie between 0 and 1")
    period = (insolation or {}).get("period")
    if not period or not math.isfinite(period):
        raise ValueError("stop: orbits need an insolation with a finite orbital period")


def forecast(means: Sequence[float], stop: dict) -> Optional[dict]:
    """The line through the last ``window_orbits`` means and the joint
    prediction interval of each of the next ``hold_orbits``; None while the
    history is shorter than the window."""
    from scipy.special import stdtrit
    w, hold = int(stop["window_orbits"]), int(stop["hold_orbits"])
    if len(means) < w:
        return None
    y = np.asarray(means[-w:], dtype=np.float64)
    x = np.arange(w) - 0.5 * (w - 1)
    sxx = float(x @ x)
    slope = float(x @ y) / sxx
    scatter = y - y.mean() - slope * x
    s = math.sqrt(float(scatter @ scatter) / (w - 2))
    ahead = np.arange(1, hold + 1) + 0.5 * (w - 1)
    quantile = float(stdtrit(w - 2, 1.0 - (1.0 - stop["confidence"]) / (2.0 * hold)))
    centre = y.mean() + slope * ahead
    half = quantile * s * np.sqrt(1.0 + 1.0 / w + ahead ** 2 / sxx)
    return {"slope_per_orbit": slope, "scatter": s,
            "lower": (centre - half).tolist(), "upper": (centre + half).tolist()}


def settled(prediction: Optional[dict], stop: dict) -> bool:
    """Whether every predicted interval lies strictly inside the limits."""
    return prediction is not None and (min(prediction["lower"]) > -stop["limit"]
                                       and max(prediction["upper"]) < stop["limit"])
