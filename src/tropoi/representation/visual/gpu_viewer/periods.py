"""Frequencies in time: which windows of saved states a selection takes and what they are multiplied by (no CuPy).

With the coordinate ``frequency`` in a selection, time says where a window of saved states lies: at one place,
at each place along an axis, or, for a mean, at several places that cover the range and overlap by half (two
overlap by more, where a third does not fit). Each window x has its mean and straight-line trend removed and is multiplied by a Hann taper h; its transform is
X(f) = sum_j h_j x_j exp(-2 pi i f t_j). Two things are drawn from it:

    magnitude and phase   2 |X| / sum h, the amplitude of a steady oscillation at f, and its phase in the
                          middle of the range, the same instant for every window
    power                 2 |X|^2 / (n sum h^2): summed over the window's frequencies, the variance of the
                          tapered series (Parseval)

A steady oscillation of amplitude A on one of the window's frequencies has magnitude A there, and power A^2 / 3
there and A^2 / 12 in each neighbour: A^2 / 2 in all. Of the coefficients of degree n and order m, which are
complex, the two senses of rotation are apart: a positive frequency travels east, a negative one west.

Coherence, over K windows, is |<X R*>|^2 / (<|X|^2> <|R|^2>) with the series R of a reference point: 1 where the
two keep their phase and amplitude ratio from window to window. K windows of unrelated noise exceed
1 - 0.05^(1 / (K - 1)) one time in twenty (Goodman 1957; Carter 1987, Proc. IEEE 75, 236). Windows that overlap
count for fewer: Welch (1967, IEEE Trans. Audio Electroacoust. 15, 70) gives how many.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .catalog import SelectionError, coordinates

LEAST = 8                      # saved states in the shortest window
PLACES = 240                   # places of a window along a time axis, at most
VALUES = ("power", "amplitude", "coherence")
#: how far a state may lie from an even axis, as a share of the spacing: stored times are rounded, some to whole
#: seconds. The phase it is given is then wrong by pi times this at most (0.18 degrees), at the shortest period
EVEN = 1e-3


def spacing(times) -> float:
    """The spacing of ``times`` (s) when it is even, else a SelectionError."""
    times = np.asarray(times, dtype=np.float64)
    d = np.diff(times)
    if d.size + 1 < LEAST:
        raise SelectionError(f"frequencies need at least {LEAST} saved states, and here are {d.size + 1}")
    step = (times[-1] - times[0]) / d.size
    if not step > 0 or np.abs(times - times[0] - step * np.arange(times.size)).max() > EVEN * step:
        raise SelectionError("frequencies need saved states at even intervals: "
                             f"these are {d.min() / 86400:.4g} to {d.max() / 86400:.4g} days apart")
    return float(step)


def taper(n) -> np.ndarray:
    """Hann, sampled in the middle of each of the ``n`` intervals: its sum is n / 2, that of its square 3 n / 8."""
    return np.sin(math.pi * (np.arange(n) + 0.5) / n) ** 2


def frequencies(n, dt, signed=False) -> np.ndarray:
    """The frequencies (1/s) of a window of ``n`` states ``dt`` apart, 0 left out; with their negatives if ``signed``."""
    f = np.arange(1, n // 2 + 1) / (n * dt)
    return np.concatenate([-f[::-1], f]) if signed else f


def between(f, first, last) -> np.ndarray:
    """Mask of the frequencies from ``first`` to ``last``, both included."""
    near = 1e-9 * np.abs(f).max()
    return (f >= first - near) & (f <= last + near)


def rows(n, dt, f) -> np.ndarray:
    """(frequency, cos or sin, state): what a window is multiplied by, time counted from its first state. A
    constant and a straight line give zero."""
    t = np.arange(n) * dt
    a = 2 * math.pi * np.abs(np.asarray(f, dtype=np.float64))[:, None] * t
    B = np.stack([np.cos(a), np.sin(a)], axis=1) * taper(n)
    line = np.stack([np.ones(n), 2 * np.arange(n) / max(n - 1, 1) - 1], axis=1)
    return B - (B @ line) @ np.linalg.solve(line.T @ line, line.T)


def senses(cos, sin, f):
    """The transform of a complex series at the signed frequencies ``f`` from its products with the cos and sin
    rows: positive for a coefficient whose phase falls, a wave cos(m lon - 2 pi f t) that travels east."""
    return cos + 1j * np.sign(f) * sin


def period_text(seconds, long=False) -> str:
    """A period or a length of time, to three digits, in days or, below one, hours."""
    v, unit = (seconds / 86400, ("day", "d")) if seconds >= 86400 * 0.9995 else (seconds / 3600, ("hour", "h"))
    text = f"{v:.0f}" if v >= 99.95 else f"{v:.3g}"
    return f"{text} {unit[0] + 's' * (text != '1') if long else unit[1]}"


def chance(windows, overlap) -> float:
    """The coherence that unrelated noise exceeds one time in twenty; ``overlap`` as a share of a window."""
    m = 512
    h, r = taper(m), 0.0
    power = float((h * h).sum())
    for k in range(1, windows):
        shift = round(k * (1 - overlap) * m)
        if shift < m:
            r += 2 * (1 - k / windows) * (float((h[shift:] * h[:m - shift]).sum()) / power) ** 2
    count = windows / (1 + r)
    return 1.0 if count <= 1 else 1 - 0.05 ** (1 / (count - 1))


@dataclass(frozen=True)
class Windows:
    """The windows and frequencies of one selection."""
    n: int                       # states in a window
    dt: float                    # s between them
    first: int                   # the saved states read, first to last
    last: int
    starts: np.ndarray           # first state of each window
    centres: np.ndarray          # s, the middle of each
    f: np.ndarray                # 1/s
    signed: bool                 # of coefficients: a positive frequency travels east
    middle: float                # s, the instant phases refer to

    @property
    def length(self) -> float:
        """The time a window covers (s)."""
        return self.n * self.dt

    @property
    def overlap(self) -> float:
        k = self.starts.size
        return max(0.0, 1 - (self.starts[-1] - self.starts[0]) / (k - 1) / self.n) if k > 1 else 0.0

    def rows(self) -> np.ndarray:
        return rows(self.n, self.dt, self.f)

    def scale(self, value) -> np.ndarray:
        """What |X|^2 is multiplied by for power, and |X| otherwise, at each frequency."""
        both = 1.0 if self.signed else 2.0
        last = np.isclose(np.abs(self.f) * 2 * self.dt, 1.0, rtol=1e-9)      # cos only: its own negative
        c = np.where(last, both / 2, both)
        h = taper(self.n)
        return c / (self.n * (h * h).sum()) if value == "power" else c / h.sum()

    def turn(self) -> np.ndarray:
        """(window, frequency): the factor that brings the phase of X from the window's first state to ``middle``."""
        sense = -np.sign(self.f) if self.signed else np.ones(self.f.size)
        t = self.centres - (self.n - 1) / 2 * self.dt - self.middle
        return np.exp(-2j * math.pi * np.abs(self.f)[None, :] * sense[None, :] * t[:, None])


def windows(times, sel) -> Windows:
    """What ``sel`` takes. ``sel["window"]`` is the states of a window (absent: the whole range); ``sel["frequency"]``
    is fixed at ``value`` (1/s), or has ``first`` and ``last`` (absent: every frequency of the window)."""
    t, part, signed = sel["time"], sel["frequency"], sel.get("domain") == "spectral"
    S = times.size
    a, b = (0, S - 1) if t["role"] == "fixed" else (int(t.get("first", 0)), int(t.get("last", S - 1)))
    if not 0 <= a <= b < S:
        raise SelectionError("saved time range out of range")
    dt, N = spacing(times[a:b + 1]), b - a + 1
    n = min(int(sel.get("window") or N), N)
    if n < LEAST:
        raise SelectionError(f"a window needs at least {LEAST} saved states")
    if t["role"] == "fixed":
        starts = np.array([min(max(round(float(t["index"]) - (n - 1) / 2), a), b - n + 1)])
    elif t["role"] == "reduce":                # as many as overlap by half, spread over the range; at least two, one
        k = 1 if n == N else max(1 + (N - n) // (n // 2), 2)              # at each end, where one leaves states out
        starts = np.rint(np.linspace(a, b - n + 1, k)).astype(int)
    else:
        if n == N:
            raise SelectionError("the window is as long as the range: a shorter one can move along the time axis")
        starts = np.arange(a, b - n + 2, -(-(N - n + 1) // PLACES))
    f = frequencies(n, dt, signed)
    if part["role"] == "fixed":
        v = float(part["value"])
        f = np.array([math.copysign(min(max(abs(v), 1 / (n * dt)), 0.5 / dt), v if signed else 1.0)])
    elif part.get("first") is not None:
        f = f[between(f, part["first"], part["last"])]
        if f.size == 0:
            raise SelectionError("no frequency of this window lies in the range: a longer window has more")
    return Windows(n, dt, a, b, starts, times[starts] + (n - 1) / 2 * dt, f, signed, float(times[a] + times[b]) / 2)


def check(sel, linear=True) -> None:
    """What is not defined, before anything is computed."""
    value = sel.get("value", "power")
    if value not in VALUES:
        raise SelectionError(f"unknown value {value!r}")
    role = {c: sel[c]["role"] for c in coordinates(sel) if c in sel}
    if sel.get("weighting"):
        raise SelectionError("pₛ weights change in time: they are not defined for frequencies")
    if value == "power":
        return
    for c, r in role.items():
        op = sel[c].get("op", "mean")
        if r == "reduce" and (op != "mean" or c == "frequency"):
            raise SelectionError(f"{c} {op} of a {'coherence' if value == 'coherence' else 'complex amplitude'} is not defined")
    if value == "coherence":
        if sel.get("domain") == "spectral":
            raise SelectionError("coherence with a point is of the field, not of its coefficients")
        if role["time"] != "reduce":
            raise SelectionError("coherence compares windows over a range: give time its mean")
        if not sel.get("reference"):
            raise SelectionError("coherence needs a reference point")


__all__ = ["LEAST", "VALUES", "Windows", "between", "chance", "check", "frequencies", "period_text", "rows", "senses", "spacing", "taper", "windows"]
