"""Frequencies in time: which windows of saved states a selection takes and what they are multiplied by (no CuPy).

With the coordinate ``frequency`` in a selection, time says where a window of saved states lies: at one place,
at each place along an axis, or, for a mean, at several places that cover the range and overlap by half (two
overlap by more, where a third does not fit). Nothing is removed from a window x of length T = n dt. It is multiplied
by a Hann taper h; its transform is X(f) = sum_j h_j x_j exp(-2 pi i f t_j). Two things are drawn from it:

    magnitude and phase   2 |X| / sum h, the amplitude of a steady oscillation at f, and its phase in the
                          middle of the range, the same instant for every window
    power                 2 |X|^2 / (n sum h^2): summed over the window's own frequencies j / T, the variance of the
                          tapered series (Parseval)

A steady oscillation of amplitude A on one of the window's own frequencies has magnitude A there, and power A^2 / 3
there and A^2 / 12 in each neighbour: A^2 / 2 in all. Of the coefficients of degree n and order m, which are
complex, the two senses of rotation are apart: a positive frequency travels east, a negative one west.

The mean and the slowest oscillations. Below 2 / T the responses of the taper to a constant, to the cosine and to the sine
overlap: X alone would show a constant C as an oscillation of amplitude C and period T. So a constant is fitted together
with each frequency, by least squares with the weights h (the floating mean of Zechmeister and Kuerster 2009, A&A 496, 577):

    x = c + a cos(2 pi f t) + b sin(2 pi f t)

Magnitude and phase are those of a and b. Power is the weighted variance that a and b explain beyond a constant, times 2/3,
which makes it the power above. From 2 / T on, a, b and c are independent on the window's own frequencies and both are what
X gives, whatever the mean and with nothing removed first. The mean itself is the frequency 0: magnitude and phase (0 or 180
degrees) of the plain mean of the window's states, and power its square.

The longest period is 2 T, of which a window sees half a cycle. Frequencies below 1 / T are candidates, not further
independent ones: they overlap each other and 1 / T, resolve nothing more, and are in no sum. A sum over frequency takes
the window's own ones, each with its projection alone, whose sum is the variance about the taper-weighted mean. Power peaks
at the period of a lone slow oscillation, and is never more than 2/3 of the variance
with the weights h; the magnitude is what the amplitude would be if the oscillation had that period, and grows with it. White noise has 5.5 times the squared magnitude at 2 T that it has at short periods.

Detrended, as an option, a window has its mean and its straight line of best fit removed first. Then there is no mean
to show, the longest period is T, and every frequency is a projection alone.

The signal of some of the window's own frequencies is their sum as a function of time, in the units of the quantity: the
tapered window, less its weighted mean, transformed, the frequencies chosen kept, transformed back and read in the
middle, where the taper is 1. That is one row of weights,

    s(middle) = sum_j h_j (x_j - m) (2 / n) sum_f cos(2 pi f (t_j - t_middle)),    m = sum h x / sum h

for a window of an odd number of states, whose middle is one of them. All its frequencies and m, which has whatever is slower,
add up to that state exactly. A constant and a straight line give zero to every set without the mean. The ends of a
band are soft: an oscillation on the outermost frequency kept passes with 3/4 of its amplitude, on the next one out with 1/4.
Cutting the transform of the whole run instead, without a taper, would join its last state to its first: of a trend
of 30 K, a band of 10 to 20 days of two years then holds up to 6 K that no planet put there.

Coherence, over K windows, is |<X R*>|^2 / (<|X|^2> <|R|^2>) with the series R of a reference point: 1 where the
two keep their phase and amplitude ratio from window to window. K windows of unrelated noise exceed
1 - 0.05^(1 / (K - 1)) one time in twenty (Goodman 1957; Carter 1987, Proc. IEEE 75, 236). Windows that overlap
count for fewer: Welch (1967, IEEE Trans. Audio Electroacoust. 15, 70) gives how many.

All of this needs states at even intervals. Where a run has others too, its last state or a second series of them, only the longest
even sequence without a gap is read (:func:`sequence`), each state at its own time, and nothing is interpolated.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np

from .catalog import SelectionError, coordinates, directed

MEAN = 0.04                    # share of a logarithmic scale of frequencies that the mean takes, before the slowest
LEAST = 8                      # saved states in the shortest window
PLACES = 240                   # places of a window along a time axis, at most
VALUES = ("power", "amplitude", "coherence", "signal")
#: how far a state may lie from an even axis, as a share of the spacing: stored times are rounded, some to whole
#: seconds. The phase it is given is then wrong by pi times this at most (0.18 degrees), at the shortest period;
#: in a part of the run, by twice that
EVEN = 1e-3
BETWEEN = 4                    # the step of an even sequence is looked for between states up to so many apart


def spacing(times) -> float:
    """The spacing of ``times`` (s) when it is even, else a SelectionError."""
    times = np.asarray(times, dtype=np.float64)
    d = np.diff(times)
    if d.size + 1 < LEAST:
        raise SelectionError(f"frequencies need at least {LEAST} saved states, and here are {d.size + 1}")
    step = (times[-1] - times[0]) / d.size
    if not step > 0 or np.abs(times - times[0] - step * np.arange(times.size)).max() > EVEN * step:
        raise SelectionError("frequencies need saved states at even intervals: "
                             f"these are {d.min():.6g} to {d.max():.6g} s apart")
    return float(step)


def sequence(times) -> np.ndarray:
    """Which of the saved states frequencies are found from, as indices in ``times``: all of them where they are evenly spaced, else
    the longest sequence of them that is, without a gap (the first of equals). A SelectionError where it is too short."""
    times = np.asarray(times, dtype=np.float64)
    kept, _ = _sequence(times.tobytes())
    if kept.size < LEAST:
        spacing(times)                         # says why
    return kept


def step(times) -> float:
    """The spacing (s) of the states frequencies are found from; of a run without frequencies the mean one, or 1."""
    _, every = _sequence(np.asarray(times, dtype=np.float64).tobytes())
    if every is not None:
        return every
    return float(times[-1] - times[0]) / (times.size - 1) if times.size > 1 and times[-1] > times[0] else 1.0


def left_out(times) -> np.ndarray:
    """The saved states that are in no frequency, as indices in ``times``; none of a run that has no frequencies at all."""
    kept, every = _sequence(np.asarray(times, dtype=np.float64).tobytes())
    return np.setdiff1d(np.arange(times.size), kept) if every is not None else np.zeros(0, dtype=int)


def states_text(states, most=None) -> str:
    """The saved states ``states`` by number, "3, 7 to 9"; ``most``: so many of these parts, and how many states there are more."""
    parts = np.split(states, np.flatnonzero(np.diff(states) > 1) + 1)
    shown = parts if most is None or len(parts) <= most else parts[:most]
    more = sum(p.size for p in parts[len(shown):])
    return ", ".join(f"{p[0]}" + f" to {p[-1]}" * (p.size > 1) for p in shown) + f" and {more} more" * (more > 0)


@functools.lru_cache(maxsize=32)
def _sequence(raw) -> tuple:
    """(states, spacing) of :func:`sequence` in the float64 times ``raw``; no spacing where there is no such sequence."""
    t = np.frombuffer(raw)
    best = np.arange(t.size)
    try:
        return best, spacing(t)
    except SelectionError:
        best = best[:0]
    if t.size < LEAST or not np.isfinite(t).all() or (np.diff(t) < 0).any():
        return best, None
    gaps = np.sort(np.concatenate([t[k:] - t[:-k] for k in range(1, BETWEEN + 1)]))
    gaps = gaps[gaps > 0]
    # A sequence of n states has n - 1 gaps of one length: the lengths are tried from the most frequent on, until none is left
    # that could give a longer sequence than the one found
    low, high, first, last = (np.searchsorted(gaps, gaps * (1 + s * near), side) for near in (4 * EVEN, 1e-6)
                              for s, side in ((-1, "left"), (1, "right")))
    many, same = high - low, last - first      # as long within the tolerance, and as good as equal
    while many.size and many.max() + 1 > max(best.size, LEAST - 1):
        i = int(many.argmax())
        near = np.flatnonzero((np.abs(gaps - gaps[i]) <= EVEN * gaps[i]) & (many > 0))
        gap = gaps[near[same[near].argmax()]]
        best = _longest(t, gap, best)
        many[np.abs(gaps - gap) <= EVEN * gap] = many[i] = 0
    return best, spacing(t[best]) if best.size >= LEAST else None


def _longest(t, gap, best) -> np.ndarray:
    """The longest even sequence of states about ``gap`` apart, of every chain of such states; ``best`` where none is longer."""
    after = np.searchsorted(t, t + gap)        # the state nearest to a gap later, where one is near
    after = np.where((after == t.size) | (t + gap - t[after - 1] < t[np.minimum(after, t.size - 1)] - t - gap), after - 1, after)
    linked, length = np.abs(t[after] - t - gap) <= 4 * EVEN * gap, np.ones(t.size, dtype=int)
    links = np.flatnonzero(linked)
    for i in links[::-1]:
        length[i] += length[after[i]]
    heads = np.setdiff1d(links, after[links])
    for i in heads[np.argsort(-length[heads], kind="stable")]:
        if length[i] <= best.size:
            break
        chain = [int(i)]
        while linked[chain[-1]]:
            chain.append(int(after[chain[-1]]))
        best = _even(t, np.array(chain), best)
    return best


def _even(t, chain, best) -> np.ndarray:
    """The longest stretch of ``chain`` that :func:`spacing` takes; ``best`` where none is longer. State k, a time d after its first,
    is off the axis through the first and the last by EVEN of the step s at most: d / (k + EVEN) <= s <= d / (k - EVEN)."""
    x, every, near = t[chain], np.arange(1, chain.size), EVEN * (1 - 1e-6)          # rounding does not decide
    m = max(best.size, 2)                      # a longer one has its states m // 2 and m on one axis: only such starts are tried
    far, half = x[m:] - x[:-m], x[m // 2:x.size - m + m // 2] - x[:-m]
    for a in np.flatnonzero(np.abs(half - far * (m // 2) / m) <= 2.01 * EVEN * far / m):
        ahead = max(best.size, 1)              # so many states after the first make it longer than the best; more are read if they can
        while a + ahead < chain.size:
            k, d = every[:ahead], x[a + 1:a + 1 + ahead] - x[a]
            low, high = np.maximum.accumulate(d / (k + near)), np.minimum.accumulate(d / (k - near))
            ends = np.flatnonzero((low <= d / k) & (d / k <= high))
            if ends.size and ends[-1] + 2 > best.size:
                best = chain[a:a + ends[-1] + 2]
            if low[-1] > high[-1] or a + ahead + 1 == chain.size:      # no spacing serves them all, nor any more
                break
            ahead = min(2 * ahead, chain.size - a - 1)
    return best


def taper(n) -> np.ndarray:
    """Hann, sampled in the middle of each of the ``n`` intervals: its sum is n / 2, that of its square 3 n / 8."""
    return np.sin(math.pi * (np.arange(n) + 0.5) / n) ** 2


def slowest(n, dt, detrend=False) -> float:
    """The lowest frequency (1/s) looked for in a window: half a cycle in it, or one where it is detrended."""
    return (1.0 if detrend else 0.5) / (n * dt)


def frequencies(n, dt, signed=False, detrend=False, mean=False) -> np.ndarray:
    """The frequencies (1/s) of a window of ``n`` states ``dt`` apart: its own, j / (n dt), after the slowest candidate
    unless ``detrend``; with their negatives if ``signed``, and with 0 for the ``mean``."""
    f = np.arange(1, n // 2 + 1) / (n * dt)
    if not detrend:
        f = np.concatenate([[slowest(n, dt)], f])
    return np.concatenate([-f[::-1]] * signed + [[0.0]] * mean + [f])


def grid(n, dt, sel) -> np.ndarray:
    """The frequencies of an axis or a reduction of ``sel["frequency"]``, its range aside. The mean is on an axis only, and
    the candidates below 1 / T are in no sum: they are not independent. A signal has both the window's own and the mean.
    ``least``: those of so many cycles in the window or more."""
    part, signal = sel["frequency"], sel.get("value") == "signal"
    f = frequencies(n, dt, directed(sel), bool(sel.get("detrend")),
                    (signal or part["role"] in ("x", "y")) and has_mean(sel))
    return f[(np.abs(f) * n * dt > (1 if summed(sel) else part.get("least", 0)) - 1e-9) | signal & (f == 0)]


def has_mean(sel) -> bool:
    """The mean of the windows can be shown: it is not removed, and it is no coherence, which a constant has with anything."""
    return not sel.get("detrend") and sel.get("value", "power") != "coherence"


def summed(sel) -> bool:
    return sel["frequency"]["role"] == "reduce" and sel["frequency"].get("op", "sum") == "sum"


def between(f, first, last) -> np.ndarray:
    """Mask of the frequencies from ``first`` to ``last``, both included."""
    near = 1e-9 * np.abs(f).max()
    return (f >= first - near) & (f <= last + near)


def rows(n, dt, f, kind="fit") -> np.ndarray:
    """(frequency, cos or sin, state): what a window is multiplied by, time counted from its first state. All give zero
    for a constant, except at the frequency 0, whose first row takes the mean. ``kind``:

    fit        a and b of the fit with a constant, times sum h / 2: magnitude and phase
    explained  the sum of their squares is the variance a and b explain, on the same scale: power
    share      the projection on cos and sin alone: the terms of Parseval's sum
    detrended  the same of a window less its mean and line: a straight line gives zero too
    """
    t, h, f = np.arange(n) * dt, taper(n), np.abs(np.asarray(f, dtype=np.float64))
    a = 2 * math.pi * f[:, None] * t
    W = np.stack([np.cos(a), np.sin(a)], axis=1)
    B = W * h
    if kind == "detrended":
        line = np.stack([np.ones(n), 2 * np.arange(n) / max(n - 1, 1) - 1], axis=1)
        return B - (B @ line) @ np.linalg.solve(line.T @ line, line.T)
    B -= B.sum(axis=2, keepdims=True) * h / h.sum()
    if kind != "share":                        # at 2 / T the matrix is 1, and beyond it cos and sin hardly overlap
        for i in np.flatnonzero((f > 0) & (f * n * dt < 2)):
            v, V = np.linalg.eigh(B[i] @ W[i].T / (h.sum() / 2))
            B[i] = (V * v ** (-1.0 if kind == "fit" else -0.5)) @ V.T @ B[i]
    B[f == 0] = np.stack([np.ones(n) / n, np.zeros(n)])
    return B


def signal_row(n, dt, f, detrend=False) -> np.ndarray:
    """(state): the weights of the signal of the window's own frequencies ``f``, with its mean where 0 is among them, in the
    middle of a window of an odd number ``n`` of states."""
    h, k, own = taper(n), np.arange(n) - (n - 1) / 2, np.asarray(f, dtype=np.float64)
    row = 2 / n * np.cos(2 * math.pi * dt * own[own != 0][:, None] * k).sum(axis=0) * h
    if detrend:                                # cosines about the middle are even: of the line, the mean alone is left
        return row - row.mean()
    return row - row.sum() * h / h.sum() + (own == 0).any() * h / h.sum()


def senses(cos, sin, f):
    """The transform of a complex series at the signed frequencies ``f`` from its products with the cos and sin
    rows: positive for a coefficient whose phase falls, a wave cos(m lon - 2 pi f t) that travels east."""
    return cos + 1j * np.sign(f) * sin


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
    states: np.ndarray           # the saved states read, evenly spaced: those between first and last, less any that are not
    starts: np.ndarray           # first state of each window
    centres: np.ndarray          # s, the middle of each
    f: np.ndarray                # 1/s
    signed: bool                 # of coefficients: a positive frequency travels east
    middle: float                # s, the instant phases refer to
    detrend: bool = False        # less their mean and line of best fit
    summed: bool = False         # over frequency
    hidden: tuple = ()           # the window's own frequencies below and above the range of an axis, where it adds them up

    @property
    def first(self) -> int:
        return int(self.states[0])

    @property
    def last(self) -> int:
        return int(self.states[-1])

    @property
    def places(self) -> np.ndarray:
        """Where in ``states`` each window starts."""
        return np.searchsorted(self.states, self.starts)

    @property
    def length(self) -> float:
        """The time a window covers (s)."""
        return self.n * self.dt

    @property
    def overlap(self) -> float:
        k = self.starts.size
        return max(0.0, 1 - (self.places[-1] - self.places[0]) / (k - 1) / self.n) if k > 1 else 0.0

    def kind(self, value) -> str:
        """Which of :func:`rows` give ``value``."""
        if value == "signal":
            return "signal, detrended" if self.detrend else "signal"
        return "detrended" if self.detrend else "fit" if value != "power" else "share" if self.summed else "explained"

    def status(self) -> np.ndarray:
        """Of each frequency: "mean", "fitted" (below 1 / T), "native" (one of the window's own) or "between" two of those."""
        c = np.abs(self.f) * self.length
        native = np.abs(c - np.rint(c)) < 1e-6 * np.maximum(c, 1)
        return np.where(c == 0, "mean", np.where(c < 1 - 1e-6, "fitted", np.where(native, "native", "between")))

    def rows(self, value, fs=slice(None)) -> np.ndarray:
        """What a window is multiplied by, at the frequencies ``fs`` of ``f``: each has rows of its own."""
        if value == "signal":                  # one row, and none for the sine
            row = signal_row(self.n, self.dt, self.f, self.detrend)
            return np.stack([row, np.zeros(self.n)])[None]
        return rows(self.n, self.dt, self.f[fs], self.kind(value))

    def scale(self, value) -> np.ndarray:
        """What |X|^2 is multiplied by for power, and |X| otherwise, at each frequency."""
        both = 1.0 if self.signed else 2.0
        last = np.isclose(np.abs(self.f) * 2 * self.dt, 1.0, rtol=1e-9)      # cos only: its own negative
        c = np.where(last, both / 2, both)
        h = taper(self.n)
        return np.where(self.f == 0, 1.0, c / (self.n * (h * h).sum()) if value == "power" else c / h.sum())

    def turn(self) -> np.ndarray:
        """(window, frequency): the factor that brings the phase of X from the window's first state to ``middle``."""
        sense = -np.sign(self.f) if self.signed else np.ones(self.f.size)
        t = self.centres - (self.n - 1) / 2 * self.dt - self.middle
        return np.exp(-2j * math.pi * np.abs(self.f)[None, :] * sense[None, :] * t[:, None])


def windows(times, sel) -> Windows:
    """What ``sel`` takes. ``sel["window"]`` is the states of a window (absent: the whole range); ``sel["frequency"]``
    is fixed at ``value`` (1/s; 0: the mean), or has ``first`` and ``last`` (absent: every frequency of the window; 0 stands
    for the mean too). ``sel["detrend"]``: less their mean and line. The windows of a signal have an odd number of states.
    Of the states in the range, those of :func:`sequence` are read."""
    t, part, signed = sel["time"], sel["frequency"], directed(sel)
    S = times.size
    a, b = (0, S - 1) if t["role"] == "fixed" else (int(t.get("first", 0)), int(t.get("last", S - 1)))
    if not 0 <= a <= b < S:
        raise SelectionError("saved time range out of range")
    states = sequence(times)
    states = states[(states >= a) & (states <= b)]
    if states.size < LEAST:
        spacing(times[states])                 # says so; that the states are even has been seen of the whole sequence
    dt, N = step(times), states.size
    n = min(int(sel.get("window") or N), N)
    signal = sel.get("value") == "signal"
    if n < LEAST - signal:                     # the shortest, less the state that makes its number odd
        raise SelectionError(f"a window needs at least {LEAST} saved states")
    n -= signal and 1 - n % 2                  # its middle is a saved state
    if t["role"] == "fixed":
        now = np.interp(float(t["index"]), np.arange(S), times)
        starts = np.array([min(max(round(np.interp(now, times[states], np.arange(N)) - (n - 1) / 2), 0), N - n)])
    elif t["role"] == "reduce":                # as many as overlap by half, spread over the range; at least two, one
        k = 1 if n == N else max(1 + (N - n) // (n // 2), 2)              # at each end, where one leaves states out
        starts = np.rint(np.linspace(0, N - n, k) + states[0]).astype(int) - states[0]
    else:
        if n == N:
            raise SelectionError("the window is as long as the range: a shorter one can move along the time axis")
        starts = np.arange(0, N - n + 1, 1 if signal else -(-(N - n + 1) // PLACES))         # a signal is read at every state
    starts = states[starts]
    detrend, f, hidden = bool(sel.get("detrend")), grid(n, dt, sel), ()
    if part["role"] == "fixed":
        v = float(part["value"])
        if v == 0 and not has_mean(sel):
            raise SelectionError("the mean is removed with the trend" if detrend else "a mean has no coherence")
        f = np.array([math.copysign(min(max(abs(v), slowest(n, dt, detrend)), 0.5 / dt), v if signed else 1.0) if v else 0.0])
    elif part.get("first") is not None:
        if part.get("beyond"):
            own, near = frequencies(n, dt, signed, True), 1e-9 * np.abs(f).max()
            hidden = own[own < part["first"] - near], own[own > part["last"] + near]
        f = f[between(f, part["first"], part["last"])]
        if f.size == 0:
            raise SelectionError("no frequency of this window lies in the range: a longer window has more")
    return Windows(n, dt, states, starts, times[starts] + (n - 1) / 2 * dt, f, signed, float(times[states[0]] + times[states[-1]]) / 2,
                   detrend, summed(sel), hidden)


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
    if value == "signal":
        if directed(sel):
            raise SelectionError("a signal is of the field, not of its coefficients")
        if role["frequency"] != "reduce" or sel["frequency"].get("op", "sum") != "sum":
            raise SelectionError("a signal is the sum of a range of periods: give frequency its sum")
        if role["time"] == "reduce":
            raise SelectionError("a signal is at one time or along it: give time a slice or an axis")
        if any(r == "reduce" and sel[c].get("op", "mean") != "mean" for c, r in role.items() if c != "frequency"):
            raise SelectionError("of a signal only the means are taken, before it is filtered")
        return
    for c, r in role.items():
        op = sel[c].get("op", "mean")
        if r == "reduce" and (op != "mean" or c == "frequency"):
            raise SelectionError(f"{c} {op} of a {'coherence' if value == 'coherence' else 'complex amplitude'} is not defined")
    if value == "coherence":
        if directed(sel):
            raise SelectionError("coherence with a point is of the field, not of its coefficients")
        if role["time"] != "reduce":
            raise SelectionError("coherence compares windows over a range: give time its mean")
        if not sel.get("reference"):
            raise SelectionError("coherence needs a reference point")


__all__ = ["LEAST", "MEAN", "VALUES", "Windows", "between", "chance", "check", "frequencies", "grid", "has_mean", "left_out", "rows",
           "senses", "sequence", "signal_row", "slowest", "spacing", "states_text", "step", "taper", "windows"]
