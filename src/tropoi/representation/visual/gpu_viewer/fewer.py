"""A run with only its strongest frequencies: which they are, and the sums that rebuild a saved state from them (no CuPy).

The saved states of a run are as many numbers in time as there are states. Written as a Fourier series they are no fewer,
but some of its frequencies, the orbit and the solar day above all, can hold most of the change. Here every frequency of the
run is ranked once, for the whole state and not for one quantity, so that the same few serve every plot; the state rebuilt
from the first K of them and its mean is then shown in place of the saved one (kept.py), and what is drawn, a product or a
maximum too, is formed of it as it is of the saved ones.

* The series is over a window of whole solar days and, as nearly as it can, whole orbits (:func:`window`): only there does
  each of them have a frequency of its own, rather than be spread over its neighbours. No taper, and no trend removed: a
  state rebuilt from every frequency is the saved one.
* A frequency's rank is the mean of its shares of three variances in time over the whole atmosphere: of the wind, as kinetic
  energy, of temperature, and of ln pₛ; of a shallow layer, of the wind and of φ; of a barotropic one, of the wind.
* States outside the window, a few at the end, are given by the series too, which repeats itself after the window.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from tropoi.spatial.laplacian import laplacian_eigenvalues

from . import periods
from .catalog import SelectionError
from .external import SOLVER

GIVEN_UP = 0.05                # share of the states that the window may leave out to hold whole days and orbits
AS_GOOD = 0.02                 # windows as near to that, in cycles, as the best one: the longest of them is taken
WORKERS = 2                    # more gain little: the transforms wait for memory


@dataclass(frozen=True)
class _Window:
    """The saved states the series is of, ``dt`` seconds apart, and where on that axis every saved state lies."""
    states: np.ndarray
    dt: float
    place: np.ndarray                  # of each saved state, in steps from the first of ``states``

    @property
    def n(self) -> int:
        return self.states.size

    @property
    def most(self) -> int:
        """How many frequencies it has: j / (n dt), j = 1 ... n // 2."""
        return self.n // 2

    def waves(self, states, k) -> np.ndarray:
        """(state, cos and sin of each): the frequencies ``k`` / (n dt) at the saved ``states``."""
        turn = 2 * math.pi * np.remainder(np.outer(self.place[states], k) / self.n, 1.0)
        return np.stack([np.cos(turn), np.sin(turn)], axis=2).reshape(len(turn), -1)

    def finders(self, k, part=slice(None)) -> np.ndarray:
        """(cos and sin of each, state): what the states ``part`` of the window are multiplied by, and summed, for the
        coefficients of :meth:`waves`. The fastest frequency of an even number of states has no sine."""
        k = np.asarray(k)
        out = self.waves(self.states[part], k).T * (2 / self.n)
        fastest = np.flatnonzero(2 * k == self.n)
        out[2 * fastest] /= 2
        out[2 * fastest + 1] = 0.0
        return out


def window(times, day=None, orbit=None) -> _Window:
    """The window in a run saved at ``times`` (s): its longest even sequence of states, less as many at the end as make it
    whole solar days ``day`` and orbits ``orbit`` (s; None: there is none)."""
    times = np.asarray(times, dtype=np.float64)
    states, dt = periods.sequence(times), periods.step(times)
    N, off = states.size, 0.0
    n = np.arange(N, max(N - int(GIVEN_UP * N), periods.LEAST) - 1, -1)
    for cycle in (day, orbit):
        if cycle and N * dt >= cycle:
            cycles = n * dt / cycle
            off = off + np.abs(cycles - np.round(cycles))
    n = int(n[np.flatnonzero(off <= np.min(off) + AS_GOOD)[0]]) if np.ndim(off) else N
    place = (times - times[states[0]]) / dt
    place[states] = np.arange(N)
    return _Window(states[:n], dt, place)


@dataclass(frozen=True)
class _Ranking:
    """The frequencies of a run from the strongest on: ``order``, k of each, and the share of each variance that the first K
    of them hold together, ``held[name][K - 1]``."""
    window: _Window
    order: np.ndarray
    held: dict

    @property
    def most(self) -> int:
        return self.order.size

    def count(self, f) -> int:
        """How many frequencies the fraction ``f`` of the slider stands for, whose scale is logarithmic."""
        return int(round(self.most ** min(max(f, 0.0), 1.0)))

    def __deepcopy__(self, memo):              # with a state that is tried out (drops.py): nothing here changes
        return self

    def nbytes(self, info, kept) -> int:
        """What the coefficients of ``kept`` frequencies and the mean would take, every row of the state in single precision."""
        return (1 + 2 * kept) * info.rows * (info.l_max + 1) * (info.l_max + 2) // 2 * 8

    def rebuilt(self, x, kept) -> np.ndarray:
        """Every saved state of the coefficients ``x``, (saved state, anything), from the strongest ``kept`` frequencies and the mean."""
        at, k = self.window, self.order[:kept]
        F = np.fft.fft(x[at.states], axis=0)
        some = np.zeros_like(F)
        on = np.concatenate([[0], k, at.n - k])
        some[on] = F[on]
        out = np.empty_like(x, dtype=F.dtype)
        out[at.states] = np.fft.ifft(some, axis=0)
        beyond = np.setdiff1d(np.arange(len(x)), at.states)
        if beyond.size:
            out[beyond] = at.waves(beyond, k) @ (at.finders(k) @ x[at.states]) + x[at.states].mean(axis=0)
        return out

    def frac(self, kept) -> float:
        return math.log(kept) / math.log(self.most) if self.most > 1 else 1.0

    def frequency(self, i) -> float:
        """The ``i``-th strongest (1/s)."""
        return float(self.order[i]) / (self.window.n * self.window.dt)


def read_kept(text) -> tuple:
    """``2`` or ``1%`` as ("count", 2) or ("share", 0.01)."""
    share = str(text).strip().endswith("%")
    try:
        v = float(str(text).strip().removesuffix("%"))
    except ValueError:
        v = math.nan
    if not (v > 0 and math.isfinite(v) and (v <= 100 if share else v == int(v))):
        raise ValueError(f"--frequencies {text}: write how many to keep, 2, or a share of them, 1%")
    return ("share", v / 100) if share else ("count", int(v))


def refusal(info) -> str:
    """Why the frequencies of a run cannot be ranked; empty when they can."""
    if info.solver == SOLVER:
        return "this is for runs of Palintropos: another model's fields are read from its file as they are shown"
    if info.basis is not None:
        return "this file has no saved states to choose frequencies of: it is a few functions of time already"
    try:
        periods.sequence(info.times)
    except SelectionError as err:
        return str(err)
    return ""


def weights(info, degree, order) -> dict:
    """{variance: {row of the state: weight of each coefficient}}: the variance over the sphere and, by the thickness of the
    layers, the column is the sum of weight times |coefficient|^2. That of the wind is its kinetic energy."""
    twice = np.where(order == 0, 1.0, 2.0)
    lam = laplacian_eigenvalues(int(np.max(degree)), info.radius)[degree]
    wind = np.divide(-0.5 * twice, lam, out=np.zeros(lam.shape), where=lam != 0)
    out = {}
    for name, field, w in (("wind", "zeta", wind), ("wind", "delta", wind), ("T", "temperature", twice), ("ln pₛ", "ln_ps", twice), ("φ", "phi", twice)):
        spec = info.fields.get(field)
        if spec is None:
            continue
        thick = np.diff(info.interfaces) if spec["levels"] and info.interfaces is not None and info.interfaces.size == spec["count"] + 1 \
            else np.full(spec["count"], 1.0 / spec["count"])
        out.setdefault(name, {}).update({spec["row0"] + k: w * thick[k] for k in range(spec["count"])})
    return out


def rank(info, at, degree, order, read, progress=lambda done: None) -> _Ranking:
    """Rank the frequencies of the window ``at``. ``read(row)``: the coefficients (window state, packed (n, m)) of one row of the
    state, whose ``degree`` and ``order`` are given. ``progress`` is told the share done."""
    parts = weights(info, degree, order)

    def power(name, row, w, x):
        x = np.ascontiguousarray((x - x[:1]).T)                 # without what never changes, which single precision would spread
        F = np.fft.fft(x, axis=1)
        P = w @ (F.real.astype(np.float64) ** 2 + F.imag.astype(np.float64) ** 2)
        both = P[1:at.most + 1] + P[:-at.most - 1:-1]           # a frequency and its negative
        if at.n % 2 == 0:
            both[-1] = P[at.most]
        return name, both / at.n ** 2

    total = {name: np.zeros(at.most) for name in parts}
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs, count, every = [], 0, sum(len(rows) for rows in parts.values())
        for name, rows in parts.items():
            for row, w in rows.items():
                count += 1
                progress(count / (every + 1))
                jobs.append(pool.submit(power, name, row, w, read(row)))
                if len(jobs) >= 2 * WORKERS:                    # no more rows in memory than are worked on
                    done, got = jobs.pop(0).result()
                    total[done] += got
        for job in jobs:
            done, got = job.result()
            total[done] += got
    shares = {name: P / P.sum() for name, P in total.items() if P.sum() > 0}
    score = np.mean(list(shares.values()), axis=0) if shares else np.zeros(at.most)
    best = np.argsort(-score, kind="stable")
    return _Ranking(at, best + 1, {name: np.minimum(np.cumsum(s[best]), 1.0) for name, s in shares.items()})


def name(ranking, i, day, orbit, clock) -> str:
    """The ``i``-th strongest frequency as so many cycles in an orbit or a solar day, where it is one, else by its period."""
    at, f = ranking.window, ranking.frequency(i)
    for cycle, text in ((orbit, "orbit"), (day, "solar day")):
        if not cycle or at.n * at.dt < (1 - 1e-3) * cycle:
            continue
        j = round(f * cycle)
        if 1 <= j <= 12 and abs(f - j / cycle) * at.n * at.dt < 0.25 and cycle > 2 * at.dt:
            return f"{j}/{text}"
    return clock.length(1 / f)


__all__ = ["name", "rank", "read_kept", "refusal", "weights", "window"]
