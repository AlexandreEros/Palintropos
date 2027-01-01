"""A run without its stack of states: time written as a few functions, and one field of the whole state for each.

A ``.trop`` capsule holds every saved state, thousands of them. Most of what they say is said many times over: the year,
the day and a limited number of patterns of weather. Here the state is a sum of products

    x(t) = Σ_j  w_j(t) · F_j,

with w_j a real function of time and F_j the coefficients of one state. Whoever reads the run, at one time, as a mean over many
or at a frequency, needs the numbers w_j(t) and the few F_j, never the states. The functions are, in this order:

* **clocks**: the products of the harmonics of each clock, 1, cos and sin of 2π k φ. A :class:`_Clock` is a phase φ(t) that
  comes back after its period: the solar day (phase H, harmonic q), the orbit (mean anomaly M, harmonic p). With two of them the
  coefficients lie on the lattice of frequencies q / day + p / orbit (:meth:`_Basis.lattice`). Another clock is another entry.
* **slow** terms: Legendre polynomials over the run, for a trend that no clock has.
* **modes**: the patterns that hold most of what is left, and their series, one number for each saved state (an orthogonal
  decomposition of the remainder of wind, temperature and ln pₛ together). This is the weather.
* **exact** states: the first and the last, as saved in single precision. A start from rest is no part of any climate.

What is left after these is *not* in the file. It is measured state by state against the run and recorded (``left_out``), and the
run, which is only read, stays where it is: the file names it by its SHA-256.

Coefficients and series are integers times a step. The step is uniform in the variance over the sphere, so that precision goes where the
variance is and the many small coefficients become zeros, which a ZIP file stores in next to nothing; it is chosen so that rounding adds
at most the share ``QUIET`` to what the functions leave out.

The file is a ZIP like a capsule and has its suffix, but another ``format``: what reads capsules refuses it by name
(:class:`~.trop.Trop`). NumPy and the standard library only.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from .trop import METADATA, RECORDS, Trop, TropError, _strict

FORMAT = "palintropos.compact/1"
QUIET = 0.02                   # what rounding may add to the variance left out, as a share of it
MODES, HARMONICS, SLOW = 200, 3, 2
SPARE, PASSES = 20, 2          # of the randomized search for the modes: more directions than are kept, and passes over the run
LARGEST = 2 ** 30              # integer a number is stored as
ALIKE = 1e-6                   # of the largest singular value of the functions: below it, single precision does not tell them apart
BLOCK = 256                    # states packed at once


@dataclass(frozen=True)
class _Clock:
    """A cyclic coordinate of time: ``phase`` runs from 0 to 1 in ``period`` seconds, and is 0 at ``epoch``."""
    name: str                          # solar day, orbit
    symbol: str                        # of the phase: H, M
    harmonic: str                      # of its harmonics: q, p
    period: float
    epoch: float
    harmonics: int
    tick: float | None = None          # the phase of a saved state, where the last harmonic has two states in each of its cycles: no sine is seen

    def phase(self, t):
        return (np.asarray(t, dtype=np.float64) - self.epoch) / self.period

    def functions(self, phase) -> np.ndarray:
        """(phase, function): 1, then cos and sin of each harmonic."""
        a, out = 2 * math.pi * np.asarray(phase, dtype=np.float64), [np.ones(np.shape(phase))]
        for k in range(1, self.harmonics + 1):
            if k == self.harmonics and self.tick is not None:
                out.append(np.cos(k * (a - 2 * math.pi * self.tick)))
            else:
                out += [np.cos(k * a), np.sin(k * a)]
        return np.stack(out, axis=-1)

    def turning(self) -> dict:
        """{k: its row over :meth:`functions` that gives the amplitude of exp(2π i k φ)}, k of either sign."""
        n = 1 + 2 * self.harmonics - (self.tick is not None)
        out = {0: np.eye(n)[0].astype(complex)}
        for k in range(1, self.harmonics + 1):
            row = np.zeros(n, dtype=complex)
            if k == self.harmonics and self.tick is not None:          # half of it in either sense: the states cannot tell
                row[2 * k - 1] = 0.5
                out[k], out[-k] = (row * np.exp(s * 2j * math.pi * k * self.tick) for s in (-1, 1))
            else:
                row[2 * k - 1], row[2 * k] = 0.5, -0.5j
                out[k], out[-k] = row, row.conj()
        return out


class _Basis:
    """The functions of time of one file, at its saved ``times``, between them, or at phases of its clocks."""

    def __init__(self, times, clocks=(), slow=0, series=None, exact=()):
        self.times = np.asarray(times, dtype=np.float64)
        self.clocks, self.slow, self.exact = tuple(clocks), int(slow), np.asarray(exact, dtype=int)
        self.series = np.zeros((self.times.size, 0), np.float32) if series is None else series
        self.parts = dict(clocks=math.prod(c.functions(0.0).size for c in self.clocks), slow=self.slow,
                          modes=self.series.shape[1], exact=self.exact.size)

    @property
    def count(self) -> int:
        return sum(self.parts.values())

    def smooth(self, t) -> np.ndarray:
        """The clocks and the slow terms at any time ``t`` (s)."""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        return np.concatenate([self._clocks([c.functions(c.phase(t)) for c in self.clocks], t.size), self._slow(t)], axis=1)

    def _clocks(self, functions, n):
        out = np.ones((n, 1))
        for f in functions:
            out = (out[:, :, None] * f[:, None, :]).reshape(n, -1)
        return out

    def _slow(self, t):
        a, b = self.times[0], self.times[-1]
        x = 2 * (t - a) / (b - a) - 1 if b > a else np.zeros(t.size)
        return np.polynomial.legendre.legvander(x, self.slow)[:, 1:]

    @cached_property
    def table(self) -> np.ndarray:
        """(saved state, function), float32."""
        exact = np.zeros((self.times.size, self.exact.size), np.float32)
        exact[self.exact, np.arange(self.exact.size)] = 1
        return np.concatenate([self.smooth(self.times).astype(np.float32), self.series, exact], axis=1)

    def samples(self, ptr, states, weights) -> np.ndarray:
        """(sample, function): of sums over saved states, sample i over ``states[ptr[i]:ptr[i + 1]]`` with their ``weights``."""
        ptr = np.asarray(ptr, dtype=np.int64)
        states, weights = np.asarray(states)[ptr[0]:ptr[-1]], np.asarray(weights)[ptr[0]:ptr[-1]]
        ptr = ptr - ptr[0]
        if states.size == ptr.size - 1 and (weights == 1).all() and (np.diff(ptr) == 1).all():
            return self.table[states]
        out = np.empty((ptr.size - 1, self.count), np.float32)
        for i, (a, b) in enumerate(zip(ptr[:-1], ptr[1:])):
            out[i] = weights[a:b].astype(np.float64) @ self.table[states[a:b]]
        return out

    def between(self, x) -> np.ndarray:
        """(1, function) at the place ``x`` among the saved states, 2.5 being half way from the third to the fourth: the clocks go
        on, the series and the exact states are joined by a straight line."""
        i = min(int(math.floor(x)), self.times.size - 2)
        w, n = x - i, self.parts["clocks"] + self.parts["slow"]
        out = ((1 - w) * self.table[i].astype(np.float64) + w * self.table[i + 1])[None]
        out[:, :n] = self.smooth((1 - w) * self.times[i] + w * self.times[i + 1])
        return out.astype(np.float32)

    def at_phases(self, phases) -> np.ndarray:
        """(sample, function) of the climate the clocks hold at ``phases``, {name of a clock: its phases, broadcast together}. A clock
        that is not named is averaged over. The slow terms and the modes have their mean over the run."""
        unknown = set(phases) - {c.name for c in self.clocks}
        if unknown:
            raise ValueError(f"no clock named {', '.join(sorted(unknown))} (there are: {', '.join(c.name for c in self.clocks) or 'none'})")
        given = dict(zip(phases, np.broadcast_arrays(*(np.atleast_1d(v) for v in phases.values()))))
        n = next(iter(given.values())).size if given else 1
        rows = []
        for c in self.clocks:
            f = c.functions(given.get(c.name, np.zeros(n)))
            if c.name not in given:
                f[:, 1:] = 0
            rows.append(f)
        k = self.parts["clocks"]
        out = np.zeros((n, self.count))
        out[:, :k] = self._clocks(rows, n)
        out[:, k:self.count - self.exact.size] = self.table[:, k:self.count - self.exact.size].mean(axis=0, dtype=np.float64)
        return out.astype(np.float32)

    def lattice(self) -> dict:
        """{(k of each clock): row over the functions of the clocks}: times the fields, the amplitude of exp(2π i Σ k φ), whose
        frequency is Σ k / period."""
        out = {(): np.ones(1, dtype=complex)}
        for c in self.clocks:
            out = {(*ks, k): np.outer(a, b).ravel() for ks, a in out.items() for k, b in c.turning().items()}
        return out


def clock(name, symbol, harmonic, period, epoch, times, step, most=HARMONICS):
    """The clock of a cycle of ``period`` seconds in a run saved at ``times``, about ``step`` seconds apart: with as many harmonics, at ``most``, as
    the states resolve. None where they do not resolve the cycle, or hold less than one: what cannot be told from a trend is not called a season."""
    times = np.asarray(times, dtype=np.float64)
    resolved = period / (2 * step) * (1 + 1e-6)
    harmonics = min(int(resolved), int(most))
    if harmonics < 1 or times[-1] - times[0] < period * (1 - 1e-3):
        return None
    c = _Clock(name, symbol, harmonic, float(period), float(epoch), harmonics)
    if abs(harmonics / resolved - 1) < 1e-4:
        c = _Clock(**{**asdict(c), "tick": float(c.phase(times[0]) % 1)})
    return c


# ---------------------------------------------------------------------------
# Making one
# ---------------------------------------------------------------------------

def _digest(path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _packed(run, degree, order, rows, folder):
    """The states of an open capsule, (row, state, coefficient) complex64, in a file of ``folder``: by row, as the fit reads them."""
    S = run.arrays["atmosphere"]["shape"][0]
    out = np.lib.format.open_memmap(Path(folder) / "states.npy", "w+", np.complex64, (rows, S, degree.size))
    block, at = np.empty((rows, min(BLOCK, S), degree.size), np.complex64), 0
    for i, frame in enumerate(run.states(degree, order)):
        block[:, i - at] = frame
        if i - at + 1 == block.shape[1] or i == S - 1:
            out[:, at:i + 1] = block[:, :i + 1 - at]
            at = i + 1
    return out


def _modes(rows, count, keep, span, seed=0):
    """(state, mode): the ``count`` orthonormal series that hold most of the remainder of the run outside the columns ``span``, by a
    randomized search (Halko, Martinsson and Tropp 2011, SIAM Review 53, 217). ``rows()`` gives the scaled rows of the state one by
    one; the states that ``keep`` leaves out (0) have no part in it. Fewer come back where the remainder has no more."""
    S, held, n = keep.size, keep > 0, span.shape[1]
    size = min(count + SPARE, int(keep.sum()) - span.shape[1])
    if count < 1 or size < 1:
        return np.zeros((S, 0), np.float32)

    def outside(Y):
        """An orthonormal basis of ``Y`` outside ``span``: factored together, so that it is outside even where ``Y`` has fewer directions than
        columns and the last of them are arbitrary."""
        Q = np.zeros_like(Y)
        Q[held] = np.linalg.qr(np.concatenate([span[held], Y[held] - span[held] @ (span[held].T @ Y[held])], axis=1))[0][:, n:]
        return Q

    Y = np.random.default_rng(seed).standard_normal((S, size)).astype(np.float32) * keep[:, None]
    for _ in range(PASSES + 1):
        Q = outside(Y)
        Y, G = np.zeros_like(Q), np.zeros((size, size))
        for x in rows():
            Z = x.T @ Q
            Y += x @ Z
            G += Z.T @ Z
    # of the last pass: the strongest directions within Q
    power, V = np.linalg.eigh(G)
    some = power[::-1][:count] > 1e-13                 # of a variance: less is the rounding of single precision
    V = np.ascontiguousarray(V[:, ::-1][:, :count][:, some]).astype(np.float32)
    return np.ascontiguousarray(Q @ V)


def _planes(a) -> np.ndarray:
    """Integers as (byte of the number, number): like bytes lie together, and the ZIP file is smaller."""
    a = np.ascontiguousarray(a)
    most = int(np.abs(a).max(initial=0))
    a = a.astype(np.int8 if most < 128 else np.int16 if most < 2 ** 15 else np.int32)
    return a.reshape(-1, 1).view(np.uint8).T


def _joined(planes, shape) -> np.ndarray:
    return np.ascontiguousarray(planes.T).view({1: np.int8, 2: np.int16, 4: np.int32}[planes.shape[0]]).reshape(shape)


def _companions(run) -> dict:
    """{array: indices of its gridded variables} of a capsule's arrays sampled with its states; ``None`` for one sampled at other times."""
    times, out = run.times("atmosphere"), {}
    for name in ("surface", "substrate", "radiation"):
        spec = run.arrays[name]
        planes = [i for i, v in enumerate(spec["variables"]) if v["representation"] == "grid"] if spec["shape"][0] else []
        if planes:
            out[name] = planes if np.array_equal(run.times(name), times) else None
    return out


def compact(source, out, *, clocks, variance, modes=MODES, slow=SLOW, invocation=None, log=print) -> dict:
    """Write the compact file ``out`` of the capsule ``source`` and return its metadata. ``variance``: {name: {row of the state: weight of each
    packed coefficient}}, the variances that the modes share and errors are told in; every row is in one of them."""
    source, out = Path(source).resolve(), Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists and is not replaced")
    partial = out.with_name(out.name + ".partial")
    with Trop(source) as run, tempfile.TemporaryDirectory(dir=out.resolve().parent, prefix=".compact-") as folder:
        L = run.metadata["horizontal"]["retained_truncation"]
        L = int(run.metadata["horizontal"]["l_max"] if L is None else min(L, run.metadata["horizontal"]["l_max"]))
        order = np.concatenate([np.full(L + 1 - m, m) for m in range(L + 1)])
        degree = np.concatenate([np.arange(m, L + 1) for m in range(L + 1)])
        times = run.times("atmosphere")
        S, R = times.size, 1 + max(r for rows in variance.values() for r in rows)
        log(f"reading {S} states of {source.name}")
        states = _packed(run, degree, order, R, folder)
        weight, family = np.zeros((R, degree.size)), np.empty(R, dtype=object)
        for name, rows in variance.items():
            for r, w in rows.items():
                weight[r], family[r] = w, name
        if any(f is None for f in family):
            raise ValueError("every row of the state needs a variance")
        exact = np.unique([0, S - 1])
        keep = np.ones(S, np.float32)
        keep[exact] = 0
        if S < 8:
            raise TropError(f"{source}: {S} saved states are as few as a compact file would hold")
        slow = min(slow, S - 3)
        basis = _Basis(times, clocks, slow)
        B = basis.smooth(times)
        norm = np.linalg.norm(B, axis=0)
        # least squares by singular values: where two functions are one at these states, or are more than the states, single precision cannot
        # tell them apart, and the smallest coefficients that give the states are taken
        span, sizes, turn = np.linalg.svd(B / norm * keep[:, None], full_matrices=False)
        told = sizes > ALIKE * sizes[0]
        span, sizes, turn = span[:, told], sizes[told], turn[told]
        condition = float(sizes[0] / sizes[-1])
        if sizes.size < norm.size:
            log(f"only {sizes.size} of the {norm.size} functions of the clocks and the trend can be told apart at these {S} states: "
                "their sum is that of the run, the share of each harmonic is not known")
        span32, used = span.astype(np.float32), keep[:, None]
        total = {name: 0.0 for name in variance}
        for r in range(R):
            x = np.asarray(states[r])
            d = (x - x.mean(axis=0)).astype(np.complex64)
            total[family[r]] += float((d.real ** 2 + d.imag ** 2).sum(axis=0, dtype=np.float64) @ weight[r])
        scale = np.stack([np.sqrt(weight[r] / (total[family[r]] or 1.0)) for r in range(R)])

        def rows():
            for r in range(R):
                x = np.asarray(states[r]) * scale[r].astype(np.float32)
                yield x.view(np.float32) * used

        log(f"finding {modes} modes beside {basis.count} functions: " + ", ".join(["mean", *(c.name for c in clocks), "trend"]))
        U = _modes(rows, modes, keep, span32)
        # the fields, scaled: each is of a function of unit length, so its squares are shares of variance
        unit = np.concatenate([(turn.T / sizes) @ span.T, U.T]).astype(np.float32)
        functions = np.concatenate([B / norm, U], axis=1).astype(np.float32)
        F = np.empty((functions.shape[1], R, degree.size), np.complex64)
        for r in range(R):
            F[:, r] = _times(unit, np.asarray(states[r]) * scale[r].astype(np.float32))
        held = np.zeros(R)
        for r in range(R):
            E = np.asarray(states[r]) * scale[r].astype(np.float32) - _times(functions, F[:, r])
            held[r] = float((np.abs(E[keep > 0]) ** 2).sum(dtype=np.float64))
        remainder = {name: max(sum(held[r] for r in rows), 1e-12) for name, rows in variance.items()}
        # steps: rounding of a number to a multiple of d adds d^2 / 12, half of QUIET to the fields and half to the series
        real = np.where(order == 0, 1, 2)
        step = np.empty(R)
        for name, members in variance.items():
            numbers = sum(int(real[weight[r] > 0].sum()) for r in members)
            largest = max(float(np.abs(F[:, r].view(np.float32)).max()) for r in members)          # which 32 bits are to hold
            for r in members:
                step[r] = max(math.sqrt(12 * QUIET / 2 * remainder[name] / (numbers * F.shape[0])), largest / LARGEST, 1e-30)
        scaled = F.view(np.float32).reshape(F.shape + (2,)) / step[None, :, None, None].astype(np.float32)
        q_fields = np.rint(scaled).astype(np.int32)
        size = np.sqrt((np.abs(F[len(norm):]) ** 2).sum(axis=(1, 2), dtype=np.float64))                # of each mode, all variances together
        series_step = math.sqrt(12 * QUIET / 2 * min(remainder.values()) / (max(U.shape[1], 1) * S)) / np.maximum(size, 1e-30)
        series_step = np.maximum(series_step, 1 / LARGEST)
        q_series = np.rint(U / series_step).astype(np.int32)
        back = np.divide(1.0, scale, out=np.zeros_like(scale), where=scale > 0) * step[:, None]
        metadata = {k: run.metadata[k] for k in ("name", "run_id", "model", "solver", "created", "time_units", "configuration", "code",
                                                 "horizontal", "vertical", "substrate", "constants") if k in run.metadata}
        metadata["arrays"] = {name: {k: v for k, v in spec.items() if k in ("variables", "axes", "shape", "dtype")}
                              for name, spec in run.arrays.items()}
        names = {}
        zipped = zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, allowZip64=True)
        try:
            def member(name, a, **about):
                with zipped.open(f"{name}.npy", "w", force_zip64=True) as fh:
                    np.lib.format.write_array(fh, np.ascontiguousarray(a), allow_pickle=False)
                names[name] = dict(about, sha256=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())

            member("fields", _planes(q_fields), shape=q_fields.shape)
            member("steps", back)
            member("series", _planes(q_series), shape=q_series.shape)
            member("series_steps", series_step)
            member("norm", norm)
            member("states", np.stack([states[:, i] for i in exact]))
            for name in run.arrays:
                if run.arrays[name]["shape"][0]:
                    member(f"{name}_times", run.times(name))
            whole = _Basis(times, clocks, slow, _series(q_series, series_step), exact)
            log("measuring what is left out")
            left = _left_out(states, whole, _fields(q_fields, back, norm), weight, family, variance, total, exact)
            solved = np.concatenate([unit[:len(norm)] / norm[:, None], unit[len(norm):]]).astype(np.float32)        # for functions of their own length
            for name, planes in _companions(run).items():
                left["grids"] = {**left.get("grids", {}), **_grid(run, name, planes, member, solved, whole, keep, log)}
            kept = [n for n in run.metadata["records"] if n.startswith("terrain/")]
            for n in kept:
                zipped.writestr(RECORDS + n, run.record(n))
            metadata.update(
                format=FORMAT, records={n: run.metadata["records"][n] for n in kept}, members=names,
                parent=dict(file=source.name, sha256=_digest(source), bytes=source.stat().st_size, format=run.metadata["format"],
                            invocation=run.metadata.get("invocation")),
                made_by=dict(invocation=list(invocation or ()), quiet=QUIET, modes=int(U.shape[1])),
                temporal=dict(clocks=[asdict(c) for c in clocks], slow=slow, exact=exact.tolist(), parts=whole.parts, condition=condition, told_apart=int(sizes.size)),
                l_max=L, left_out=left)
            zipped.writestr(METADATA, json.dumps(_strict(metadata), indent=1, allow_nan=False))
            zipped.close()
            with _Compact(partial) as again:       # the file itself, read back
                if not np.array_equal(again.fields(), _with_exact(_fields(q_fields, back, norm), whole, states[:, exact])):
                    raise TropError(f"{partial}: the file does not read back as written")
            os.replace(partial, out)
        finally:
            zipped.close()
            partial.unlink(missing_ok=True)
        del states
    return metadata


def _times(M, F) -> np.ndarray:
    """A real matrix times a complex one, in single precision."""
    F = np.ascontiguousarray(F, dtype=np.complex64)
    return (M @ F.view(np.float32)).view(np.complex64)


def _series(q, step):
    return (q * step).astype(np.float32)


def _fields(q, steps, norm):
    """The fields of the clocks, the slow terms and the modes, complex64, in the units of the state."""
    F = (q * steps[None, :, :, None]).astype(np.float32)
    F[:norm.size] /= norm[:, None, None, None].astype(np.float32)
    return np.ascontiguousarray(F).view(np.complex64)[..., 0]


def _with_exact(F, basis, states):
    """And those of the exact ``states`` (row, state, coefficient): what the sum lacks of each."""
    n = F.shape[0]
    less = _times(basis.table[basis.exact, :n], F.reshape(n, -1)).reshape(-1, *F.shape[1:])
    return np.concatenate([F, np.stack([states[:, i] for i in range(states.shape[1])]) - less]).astype(np.complex64)


def _left_out(states, basis, F, weight, family, variance, total, exact) -> dict:
    """What the sum lacks of the run: the share of each variance that it holds, the error (rms over the sphere, the column and time) and its
    largest in one state, by variance and by row, and the share by point of the lattice of the clocks."""
    S, n = basis.times.size, F.shape[0]
    by_state, by_row = {name: np.zeros(S) for name in variance}, np.zeros(weight.shape[0])
    places, k = basis.lattice(), basis.parts["clocks"]
    lattice = {ks: {} for ks in places}
    for r in range(weight.shape[0]):
        E = np.asarray(states[r]) - _times(basis.table[:, :n], F[:, r])
        e = (E.real ** 2 + E.imag ** 2).astype(np.float64) @ weight[r]
        e[exact] = 0.0
        by_state[family[r]] += e
        by_row[r] = e.mean() / (4 * math.pi)
        for ks, row in places.items():
            a = np.abs(row @ F[:k, r]) ** 2 @ weight[r]
            lattice[ks][family[r]] = lattice[ks].get(family[r], 0.0) + float(a) * S / (total[family[r]] or 1.0)
    mean = (0,) * len(basis.clocks)
    return dict(
        held={name: 1 - float(e.sum()) / (total[name] or 1.0) for name, e in by_state.items()},
        mean_square={name: float(e.mean()) / (4 * math.pi) for name, e in by_state.items()},
        mean_square_of_run={name: total[name] / S / (4 * math.pi) for name in variance},
        worst={name: dict(state=int(e.argmax()), mean_square=float(e.max()) / (4 * math.pi)) for name, e in by_state.items()},
        mean_square_by_row=by_row.tolist(),
        lattice=[dict(harmonics=list(ks), share=v) for ks, v in lattice.items() if ks != mean])


def _grid(run, name, planes, member, solved, basis, keep, log) -> dict:
    """Write the gridded variables of one array: on the functions of the state where it is sampled with it, else its samples in 16 bits."""
    spec, n = run.arrays[name], solved.shape[0]
    grid = [i for i, v in enumerate(spec["variables"]) if v["representation"] == "grid"]
    if planes is None:
        X = np.stack([f[grid].real for f in run.frames(name)]).astype(np.float32)
        low, high = (f(X, axis=(0, 3, 4), keepdims=True).astype(np.float64) for f in (np.min, np.max))
        step = np.maximum((high - low) / 65535, 1e-30)
        q = np.rint((X - low) / step).astype(np.int32)
        member(name, _planes(np.diff(q, axis=-1, prepend=0)), shape=q.shape, variables=grid)       # differences along a parallel: smaller
        member(f"{name}_low", low)
        member(f"{name}_steps", step)
        return {spec["variables"][i]["name"]: dict(rms=float(np.sqrt(np.mean(step[:, k] ** 2) / 12)), samples=spec["shape"][0]) for k, i in enumerate(grid)}
    out, each = {}, []
    for k, i in enumerate(grid):
        X = np.stack([f[i][..., :run.metadata["horizontal"]["nlat"], :run.metadata["horizontal"]["nlon"]].real for f in run.frames(name)]).astype(np.float32)
        shape = X.shape[1:]
        X = X.reshape(len(X), -1)
        first = X.mean(axis=0)
        G = solved @ ((X - first) * keep[:, None])
        E = (X - first) - basis.table[:, :n] @ G
        rest = float((E[keep > 0].astype(np.float64) ** 2).sum())
        power = np.maximum((basis.table[:, :n].astype(np.float64) ** 2).sum(axis=0), 1e-12)
        step = np.sqrt(12 * QUIET * max(rest, 1e-12) / (X.shape[1] * n * power))[:, None]
        step = np.maximum(step, np.abs(G).max(axis=1, keepdims=True) / LARGEST)
        q = np.rint(G / step).astype(np.int32)
        G = (q * step).astype(np.float32)
        E = X - first - basis.table[:, :n] @ G
        each.append((q, step, first, E[basis.exact]))
        E[basis.exact] = 0
        worst = int(np.abs(E).max(axis=1).argmax())
        out[spec["variables"][i]["name"]] = dict(rms=float(np.sqrt((E.astype(np.float64) ** 2).mean())), largest=float(np.abs(E).max()), state=worst)
        log(f"{spec['variables'][i]['name']}: rms error {out[spec['variables'][i]['name']]['rms']:.3g}")
    member(name, _planes(np.stack([e[0] for e in each])), shape=(len(grid), n, *shape), variables=grid)
    member(f"{name}_steps", np.stack([e[1] for e in each]))
    member(f"{name}_mean", np.stack([e[2] for e in each]))
    member(f"{name}_exact", np.stack([e[3] for e in each]))
    return out


def error_text(name, mean_square) -> str:
    """A mean square error of one of the variances of the state, as the rms error it is."""
    v = math.sqrt(max(mean_square, 0.0))
    return {"wind": f"{math.sqrt(2) * v:.2g} m/s", "T": f"{v:.2g} K", "ln pₛ": f"{100 * v:.2g} %"}.get(name, f"{v:.2g} m²/s²")


def summary(meta, size, source) -> str:
    """What ``tropoi compact`` prints of the file it made."""
    left, parts = meta["left_out"], meta["temporal"]["parts"]
    S, clocks = meta["arrays"]["atmosphere"]["shape"][0], meta["temporal"]["clocks"]
    lines = [f"{S} saved states as {sum(parts.values())} functions of time: {parts['clocks']} of "
             + (" and ".join(f"the {c['name']} ({c['harmonics']} harmonics)" for c in clocks) or "no clock, only the mean")
             + f", {parts['slow']} of trend, {parts['modes']} modes of weather, {parts['exact']} exact states",
             f"{size / 2**20:.1f} MiB on disk; the run has {meta['parent']['bytes'] / 2**20:.1f}"]
    for name, held in left["held"].items():
        worst = left["worst"][name]
        lines.append(f"  {name}: {100 * held:.1f} % of its variance in time; rms error {error_text(name, left['mean_square'][name])} "
                     f"of {error_text(name, left['mean_square_of_run'][name])}, {error_text(name, worst['mean_square'])} in the worst state ({worst['state']})")
    for name, e in left.get("grids", {}).items():
        lines.append(f"  {name}: " + (f"its {e['samples']} samples, rounded by {e['rms']:.2g} rms" if "samples" in e else
                                      f"rms error {e['rms']:.2g}, at most {e['largest']:.2g} (state {e['state']})"))
    lines.append(f"The rest is in the run only, which is unchanged: {source}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Reading one
# ---------------------------------------------------------------------------

def is_compact(path) -> bool:
    """A file with the suffix of a capsule whose metadata say that it is a compact one."""
    try:
        with zipfile.ZipFile(path) as z:
            return "fields.npy" in z.namelist() and "atmosphere.npy" not in z.namelist()
    except (OSError, zipfile.BadZipFile):
        return False


class _Compact(Trop):
    """A compact file, read-only. Its ``arrays`` describe those of the run it was made from."""
    FORMAT = FORMAT

    def _member(self, name) -> np.ndarray:
        try:
            with self._zip.open(f"{name}.npy") as fh:
                a = np.lib.format.read_array(fh, allow_pickle=False)
        except Exception as err:
            raise TropError(f"{self.path}: {name}.npy is damaged: {err}") from err
        if hashlib.sha256(a.tobytes()).hexdigest() != self.metadata["members"][name]["sha256"]:
            raise TropError(f"{self.path}: {name}.npy does not match its digest")
        shape = self.metadata["members"][name].get("shape")
        return a if shape is None else _joined(a, shape)

    def times(self, name) -> np.ndarray:
        return self._member(f"{name}_times") if f"{name}_times" in self.metadata["members"] else np.zeros(0)

    def frames(self, name):
        raise TropError(f"{self.path} holds no states: it is a compact file of {self.metadata['parent']['file']}")

    @cached_property
    def basis(self) -> _Basis:
        t = self.metadata["temporal"]
        return _Basis(self.times("atmosphere"), [_Clock(**c) for c in t["clocks"]], t["slow"],
                      _series(self._member("series"), self._member("series_steps")), t["exact"])

    def fields(self) -> np.ndarray:
        """(function, row of the state, packed coefficient) complex64, for :attr:`basis`."""
        F = _fields(self._member("fields"), self._member("steps"), self._member("norm"))
        return _with_exact(F, self.basis, np.moveaxis(self._member("states"), 0, 1))

    def grid(self, name) -> tuple:
        """(on the functions of time or not, values) of a gridded array: (function, variable, level, latitude, longitude), or its own
        samples in the place of the functions. Float32, offsets added, as the variables that ``members[name]["variables"]`` lists."""
        about = self.metadata["members"][name]
        offset = np.array([self.arrays[name]["variables"][i]["offset"] for i in about["variables"]], dtype=np.float64).reshape(-1, 1, 1, 1)
        q = self._member(name)
        if f"{name}_low" in self.metadata["members"]:
            X = self._member(f"{name}_low") + np.cumsum(q, axis=-1) * self._member(f"{name}_steps")
            return False, (X + offset).astype(np.float32)
        shape = q.shape
        G = (q.reshape(*shape[:2], -1) * self._member(f"{name}_steps")).astype(np.float32)
        G[:, 0] += self._member(f"{name}_mean") + offset.reshape(-1, 1).astype(np.float32)           # the first function is 1
        G = np.concatenate([G, self._member(f"{name}_exact")], axis=1)
        return True, np.moveaxis(G.reshape(shape[0], -1, *shape[2:]), 0, 1)


def opened(path) -> Trop:
    """The capsule or the compact file at ``path``."""
    return _Compact(path) if is_compact(path) else Trop(path)


__all__ = ["FORMAT", "HARMONICS", "MODES", "clock", "compact", "error_text", "is_compact", "opened", "summary"]
