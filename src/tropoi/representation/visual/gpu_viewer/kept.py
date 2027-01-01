"""Samples of a run rebuilt on the GPU from its strongest frequencies (fewer.py), in place of the saved states.

What a plot reads of the states, rows of coefficients after the sums over levels or the nodes of a gridded field, is linear
in them. Its own Fourier coefficients are found from every state of the window, once for a level or a section and as many
frequencies as asked for; a sample is then a short sum of them, whatever time or mean over time it is. So nothing is stored for the
whole state, which a card full of states has no room for, and moving in time costs next to nothing.

The coefficients are found in groups of frequencies, strongest first, which a slider that moves on finds again. Groups that
the memory set aside on the card cannot hold stay in the computer's.
"""
from __future__ import annotations

import threading
import weakref

import cupy as cp
import numpy as np

from .engine import Memo

#: where the groups of frequencies end: a few at first, so that few cost little
ENDS = (16, 64, 192)
STEP = 256
PASS = 24 << 20                # bytes of Fourier coefficients found in one pass over the states
SUMS = 16 << 20                # bytes of its matrix on the device at once

LARGE = 64 << 20               # bytes of saved states read in a pass, from which on the card gets its memory back after it


def groups(kept):
    """[(first, end)] of the groups that hold the strongest ``kept`` frequencies."""
    out, a = [], 0
    while a < kept:
        b = ENDS[len(out)] if len(out) < len(ENDS) else a + STEP
        out.append((a, b))
        a = b
    return out


class _Ranker(threading.Thread):
    """Ranks the frequencies of an engine's run while the window goes on: the share ``done``, and then :attr:`ranking`."""

    def __init__(self, eng):
        super().__init__(daemon=True)
        self.eng, self.done, self.ranking, self.error, self.stopped = eng, 0.0, None, "", False

    def run(self):
        def progress(done):
            self.done = done
            if self.stopped:
                raise InterruptedError

        try:
            self.ranking = self.eng.rank(progress)
        except InterruptedError:
            pass
        except Exception as err:  # noqa: BLE001 - told in the window, which goes on without it
            self.error = f"the frequencies could not be ranked: {str(err) or type(err).__name__}"

    def stop(self):
        """The run is closed: stop after the row at hand."""
        self.stopped = True
        if self.is_alive():
            self.join()


class _Kept:
    """The rebuilt samples of one engine, for the frequencies of ``ranking``."""

    def __init__(self, eng, ranking):
        self.eng, self.ranking = weakref.proxy(eng), ranking           # the engine holds this: with a cycle it, and its memory, would outlive its run
        self.host = (None, {})                 # (what of, {group: coefficients}) of the last ones too large for the device
        self.memo = Memo(eng.memo.max_bytes // 3)              # apart from the engine's, whose samples would push them out
        at = ranking.window
        self.every = np.arange(at.n + 1, dtype=np.int32), at.states.astype(np.int32), np.ones(at.n, np.float32)

    def samples(self, name, size, read, taps, kept):
        """(sample, ``size``) float32 on the device: the sums ``taps``, (pointer, saved states, weights), over states rebuilt from ``kept``
        frequencies and the mean. ``read(a, b)``: the same numbers of the saved states a to b of the window; ``name`` them in the memo."""
        ptr, states, w = (np.asarray(a) for a in taps)
        states, w = states[ptr[0]:ptr[-1]], w[ptr[0]:ptr[-1]].astype(np.float64)
        ptr = (ptr - ptr[0])[:-1]
        used, back = np.unique(states, return_inverse=True)
        out = None
        for (a, b), D in self.found(name, size, read, kept):
            k = self.ranking.order[a:min(b, kept, self.ranking.most)]
            M = self.ranking.window.waves(used, k)[back.ravel()] * w[:, None]
            if a == 0:
                M = np.concatenate([w[:, None], M], axis=1)
            M = np.add.reduceat(M, ptr, axis=0).astype(np.float32)
            M, D = self.eng.up(M)[0], D[:M.shape[1]]
            if out is None:
                out = cp.zeros((len(M), size), dtype=cp.float32)
            for i in range(0, len(M), rows := max(1, PASS // (4 * size))):
                out[i:i + rows] += M[i:i + rows] @ D
        return out

    def found(self, name, size, read, kept):
        """Each group and its Fourier coefficients on the device, (mean in the first, cos and sin of each frequency; ``size``)."""
        eng, every = self.eng, groups(min(kept, self.ranking.most))
        nbytes = 4 * size * (1 + 2 * min(every[-1][1], self.ranking.most))
        here = nbytes <= self.memo.max_bytes
        if not here and self.host[0] != name:
            self.host = name, {}
        held = {g: self.memo.get((name, g)) if here else self.host[1].get(g) for g in every}
        todo, now = [g for g in every if held[g] is None], []
        while todo:                            # as many groups in a pass over the states as there is room for
            now, rows = [todo.pop(0)], 0
            while todo and 8 * size * sum(b - a for a, b in (*now, todo[0])) <= PASS:
                now.append(todo.pop(0))
            for g, D in zip(now, self.find(now, size, read)):
                if here:
                    held[g] = self.memo[name, g] = D
                else:
                    held[g] = self.host[1][g] = eng.fetch(D)
            D = None
            if 4 * size * self.ranking.window.n > LARGE:       # its blocks are of sizes that nothing else asks for
                eng.stream.synchronize()
                cp.get_default_memory_pool().free_all_blocks()
        for g in every:
            yield g, held[g] if here else cp.asarray(held[g])

    def find(self, now, size, read):
        """The coefficients of the groups ``now``, in one pass over the states."""
        eng, at, order = self.eng, self.ranking.window, self.ranking.order
        ks = [order[a:b] for a, b in now]
        turns = self.memo.get("turns")
        if turns is None:                      # every angle there is between these states
            angle = 2 * np.pi * np.arange(at.n) / at.n
            turns = self.memo["turns"] = [cp.asarray(f(angle).astype(np.float32)) for f in (np.cos, np.sin)]
        k = np.concatenate(ks)
        mean = now[0][0] == 0
        rows = 2 * k.size + mean
        D = cp.zeros((rows, size), dtype=cp.float32)
        kd, both = cp.asarray(k.astype(np.int64))[:, None], cp.empty((rows, 0), dtype=cp.float32)
        scale = np.where(2 * k == at.n, 1, 2) / at.n       # the fastest of an even number has no sine, which is 0 here
        scale = cp.asarray(np.repeat(scale, 2).astype(np.float32))[:, None]
        first = read(0, 1).copy()              # without it: a large constant leaves no rounding in the others
        step = max(1, min(at.n, eng.CHUNK_BYTES // 8 // (4 * size), SUMS // (4 * rows)))
        for a in range(0, at.n, step):
            b = min(a + step, at.n)
            turn = kd * cp.arange(a, b) % at.n
            if both.shape[1] != b - a:
                both = cp.empty((rows, b - a), dtype=cp.float32)
            if mean:
                both[0] = np.float32(1 / at.n)
            for i, f in enumerate(turns):
                both[mean + i::2] = f[turn]
            both[int(mean):] *= scale
            X = read(a, b)
            X -= first
            D += both @ X
        if mean:
            D[0] += first[0]
        out, a = [], 0
        for i, part in enumerate(ks):
            b = a + 2 * part.size + (mean and i == 0)
            out.append(D[a:b] if len(ks) == 1 else D[a:b].copy())
            a = b
        return out

    def coefficients(self, x, t0, nt, kept):
        """As engine.Engine._coefficients, of the plan set up as ``x``, whose taps in time are ``x["taps"]``."""
        eng, size = self.eng, x["nK"] * x["nB"] * self.eng.nk * 2
        d = self.every_state()

        def read(a, b):
            C = cp.empty(((b - a) * x["nK"] * x["nB"], eng.nk), dtype=cp.complex64)
            eng._prepare(x, d, a, b - a, C)
            return C.view(cp.float32).reshape(b - a, size)

        ptr, ts, tw = x["taps"]
        V = self.samples(("C", x["rows"]), size, read, (ptr[t0:t0 + nt + 1], ts, tw), kept)
        return cp.ascontiguousarray(V).reshape(-1, 2 * eng.nk).view(cp.complex64)

    def every_state(self):
        """The states of the window as the taps of as many samples, on the device."""
        got = self.memo.get("states")
        if got is None:
            got = self.memo["states"] = tuple(self.eng.up(*self.every))
        return got

    def nodes(self, name, native, states, kept):
        """Samples of a gridded field at the saved ``states``: ``native(states)`` gives the saved ones, (state, level, latitude, longitude)."""
        at = self.ranking.window
        shape = native(at.states[:1]).shape[1:]
        size = int(np.prod(shape))

        def read(a, b):
            return cp.ascontiguousarray(native(at.states[a:b])).reshape(b - a, size)

        taps = np.arange(states.size + 1), states, np.ones(states.size)
        return self.samples(("G", name), size, read, taps, kept).reshape((states.size,) + shape)


def ranker(eng) -> _Ranker:
    """A thread, not yet started, that ranks the frequencies of the engine's run."""
    return _Ranker(eng)


def keeper(eng, ranking) -> _Kept:
    """What gives the engine its rebuilt samples."""
    return _Kept(eng, ranking)


__all__ = ["groups", "keeper", "ranker"]
