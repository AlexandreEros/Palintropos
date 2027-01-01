"""The streamfunction of the solenoidal part of a flow in a rectangle of two coordinates (NumPy; the arrays may be CuPy's).

The flow is given by what it carries across the edges of a grid whose corners hold ψ: ``along1[i, j]`` through the edge
from corner (i, j) to (i, j + 1), towards larger x₁, and ``along2[i, j]`` through that from (i, j) to (i + 1, j), towards
larger x₂. They are transports (kg/s, say), not densities, so the metric that turns one into the other has been used
already, and what leaves a cell is their plain difference. The solenoidal part is

    along1 = ψ[i, j + 1] − ψ[i, j],        along2 = −(ψ[i + 1, j] − ψ[i, j]),

which leaves every cell exactly what enters it. ψ makes the rest, the gradient of a potential χ, as small as it can be:
it is the least sum over the edges of (transport − that of ψ)² × (length across the edge / length of the edge), the
finite-volume form of ∇²ψ = curl F. Where the transports have no divergence, ψ is their sum along any path, and the
lengths do not matter; where they have, the lengths decide what is taken off, so they must be true ones.

The sides, two for each coordinate:

* ``closed``: ψ is constant along it. The solenoidal flow does not cross it; what the flow carries across belongs to χ.
* ``open``: the flow crosses it. χ is constant along it, the natural condition of the least sum.
* a periodic coordinate has no sides.

Closed sides that meet share one constant, 0. Two that face each other with nothing closed between them do not: the
difference is what the solenoidal flow carries between them, which is the mean of the transport over the length. With no
closed side at all ψ has mean 0.

The lengths are products of a factor of x₁ and a factor of x₂, so the least sum separates: one symmetric eigenproblem
for each coordinate, solved on the host once, and four matrix products for each flow (fast diagonalisation, Lynch, Rice
and Thomas 1964).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CLOSED, OPEN, PERIODIC = "closed", "open", "periodic"


@dataclass(frozen=True)
class _Side:
    """One coordinate: its corners, and the lengths of its edges as factors of the true ones."""
    edge: np.ndarray                   # of each edge, for the transport across it that ψ gives
    across: np.ndarray                 # at each corner, the length that belongs to it
    ends: tuple                        # (closed or open, closed or open), or (periodic, periodic)

    @property
    def periodic(self):
        return self.ends[0] == PERIODIC


def side(edge, across, ends):
    """``edge[j]``: the length of the edge from corner j to j + 1, as it divides (ψ[j + 1] − ψ[j])²; ``across``: a length for
    each corner, as it multiplies the squares of the edges of the other coordinate there. Each may leave out any factor that depends on the
    other coordinate and is in the other's. A periodic coordinate has as many corners as edges."""
    edge, across, ends = np.asarray(edge, float), np.asarray(across, float), tuple(ends)
    if PERIODIC in ends and ends != (PERIODIC, PERIODIC) or not set(ends) <= {CLOSED, OPEN, PERIODIC}:
        raise ValueError(f"sides {ends}: each is closed or open, or both are periodic")
    if across.size != edge.size + (ends[0] != PERIODIC):
        raise ValueError(f"{across.size} corners do not go with {edge.size} edges")
    inside = across[ends[0] == CLOSED:across.size - (ends[1] == CLOSED)]
    if not (edge > 0).all() or not np.isfinite(edge).all() or not (inside > 0).all() or not np.isfinite(inside).all():
        raise ValueError("lengths must be positive, but at a closed side")
    return _Side(edge, across, ends)


def _difference(n, periodic):
    D = np.zeros((n, n + (not periodic)))
    D[np.arange(n), np.arange(n)] = -1.0
    D[np.arange(n), (np.arange(n) + 1) % D.shape[1]] = 1.0
    return D


def _modes(s):
    """(free corners, eigenvalues, vectors) of S v = λ M v, with S = Dᵀ diag(1 / edge) D, M = diag(across), vᵀ M v = 1."""
    D = _difference(s.edge.size, s.periodic)
    free = slice(int(s.ends[0] == CLOSED), s.across.size - int(s.ends[1] == CLOSED))
    m = 1.0 / np.sqrt(s.across[free])
    B = D[:, free] * m / np.sqrt(s.edge)[:, None]
    lam, Q = np.linalg.eigh(B.T @ B)
    lam = np.maximum(lam, 0.0)
    if CLOSED not in s.ends:                       # the constant, which no edge sees
        lam[0] = 0.0
    return free, lam, Q * m[:, None]


class _Solver:
    """ψ of flows on one grid; ``xp`` is the library of their arrays, and the matrices are of ``dtype`` there."""

    def __init__(self, one, two, xp, dtype):
        (self.free1, lam, V), (self.free2, mu, W) = _modes(one), _modes(two)
        total = lam[:, None] + mu[None, :]
        still = total <= 1e-13 * total.max(initial=0.0)          # the constant, where no side is closed: ψ has none of it
        gain = np.where(still, 0.0, 1.0 / np.where(still, 1.0, total))
        # rhs = D₂ᵀ(r₁ along1) − D₁ᵀ(r₂ along2), with r₁ = across₁ / edge₂ and r₂ = across₂ / edge₁. A closed side has no equation,
        # and its corners none of the factors that may be infinite there (a pole's)
        D1, D2 = _difference(one.edge.size, one.periodic), _difference(two.edge.size, two.periodic)

        def put(a):
            return xp.asarray(np.ascontiguousarray(a), dtype=dtype)
        self.xp, self.shape = xp, (one.across.size, two.across.size)
        self.V, self.W, self.gain = put(V), put(W.T), put(gain)
        self.from1 = put(V.T * one.across[self.free1]), put((D2[:, self.free2] / two.edge[:, None]) @ W)
        self.from2 = put(V.T @ (D1[:, self.free1] / one.edge[:, None]).T), put(two.across[self.free2][:, None] * W)
        self.through = None
        for a, b, axis in ((one, two, 0), (two, one, 1)):
            if a.ends == (CLOSED, CLOSED) and CLOSED not in b.ends:
                self.through = axis, put(b.across / b.across.sum()), put(np.concatenate([[0.0], np.cumsum(a.edge)]) / a.edge.sum())

    def __call__(self, along1, along2):
        """ψ[i, j] at the corners."""
        hat = self.from1[0] @ along1[self.free1] @ self.from1[1] - self.from2[0] @ along2[:, self.free2] @ self.from2[1]
        psi = self.xp.zeros(self.shape, dtype=hat.dtype)
        psi[self.free1, self.free2] = self.V @ (hat * self.gain) @ self.W
        if self.through is not None:               # what goes between two closed sides
            axis, share, rise = self.through
            psi += (share @ along1.sum(axis=1)) * rise if axis else -(along2.sum(axis=0) @ share) * rise[:, None]
        return psi


def solver(one, two, xp=np, dtype=np.float64):
    """The solver for a grid of two coordinates (:func:`side`)."""
    return _Solver(one, two, xp, dtype)


def transports(psi, periodic1=False, periodic2=False):
    """(along1, along2) of a streamfunction at the corners."""
    def step(a, axis, periodic):
        if periodic:
            a = np.concatenate([a, a[:1] if axis == 0 else a[:, :1]], axis=axis)
        return np.diff(a, axis=axis)
    return step(psi, 1, periodic2), -step(psi, 0, periodic1)


def halves(edge, periodic=False):
    """The length that belongs to each corner: half of the edges on its two sides."""
    edge = np.asarray(edge, float)
    if periodic:
        return (edge + np.roll(edge, 1)) / 2
    return np.concatenate([[edge[0] / 2], (edge[1:] + edge[:-1]) / 2, [edge[-1] / 2]])


def interpolation(x, at, period=None):
    """The matrix that takes values at the increasing ``x`` to ``at``, by the cubic through the four nearest; with ``period``
    round the end. Outside ``x`` it stays at the last value."""
    x, at = np.asarray(x, float), np.asarray(at, float)
    n, P = x.size, np.zeros((at.size, x.size))
    if period:
        at = x[0] + (at - x[0]) % period
        k = np.clip(np.searchsorted(x, at, side="right") - 1, 0, n - 1)
        idx = k[:, None] + np.arange(-1, 3)
        nodes = x[idx % n] + period * np.floor_divide(idx, n)
        idx = idx % n
    else:
        at, w = np.clip(at, x[0], x[-1]), min(n, 4)
        k = np.clip(np.searchsorted(x, at, side="right") - 2, 0, n - w)
        idx = k[:, None] + np.arange(w)
        nodes = x[idx]
    for a in range(idx.shape[1]):
        v = np.ones(at.size)
        for b in range(idx.shape[1]):
            if b != a:
                v *= (at - nodes[:, b]) / (nodes[:, a] - nodes[:, b])
        np.add.at(P, (np.arange(at.size), idx[:, a]), v)
    return P


__all__ = ["CLOSED", "OPEN", "PERIODIC", "side", "solver", "transports", "halves", "interpolation"]
