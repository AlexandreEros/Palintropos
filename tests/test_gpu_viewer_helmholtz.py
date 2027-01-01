"""The solver of the solenoidal part (gpu_viewer.helmholtz): flows whose ψ and χ are prescribed, on the host."""
import itertools

import numpy as np
import pytest

from tropoi.representation.visual.gpu_viewer.helmholtz import (
    CLOSED, OPEN, PERIODIC, halves, interpolation, side, solver, transports)

ENDS = list(itertools.product((CLOSED, OPEN), repeat=2)) + [(PERIODIC, PERIODIC)]


def grid(n1, n2, ends1, ends2, uneven=0.6):
    """Sides of a rectangle with uneven edges, their corners, and the lengths of the edges."""
    rng = np.random.default_rng(1)
    h1, h2 = (1 + uneven * rng.random(n) for n in (n1, n2))
    d1, d2 = (halves(h, e[0] == PERIODIC) for h, e in ((h1, ends1), (h2, ends2)))
    return side(h1, d1, ends1), side(h2, d2, ends2), h1, h2, d1, d2


def gradient(chi, h1, h2, d1, d2):
    """Transports of ∇χ where χ is at the middles of the cells and 0 beyond the sides (open), or round the ends."""
    n1, n2 = chi.shape
    per1, per2 = d1.size == n1, d2.size == n2
    a = np.concatenate([chi[-1:], chi]) if per1 else np.pad(chi, ((1, 1), (0, 0)))
    b = np.concatenate([chi[:, -1:], chi], axis=1) if per2 else np.pad(chi, ((0, 0), (1, 1)))
    return np.diff(a, axis=0) / d1[:, None] * h2[None, :], np.diff(b, axis=1) / d2[None, :] * h1[:, None]


@pytest.mark.parametrize("ends1", ENDS)
@pytest.mark.parametrize("ends2", ENDS)
def test_prescribed_streamfunction_and_potential(ends1, ends2):
    """ψ comes back whatever ∇χ is added, with the constants of its closed sides."""
    s1, s2, *lengths = grid(17, 11, ends1, ends2)
    rng = np.random.default_rng(2)
    psi = rng.standard_normal((s1.across.size, s2.across.size))
    meet = CLOSED in ends1 and CLOSED in ends2
    psi[0 if ends1[0] == CLOSED else slice(0)] = 0
    psi[-1 if ends1[1] == CLOSED else slice(0)] = 0 if meet or ends1[0] != CLOSED else 3.5
    psi[:, 0 if ends2[0] == CLOSED else slice(0)] = 0
    psi[:, -1 if ends2[1] == CLOSED else slice(0)] = 0 if meet or ends2[0] != CLOSED else -2.5
    if CLOSED not in ends1 + ends2:
        w = s1.across[:, None] * s2.across[None, :]
        psi -= (w * psi).sum() / w.sum()
    flow = transports(psi, ends1[0] == PERIODIC, ends2[0] == PERIODIC)
    chi = rng.standard_normal((17, 11))
    grad = gradient(chi, *lengths)
    got = solver(s1, s2)(*(a + b for a, b in zip(flow, grad)))
    np.testing.assert_allclose(got, psi, atol=1e-11)


@pytest.mark.parametrize("closed", (0, 1))
def test_uniform_flow_between_closed_sides(closed):
    """A uniform flow along two closed sides is solenoidal: ψ is linear, and nothing is left for χ."""
    ends = [(OPEN, OPEN), (OPEN, OPEN)]
    ends[closed] = (CLOSED, CLOSED)
    s1, s2, h1, h2, d1, d2 = grid(9, 7, *ends)
    along1 = 2.0 * h2[None, :] * np.ones((10, 1)) * (closed == 1)
    along2 = 2.0 * h1[:, None] * np.ones((1, 8)) * (closed == 0)
    psi = solver(s1, s2)(along1, along2)
    want = 2.0 * np.concatenate([[0], np.cumsum(h2)])[None, :] if closed else -2.0 * np.concatenate([[0], np.cumsum(h1)])[:, None]
    np.testing.assert_allclose(psi, np.broadcast_to(want, psi.shape), atol=1e-12)


def test_the_sphere():
    """Latitude and longitude: ψ = a Y with poles that are points, from the transports of its winds and of ∇χ, second order."""
    def error(n):
        lat, lon = np.linspace(-np.pi / 2, np.pi / 2, n + 1), np.arange(2 * n) * np.pi / n
        mid, half = (lat[1:] + lat[:-1]) / 2, np.pi / n
        P, L = np.meshgrid(lat, lon + half / 2)                 # through a parallel, towards the north
        PM, LM = np.meshgrid(mid, lon)                          # through a meridian, towards the east
        # ψ = sin φ + cos²φ sin 2λ, χ = cos φ sin φ cos λ
        v = 2 * np.cos(P) * np.cos(2 * L) + (np.cos(P) ** 2 - np.sin(P) ** 2) * np.cos(L)
        u = -(np.cos(PM) - 2 * np.cos(PM) * np.sin(PM) * np.sin(2 * LM)) - np.sin(PM) * np.sin(LM)
        cos = np.cos(lat)
        with np.errstate(divide="ignore"):
            across = halves(np.full(n, half)) / cos
        one = side(np.full(2 * n, half), np.full(2 * n, half), (PERIODIC, PERIODIC))
        two = side(half / np.cos(mid), across, (CLOSED, CLOSED))
        got = solver(one, two)(-(-u) * half, v * np.cos(P) * half)
        want = -(np.sin(lat) + cos ** 2 * np.sin(2 * lon)[:, None])
        got -= (got * cos).sum() / (cos.sum() * 2 * n)
        return np.abs(got - want).max()
    coarse, fine = error(24), error(48)
    assert fine < coarse / 3.5


def test_interpolation_is_exact_for_cubics_and_goes_round():
    x = np.array([0.0, 0.7, 1.1, 2.0, 2.4, 3.0])
    at = np.linspace(0, 3, 31)
    np.testing.assert_allclose(interpolation(x, at) @ (x ** 3 - x), at ** 3 - at, atol=1e-12)
    lon = np.arange(64) * 360.0 / 64
    at = np.array([-10.0, 0.0, 359.0, 725.0])
    np.testing.assert_allclose(interpolation(lon, at, 360.0) @ np.sin(np.radians(lon)), np.sin(np.radians(at)), atol=1e-5)


def test_sides_are_checked():
    for bad in (((OPEN, PERIODIC), 5), ((PERIODIC, PERIODIC), 5), (("shut", OPEN), 5)):
        with pytest.raises(ValueError):
            side(np.ones(4), np.ones(bad[1]), bad[0])
    with pytest.raises(ValueError):
        side(np.ones(4), np.array([np.inf, 1, 1, 1, 1]), (OPEN, CLOSED))
