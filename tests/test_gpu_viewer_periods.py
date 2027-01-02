"""Frequencies in the GPU viewer: the mathematics of a window, the coordinate's roles and its options, without a
GPU or CuPy. The transforms on the GPU: ``tools/spectral_gpu_viewer/run.sh periods``.

The tolerances are of rounding in double precision; the identities are those of a Hann window of period-sampled
oscillations, whose transform has three terms. What is fitted at each frequency is compared with NumPy's least squares.
"""
from __future__ import annotations

import builtins
import dataclasses
import itertools
import math
import subprocess
import symtable
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from tropoi.cli.main import main
from tropoi.representation.visual.gpu_viewer import dimensions, display, periods, wording
from tropoi.representation.visual.gpu_viewer.archive import describe
from tropoi.representation.visual.gpu_viewer.catalog import NATIVE, SelectionError, coordinates
from tropoi.representation.visual.gpu_viewer.controls import Controls
from tropoi.representation.visual.gpu_viewer.opening import Opening
from tropoi.representation.visual.gpu_viewer.state import ROLE_BUTTONS, State

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
W5, BEN2 = (describe(EXAMPLES / f"{name}.trop") for name in ("W5", "THAI-Ben2-3d"))
DAY, HOUR = 86400.0, 3600.0
N, DT = 96, 0.25 * DAY


def selection(times, time=None, frequency=None, **more):
    return dict(quantity="zeta", time=time or dict(role="reduce", op="mean", first=0, last=times.size - 1),
                frequency=frequency or dict(role="x"), vertical=dict(role="none"), latitude=dict(role="fixed", value=0.0),
                longitude=dict(role="fixed", value=0.0), **more)


def transform(x, w):
    """(window, frequency) of the series ``x``: complex amplitude and power, as the GPU does it."""
    out = []
    for value in ("amplitude", "power"):
        P = np.stack([w.rows(value) @ x[w.states][k:k + w.n] for k in w.places])
        Z = periods.senses(P[:, :, 0], P[:, :, 1], w.f) if w.signed else P[:, :, 0] - 1j * P[:, :, 1]
        out.append(Z * w.scale("amplitude") * w.turn() if value == "amplitude" else np.abs(Z) ** 2 * w.scale("power"))
    return out


def at(w, cycles):
    """Where the frequency of ``cycles`` in a window is."""
    return int(np.abs(w.f * w.length - cycles).argmin())


def fitted(x, cycles):
    """Least squares with the weights h of a constant and an oscillation, by NumPy: its amplitude and phase in the middle of
    the window, and 2/3 of the weighted variance it explains beyond a constant."""
    h, a = periods.taper(x.size), 2 * np.pi * cycles * (np.arange(x.size) - (x.size - 1) / 2) / x.size
    A, root = np.stack([np.ones(x.size), np.cos(a), np.sin(a)], axis=1), np.sqrt(h)
    c = np.linalg.lstsq(A * root[:, None], x * root, rcond=None)[0]
    y = x - (h * x).sum() / h.sum()
    explained = ((h * y ** 2).sum() - (h * (x - A @ c) ** 2).sum()) / h.sum()
    return c[1] - 1j * c[2], 2 / 3 * explained


T = 40 * DAY + np.arange(N) * DT               # a run need not start at 0


# -- one window ----------------------------------------------------------------------

@pytest.mark.parametrize("detrend, off", [(False, 1e-12), (True, 2e-4)])           # a trend takes a little of it
def test_a_steady_oscillation_has_its_amplitude_and_phase(detrend, off):
    w = periods.windows(T, selection(T, detrend=detrend))
    j = at(w, 12)
    f = w.f[j]
    assert f == pytest.approx(12 / (N * DT))
    amplitude, power = transform(3.0 * np.cos(2 * np.pi * f * (T - w.middle) + 0.7), w)
    assert amplitude[0, j] == pytest.approx(3.0 * np.exp(0.7j), rel=off)
    assert power[0, j - 1:j + 2] == pytest.approx(np.array([9 / 12, 9 / 3, 9 / 12]), rel=10 * off)
    assert power[0, at(w, 2):].sum() == pytest.approx(9 / 2, rel=5 * off)


# the mean, the trend and what is slower than the window

@pytest.mark.parametrize("domain", ["grid", "spectral"])
def test_a_constant_is_the_mean_and_nothing_else(domain):
    """Also between the window's own frequencies and below them: 250 K are no oscillation of 250 K and the period T."""
    w = periods.windows(T, selection(T, domain=domain))
    zero = w.f == 0
    assert zero.sum() == 1
    amplitude, power = transform(np.full(N, -250.0), w)
    assert amplitude[0, zero][0] == pytest.approx(-250.0) and power[0, zero][0] == pytest.approx(250.0 ** 2)
    assert np.abs(amplitude[0, ~zero]).max() < 1e-10 and power[0, ~zero].max() < 1e-20
    for cycles in (0.5, 0.63, 0.98, 1.4, 2.5, 7.4):
        w = periods.windows(T, selection(T, frequency=dict(role="fixed", value=cycles / (N * DT)), domain=domain))
        assert np.abs(transform(np.full(N, 250.0), w)[0]).max() < 1e-10


def test_the_mean_is_that_of_the_states():
    """Of each window, whatever oscillates or drifts in it: the same number as the mean over time without frequency."""
    x = np.random.default_rng(5).normal(size=N) + 280 + np.linspace(0, 9, N)
    w = periods.windows(T, selection(T, window=24))
    amplitude, power = transform(x, w)
    means = np.array([x[s:s + 24].mean() for s in w.starts])
    assert w.f[0] == 0 and amplitude[:, 0] == pytest.approx(means) and power[:, 0] == pytest.approx(means ** 2)


def test_without_detrending_the_transform_is_of_the_series_itself():
    """From 2 / T on, at the window's own frequencies: the plain tapered sum, though nothing was removed."""
    x = np.random.default_rng(6).normal(size=N) + 280 + np.linspace(0, 9, N)
    w = periods.windows(T, selection(T))
    h, own = periods.taper(N), w.f * w.length > 2 - 1e-9
    X = np.exp(-2j * np.pi * w.f[own][:, None] * (T - w.middle)) @ (h * x)
    amplitude, power = transform(x, w)
    both = np.where(np.isclose(w.f[own] * 2 * DT, 1), 1, 2)
    assert np.abs(amplitude[0, own][:-1] - 2 * X[:-1] / h.sum()).max() < 1e-12 * 280
    assert np.abs(power[0, own] - both * np.abs(X) ** 2 / (N * (h ** 2).sum())).max() < 1e-12 * 280


def test_a_trend_is_heard_at_the_longest_periods():
    """A straight line has most power at half a cycle, falls from there on, and is gone only when it is removed."""
    line = 280 + 6.0 * np.linspace(-0.5, 0.5, N)
    w = periods.windows(T, selection(T))
    amplitude, power = transform(line, w)
    slow = power[0, 1:]
    assert w.f[1] == pytest.approx(0.5 / (N * DT)) and (np.diff(slow[:12]) < 0).all() and slow[0] > 20 * slow[2]
    h, y = periods.taper(N), line - 280
    assert 0.98 < slow[0] / (2 / 3 * (h * y ** 2).sum() / h.sum()) < 1, "nearly all of its variance"
    assert np.angle(amplitude[0, 1]) == pytest.approx(-np.pi / 2), "it rises through the middle, as a sine does"
    less = periods.windows(T, selection(T, detrend=True))
    assert np.abs(transform(line, less)[0]).max() < 1e-10


@pytest.mark.parametrize("cycles", [0.5, 0.63, 0.8, 1.0, 1.37])
@pytest.mark.parametrize("phase", [0.0, 0.7, np.pi / 2, 2.5])
def test_an_oscillation_longer_than_the_window_has_its_amplitude_and_phase(cycles, phase):
    """Whatever part of the cycle is seen, and whatever the mean."""
    f = cycles / (N * DT)
    x = 280 + 3 * np.cos(2 * np.pi * f * (T - (T[0] + T[-1]) / 2) + phase)
    w = periods.windows(T, selection(T, frequency=dict(role="fixed", value=f)))
    amplitude, power = transform(x, w)
    assert w.f.tolist() == [f] and amplitude[0, 0] == pytest.approx(3 * np.exp(1j * phase), rel=1e-9)
    h = periods.taper(N)
    y = x - (h * x).sum() / h.sum()
    most = 2 / 3 * (h * y ** 2).sum() / h.sum()
    assert power[0, 0] == pytest.approx(most, rel=1e-9), "it explains the whole variance"
    for other in np.array([0.5, 0.63, 0.8, 1.0, 1.37]) / (N * DT):
        if other != f:
            there = transform(x, periods.windows(T, selection(T, frequency=dict(role="fixed", value=other))))[1][0, 0]
            assert there < power[0, 0], "power peaks at the period it has"


@pytest.mark.parametrize("cycles", [0.5, 0.75, 1.0, 1.5, 1.99, 2.0, 5.0])
def test_what_is_fitted_is_the_least_squares_of_numpy(cycles):
    rng = np.random.default_rng(7)
    drift = 280 + np.cumsum(rng.normal(size=N)) + 5 * np.linspace(0, 1, N) ** 2          # slow, and no oscillation
    w = periods.windows(T, selection(T, frequency=dict(role="fixed", value=cycles / (N * DT))))
    amplitude, power = transform(drift, w)
    want = fitted(drift, cycles)
    assert amplitude[0, 0] == pytest.approx(want[0], rel=1e-9) and power[0, 0] == pytest.approx(want[1], rel=1e-9)


def test_a_slow_change_belongs_to_the_slow_periods():
    """Half a cycle that ends, as in a run that settles: the power is at the periods from T / 2 on, not at the short ones."""
    x = 280 + 4 * np.exp(-(T - T[0]) / (0.4 * N * DT))
    w = periods.windows(T, selection(T))
    power = transform(x, w)[1][0]
    assert power[1:].argmax() == 0 and power[at(w, 5):].sum() < 1e-3 * power[1]
    assert transform(x, periods.windows(T, selection(T, detrend=True)))[1].sum() < 0.5 * power[1], "a trend takes most of it"


@pytest.mark.parametrize("sense", [1, -1])
def test_a_wave_longer_than_the_window_keeps_its_sense(sense):
    f = 0.5 / (N * DT)
    w = periods.windows(T, selection(T, domain="spectral"))
    amplitude, power = transform(7.0 + 2 * np.exp(-2j * np.pi * sense * f * (T - w.middle)), w)
    here, there = (int(np.isclose(w.f, s * sense * f).argmax()) for s in (1, -1))
    assert amplitude[0, here] == pytest.approx(2.0) and abs(amplitude[0, there]) < 1e-9
    assert power[0, there] < 0.3 * power[0, here], "the variance itself is less well told apart in half a cycle"


def test_steps_and_axes_hold_each_period_once():
    w, less = (periods.windows(T, selection(T, detrend=d)) for d in (False, True))
    assert w.f * w.length == pytest.approx(np.r_[0, 0.5, 1:N // 2 + 1]) and less.f * less.length == pytest.approx(np.r_[1:N // 2 + 1])
    f = periods.windows(T, selection(T, domain="spectral")).f
    assert np.array_equal(f, -f[::-1]) and (np.diff(f) > 0).all()


def test_limits_can_be_asked_of_part_of_the_frequencies():
    """What the colour limits are taken from: without the mean, or of two cycles and more."""
    for domain, least, first in itertools.product(("grid", "spectral"), (0.5, 2), (None, 0.0)):
        part = dict(role="x", least=least, **({} if first is None else dict(first=first, last=1.0)))
        w = periods.windows(T, selection(T, frequency=part, domain=domain))
        assert np.abs(w.f).min() * w.length == pytest.approx(least)


def test_the_mean_and_the_candidates_are_in_no_sum():
    """Parseval's sum is over the window's own frequencies: the variance of the tapered series about its weighted mean."""
    x = 280 + np.random.default_rng(1).normal(size=N) + 4 * np.linspace(0, 1, N)
    whole = dict(role="reduce", op="sum")
    h = periods.taper(N)
    variance = (h ** 2 * (x - (h * x).sum() / h.sum()) ** 2).sum() / (h ** 2).sum()
    for domain in ("grid", "spectral"):
        w = periods.windows(T, selection(T, frequency=whole, domain=domain))
        assert np.abs(w.f).min() * w.length == pytest.approx(1)
        assert transform(x, w)[1].sum() == pytest.approx(variance, rel=1e-12)
    shown = periods.windows(T, selection(T))
    power = transform(x, shown)[1][0]
    assert power[1:].sum() > 1.2 * variance, "what an axis shows overlaps, and is not to be added"
    assert power[at(shown, 2):] == pytest.approx(transform(x, periods.windows(T, selection(T, frequency=whole)))[1][0, 1:])
    slow = dict(whole, first=0.4 / (N * DT), last=0.9 / (N * DT))
    with pytest.raises(SelectionError, match="longer window"):
        periods.windows(T, selection(T, frequency=slow))
    most = periods.windows(T, selection(T, frequency=dict(role="reduce", op="max")))
    assert most.f[0] * most.length == pytest.approx(0.5), "a maximum over the periods takes the candidate, never the mean"


def test_noise_reads_higher_in_the_magnitude_of_half_a_cycle():
    """The cost of telling an oscillation from a constant in half a cycle, which the guide states: 5.5 in the square."""
    noise = {}
    for cycles in (0.5, 1.0, 12.0):
        for value in ("amplitude", "power"):
            w = periods.windows(T, selection(T, frequency=dict(role="fixed", value=cycles / (N * DT))))
            noise[cycles, value] = (w.rows(value) ** 2).sum() * w.scale(value)[0] ** (1 if value == "power" else 2)
    assert noise[0.5, "amplitude"] / noise[12.0, "amplitude"] == pytest.approx(5.5, abs=0.1)
    assert noise[0.5, "power"] < noise[1.0, "power"] < noise[12.0, "power"]


def test_a_mean_has_no_coherence_and_a_detrended_window_no_mean():
    mean = dict(role="fixed", value=0.0)
    assert periods.windows(T, selection(T, frequency=mean)).f.tolist() == [0]
    for more, why in ((dict(detrend=True), "removed"), (dict(value="coherence"), "coherence")):
        with pytest.raises(SelectionError, match=why):
            periods.windows(T, selection(T, frequency=mean, **more))
        assert 0 not in periods.windows(T, selection(T, **more)).f


# detrended

def test_a_constant_and_a_trend_have_no_oscillation():
    w = periods.windows(T, selection(T, detrend=True))
    amplitude, power = transform(2.5e2 + 3e-5 * (T - T[0]), w)
    assert np.abs(amplitude).max() < 1e-11 * 2.5e2


def test_power_adds_up_to_the_variance():
    """Parseval, for the detrended and tapered series, whose mean is what is left out."""
    x = np.random.default_rng(1).normal(size=N)
    w = periods.windows(T, selection(T, detrend=True))
    h = periods.taper(N)
    y = h * (x - np.polyval(np.polyfit(T - T[0], x, 1), T - T[0]))
    _, power = transform(x, w)
    assert power.sum() == pytest.approx(((y ** 2).sum() - y.sum() ** 2 / N) / (h ** 2).sum(), rel=1e-12)
    both = periods.windows(T, selection(T, domain="spectral", detrend=True))
    assert transform(x, both)[1].sum() == pytest.approx(power.sum(), rel=1e-12), "half in each sense"


@pytest.mark.parametrize("sense", [1, -1])
def test_a_wave_to_the_east_has_a_positive_frequency(sense):
    """2 Re(a exp(i m lon)) with a = exp(-2 pi i f t) is 2 cos(m lon - 2 pi f t), whose crests move east."""
    w = periods.windows(T, selection(T, domain="spectral"))
    f = 9 / (N * DT)
    m, lon = 3, np.linspace(0, 2 * np.pi, 720, endpoint=False)
    a = np.exp(-2j * np.pi * sense * f * T)
    crest = [lon[np.argmax(2 * (c * np.exp(1j * m * lon)).real)] for c in a[:2]]
    moved = (crest[1] - crest[0] + np.pi / m) % (2 * np.pi / m) - np.pi / m
    assert np.sign(moved) == sense
    _, power = transform(a, w)
    assert w.f[power[0].argmax()] == pytest.approx(sense * f)
    own = np.abs(w.f) * w.length > 0.75        # half a cycle is none of the window's own: it has a sidelobe of the taper
    assert power[0][own & (w.f * sense < 0)].max() < 1e-20 * power.max() and power[0][~own].max() < 1e-6 * power.max()


def test_between_two_frequencies_the_slice_is_exact():
    """A slice may lie between the frequencies of the window: it is the transform there, not a neighbour's."""
    f = 7.4 / (N * DT)
    w = periods.windows(T, selection(T, frequency=dict(role="fixed", value=f)))
    assert w.f.tolist() == [f]
    amplitude, _ = transform(280 + np.cos(2 * np.pi * f * (T - w.middle)), w)
    assert amplitude[0, 0] == pytest.approx(1.0, rel=2e-3)


# -- several windows -------------------------------------------------------------------

def test_windows_overlap_by_half_and_cover_the_range():
    for n in range(periods.LEAST, N + 1):
        w = periods.windows(T, selection(T, window=n))
        assert w.starts[0] == 0 and w.starts[-1] == N - n, "no state is left out"
        assert (np.diff(w.starts) <= n).all()
        if w.starts.size > 2:
            assert (np.diff(w.starts) >= n // 2).all() and w.overlap <= 0.5 + 1 / n


def test_the_phase_of_a_steady_oscillation_is_that_of_every_window():
    f = 10 / (24 * DT)
    w = periods.windows(T, selection(T, dict(role="x", first=0, last=N - 1), dict(role="fixed", value=f), window=24))
    amplitude, _ = transform(np.cos(2 * np.pi * f * (T - w.middle) + 0.3), w)
    assert w.starts.size > 50 and np.angle(amplitude[:, 0]) == pytest.approx(np.full(w.starts.size, 0.3), abs=1e-3)


def test_the_lead_is_positive_for_what_peaks_first():
    """cos(2 pi f (t + s)) has each crest ``s`` before cos(2 pi f t): it leads by 360 f s degrees."""
    f, s = 10 / (24 * DT), 0.1 * 24 * DT / 10
    w = periods.windows(T, selection(T, frequency=dict(role="fixed", value=f), window=24))
    X, R = (transform(np.cos(2 * np.pi * f * (T + d)), w)[0][:, 0] for d in (s, 0.0))
    lead = np.degrees(np.angle((X * R.conj()).sum()))              # the phase of coherence, as in transform.py
    assert lead == pytest.approx(36.0, abs=0.5)


def test_a_slice_of_time_stays_inside_the_run():
    for i in (0, 5, 50, N - 1):
        w = periods.windows(T, selection(T, dict(role="fixed", index=float(i)), window=21))
        assert 0 <= w.starts[0] <= N - 21 and (w.starts[0] == i - 10 or i in (0, 5, N - 1))


def test_noise_passes_the_chance_level_one_time_in_twenty():
    """Windows apart: the published level is exact for them. Half overlapped, with Welch's count, it is close."""
    rng, trials = np.random.default_rng(3), 20000
    for n, overlap in ((8, 0.0), (8, 0.5)):
        size, hop = 32, round(32 * (1 - overlap))
        rows = periods.rows(size, 1.0, np.array([6 / size]))[0]
        x, y = rng.normal(size=(2, trials, size + hop * (n - 1)))
        X, Y = (np.stack([v[:, k * hop:k * hop + size] @ rows.T @ np.array([1, -1j]) for k in range(n)]) for v in (x, y))
        C = np.abs((X * Y.conj()).sum(0)) ** 2 / ((np.abs(X) ** 2).sum(0) * (np.abs(Y) ** 2).sum(0))
        passed = (C > periods.chance(n, overlap)).mean()
        noise = 4 * math.sqrt(0.05 * 0.95 / trials)          # four standard errors of the count
        assert abs(passed - 0.05) < noise + (0.005 if overlap else 0), (overlap, passed)
    assert periods.chance(1, 0.0) == 1.0 and periods.chance(5, 0.0) == pytest.approx(1 - 0.05 ** 0.25)


# -- the signal of a band ---------------------------------------------------------------

def signal(x, first=None, last=None, time=None, **more):
    """(windows, signal in the middle of each) of the periods between the frequencies ``first`` and ``last``."""
    ends = {} if first is None else dict(first=first, last=last)
    w = periods.windows(T, selection(T, time or dict(role="x", first=0, last=N - 1), dict(role="reduce", op="sum", **ends),
                                     value="signal", **more))
    row = w.rows("signal")
    assert row.shape == (1, 2, w.n) and w.n % 2 == 1 and not row[0, 1].any()
    return w, np.array([row[0, 0] @ x[s:s + w.n] for s in w.starts])


@pytest.mark.parametrize("window", [41, 40, 9])
def test_bands_add_up_to_the_saved_states(window):
    x = 250 + np.random.default_rng(3).normal(size=N) + 0.3 * np.arange(N)
    w, whole = signal(x, window=window)
    assert w.n == window - 1 + window % 2 and w.centres == pytest.approx(T[w.starts + w.n // 2])
    assert whole == pytest.approx(x[w.starts + w.n // 2], abs=1e-10), "every period and the mean: the states themselves"
    a, b = 1.5 / w.length, 3.5 / w.length
    parts = [signal(x, first, last, window=window)[1] for first, last in ((0.0, a), (a, b), (b, 1.0))]
    assert sum(parts) == pytest.approx(whole, abs=1e-10)


@pytest.mark.parametrize("detrend", [False, True])
def test_a_band_holds_nothing_of_a_constant_or_a_trend(detrend):
    for x in (np.full(N, 250.0), 250 + 0.3 * np.arange(N)):
        assert np.abs(signal(x, 1 / (40 * DT), 1.0, window=41, detrend=detrend)[1]).max() < 1e-10


def test_a_band_keeps_its_oscillation_and_no_other():
    n = 41
    gain = {}
    for j in (3, 4, 5, 6, 7, 8, 9):
        x = np.cos(2 * np.pi * j * np.arange(N) / n + 0.7)
        w, y = signal(x, 5 / (n * DT), 7 / (n * DT), window=n)
        gain[j] = np.linalg.lstsq(x[w.starts + n // 2][:, None], y, rcond=None)[0][0]
        assert y == pytest.approx(gain[j] * x[w.starts + n // 2], abs=1e-10), "no shift in time"
    assert list(gain.values()) == pytest.approx([0, 0.25, 0.75, 1, 0.75, 0.25, 0], abs=1e-10)       # three terms of a Hann window


def test_a_signal_on_too_few_pixels_is_refused():
    def why(pixels, first, last):
        sel = selection(T, dict(role="x", first=0, last=N - 1), dict(role="reduce", op="sum", first=first, last=last), value="signal", window=9)
        info = types.SimpleNamespace(times=T)
        return display.crowded(info, sel, dict(x=dict(coordinate="time"), y=None), pixels, 100)
    fast, slow = (0.4 / DT, 0.5 / DT), (0.0, 0.1 / DT)
    assert not why(200, *fast) and not why(200, *slow)
    assert "slower ones" in why(60, *fast) and not why(60, *slow)


def test_the_shortest_window_a_slider_offers_has_a_signal():
    s = State(BEN2)
    s.set_frequency(True)
    s.spec_value = "signal"
    s.settle()
    for how in (lambda: s.set_window(0.0), lambda: setattr(s, "window", periods.LEAST)):
        s.window = None
        how()
        w = periods.windows(BEN2.times, s.selection())
        assert w.n == s.states == periods.LEAST - 1 and w.f.size
    with pytest.raises(SelectionError, match="at least"):
        periods.windows(BEN2.times, {**s.selection(), "window": periods.LEAST - 2})
    with pytest.raises(SelectionError, match="at least"):      # what is no signal keeps its own
        periods.windows(BEN2.times, {**s.selection(), "value": "power", "window": periods.LEAST - 1})


def test_the_signal_takes_the_place_of_the_quantity():
    s = State(BEN2)
    before = s.selection()
    s.set_frequency(True)
    s.spec_value = "signal"
    assert s.settle() and s.role["frequency"] == "reduce" and s.role["time"] == "slice" and s.track == "time"
    assert not s.waves and not s.signed and wording.units(s) == s.q.units, "with its mean, a temperature is positive"
    s.quantity = "temperature"
    f = periods.frequencies(s.states, s.dt, detrend=True)
    s.rng["frequency"] = [f[2], f[4]]
    assert s.signed and wording.title(s)[0].startswith("Air temperature, ") and " to " in wording.title(s)[0]
    sel = s.selection()
    assert sel["value"] == "signal" and sel["frequency"] == dict(role="reduce", op="sum", first=f[2], last=f[4])
    assert periods.windows(BEN2.times, sel).f == pytest.approx(f[2:5]) and s.states % 2 == 1
    assert not s.allowed("frequency", "x")[0] and not s.allowed("time", "mean")[0] and not s.allowed("longitude", "max")[0]
    assert s.allowed("time", "x")[0] and s.allowed("longitude", "mean")[0]
    lay = display.build(BEN2, sel, 948, 474)
    assert lay["kind"] == "field" and not lay["phase"] and not lay["log"]
    s.set_frequency(False)
    assert {k: v for k, v in s.selection().items() if k != "quantity"} == {k: v for k, v in before.items() if k != "quantity"}
    s.set_frequency(True)                      # F alone compares the two
    assert s.signal and s.selection() == sel
    for change, why in ((dict(time=dict(role="reduce", first=0, last=5)), "slice or an axis"), (dict(frequency=dict(role="x")), "its sum"),
                        (dict(longitude=dict(role="reduce", op="max")), "only the means"), (dict(domain="spectral"), "coefficients")):
        with pytest.raises(SelectionError, match=why):
            periods.check({**sel, **change})


# -- what a range leaves out -------------------------------------------------------------

@pytest.mark.parametrize("domain", ["grid", "spectral"])
@pytest.mark.parametrize("detrend", [False, True])
@pytest.mark.parametrize("time", [dict(role="reduce", op="mean", first=0, last=N - 1), dict(role="x", first=0, last=N - 1)])
def test_what_lies_beyond_a_range_completes_the_sum(domain, detrend, time):
    rng = np.random.default_rng(5)
    x = 250 + rng.normal(size=N) + 0.1 * np.arange(N) + 1j * rng.normal(size=N) * (domain == "spectral")
    more = dict(window=32, domain=domain, detrend=detrend)
    first, last = 3.5 / (32 * DT), 7.5 / (32 * DT)
    axis = periods.windows(T, selection(T, time, dict(role="x", first=first, last=last, beyond=True), **more))
    whole = periods.windows(T, selection(T, time, dict(role="reduce", op="sum"), **more))
    shown = periods.windows(T, selection(T, time, dict(role="reduce", op="sum", first=first, last=last), **more))
    low, high = axis.hidden
    assert sorted([*low, *shown.f, *high]) == pytest.approx(whole.f), "each of the window's own once, no fit and no mean"
    parts = [transform(x, dataclasses.replace(whole, f=f, hidden=()))[1].sum(axis=1) for f in (low, shown.f, high)]
    assert sum(parts) == pytest.approx(transform(x, whole)[1].sum(axis=1), rel=1e-12)
    assert transform(x, axis)[1].sum(axis=1) == pytest.approx(parts[1], rel=1e-12), "nor do the cells between change"


def test_the_axis_of_a_range_has_a_cell_to_each_side():
    s = State(W5)
    s.set_frequency(True)
    s.set_role("frequency", "x")
    s.spec_value = "power"
    assert "beyond" not in s.selection()["frequency"]
    f = periods.frequencies(s.states, s.dt, detrend=True)

    def axis(first, last):
        s.rng["frequency"] = [first, last]
        return display.build(W5, s.selection(), 948, 474)["x"]
    both = axis(f[2], f[9])
    assert np.isnan(both["positions"][[0, -1]]).all() and both["positions"][1:-1] == pytest.approx(f[2:10])
    assert (np.diff(both["edges"]) > 0).all() and len(both["cuts"]) == 2 and (both["apart"], both["rest"]) == (1, 1)
    names = [t for _, t in display.ticks(both, 948)]
    assert names[0] == "slower" and names[-1] == "faster" and "mean" not in names
    assert wording.samples(dict(x=both, y=None), s.selection()) == "8 periods"
    fast = axis(0.0, f[9])                         # the mean and the fit are on it: nothing slower is left out
    assert fast["positions"][0] == 0 and np.isnan(fast["positions"][-1]) and (fast["apart"], fast["rest"]) == (2, 1)
    assert not np.isnan(axis(0.0, s.full_ranges()["frequency"][1])["positions"]).any()
    s.spec_value = "amplitude"
    assert not np.isnan(axis(f[2], f[9])["positions"]).any(), "magnitudes do not add up"
    text = wording.unseen_text(s, [(2, f[0], "slower", 0.624), (1, f[10], "faster", None)])
    assert text.startswith("power not shown: 62% in 2 slower periods to ") and ", 1 faster period to " in text


# -- what a period is ----------------------------------------------------------------------

def test_the_slice_says_what_its_period_is_and_snaps():
    s = State(BEN2)
    s.set_frequency(True)
    one = 1 / (s.states * s.dt)
    for cycles, status, text in ((0, "mean", "of the window"), (0.6, "fitted", "fitted: 0.6 cycle seen"), (3, "native", f"native 3 of {s.states // 2}"),
                                 (3.4, "between", "between native 3 and 4")):
        s.value["frequency"] = cycles * one
        assert wording.value_text(s, "frequency")[1] == text
        assert periods.windows(s.info.times, s.selection()).status().tolist() == [status]
    s.snap = True
    for cycles, near in ((0, 0), (0.6, 0.5), (0.9, 1), (3.4, 3), (3.6, 4)):
        s.value["frequency"] = cycles * one
        assert s.frequency() * s.states * s.dt == pytest.approx(near)
        assert s.selection()["frequency"]["value"] == s.frequency()
    s.value["frequency"] = one
    s.play("frequency")
    seen = set()
    for _ in range(300):
        s.advance("frequency", 0.05, 10.0, False)
        seen.add(round(s.frequency() * s.states * s.dt, 9))
    assert seen <= {0.5, *map(float, range(1, s.states // 2 + 1))} and len(seen) > 5, "it plays from one to the next"


def test_the_fit_stands_alone_on_the_track():
    f = np.array([0.5, 1, 2, 3, 4])
    mask = display.dial(f, [4.0, 4, 4, 4, 4], 400, 15, lambda v: v / 4, slowest=1.0)
    filled = mask[-1] > 0
    assert filled[100:399].all() and filled[48:52].any() and not filled[56:96].any() and not filled[:44].any()
    assert display.dial(f, [4.0, 4, 4, 4, 4], 400, 15, lambda v: v / 4)[-1][50:].all()


def test_what_has_no_frequencies():
    uneven = T + 0.3 * DT * np.sin(np.arange(N))
    for times, sel, why in ((uneven, selection(uneven), "even intervals"), (T[:5], selection(T[:5]), "at least"),
                            (T, selection(T, dict(role="x", first=0, last=N - 1)), "as long as the range"),
                            (T, selection(T, frequency=dict(role="x", first=1 / DAY / 1000, last=1 / DAY / 900)), "longer window")):
        with pytest.raises(SelectionError, match=why):
            periods.windows(times, sel)
    for more, why in ((dict(value="amplitude", frequency=dict(role="reduce", op="sum")), "frequency sum"),
                      (dict(value="coherence"), "reference"), (dict(weighting="surface_pressure"), "weights")):
        with pytest.raises(SelectionError, match=why):
            periods.check({**selection(T), **more})


def test_times_rounded_to_whole_seconds_are_even():
    """As in the output of ROCKE-3D for THAI, whose spacings are 21081 and 21082 s."""
    exact = np.arange(250) * 21081.6
    assert periods.spacing(np.round(exact)) == pytest.approx(21081.6, rel=1e-5)
    one_late = exact.copy()
    one_late[100] += 60.0
    with pytest.raises(SelectionError, match="even intervals"):
        periods.spacing(one_late)


# -- states off the interval -------------------------------------------------------------

MARS = np.append(np.arange(0, 641_821, 380), 641_856) * 184.948425         # the saved steps of the two-year gray Mars run, in s


def with_days(n=200, every=6 * HOUR, day=88_775.0):
    """(times, whether each is on the interval): states ``every`` so many seconds and one at the end of each day of another length."""
    own, days = np.arange(n) * every, np.arange(1, int(n * every / day)) * day
    days = days[np.abs(days[:, None] - own).min(axis=1) > 1]
    t = np.concatenate([own, days])
    order = np.argsort(t)
    return t[order], (order < n)


def test_a_last_state_off_the_interval_is_left_out():
    assert periods.sequence(MARS).tolist() == list(range(1690)) and periods.left_out(MARS).tolist() == [1690]
    assert periods.step(MARS) == pytest.approx(380 * 184.948425, rel=1e-12)
    w = periods.windows(MARS, selection(MARS))
    assert (w.n, w.first, w.last) == (1690, 0, 1689) and w.dt == pytest.approx(70280.4015, rel=1e-12)
    assert 1 / w.f.max() == pytest.approx(2 * 70280.4015, rel=1e-12)
    for steps in (1, 379, 381, 700):           # however far from the interval it is
        t = np.append(MARS[:-1], MARS[-2] + steps * 184.948425)
        assert periods.left_out(t).tolist() == [1690], steps


def test_states_of_another_series_between_them_are_left_out():
    t, own = with_days()
    assert (~own).sum() > 40 and np.array_equal(periods.sequence(t), np.flatnonzero(own))
    t = np.append(t, t[-1] + 1000.0)           # and a last one too
    assert np.array_equal(periods.left_out(t), np.append(np.flatnonzero(~own), t.size - 1))
    rounded = np.round(np.sort(np.append(np.arange(250) * 21081.6, np.arange(1, 60) * 88_775.0)))
    assert periods.sequence(rounded).size == 250 and periods.step(rounded) == pytest.approx(21081.6, rel=1e-5)


@pytest.mark.parametrize("times", [MARS, with_days()[0]], ids=["last", "between"])
@pytest.mark.parametrize("more", [{}, dict(window=48)], ids=["whole", "windows"])
def test_an_oscillation_is_found_as_it_is_in_true_time(times, more):
    """Sampled at every saved time, the ones left out too: amplitude, phase in the middle of what is read, and power."""
    w = periods.windows(times, selection(times, **more))
    cycles, A, phase = 6, 3.0, 0.7
    x = 280 + A * np.cos(2 * np.pi * cycles / w.length * (times - w.middle) + phase)
    Z, power = transform(x, w)
    assert Z[:, at(w, cycles)] == pytest.approx(np.full(w.starts.size, A * np.exp(1j * phase)), rel=1e-9)
    assert power[:, at(w, cycles)] == pytest.approx(np.full(w.starts.size, A ** 2 / 3), rel=1e-9)
    spoiled = x.copy()
    spoiled[periods.left_out(times)] = np.nan
    assert np.array_equal(transform(spoiled, w)[0], Z), "nothing of the others is read"
    assert w.centres == pytest.approx(times[w.starts] + (w.n - 1) / 2 * w.dt) and w.middle == (times[w.first] + times[w.last]) / 2


def test_a_range_of_time_takes_its_states_on_the_interval():
    t, own = with_days()
    a, b = 21, 120
    w = periods.windows(t, selection(t, dict(role="reduce", op="mean", first=a, last=b)))
    assert np.array_equal(w.states, np.flatnonzero(own)[(np.flatnonzero(own) >= a) & (np.flatnonzero(own) <= b)])
    for i in range(t.size):                    # a slice: the window whose middle is nearest in time, or the first or last one
        w = periods.windows(t, selection(t, dict(role="fixed", index=float(i)), dict(role="fixed", value=1 / DAY), window=21))
        inside = min(max(t[i], t[own][10]), t[own][-11])
        assert abs(w.centres[0] - inside) <= w.dt / 2 * (1 + 1e-9)


def test_there_is_no_sequence_across_a_gap_nor_of_a_few_states():
    gap = np.delete(T, 7)
    assert periods.sequence(gap).tolist() == list(range(7, N - 1)), "the longer part"
    fluxes = np.concatenate([[0], *(s + 380 * np.arange(5) for s in (320_720, 413_820, 499_320, 568_100)), [641_856]]) * 184.948425
    with pytest.raises(SelectionError, match="even intervals"):         # of the same run: at most five in a row
        periods.sequence(fluxes)
    assert periods.left_out(fluxes).size == 0
    assert periods.sequence(np.concatenate([np.arange(30) * DAY, 30 * DAY + np.arange(50) * HOUR])).tolist() == list(range(30, 80))
    assert periods.sequence(np.sort(np.append(T, T[3]))).size == N, "a time that is there twice counts once"


@pytest.mark.parametrize("times", [MARS, with_days()[0]], ids=["last", "between"])
def test_the_window_reaches_every_state_and_says_what_is_left_out(times):
    s = State(dataclasses.replace(BEN2, times=times), "temperature")
    s.value["time"] = float(times.size - 1)
    assert s.selection()["time"]["index"] == times.size - 1 and "left out" not in wording.description(s, None)
    assert np.array_equal(display.axis_spec(s.info, dict(time=dict(role="x", first=0, last=times.size - 1)), "time")["positions"], times)
    assert s.set_frequency(True) == "" and s.info.times is times
    off = periods.left_out(times)
    for role in ("mean", "slice"):
        s.set_role("time", role)
        w = periods.windows(times, s.selection())
        assert (w.n, w.dt) == (s.states, pytest.approx(s.dt, rel=1e-9)) and s.span == times.size - off.size
    assert f"{off.size} of {times.size} states left out" in wording.description(s, None) and f"{s.span} of {times.size} saved states" in wording.left_out_text(s)
    s.set_role("time", "mean")
    s.set_range("time", 1, 0.0)                # no room for a window: the range stays
    assert s.trange == [0, times.size - 1]
    assert s.set_frequency(False) == "" and s.role["time"] == "slice"


def test_the_longest_even_part_is_found_beside_a_drifting_one():
    drift, even = np.arange(30) + 3e-5 * np.arange(30) ** 2, np.arange(20.0)
    assert periods.sequence(np.append(drift, 100 + even)).tolist() == list(range(30, 50))
    assert periods.sequence(np.append(even, 100 + drift)).tolist() == list(range(20))
    slower = np.append(np.arange(60.0), 59 + 1.0015 * np.arange(1, 101))         # linked, but of two spacings
    kept = periods.sequence(slower)
    assert kept.size >= 101 and kept[-1] == slower.size - 1 and periods.spacing(slower[kept]) == pytest.approx(1.0015, rel=1e-4)


@pytest.mark.parametrize("n", [11, 101])
def test_rounded_times_are_as_even_beside_another_state_as_alone(n):
    t = np.round(np.arange(n) * 600.4)
    assert periods.spacing(t) and periods.sequence(np.append(t, t[-1] + 60)).tolist() == list(range(n))
    for a in range(n - periods.LEAST + 1):     # nor does a range of them lose its frequencies
        w = periods.windows(t, selection(t, dict(role="reduce", op="mean", first=a, last=a + periods.LEAST - 1)))
        assert w.n == periods.LEAST and w.dt == periods.step(t)


def test_a_range_without_room_for_a_window_becomes_the_whole_run():
    after_gap = np.append(T, T[-1] + 10 * DAY + np.arange(9) * HOUR)
    for times, ends in ((after_gap, [N, N + 8]), (T, [3, 5])):
        s = State(dataclasses.replace(BEN2, times=times), "temperature")
        s.trange = list(ends)
        assert s.set_frequency(True) == "" and s.trange == [0, times.size - 1]
        assert periods.windows(times, s.selection()).n == s.states and wording.description(s, None)


def test_the_states_left_out_are_listed():
    assert periods.states_text(np.array([3, 7, 8, 9, 12])) == "3, 7 to 9, 12"
    assert periods.states_text(np.arange(0, 20, 2), 3) == "0, 2, 4 and 7 more"
    assert wording.left_out_text(State(BEN2)) == ""


def test_the_command_line_opens_a_run_whose_last_state_is_off(seen, monkeypatch):
    from tropoi.representation.visual.gpu_viewer import launch
    monkeypatch.setattr(launch, "describe", lambda path: dataclasses.replace(W5, times=np.append(W5.times[:-1], W5.times[-2] + 600.0)))
    run = ["viewer", str(EXAMPLES / "W5.trop"), "--quantity", "zeta", "--slice"]
    assert main([*run, "frequency=2h"]) == 0, "the shortest period, of twice the interval"
    s = seen["state"]
    assert s.states == W5.times.size - 1 and periods.windows(s.info.times, s.selection()).last == W5.times.size - 2


# -- the coordinate --------------------------------------------------------------------

def test_a_selection_has_frequency_only_when_asked_for():
    s = State(BEN2)
    assert "frequency" not in s.selection() and coordinates(s.selection()) == NATIVE
    assert s.set_frequency(True) == ""
    assert coordinates(s.selection()) == ("time", "frequency", "vertical", "latitude", "longitude")


@pytest.mark.parametrize("role", ["x", "slice", "mean"])
def test_it_takes_the_role_of_time_and_gives_it_back(role):
    s = State(BEN2)
    s.set_role("time", role)
    before, track = s.role, s.track
    s.set_frequency(True)
    assert s.role["frequency"] == ("slice" if role == "mean" else role) and s.role["time"] == "reduce"
    assert s.track == ("frequency" if role != "x" else track)
    s.set_frequency(False)
    assert s.role == (before if role != "mean" else {**before, "time": "slice"})
    if role != "mean":
        assert s.track == track


def test_every_assignment_of_roles_is_valid_or_refused_with_a_reason():
    """Any three presses, in every domain and with any value: what the state offers, the windows accept."""
    for domain, value in (("grid", "power"), ("grid", "amplitude"), ("grid", "coherence"), ("spectral", "power"), ("parallels", "power"),
                          ("parallels", "amplitude")):
        for presses in itertools.product(itertools.product(("time", "frequency", "latitude"), ROLE_BUTTONS), repeat=2):
            s = State(W5)
            s.set_domain(domain)
            s.set_frequency(True)
            s.spec_value = value
            s.settle()
            for c, b in presses:
                s.set_role(c, b)
            sel = s.selection()
            assert s.periodic
            periods.check(sel)
            w = periods.windows(W5.times, sel)
            assert w.n == s.states and (value != "coherence" or w.starts.size >= 3)
            wording.description(s, None), wording.title(s), wording.units(s)
            for c in s.coords():
                assert wording.part_text(s, s.coord(c))


def test_a_quantity_without_even_times_loses_it_until_another_has_them():
    s = State(BEN2)
    s.set_frequency(True)
    s.set_quantity("terrain")
    assert s.role["frequency"] == "none" and "frequency" not in s.selection() and "elevation" in s.set_role("frequency", "x")
    s.set_quantity("temperature")
    assert s.role["frequency"] == "slice"


def other_model(levels):
    """Another model's zonal wind on ``levels`` (hPa), with times rounded to whole seconds."""
    from dataclasses import replace

    from tropoi.representation.visual.gpu_viewer.archive import GridField
    from tropoi.representation.visual.gpu_viewer.external import LEVEL, SOLVER
    from tropoi.representation.visual.gpu_viewer.terrain import Terrain
    lat, lon = np.linspace(-88.0, 88.0, 45), np.arange(72) * 5.0 - 180.0
    nodes = lat, np.cos(np.radians(lat)), lon
    field = GridField("external_u", ((0, 1),), np.round(np.arange(250) * 21081.6), levels, None, LEVEL, nodes)
    return replace(BEN2, solver=SOLVER, fields={}, grids={"external_u": field}, times=field.times, nodes=nodes, l_max=0,
                   full_levels=field.levels, interfaces=None, vertical=LEVEL, nlat=45, nlon=72,
                   terrain=Terrain("not described", known=False))


def test_the_output_of_another_model_has_frequencies():
    """Its values are gridded and its levels have no mean: the coordinate works, and what it lacks is refused in words."""
    s = State(other_model(np.linspace(1.0, 900.0, 40)))
    assert s.quantity == "external_u" and not s.set_frequency(True) and s.role["frequency"] == "slice"
    assert periods.windows(s.info.times, s.selection()).f.size == 1
    assert not s.allowed("vertical", "mean")[0] and "layers" in s.allowed("vertical", "mean")[1]
    s.set_role("frequency", "x")
    w = periods.windows(s.info.times, s.selection())
    assert w.f.size == 127 and w.f[0] == 0 and 1 / w.f[1:3] == pytest.approx(np.array([500, 250]) * 21081.6, rel=1e-4)
    assert wording.title(s) and all(wording.part_text(s, s.coord(c)) for c in s.coords())


def test_the_next_run_opens_at_the_same_pressure_place_and_period():
    """From one model to another, and back to a run in σ or on a surface of constant pressure."""
    def after(info, old, ps=None):
        s = State(info, old.quantity)
        s.ps = ps
        s.keep(old)
        return s
    one, two, ps = other_model(np.linspace(1.0, 900.0, 40)), other_model(np.geomspace(0.1, 1000.0, 51)), (9e4, 1.1e5, 1e5)
    a = State(one)
    a.set_frequency(True)
    a.value.update(vertical=250.0, latitude=60.0, longitude=-120.0, frequency=1 / (14.7 * DAY))
    b = after(two, a)
    assert b.pressure() == pytest.approx(25000.0) and b.role["frequency"] == "slice" and b.frequency() == a.frequency()
    level = b.selection()["vertical"]["level"]
    assert level == np.abs(two.full_levels - 250.0).argmin()
    assert (b.value["latitude"], b.value["longitude"]) == (60.0, -120.0)
    ours = after(BEN2, b, ps)
    assert ours.quantity == "u" and ours.info.vertical == "σ" and ours.value["vertical"] == pytest.approx(0.25, rel=0.02)
    ours.set_vertical("pressure")
    ours.set_pressure(3e4)
    back = after(BEN2, after(one, ours), ps)
    assert back.info.vertical == "pressure" and back.value["vertical"] == pytest.approx(3e4)
    assert after(BEN2, a).pressure() is None              # not read for it: its own middle level, as before


def test_it_goes_along_to_the_coefficients_and_back():
    s = State(BEN2)
    s.set_frequency(True)
    s.set_domain("spectral")
    assert s.periodic and s.spec_value == "power" and s.selection()["frequency"]["role"] == "fixed"
    s.set_frac("frequency", 0.1)
    assert s.frequency() < 0 and "westward" in wording.value_text(s, "frequency")[1]
    s.set_domain("grid")
    assert s.periodic and s.frequency() > 0 and s.spec_value == "amplitude"
    s.set_frequency(False)
    s.set_domain("spectral")
    assert not s.periodic


def test_steps_go_through_the_frequencies_of_the_window():
    s = State(W5)
    s.set_frequency(True)
    one = 1 / (s.states * s.dt)
    s.value["frequency"] = 5 * one
    s.step("frequency", 1)
    assert s.frequency() == pytest.approx(6 * one)
    seen = []
    for _ in range(8):
        s.step("frequency", -1)
        seen.append(s.frequency() / one)
    assert seen == pytest.approx([5, 4, 3, 2, 1, 0.5, 0, 0]), "to half a cycle, then the mean"
    s.detrend = True
    assert s.frequency() == pytest.approx(one) == s.slowest(), "which has gone with the trend"
    s.set_domain("spectral")
    s.value["frequency"] = one
    s.step("frequency", -1)
    assert s.frequency() == pytest.approx(-one)
    s.detrend = False
    seen = []
    for _ in range(3):
        s.step("frequency", 1)
        seen.append(s.frequency() / one)
    assert seen == pytest.approx([-0.5, 0, 0.5])
    for f in np.linspace(0, 1, 23):
        s.set_frac("frequency", f)
        assert s.frac("frequency") == pytest.approx(f, abs=1 / s.states)


@pytest.mark.parametrize("detrend", [False, True])
def test_the_slider_has_the_mean_at_its_end(detrend):
    s = State(W5)
    s.set_frequency(True)
    s.detrend = detrend
    s.set_frac("frequency", 0.0)
    assert (s.frequency() == 0) != detrend and s.frac("frequency") == 0
    assert wording.value_text(s, "frequency")[0] == ("15.1 sidereal days" if detrend else "Mean")
    for f in np.linspace(periods.MEAN, 1, 23):
        s.set_frac("frequency", f)
        assert s.frequency() >= s.slowest() and s.frac("frequency") == pytest.approx(f)
    s.value["frequency"] = 0.0
    s.spec_value = "coherence"
    s.settle()
    assert s.frequency() == s.slowest(), "a mean has no coherence"


@pytest.mark.parametrize("domain", ["grid", "spectral"])
def test_playing_goes_through_the_periods_without_the_mean(domain):
    s = State(W5)
    s.set_domain(domain)
    s.set_frequency(True)
    s.value["frequency"], seen = 0.0, []
    for _ in range(3000):                          # small steps, as at a high frame rate, and twice round
        s.advance("frequency", 0.01, 10.0, False)
        seen.append(s.value["frequency"])
    assert s.slowest() <= min(np.abs(seen)) < 1.01 * s.slowest() and max(seen) > 0.49 / s.dt
    assert (np.diff(seen) < 0).sum() >= 1 and len(set(seen)) > 1000, "it does not stay at the slowest"


def test_the_axis_has_a_cell_to_each_frequency_and_round_periods():
    s = State(W5)
    s.set_frequency(True)
    s.set_role("frequency", "x")
    s.spec_value = "power"
    lay = display.build(W5, s.selection(), 948, 474)
    count = W5.times.size // 2 + 2                 # the mean and half a cycle before the window's own
    assert lay["x"]["positions"].size == count and lay["log"] and not lay["phase"]
    assert set(range(count)) >= set(lay["ix"].tolist()) and lay["ix"].min() == 0
    assert (lay["ix"] == 0).sum() == pytest.approx(periods.MEAN * 948, abs=1), "the mean has a cell of its own"
    names = [t for _, t in display.ticks(lay["x"], 948)]
    names = [t for _, t in display.ticks(lay["x"], 948, clock=s.clock)]
    assert {"mean", "fitted", "10", "1", "0.5"} <= set(names) and "20" not in names and names[:2] == ["mean", "fitted"]
    at = [x for x, _ in display.ticks(lay["x"], 948)]
    assert np.diff(at).min() >= 38
    assert (np.diff(lay["x"]["edges"]) > 0).all() and (np.diff(lay["x"]["display"]) > 0).all()
    s.detrend = True
    less = display.build(W5, s.selection(), 948, 474)["x"]
    assert less["positions"].size == count - 2 and "mean" not in [t for _, t in display.ticks(less, 948)]
    s.detrend = False
    s.set_domain("spectral")
    s.set_role("frequency", "y")
    spec = display.build(W5, s.selection(), 948, 474)["y"]
    assert "mean" in [t for _, t in display.ticks(spec, 474)] and (spec["positions"] == 0).sum() == 1
    assert spec["signed"] and spec["range"][0] == pytest.approx(-spec["range"][1]) and (np.diff(spec["edges"]) > 0).all()


def test_the_dial_shows_a_narrow_peak():
    f = np.arange(1, 301) / 300.0
    v = np.where(np.arange(300) == 217, 5.0, 0.01)
    mask = display.dial(f, v, 100, 15, lambda a: a)
    assert mask.shape == (15, 100) and mask[0].max() == 255 and mask[0].argmax() == int(f[217] * 100)


# -- order against frequency -----------------------------------------------------------

def waves_plot(x="order", y="frequency"):
    """A plot of power by order and signed frequency."""
    s = State(W5)
    s.set_domain("spectral")
    s.set_frequency(True)
    for c, role in ((x, "x"), (y, "y"), ("degree", "sum")):
        dimensions.assign(s, c, role)
    assert s.dispersion and s.spec_value == "power"
    return s


def place(spec, v):
    """Where the value ``v`` of a linear axis is, as a fraction."""
    return (v - spec["range"][0]) / (spec["range"][1] - spec["range"][0])


@pytest.mark.parametrize("sense", [1, -1])
def test_a_pattern_that_keeps_its_shape_lies_on_one_straight_line(sense):
    """g(lon - 2 pi s t) has the coefficients g_m exp(-2 pi i m s t): each order peaks at f = m s, and the plot's axes put those cells
    on a straight line through m = 0, f = 0, rising for a wave to the east."""
    s = waves_plot()
    lay = display.build(W5, s.selection(), 948, 474)
    w, t = periods.windows(W5.times, s.selection()), W5.times
    speed = sense * 4 / w.length
    at = []
    for m in range(1, 9):
        _, power = transform(np.exp(-2j * np.pi * m * speed * t), w)
        i = int(power.mean(axis=0).argmax())
        assert w.f[i] == pytest.approx(m * speed)
        j = int(np.flatnonzero(lay["y"]["positions"] == w.f[i])[0])
        at.append((place(lay["x"], lay["x"]["display"][m]), place(lay["y"], lay["y"]["display"][j])))
    x, y = np.array(at).T
    assert np.allclose(np.diff(y) / np.diff(x), (y[0] - place(lay["y"], 0.0)) / (x[0] - place(lay["x"], 0.0)))
    assert (np.diff(y) * sense > 0).all()


def test_waves_that_do_not_travel_lean_to_neither_side():
    """A standing wave is as strong to the east as to the west, a stationary one is in the mean alone, and m = 0, whose
    coefficient is real, has both signs alike."""
    w, t = periods.windows(W5.times, waves_plot().selection()), W5.times
    f = 6 / w.length
    for a in (np.cos(2 * np.pi * f * t) * np.exp(0.7j), np.cos(2 * np.pi * f * t + 0.3) + 0j):
        power = transform(a, w)[1].mean(axis=0)
        east, west = (power[int(np.abs(w.f - v).argmin())] for v in (f, -f))
        assert east == pytest.approx(west, rel=1e-9) and east == pytest.approx(power.max())
    power = transform(np.full(t.size, 2.0 - 1.0j), w)[1].mean(axis=0)
    assert w.f[power.argmax()] == 0 and power[np.abs(w.f) * w.length > 1.5].max() < 1e-20 * power.max()


@pytest.mark.parametrize("axes", [("order", "frequency"), ("frequency", "order")])
def test_a_dashed_line_joins_the_waves_of_the_speed_it_names(axes):
    s = waves_plot(*axes)
    lay = display.build(W5, s.selection(), 948, 474)
    of = {lay[a]["coordinate"]: (k, lay[a]) for k, a in enumerate("xy")}
    lines = display.rays(lay, s.clock)
    assert {turns > 0 for turns, *_ in lines} == {True, False} and len(lines) >= 4
    for turns, *ends in lines:
        value = {c: [spec["range"][0] + p[k] * (spec["range"][1] - spec["range"][0]) for p in ends] for c, (k, spec) in of.items()}
        assert value["order"][0] == 0.5 and value["order"][1] <= W5.l_max + 0.5, "none at m = 0"
        for m, f in zip(value["order"], value["frequency"]):
            assert f * s.clock.unit.seconds == pytest.approx(m * turns)
            assert abs(f) <= 0.5 / w_step(s) * (1 + 1e-9), "none past the fastest frequency"
        assert float(f"{abs(turns):.1g}") == pytest.approx(abs(turns)) and f"{abs(turns):.0e}"[0] in "125"
    mask = display.ray_mask(lines, 948, 474)
    assert mask.shape == (474, 948) and 0 < (mask > 0).mean() < 0.05


@pytest.mark.parametrize("ends", [(-3.5, 3.5), (1.5, 40.5), (-40.5, -1.5)])
def test_dashed_lines_stay_among_the_frequencies_shown(ends):
    s = waves_plot()
    one = 1 / (s.states * s.dt)
    s.rng["frequency"] = [v * one for v in ends]
    lay = display.build(W5, s.selection(), 948, 474)
    lines, spec = display.rays(lay, s.clock), lay["y"]
    own = spec["positions"][np.isfinite(spec["positions"])]
    low, high = place(spec, own.min()), place(spec, own.max())
    assert lines and {turns > 0 for turns, *_ in lines} == {v > 0 for v in ends}
    for _, *points in lines:
        assert all(0 <= x <= 1 and low - 1e-9 <= y <= high + 1e-9 for x, y in points)


def w_step(s):
    return periods.step(s.info.times)


def test_the_switch_goes_back_to_periods_and_a_logarithmic_order():
    s = waves_plot()
    c = Controls(dict(state=s, interp=False, lines=False, disp={}, edit=None, drag=None, knob=None, carry=None, msg="", pending=None, sweep_due=0.0),
                 types.SimpleNamespace(rearrange=lambda: None))

    def shown():
        lay = display.build(W5, s.selection(), 948, 474, sigma_scale=s.sigma_scale, wave_scale=s.wave_scale)
        return lay, [t for _, t in display.ticks(lay["y"], 474, gap=18, clock=s.clock)]

    lay, ticks = shown()
    assert np.ptp(np.diff(lay["x"]["edges"])) < 1e-12 and {"mean", "4 E", "4 W", "10 E"} <= set(ticks)
    assert wording.axis_note(lay["y"], s.clock).startswith("cycles per sidereal d") and "log" not in wording.axis_note(lay["x"])
    c.key("V")
    lay, ticks = shown()
    assert s.wave_scale == "log" and s.sigma_scale == "linear" and not display.rays(lay, s.clock)
    assert "period" in wording.axis_note(lay["y"], s.clock) and "logarithmic" in wording.axis_note(lay["x"]) and "0.1 E" in ticks
    c.key("V")
    assert s.wave_scale == "linear"
    dimensions.assign(s, "degree", "y")
    assert not s.dispersion and "logarithmic" in wording.axis_note(display.build(W5, s.selection(), 948, 474)["x"])


@pytest.mark.parametrize("unit", ["s", "h", "sidereal", "orbit"])
def test_ticks_of_cycles_are_where_their_numbers_say(unit):
    s = waves_plot()
    s.clock = s.clock.using(unit)
    spec = display.build(W5, s.selection(), 948, 474)["y"]
    scale = 10.0 ** display.cycle_power(spec, s.clock) / s.clock.unit.seconds
    ticks = display.ticks(spec, 474, gap=18, clock=s.clock)
    assert len(ticks) >= 5 and np.diff([x for x, _ in ticks]).min() >= 18
    for x, text in ticks:
        if text != "mean":
            number, way = text.replace("\u2009", "").split()
            assert x / 474 == pytest.approx(place(spec, float(number) * scale * (1 if way == "E" else -1)))


def test_the_bottom_line_tells_of_the_wave_under_the_pointer():
    s = waves_plot()
    lay = display.build(W5, s.selection(), 948, 474)
    w, day = periods.windows(W5.times, s.selection()), s.clock.unit.seconds
    i = int(np.flatnonzero(np.isclose(lay["y"]["positions"] * w.length, -30))[0])
    f = 30 / w.length
    text = wording.wave_text(s, lay, 3, i)
    around = 2 * math.pi * W5.radius
    assert text.startswith(f"m = 3, {wording.tidy(f'{around / 3e3:.0f}')} km · {f * day:.3g} cycles W per sidereal d, period {1 / f / day:.3g} · ")
    assert text.endswith(f"crests: {f * day / 3:.3g} turns or {360 * f * day / 3:.3g}° W per sidereal d, {f * around / 3:.3g} m s⁻¹ on the equator")
    assert "no phase speed" in wording.wave_text(s, lay, 0, i) and " W" not in wording.wave_text(s, lay, 0, i)
    still = int(np.flatnonzero(lay["y"]["positions"] == 0)[0])
    assert "does not move" in wording.wave_text(s, lay, 3, still)
    assert wording.wave_text(s, lay, 3, -1) == "" and wording.wave_text(State(W5), lay, 3, i) == ""


# -- the window's controls ---------------------------------------------------------------

def test_the_keys_and_a_click_on_the_plot():
    s = State(BEN2)
    st = dict(state=s, interp=False, lines=False, disp={}, edit=None, drag=None, knob=None, carry=None, msg="", pending=None,
              sweep_due=0.0)
    c = Controls(st, types.SimpleNamespace(rearrange=lambda: None))
    c.key("F")
    assert s.periodic and s.spec_value == "amplitude" and s.selected == "frequency"
    c.key("E")
    assert s.spec_value == "coherence" and "click the plot" in st["msg"] and s.selection()["reference"]
    st["lay"] = display.build(s.info, s.selection(), 948, 474)
    c.point(0.75, 5 / 6)
    assert s.reference["longitude"] == pytest.approx(90.0) and s.reference["latitude"] == pytest.approx(60.0)
    assert "60°N 90°E" in wording.title(s)[0]
    c.click("whole:window")
    c.grab("window", 0.0)
    assert s.window == periods.LEAST and s.states == periods.LEAST
    c.key("E")
    assert s.spec_value == "power" and not s.detrend and "detrend" not in s.selection()
    c.key("T")
    assert s.selection()["detrend"] and "less mean and trend" in wording.description(s, None)
    c.click("detrend")
    assert not s.detrend
    c.key("F")
    assert not s.periodic and st["msg"] == ""


# -- the command line --------------------------------------------------------------------

@pytest.fixture
def seen(monkeypatch):
    """The state a window opens on: the launcher runs up to the window, which is a stand-in without a GPU."""
    from tropoi.representation.visual.gpu_viewer import launch
    seen = {}

    def run(infos, options, start, opening):
        seen["state"] = State(infos[start])
        opening.apply(seen["state"])
    window = types.ModuleType("window")
    window.Options, window.run = dict, run
    package = "tropoi.representation.visual.gpu_viewer"
    monkeypatch.setattr(launch, "require", lambda: None)
    for name, module in (("window", window), ("picker", types.ModuleType("picker"))):
        monkeypatch.setitem(sys.modules, f"{package}.{name}", module)
        monkeypatch.setattr(sys.modules[package], name, module, raising=False)
    return seen


def test_the_command_line_opens_a_map_of_one_period(seen):
    assert main(["viewer", str(EXAMPLES / "W5.trop"), "--quantity", "zeta", "--slice", "frequency=5earthd", "--mean", "time=48:-1"]) == 0
    sel = seen["state"].selection()
    assert sel["frequency"] == dict(role="fixed", value=pytest.approx(1 / (5 * DAY))) and sel["value"] == "amplitude"
    assert sel["time"] == dict(role="reduce", op="mean", first=48, last=360) and sel["latitude"] == dict(role="y")


def test_the_command_line_opens_the_mean_and_what_is_longer_than_the_run(seen):
    run = ["viewer", str(EXAMPLES / "W5.trop"), "--quantity", "zeta", "--slice"]
    assert main([*run, "frequency=mean"]) == 0
    s = seen["state"]
    assert s.selection()["frequency"] == dict(role="fixed", value=0.0) and "detrend" not in s.selection()
    assert wording.title(s)[0].endswith("magnitude of its temporal mean") and wording.value_text(s, "frequency")[0] == "Mean"
    assert main([*run, "frequency=25earthd"]) == 0
    assert seen["state"].selection()["frequency"]["value"] == pytest.approx(1 / (25 * DAY))
    assert "0.6 cycle seen" in wording.description(seen["state"], None)
    assert main([*run, "frequency=5earthd", "--detrend"]) == 0
    assert seen["state"].selection()["detrend"] is True


def test_the_chance_level_is_told_where_it_is_known(seen):
    run = ["viewer", str(EXAMPLES / "W5.trop"), "--quantity", "zeta", "--value", "coherence", "--window", "4earthd", "--slice"]
    for period, text in (("1earthd", "chance level 0."), ("3earthd", "no chance level")):
        assert main([*run, f"frequency={period}"]) == 0
        assert text in wording.description(seen["state"], None)
    seen["state"].set_role("frequency", "x")
    assert " to 2.01 sidereal d" in wording.description(seen["state"], None)


def test_the_command_line_opens_a_spectrogram(seen):
    assert main(["viewer", str(EXAMPLES / "W5.trop"), "--quantity", "zeta", "--x", "time", "--y", "frequency=6h:3earthd", "--window",
                 "4earthd", "--slice", "latitude=50", "--value", "power"]) == 0
    s = seen["state"]
    sel = s.selection()
    assert sel["window"] == 96 and sel["time"]["role"] == "x" and s.role["longitude"] == "slice"
    assert (sel["frequency"]["first"], sel["frequency"]["last"]) == (pytest.approx(1 / (3 * DAY)), pytest.approx(1 / (6 * HOUR)))


def test_the_command_line_opens_the_signal_of_a_band(seen):
    assert main(["viewer", str(EXAMPLES / "W5.trop"), "--quantity", "zeta", "--value", "signal", "--sum", "frequency=1earthd:3earthd",
                 "--window", "8earthd"]) == 0
    s = seen["state"]
    assert s.signal and s.role["time"] == "slice" and s.states % 2 == 1
    sel = s.selection()
    assert sel["value"] == "signal" and sel["frequency"]["first"] == pytest.approx(1 / (3 * DAY))


def test_the_command_line_opens_coherence_and_waves(seen):
    run = ["viewer", str(EXAMPLES / "W5.trop"), "--quantity", "zeta"]
    assert main([*run, "--slice", "frequency=2earthd", "--value", "coherence", "--point", "45,-90", "--window", "4earthd"]) == 0
    assert seen["state"].selection()["reference"] == dict(latitude=dict(value=45.0), longitude=dict(value=-90.0))
    assert main([*run, "--x", "order", "--sum", "degree", "--slice", "frequency=-2earthd"]) == 0
    assert seen["state"].selection()["frequency"]["value"] == pytest.approx(-1 / (2 * DAY))


@pytest.mark.parametrize("words, why", [
    (["--slice", "frequency=fast"], "not a period"), (["--slice", "frequency=1h"], "tell periods of"),
    (["--slice", "frequency=-2earthd"], "has a sense"), (["--window", "2earthd"], "give frequency a role"),
    (["--mean", "frequency"], "use --sum frequency"), (["--quantity", "terrain", "--x", "frequency"], "does not change"),
    (["--x", "frequency", "--window", "2h"], "saved states: it can have"), (["--value", "power"], "of a spectrum"),
    (["--x", "frequency", "--point", "1,2"], "add --value coherence"),
    (["--x", "frequency", "--value", "coherence", "--point", "north"], "LATITUDE,LONGITUDE"),
    (["--sum", "frequency", "--value", "magnitude"], "taken of power"), (["--detrend"], "give frequency a role"),
    (["--slice", "frequency=mean", "--detrend"], "removes the mean"), (["--slice", "frequency=25earthd", "--detrend"], "tell periods of"),
    (["--slice", "frequency=40earthd"], "tell periods of"), (["--slice", "frequency=mean", "--value", "coherence"], "no coherence"),
])
def test_the_command_line_says_what_it_cannot_open(words, why, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    assert main(["viewer", str(EXAMPLES / "W5.trop"), *words]) != 0
    assert why in capsys.readouterr().err


def test_every_name_the_viewer_uses_is_defined():
    """Without CuPy the modules that draw cannot be imported here, so a name missing from an import would go unseen."""
    def used(table):
        yield from (n.get_name() for n in table.get_symbols() if n.is_referenced() and n.is_global())
        for child in table.get_children():
            yield from used(child)
    package = Path(periods.__file__).parent
    for path in sorted(package.glob("*.py")):
        table = symtable.symtable(path.read_text(encoding="utf-8"), str(path), "exec")
        own = {n.get_name() for n in table.get_symbols() if n.is_assigned() or n.is_imported() or n.is_namespace()}
        assert not set(used(table)) - own - set(dir(builtins)) - {"__file__", "__name__"}, path.name


def test_the_mathematics_needs_no_cupy():
    code = ("import sys; sys.modules['cupy'] = None; sys.modules['pyglet'] = None\n"
            "from tropoi.representation.visual.gpu_viewer import periods\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("value, detrend", [("power", False), ("power", True), ("amplitude", False)])
def test_the_rows_of_some_frequencies_are_those_of_the_whole_matrix(value, detrend):
    """A long matrix is made and sent to the card in blocks of frequencies (transform._Source.rows)."""
    sel = dict(time=dict(role="reduce", op="mean", first=0, last=59), frequency=dict(role="x"), value=value, detrend=detrend)
    w = periods.windows(np.arange(60) * 100.0, sel)
    whole = w.rows(value)
    parts = [w.rows(value, slice(a, a + 7)) for a in range(0, w.f.size, 7)]
    assert len(parts) > 2 and np.allclose(np.concatenate(parts), whole, rtol=0, atol=1e-13 * np.abs(whole).max())
