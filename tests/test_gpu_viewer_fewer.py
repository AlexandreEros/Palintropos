"""A run rebuilt from its strongest frequencies (fewer.py), and the row of the window for it, without a window, a GPU or CuPy."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tropoi.representation.visual.gpu_viewer import cascade, fewer, wording
from tropoi.representation.visual.gpu_viewer.archive import describe
from tropoi.representation.visual.gpu_viewer.controls import Controls, session
from tropoi.representation.visual.gpu_viewer.layout import SMALLEST, Layout
from tropoi.representation.visual.gpu_viewer.opening import Opening
from tropoi.representation.visual.gpu_viewer.state import State

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
DAY, ORBIT, DT = 88775.0, 88775.0 * 50, 88775.0 / 6          # a planet with six states a day and fifty days a year
DEGREE, ORDER = np.array([0, 1, 2, 1, 2, 2]), np.array([0, 0, 0, 1, 1, 2])


@pytest.fixture(scope="module")
def ben2():
    return describe(EXAMPLES / "THAI-Ben2-3d.trop")


def planet():
    """Two rows of temperature and one of ln pₛ whose seasons, days and half-days are known, over two years and five states."""
    t = np.arange(605) * DT
    season, day, half = (np.exp(2j * np.pi * t / p)[:, None] for p in (ORBIT, DAY, DAY / 2))
    a, b, c = (np.random.default_rng(k).normal(size=(3, 1, 6)) for k in (1, 2, 3))
    rows = [4.0 * season * a[k] + 2.0 * day * b[k] + 0.5 * half * c[k] + 10.0 for k in range(3)]
    info = SimpleNamespace(times=t, radius=3.4e6, interfaces=np.array([0.0, 0.25, 1.0]), rows=3, l_max=2, solver="", basis=None,
                           fields=dict(temperature=dict(row0=0, count=2, levels=True), ln_ps=dict(row0=2, count=1, levels=False)))
    return info, rows


def ranked(progress=lambda done: None):
    info, rows = planet()
    at = fewer.window(info.times, DAY, ORBIT)
    return info, rows, fewer.rank(info, at, DEGREE, ORDER, lambda row: rows[row][at.states], progress)


def held(s, kept=2):
    """The state ``s`` with its frequencies ranked, as the window leaves it."""
    at = fewer.window(s.archive.times, s.archive.sky.solar, s.archive.sky.orbit)
    share = np.cumsum(np.arange(at.most, 0, -1.0))
    s.ranking, s.kept = fewer._Ranking(at, np.arange(1, at.most + 1), {"wind": share / share[-1], "T": share / share[-1]}), kept
    return s


def test_it_needs_no_cupy():
    code = "import sys; sys.modules['cupy'] = None\nfrom tropoi.representation.visual.gpu_viewer import fewer\n"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_window_holds_whole_days_and_orbits():
    at = fewer.window(np.arange(605) * DT, DAY, ORBIT)
    assert at.n == 600 and at.most == 300                     # two orbits of fifty days of six states
    assert fewer.window(np.arange(605) * DT).n == 605         # nothing to fit: every state
    assert fewer.window(np.arange(605) * DT, None, 1e12).n == 605, "less than one orbit"
    assert fewer.window(np.arange(605) * DT, DAY * 1.37, ORBIT).n >= 605 - int(fewer.GIVEN_UP * 605)


@pytest.mark.parametrize("n", [40, 41])
def test_every_frequency_gives_the_saved_states(n):
    at = fewer.window(np.arange(n) * 10.0)
    x = np.random.default_rng(n).normal(size=(n, 7))
    k = np.arange(1, at.most + 1)
    back = at.waves(at.states, k) @ (at.finders(k) @ x) + x.mean(axis=0)
    np.testing.assert_allclose(back, x, atol=1e-12)


def test_the_strongest_frequencies_are_found_in_order():
    told = []
    info, rows, r = ranked(told.append)
    day, orbit = info.times[0] + DAY, ORBIT
    clock = SimpleNamespace(length=lambda t: f"{t:.0f} s")
    assert [fewer.name(r, i, day, orbit, clock) for i in range(3)] == ["1/orbit", "1/solar day", "2/solar day"]
    for share in r.held.values():
        assert (np.diff(share) >= 0).all() and share[-1] == pytest.approx(1.0) and share[2] == pytest.approx(1.0, abs=1e-9)
    assert told == sorted(told) and 0 < told[0] and told[-1] < 1


def test_the_share_held_is_that_of_the_variance():
    info, rows, r = ranked()
    at, w = r.window, fewer.weights(info, DEGREE, ORDER)
    for name, part in (("T", (0, 1)), ("ln pₛ", (2,))):
        def variance(x):
            return sum(w[name][k] @ np.var(x[k][at.states], axis=0) for k in part)
        for kept in (1, 2, 3):
            left = variance([rows[k] - r.rebuilt(rows[k], kept) for k in range(3)]) / variance(rows)
            assert r.held[name][kept - 1] == pytest.approx(1 - left, abs=1e-12)


def test_the_flux_and_the_sums_rebuild_the_same_states():
    info, rows, r = ranked()
    at, k, x = r.window, r.order[:2], rows[0]
    sums = at.waves(np.arange(605), k) @ (at.finders(k) @ x[at.states]) + x[at.states].mean(axis=0)
    np.testing.assert_allclose(r.rebuilt(x, 2), sums, atol=1e-11)          # the five states after the window too
    np.testing.assert_allclose(r.rebuilt(x, at.most)[at.states], x[at.states], atol=1e-11)


def test_the_slider_goes_from_one_to_all():
    r = ranked()[2]
    assert r.count(0) == 1 and r.count(1) == r.most
    assert all(r.count(r.frac(k)) == k for k in range(1, r.most + 1))


def test_the_ranking_can_be_stopped():
    def stop(done):
        raise InterruptedError
    with pytest.raises(InterruptedError):
        ranked(stop)


@pytest.mark.parametrize("text, asked", [("2", ("count", 2)), ("1%", ("share", 0.01)), (" 0.5% ", ("share", 0.005)), ("100%", ("share", 1.0))])
def test_how_many_can_be_written(text, asked):
    kind, v = fewer.read_kept(text)
    assert kind == asked[0] and v == pytest.approx(asked[1])


@pytest.mark.parametrize("text", ["0", "-1", "1.5", "two", "101%", "0%", "", "nan", "inf", "%"])
def test_what_is_no_number_of_frequencies_is_refused(text):
    with pytest.raises(ValueError, match="--frequencies"):
        fewer.read_kept(text)


def test_the_selection_says_how_many(ben2):
    s = State(ben2)
    assert "kept" not in s.selection()
    held(s)
    assert s.selection()["kept"] == 2 == s.copy().selection()["kept"]
    s.kept = s.ranking.most
    assert "kept" not in s.selection(), "every frequency: the saved states themselves"
    s.kept, s.ranking = 2, None
    assert "kept" not in s.selection(), "not ranked yet"


def test_what_does_not_change_or_is_saved_less_often_is_shown_as_saved(ben2):
    s = held(State(ben2))
    assert not s.no_fewer()
    s.quantity = "terrain"
    assert s.no_fewer() == "elevation does not change" and s.fewer == 0
    s = held(State(ben2))
    other = SimpleNamespace(times=ben2.times[::5])
    s.archive = SimpleNamespace(times=ben2.times, solver="", basis=None, on=lambda q: other)
    assert "saved 5 times only" in s.no_fewer() and s.fewer == 0


def controls(s):
    asked = []
    jobs = SimpleNamespace(ready=lambda: True, rearrange=lambda: None, rank=lambda: asked.append("rank"))
    st = dict(session(), state=s, disp={}, edit=None, smooth=False, interp=False, lines=False, style="map", msg="", carry=None,
              drag=None, knob=None, pending=None, archive=0, sweep_due=0.0)
    c = Controls(st, jobs)
    c.asked = asked
    return c


def test_the_key_ranks_once_and_goes_back(ben2):
    c = controls(State(ben2))
    c.key("Y")
    assert c.asked == ["rank"] and c.s.kept is not None and c.s.fewer == 0
    ranking = held(State(ben2)).ranking
    c.s.ranking = ranking
    c.ranked()
    assert c.s.fewer == 2
    c.key("Y")
    assert c.s.kept is None and "kept" not in c.s.selection()
    c.key("Y")
    assert c.asked == ["rank"] and c.s.fewer == 2


def test_turned_off_while_ranking_it_stays_off(ben2):
    c = controls(State(ben2))
    c.key("Y")
    c.key("Y")
    c.s.ranking = held(State(ben2)).ranking
    c.ranked()
    assert c.s.kept is None


def test_a_share_is_of_all_the_frequencies(ben2):
    c = controls(held(State(ben2), None))
    c.keep_few(("share", 0.5))
    assert c.s.kept == round(c.s.ranking.most / 2)
    c.keep_few(("share", 1e-6))
    assert c.s.kept == 1
    c.keep_few(("count", 10 ** 6))
    assert c.s.kept == c.s.ranking.most


@pytest.mark.parametrize("size", [SMALLEST, (1920, 1080)])
def test_its_row_lies_apart_from_the_others(ben2, size):
    at = Layout(*size)
    for s in (State(ben2), State(ben2, "surface_pressure")):
        for domain in ("grid", "spectral", "parallels"):
            s.set_domain(domain)
            s.kept = None
            before = at.arrange(s).strip
            assert "kept" not in at.sliders(s) and "whole:kept" not in at.controls(s)
            held(s)
            at.arrange(s)
            boxes = {**at.controls(s), "plot": at.plot, **{f"slider {k}": b for k, b in at.sliders(s).items()}}
            assert {"fewer", "whole:kept", "slider kept"} <= set(boxes) and at.strip < before
            names = list(boxes)
            assert not [(a, b) for i, a in enumerate(names) for b in names[i + 1:] if boxes[a].meets(boxes[b], -0.5)]
            assert all(0 <= b.x and b.right <= at.w and 0 <= b.y and b.bottom <= at.h for b in boxes.values())


def test_the_texts_never_call_it_the_field_itself(ben2):
    s = State(ben2)
    assert wording.shown_text(s) == "The field itself"
    held(s)
    assert wording.shown_text(s) == "Field rebuilt from 2 frequencies"
    many, which, holds, size = wording.kept_text(s)
    assert many == "2 of 12 (17%)" and "of wind" in holds and "of T" in holds
    assert s.ranking.nbytes(ben2, 2) == 5 * ben2.rows * (ben2.l_max + 1) * (ben2.l_max + 2) // 2 * 8, "a mean, and a cos and a sin of each"
    assert wording.small_size(s.ranking.nbytes(ben2, 2)) in size and wording.small_size(s.ranking.nbytes(ben2, 0) * 25) in size
    assert which.count(",") == 1
    s.set_domain("spectral")
    assert "rebuilt from 2 frequencies" in wording.description(s, None) and "frequenc" not in wording.shown_text(s), "the title has no room for it"
    s.kept = 12
    assert wording.kept_text(s)[0] == "All 12"


def test_states_after_the_window_are_told_from_those_in_it(ben2):
    s = held(State(ben2))
    at = s.ranking.window
    s.ranking = fewer._Ranking(fewer._Window(at.states[:23], at.dt, at.place), np.arange(1, 12), {})       # two states less at the end
    for index, said in ((22.0, False), (22.5, True), (23.0, True), (24.0, True)):
        s.value["time"] = index
        assert ("series continued past its states" in wording.description(s, None)) == said, index
    s.set_role("time", "x")
    assert "series continued for 2 states" in wording.description(s, None)
    s.trange = [0, 23]
    assert "series continued for 1 state" in wording.description(s, None)
    s.trange = [0, 22]
    assert "continued" not in wording.description(s, None)
    s.trange, s.kept = [0, 24], None
    assert "continued" not in wording.description(s, None)


def test_the_option_is_checked_on_the_metadata(ben2):
    Opening.of(frequencies="2").check(ben2)
    with pytest.raises(ValueError, match="--frequencies"):
        Opening.of(frequencies="some").check(ben2)
    assert Opening.of() is None


def test_the_flux_of_a_rebuilt_run_is_that_of_its_states():
    L = 2
    info, rows, r = ranked()
    x = np.stack(rows[:1], axis=1).astype(np.complex64)
    x[..., ORDER == 0] = x[..., ORDER == 0].real

    arch = SimpleNamespace(L=L, tri_l=DEGREE, tri_m=ORDER, states=lambda row, first=0, end=None: x[first:end, row],
                           info=SimpleNamespace(radius=info.radius, fields=dict(zeta=dict(row0=0)), nlev=1, times=info.times))
    coords = dict(vertical=SimpleNamespace(role="fixed", op=None), time=SimpleNamespace(role="fixed", op=None, weights=None))
    plan = SimpleNamespace(coords=coords, taps=SimpleNamespace(functions=None, kl=np.array([0]), kw=np.array([1.0]), ts=np.array([7]), tw=np.array([1.0])))
    flux = cascade.Flux(arch)
    assert flux.at(plan, 2, r)["now"] is None, "the thread rebuilds the run first"
    flux.at(plan, 2, r)
    flux.finish()
    got = flux.at(plan, 2, r)
    want = flux.of(r.rebuilt(x[:, 0].astype(np.complex128), 2))
    assert got["done"] == 605
    np.testing.assert_allclose(got["run"], want, atol=1e-12 * np.abs(want).max() + 1e-300)
    np.testing.assert_array_equal(got["now"], got["run"][7])

    left, old = flux.values, flux.run          # a thread of two frequencies that ends after three are asked for
    flux.at(plan, 3, r)
    flux.go(x[:, 0].astype(np.complex128), old, np.zeros(605, bool), 0, 2, r, left)
    assert len(left) == 2 and not flux.values, "its states are not those of the three"
    flux.at(plan, 3, r)                        # starts the thread, which may be done before this returns
    flux.finish()
    want = flux.of(r.rebuilt(x[:, 0].astype(np.complex128), 3)[7:8])[0]
    np.testing.assert_allclose(flux.at(plan, 3, r)["now"], want, atol=1e-12 * np.abs(want).max() + 1e-300)
