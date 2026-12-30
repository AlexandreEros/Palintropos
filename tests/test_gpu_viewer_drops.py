"""Dragging a coordinate's label to a place, without a window, a GPU or CuPy.

Every drop is compared with two things: the clicks of the grid and of the play buttons it stands for,
made one by one, and what issue #161 says it does, worked out here from the roles alone.
"""
from __future__ import annotations

import itertools
from pathlib import Path
from types import SimpleNamespace

import pytest

from tropoi.representation.visual.gpu_viewer import dimensions as dim
from tropoi.representation.visual.gpu_viewer import drops
from tropoi.representation.visual.gpu_viewer.archive import describe
from tropoi.representation.visual.gpu_viewer.catalog import COORDS, NATIVE
from tropoi.representation.visual.gpu_viewer.controls import Controls, session as fresh
from tropoi.representation.visual.gpu_viewer.layout import SMALLEST, Layout
from tropoi.representation.visual.gpu_viewer.state import State

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
RUNS = [describe(EXAMPLES / f"{name}.trop") for name in ("W5", "THAI-Ben2-3d")]
AT = Layout(*SMALLEST)
AXES = ("x", "y")


def session(s):
    jobs = SimpleNamespace(open_archive=None, rearrange=lambda: None)
    return Controls(dict(fresh(), state=s, interp=False, lines=False, disp={}, edit=None, drag=None, knob=None, carry=None, msg="",
                         pending="a frame", sweep_due=0.0), jobs)


def states():
    """Roles, reductions and playing slices of both runs and every domain."""
    k = 0
    views = [(info, "grid", None) for info in RUNS] + [(info, d, None) for d in ("spectral", "parallels") for info in RUNS] + [
        (RUNS[1], "grid", "lw_up"), (RUNS[1], "spectral", "amplitude"), (RUNS[1], "parallels", "amplitude")]      # no mean over interfaces; no sum of phases
    for info, domain, special in views:
        for roles in itertools.product(("x", "y", "slice", "mean", "max"), repeat=4):
            k += 1
            if roles.count("x") > 1 or roles.count("y") > 1 or k % 5:
                continue
            s = State(info)
            s.set_domain(domain)
            if special == "amplitude":
                s.spec_value = special
            elif special:
                s.set_quantity(special)
            if not all(role in AXES or s.allowed(c, role)[0] for c, role in zip(NATIVE, roles)):
                continue
            for c, role in zip(NATIVE, roles):
                s.chosen[c] = "reduce" if role in ("mean", "max") else role
                if s.chosen[c] == "reduce":
                    s.op[c] = role
            slices = [c for c in COORDS if s.role[c] == "slice"]
            if slices and k % 3:
                s.play(slices[k % len(slices)])
                if k % 2:
                    s.pause()
            yield s


def moves(s):
    for c in s.coords():
        for place in ("x", "y", "slices", "track", *("on:" + d for d in AT.others(s) if d != c)):
            yield c, place


def button(s, c):
    return s.op[c] if s.role[c] == "reduce" else s.role[c]


def view(s):
    return s.chosen, s.op, s.track, s.playing, s.value, s.trange, s.rng, s.selected


def expected(s, c, place):
    """What the issue says: {coordinate: role}, and the slice on the track; None when nothing changes."""
    now = {k: button(s, k) for k in s.coords()}
    if place == "slices":
        other = None
    elif place == "track":
        other = s.base
    elif place in AXES:
        other = next((k for k in now if now[k] == place), None)
    else:
        other = place[3:]
    if other == c:
        return None
    after, track = dict(now), s.track
    if other is not None:
        after[c], after[other] = now[other], now[c]
        track = {c: other, other: c}.get(track, track)
    else:
        after[c] = place if place in AXES else "slice"
        track = None                           # an empty place: whichever slice was played last
    return None if after == now and track in (None, s.track) else (after, track)


def test_a_drop_is_what_the_grid_does_and_what_the_issue_says():
    seen = dict.fromkeys(("swapped", "moved", "refused", "same", "track"), 0)
    for s in states():
        for c, place in moves(s):
            want = expected(s, c, place)
            live, clicked = session(s.copy()), session(s.copy())
            before = repr(view(live.s))
            live.lift("chip:" + c, 100, 100)
            live.carry(200, 100, place)
            assert repr(view(live.s)) == before and live.st["pending"] == "a frame", "nothing changes before the drop"
            text = live.st["carry"]["text"]
            live.let_go()
            for k in drops.clicks(s, c, place):
                clicked.click(k)
            if want is None:
                seen["same"] += 1
                assert repr(view(live.s)) == before and live.st["pending"] == "a frame"
                continue
            roles, track = want
            bad = [k for k in roles if roles[k] != button(s, k) and not s.allowed(k, roles[k])[0]]
            if repr(view(live.s)) == before:   # only a role the grid refuses stops a drop, and it says why
                assert bad and live.st["msg"] == text == s.allowed(bad[0], roles[bad[0]])[1]
                assert live.st["pending"] == "a frame"
                seen["refused"] += 1
                continue
            assert repr(view(live.s)) == repr(view(clicked.s)) and live.s.played == clicked.s.played
            assert live.st["pending"] is None and text.startswith("Release ")
            got = {k: button(live.s, k) for k in live.s.coords()}
            if bad:                            # the grid's own swap gives a slice where a reduction cannot go
                roles = {**roles, **dict.fromkeys(bad, "slice")}
            assert got == roles, (button(s, c), c, place)
            if track is not None and not bad:
                assert live.s.track == track
            assert live.s.playing in (None, s.playing)
            if live.s.track == s.track:
                assert live.s.playing == s.playing, "playback goes on when the track stays"
            seen["track" if got == {k: button(s, k) for k in got} else "moved" if place == "slices" else "swapped"] += 1
    assert all(seen.values()), seen


def test_the_example_of_the_issue():
    s = State(RUNS[1])
    for c, role in dict(vertical="y", longitude="x", latitude="mean", time="slice").items():
        s.set_role(c, role)
    s.set_role("vertical", "y")
    c = session(s)
    c.lift("chip:longitude", 0, 0)
    c.carry(50, 50, "track")
    assert c.st["carry"]["text"] == "Release for σ × time, sliced in longitude, latitude mean"
    c.let_go()
    assert [s.role[k] for k in NATIVE] == ["x", "y", "reduce", "slice"] and s.track == "longitude"


def test_a_short_press_only_selects():
    s = State(RUNS[1])
    c = session(s)
    before = [repr(v) for v in view(s)[:-1]]
    c.lift("chip:vertical", 100, 100)
    c.carry(102, 103, "x")                     # 3.6 px
    assert c.carried() is None
    c.let_go()
    assert s.selected == "vertical" and [repr(v) for v in view(s)[:-1]] == before
    c.lift("chip:vertical", 100, 100)
    c.carry(104, 100, "x")
    assert c.carried() is not None
    c.carry(100, 100, None)                    # back where it started: a drag all the same, dropped nowhere
    c.let_go()
    assert s.selected == "vertical" and [repr(v) for v in view(s)[:-1]] == before and c.st["carry"] is None


def test_a_key_ends_a_drag():
    c = session(State(RUNS[1]))
    for key in ("ESCAPE", "I"):
        c.lift("c:time", 0, 0)
        c.carry(50, 0, "x")
        c.key(key)                             # Escape does no more than that: no job is asked of the window
        c.let_go()
        assert c.s.role["time"] == "slice" and c.st["interp"] == (key == "I")


def test_a_coordinate_at_rest_can_be_dropped_too():
    c = session(State(RUNS[1]))
    c.lift("c:degree", 0, 0)
    c.carry(50, 0, "x")
    assert c.st["carry"]["text"].startswith("Release for") and not c.s.spectral
    c.let_go()
    assert c.s.spectral and dim.part(c.s, "degree") == "x" and dim.part(c.s, "time") == "slice" and "comes with it" in c.st["msg"]
    c.lift("c:mode", 0, 0)
    c.carry(50, 0, "y")
    c.let_go()
    assert dim.part(c.s, "mode") == "y" and dim.part(c.s, "vertical") == dim.OVER and c.s.spectral


def test_an_absent_vertical_cannot_be_dragged():
    c = session(State(RUNS[0]))
    c.lift("c:vertical", 0, 0)
    c.carry(50, 0, "x")
    assert c.carried() is None


def test_the_pointer_finds_each_place():
    for s in itertools.islice(states(), 0, None, 5):
        boxes = AT.arrange(s).places()
        chips = AT.chips(s)
        for a, b in itertools.combinations(boxes.values(), 2):
            assert not a.meets(b)
        for c in s.coords():
            for k, b in boxes.items():
                assert 0 <= b.x and b.right <= AT.w and 0 <= b.y and b.bottom <= AT.h
                assert AT.place(s, c, b.x + 1, b.y + 1) == k
            for d in AT.others(s):
                assert AT.place(s, c, chips[d].cx, chips[d].cy) == ("on:" + d if d != c else "slices")
            assert AT.place(s, c, AT.plot.cx, AT.plot.cy) is None
