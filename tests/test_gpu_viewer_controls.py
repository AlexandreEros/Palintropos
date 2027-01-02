"""What the GPU viewer's buttons, keys and sliders do, without a window, a GPU or CuPy."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tropoi.representation.visual.gpu_viewer.archive import describe
from tropoi.representation.visual.gpu_viewer.controls import KEYS, LIMIT_MODES, Controls, session
from tropoi.representation.visual.gpu_viewer.state import State

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def ben2():
    return describe(EXAMPLES / "THAI-Ben2-3d.trop")


@pytest.fixture
def c(ben2):
    """Controls of a session on Ben 2; ``c.asked`` lists the jobs asked of the window."""
    asked = []
    jobs = SimpleNamespace(open_archive=lambda i: asked.append(("open", i)), rearrange=lambda: None,
                           set_layout=lambda name: asked.append(("layout", name)), save=lambda whole: asked.append(("save", whole)) or "saved a.png",
                           ready=lambda: True, log_ps=lambda: (np.full(25, 11.46), np.full(25, 11.53)),
                           rank=lambda: asked.append("rank"), toggle_help=lambda: asked.append("help"), quit=lambda: asked.append("quit"))
    st = dict(session(), state=State(ben2), archive=0, interp=False, smooth=False, lines=False, style="map", layout="strided",
              disp={}, edit=None, drag=None, knob=None, carry=None, msg="", pending="a frame", sweep_due=0.0,
              speed=dict(time=12.0, vertical=20.0, latitude=20.0, longitude=20.0))
    controls = Controls(st, jobs)
    controls.asked = asked
    return controls


def everything(c):
    """All a key can change, to compare before and after."""
    s = c.s
    return repr((s.selection(), s.quantity, s.selected, s.playing, s.snap, s.sigma_scale, s.mass, s.band, s.rng,
                 s.trange, s.domain, s.spec_value, s.spec_log, c.disp(), c.asked,
                 {k: v for k, v in c.st.items() if k not in ("state", "disp")}))


def test_the_controls_need_no_cupy():
    code = ("import sys; sys.modules['cupy'] = None; sys.modules['pyglet'] = None\n"
            "from tropoi.representation.visual.gpu_viewer import controls, contours, display\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("name", sorted(set(KEYS)))
def test_every_key_does_something(c, name):
    if name == "B":
        c.s.set_band("degree", 1, 0.5)
    if name == "R":
        c.s.set_range("time", 1, 0.5)
    if name in ("E", "G"):                     # keys of the spectrum
        c.s.set_domain("spectral")
        c.s.set_quantity("temperature")
    before = everything(c)
    c.key(name)
    assert everything(c) != before and c.st["pending"] is None


def test_an_unknown_key_does_nothing(c):
    before = everything(c)
    c.key("F5")
    assert everything(c) == before.replace("'a frame'", "None")


def test_shift_goes_back_and_takes_longer_steps(c):
    first = c.s.quantity
    c.key("Q")
    assert c.s.quantity != first
    c.key("Q", shift=True)
    assert c.s.quantity == first
    c.s.value["time"] = 0.0
    c.key("RIGHT", shift=True)
    assert c.s.value["time"] == 10.0
    c.key("LEFT")
    assert c.s.value["time"] == 9.0


def test_buttons_and_keys_agree(c):
    for button, key in (("lines", "O"), ("smooth", "M"), ("mass", "P"), ("domain:spectral", "D"), ("sigma", "V"),
                        ("snap", "N"), ("blend", "I")):
        before = everything(c)
        c.click(button)
        assert everything(c) != before
        c.key(key)                             # both switch the same thing: back again
        c.s.set_quantity("temperature")
        c.st["msg"] = ""


def test_a_button_says_why_a_quantity_is_not_there(c):
    c.click("q:layer_depth")
    assert "hickness" in c.st["msg"] and c.s.quantity != "layer_depth"


@pytest.mark.parametrize("typed, field, want", [
    ("180", "lo", dict(mode="manual", manual=(180.0, 300.0))),
    ("−5e1", "lo", dict(mode="manual", manual=(-50.0, 300.0))),
    ("12,5", "step", dict(mode="sweep", manual=None, step=12.5)),
    ("400", "lo", dict(mode="manual", manual=(400.0, 500.0))),          # past the maximum: keeps the span
    ("", "lo", dict(mode="sweep", manual=None)),
])
def test_typing_a_limit(c, typed, field, want):
    c.st["last_lims"] = (200.0, 300.0, 0.0)
    c.click("field:" + field)
    c.type(typed)
    c.end_edit("RETURN")
    assert {k: c.disp()[k] for k in want} == want and c.st["edit"] is None


@pytest.mark.parametrize("typed, field, why", [("1e", "lo", "not a number"), ("-2", "step", "positive")])
def test_a_bad_limit_is_refused(c, typed, field, why):
    c.click("field:" + field)
    c.type(typed)
    c.click(None)                              # clicking elsewhere applies the field
    assert why in c.st["msg"] and (c.disp()["mode"], c.disp()["manual"], c.disp()["step"]) == ("sweep", None, None)


def test_escape_leaves_a_field_and_tab_goes_to_the_next(c):
    c.st["last_lims"] = (200.0, 300.0, 0.0)
    c.click("field:lo")
    c.type("250")
    c.end_edit("TAB")
    assert c.disp()["manual"] == (250.0, 300.0) and c.st["edit"][0] == "hi"
    c.type("9")
    c.end_edit("ESCAPE")
    assert c.disp()["manual"] == (250.0, 300.0) and c.st["edit"] is None


def test_the_limits_go_round_and_manual_starts_from_the_screen(c):
    c.st["last_lims"] = (200.0, 300.0, 0.0)
    seen = []
    for _ in LIMIT_MODES:
        c.key("K")
        seen.append(c.disp()["mode"])
    assert seen == ["frame", "manual", "sweep"] and c.disp()["manual"] == (200.0, 300.0)


def test_a_slider_moves_its_slice_and_selects_it(c):
    c.grab("slider:vertical", 1.0)
    assert c.s.selected == "vertical" and c.s.value["vertical"] == pytest.approx(c.s.info.full_levels[-1])
    c.drag(0.0)
    assert c.s.value["vertical"] == pytest.approx(c.s.info.full_levels[0])
    c.release()
    c.drag(1.0)                                # nothing is held any more
    assert c.s.value["vertical"] == pytest.approx(c.s.info.full_levels[0])


def test_the_nearer_end_of_a_range_follows_the_pointer(c):
    c.s.set_role("latitude", "mean")
    c.grab("slider:latitude", 0.75)
    c.release()
    assert c.s.rng["latitude"][0] == -90.0 and 40 < c.s.rng["latitude"][1] < 50
    c.grab("band:degree", 0.1)
    c.release()
    assert c.s.band["degree"][0] == 2 and c.s.band["degree"][1] == c.s.info.l_max


def test_limits_are_typed_in_the_unit_shown(c):
    c.s.set_quantity("zeta")
    c.st["last_lims"] = (-4.5e-5, 4.5e-5, 0.0)
    assert c.exponent(c.st["last_lims"], 1e6) == -5
    c.click("field:hi")
    c.type("3")
    c.end_edit("RETURN")
    assert c.disp()["manual"] == (-4.5e-5, 3e-5)
    c.click("field:hi")
    assert c.st["edit"] == ("hi", "3")         # and shown in it again
    c.end_edit("ESCAPE")
    c.click("field:step")
    c.type("0.5")
    c.end_edit("RETURN")
    assert c.disp()["step"] == 5e-6


def test_a_spectrum_has_its_own_limits(c):
    c.s.set_quantity("temperature")
    c.st["last_lims"] = (200.0, 300.0, 0.0)
    c.click("limits:manual")
    c.key("D")
    assert c.s.spectral and c.disp()["mode"] == "sweep"
    assert c.exponent((-12.0, 3.0), 1e6) == 0, "log values are exponents themselves"
    c.key("D")
    assert c.disp()["manual"] == (200.0, 300.0)


def test_the_track_has_its_own_buttons_and_slider(c):
    c.s.value["time"] = 3.0
    c.s.selected = "vertical"
    c.click("step_on")
    assert c.s.value["time"] == 4.0 and c.s.selected == "vertical"
    c.click("step_back")
    assert c.s.value["time"] == 3.0
    c.click("play")
    assert c.s.playing == "time"
    c.click("play:vertical")
    assert c.s.playing == c.s.track == "vertical"
    c.grab("track", 0.0)                       # the timeline stays time's
    assert c.held("time") and not c.held("vertical") and c.s.value["time"] == 0
    c.release()
    c.grab("slider:vertical", 0.0)
    assert c.held("vertical") and c.s.value["vertical"] == pytest.approx(c.s.info.full_levels[0])
    c.release()
    assert not c.held("vertical")
    c.s.set_role("time", "x")
    c.click("play")
    assert c.s.playing is None and c.s.base == "vertical", "without time the slice played last has the lowest row"


def test_a_range_goes_back_to_the_whole(c):
    c.s.set_role("longitude", "mean")
    c.s.rng["longitude"] = [-90.0, 90.0]
    c.click("other_side")
    assert c.s.rng["longitude"] == [90.0, -90.0]
    c.click("whole:longitude")
    assert not c.s.limited("longitude")


def test_lines_say_why_they_are_not_drawn(c):
    c.s.set_quantity("zeta")
    c.s.set_role("longitude", "mean")
    c.click("lines")
    assert "maps" in c.st["msg"]


def test_a_surface_is_not_learned_behind_a_frame_that_does_not_finish(c):
    """Learning reads the GPU: the window would stand still with the frame."""
    before = c.s.info.vertical
    c.jobs.ready, c.jobs.log_ps = (lambda: False), None
    c.click("vertical:pressure")
    assert c.s.info.vertical == before and "has not finished" in c.st["msg"]


# -- menus, units, earlier lines and the globe ---------------------------------------------

def test_a_menu_opens_closes_and_gives_way_to_escape(c):
    c.click("menu:limits")
    assert c.st["menu"] == "limits"
    c.key("ESCAPE")
    assert c.st["menu"] is None and "quit" not in c.asked
    c.click("c:degree")
    assert c.st["menu"] == "at:degree" and c.s.selected == "time", "a coordinate at rest is not moved by the keys"
    c.click("c:latitude")
    assert c.st["menu"] == "at:latitude" and c.s.selected == "latitude"
    c.click("c:latitude")
    assert c.st["menu"] is None


def test_a_quantity_is_found_by_typing(c):
    c.click("menu:quantity")
    c.type("eastw")
    assert c.st["find"] == "eastw"
    c.end_edit("RETURN")
    assert c.s.quantity == "u" and c.st["menu"] is None and c.st["edit"] is None
    c.click("menu:quantity")
    c.type("ζ")
    c.end_edit("RETURN")
    assert c.s.quantity == "zeta"
    c.click("menu:quantity")
    c.type("qqq")
    c.backspace()
    assert c.st["find"] == "qq"
    c.end_edit("RETURN")
    assert c.s.quantity == "zeta" and "qq" in c.st["msg"]
    c.click("menu:quantity")
    c.type("temp")
    c.end_edit("ESCAPE")
    assert c.s.quantity == "zeta" and c.st["menu"] is None


def test_the_unit_of_time_changes_words_and_nothing_else(c):
    before = c.s.selection()
    c.click("clock:h")
    assert c.s.clock.unit.id == "h" and c.s.selection() == before


def test_the_earlier_lines_are_chosen(c):
    for button in ("earlier:mean", "every:h"):
        c.click(button)
    for field, text in (("count", "12"), ("every", "6")):
        c.click("field:" + field)
        c.type(text)
        c.end_edit("RETURN")
    spec = c.st["earlier"]
    assert (spec.on, spec.count, spec.every, spec.unit, spec.mean) == (True, 12, 6.0, "h", True)
    assert spec.spacing(c.s.clock, c.s.dt) == 6 * 3600
    c.click("earlier:on")
    c.click("earlier:state")
    assert not c.st["earlier"].on and not c.st["earlier"].mean
    for field, text, why in (("count", "2.5", "whole"), ("count", "400", "up to"), ("every", "-1", "positive")):
        c.click("field:" + field)
        c.type(text)
        c.end_edit("RETURN")
        assert why in c.st["msg"] and (c.st["earlier"].count, c.st["earlier"].every) == (12, 6.0)


def test_a_click_on_the_globe_moves_slices(c):
    c.place(10.0, 20.0)
    assert "none" in c.st["msg"] and c.s.value["latitude"] == 0.0
    c.s.set_role("vertical", "y")
    c.s.set_role("latitude", "slice")
    c.place(10.0, 20.0)
    assert c.s.value["latitude"] == 10.0
    c.turn(500.0, 100.0)
    lat, lon = c.st["view"]
    assert lat == 90.0 and -180 <= lon < 180
    c.click("turn_back")
    assert c.st["view"] == session()["view"]


def test_an_exchange_says_where_a_first_slice_starts(c):
    c.click("swap:time")
    assert "a period of" in c.st["msg"] and c.s.periodic
    c.click("swap:time")
    c.click("swap:time")
    assert "a period of" not in c.st["msg"], "said once"


def test_s_saves_the_plot_and_shift_s_the_window(c):
    c.key("S")
    assert c.st["msg"] == "saved a.png"
    c.key("S", shift=True)
    assert [a for a in c.asked if a[0] == "save"] == [("save", False), ("save", True)]
    c.jobs.save = lambda whole: None           # it waits for its turn on the GPU
    c.click("save")
    assert "when the GPU has finished" in c.st["msg"]
