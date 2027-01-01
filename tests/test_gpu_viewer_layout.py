"""Where the GPU viewer's controls are and what its texts say, without a window, a GPU or CuPy."""
from __future__ import annotations

import itertools
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tropoi.representation.visual.gpu_viewer import contours, display, figures, icons, menus, theme, wording
from tropoi.representation.visual.gpu_viewer import dimensions as dim
from tropoi.representation.visual.gpu_viewer.archive import describe, gauss_nodes
from tropoi.representation.visual.gpu_viewer.catalog import COORDS, NATIVE, QUANTITIES, TWINS
from tropoi.representation.visual.gpu_viewer.controls import KEYS, SWITCHES, Controls, session
from tropoi.representation.visual.gpu_viewer.layout import SMALLEST, Layout
from tropoi.representation.visual.gpu_viewer.state import ROLE_BUTTONS, State

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
RUNS = {name: describe(EXAMPLES / f"{name}.trop") for name in ("W5", "THAI-Ben2-3d")}

#: the buttons of the window before the layout of #159 (window.py at 054e188), and the one that does their job now with the
#: menu it is in, if any
BEFORE = {"arch_prev": (None, "arch_prev"), "arch_next": (None, "arch_next"), "lines": (None, "lines"),
          "smooth": ("at:vertical", "smooth"), "mass": ("at:vertical", "mass"),
          "sigma:linear": ("at:vertical", "sigma"), "sigma:log": ("at:vertical", "sigma"), "style:map": (None, "style:map"),
          "style:contours": (None, "style:contours"), "domain": (None, "swap:latitude"), "frequency": (None, "swap:time"),
          "limits:sweep": ("limits", "limits:sweep"), "limits:frame": ("limits", "limits:frame"),
          "limits:manual": ("limits", "limits:manual"), "field:lo": (None, "field:lo"), "field:hi": (None, "field:hi"),
          "field:step": ("limits", "field:step"), "whole_band": ("at:degree", "whole_band"), "blend": (None, "blend"),
          **{f"vertical:{v}": ("at:vertical", f"vertical:{v}") for v in ("σ", "pressure", "height", "depth")},
          **{f"c:{c}": (None, f"c:{c}") for c in COORDS}, **{f"r:{c}:{b}": (f"at:{c}", f"e:{c}:{b}") for c in COORDS for b in ROLE_BUTTONS},
          **{f"q:{q.id}": ("quantity", f"q:{q.id}") for q in QUANTITIES.values() if q.listed and q.id != "free_surface_geopotential" and q.id not in TWINS.values()}}
#: the keys its on_key_press handled, with Z for the vertical coordinate, X for the zonal anomaly, J for other lines, F for frequency, T for its trend, Y for fewer frequencies and U for the panel, and the label of each on its tag
KEYS_BEFORE = dict(T="T", SPACE="Space", LEFT="←", RIGHT="→", UP="↑↓", DOWN="↑↓", PLUS="+", EQUAL="+", NUM_ADD="+", MINUS="−",
                   NUM_SUBTRACT="−", ESCAPE="Esc", **{k: k for k in "QAINKWRVCOMBPDEGLSHZFUXJY"})


def states():
    """Every combination of roles the two runs allow, in every domain."""
    for info in RUNS.values():
        for domain, roles in itertools.product(("grid", "spectral", "parallels"), itertools.product(("x", "y", "slice", "reduce"),
                                                                                                    repeat=4)):
            if roles.count("x") > 1 or roles.count("y") > 1:
                continue
            s = State(info)
            s.set_domain(domain)
            s.chosen.update(zip(NATIVE, roles))
            yield s
            for frequency in ("x", "y", "slice", "reduce") if domain == "grid" or roles[1] == "slice" else ():
                if frequency in roles and frequency in "xy" or s.no_periods():
                    continue
                other = s.copy()
                other.chosen["frequency"] = frequency
                yield other


def session_of(s, **more):
    st = dict(session(), state=s, disp={}, edit=None, smooth=False, interp=False, lines=False, style="map", msg="", carry=None,
              drag=None, pending=None, archive=0, **more)
    return Controls(st, SimpleNamespace(ready=lambda: True, rearrange=lambda: None))


def every_menu(at, s):
    """The menus that can be opened in the state ``s``."""
    names = [k.partition(":")[2] for k in at.controls(s) if k.startswith("menu:")]
    for name in (*names, *("at:" + c for c in dim.EIGHT)):
        found = menus.sheet(at, opened(s, name))
        if found is not None:
            yield found


def opened(s, name):
    c = session_of(s)
    c.st["menu"] = name
    return c


def overlaps(boxes, gap=-0.5):
    """The pairs of ``boxes`` that lie on each other, as Box.meets says it."""
    names, b = list(boxes), np.array([tuple(v) for v in boxes.values()], float).reshape(-1, 4)
    x, y, right, bottom = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    on = (x[:, None] < right + gap) & (y[:, None] < bottom + gap)
    return [(names[i], names[j]) for i, j in zip(*np.nonzero(np.triu(on & on.T, 1)))]


@pytest.mark.parametrize("open", [True, False])
@pytest.mark.parametrize("size", [SMALLEST, (1920, 1080), (1400, 1200)])
def test_controls_are_inside_the_window_and_apart(size, open):
    at = Layout(*size)
    for s in itertools.islice(states(), 0, None, 1 if size == SMALLEST else 5):
        boxes_of(at, s, open)
        s.kept, s.ranking = 2, SimpleNamespace(most=4011)          # and with the row for fewer frequencies
        assert {"slider kept", "whole:kept"} <= set(boxes_of(at, s, open))


def boxes_of(at, s, open):
    """Every control of the state ``s``, each found to lie inside the window and apart from the others."""
    at.arrange(s, open)
    boxes = {**at.controls(s), "plot": at.plot, "colours": at.bar, **{f"slider {k}": b for k, b in at.sliders(s).items()}}
    if open:
        boxes.update(globe=at.globe)
        assert at.panel.holds(at.globe.x, at.globe.y) and at.panel.holds(at.orbit.right, at.orbit.bottom)
        assert not at.globe.meets(at.orbit) and not at.sky.meets(at.orbit, -1)
    for k, b in boxes.items():
        assert b.w > 0 and b.h > 0 and 0 <= b.x and b.right <= at.w and 0 <= b.y and b.bottom <= at.h, (k, b)
    assert not overlaps(boxes)
    return boxes


def test_a_menu_is_inside_the_window_and_its_parts_apart():
    at = Layout(*SMALLEST)
    seen = set()
    energy = State(RUNS["THAI-Ben2-3d"], "kinetic_energy")
    energy.set_domain("spectral")
    for s in (energy, *itertools.islice(states(), 0, None, 3)):
        for open in (True, False):
            at.arrange(s, open)
            for sheet in every_menu(at, s):
                seen.add(sheet.name)
                box, parts = sheet.box, {**sheet.buttons, **sheet.sliders}
                assert 0 <= box.x and box.right <= at.w and 0 <= box.y and box.bottom <= at.h, (sheet.name, box)
                for k, b in parts.items():
                    assert box.holds(b.x, b.y) and box.holds(b.right, b.bottom), (sheet.name, k, b, box)
                    kind = "slider" if k in sheet.sliders else "button"
                    assert at.at(s, b.x + 0.3 * b.w, b.cy, sheet) == (kind, k), "the menu lies over what is under it"
                assert not overlaps(parts), sheet.name
                assert set(sheet.looks) == set(sheet.buttons) and set(sheet.knobs) == set(sheet.sliders)
    assert seen == {"quantity", "limits", "lines", "run", "clock", "shows", "earlier", *("at:" + c for c in dim.EIGHT)}


def test_a_map_is_exactly_two_to_one_and_other_plots_fill_the_room():
    s, section = State(RUNS["W5"]), State(RUNS["THAI-Ben2-3d"])
    section.set_role("vertical", "y")
    for size in (SMALLEST, (1920, 1080), (1400, 1200)):
        for open in (True, False):
            plot = Layout(*size).arrange(s, open).plot
            assert plot.w == 2 * plot.h
            other = Layout(*size).arrange(section, open).plot
            assert other.w * other.h >= plot.w * plot.h and other.w == int(other.w) and other.h == int(other.h)
    assert Layout(*SMALLEST).arrange(s).plot[2:] == (812, 406)
    assert Layout(*SMALLEST).arrange(s, False).plot[2:] == (880, 440)
    with pytest.raises(ValueError):
        Layout(1300, 760)


def test_every_control_of_the_old_window_is_still_there():
    at = Layout(*SMALLEST)
    for info in RUNS.values():
        s = State(info)
        at.arrange(s)
        for old, (menu, now) in BEFORE.items():
            if info.nlev == 0 and "vertical" in (menu or "") + old or old in ("r:frequency:min",):
                continue
            there = at.controls(s) if menu is None else menus.sheet(at, opened(s, menu)).buttons
            assert now.replace(":mean", ":sum" if "frequency" in now else ":mean") in there, old
        s.set_domain("spectral")
        at.arrange(s)
        assert {"value:power", "value:amplitude", "log"} <= set(menus.sheet(at, opened(s, "shows")).buttons)
        assert {"band:degree"} <= set(menus.sheet(at, opened(s, "at:degree")).sliders) | set(at.sliders(s))
        s.set_domain("grid")
        s.set_frequency(True)
        at.arrange(s)
        assert {"value:coherence", "value:signal"} <= set(menus.sheet(at, opened(s, "shows")).buttons)
        assert {"detrend", "whole:window"} <= set(menus.sheet(at, opened(s, "at:frequency")).buttons)
        s.set_role("frequency", "x")
        s.set_role("time", "y")
        at.arrange(s)
        for c in ("time", "frequency"):
            sheet = menus.sheet(at, opened(s, "at:" + c))
            assert "slider:" + c in sheet.sliders and "whole:" + c in sheet.buttons, "the range of an axis"


def test_every_slice_can_be_played_and_every_range_set():
    at = Layout(*SMALLEST)
    for s in states():
        at.arrange(s)
        buttons, sliders = at.controls(s), at.sliders(s)
        assert s.base == ("time" if s.role["time"] in ("slice", "reduce") else s.track), "the timeline is the lowest row"
        for c in COORDS:
            if s.role[c] == "slice":
                assert ("play" if c == s.base else "play:" + c) in buttons
            if s.role[c] in ("slice", "reduce"):
                slider = "slider:" if s.role[c] == "slice" or s.coord(c) == c else "band:"
                assert ("track" if c == s.base else slider + (c if slider == "slider:" else s.coord(c))) in sliders


def test_every_key_of_the_old_window_is_shown_by_h():
    assert set(KEYS_BEFORE) == set(KEYS)
    at = Layout(*SMALLEST)
    for s in states():
        near, rest = at.arrange(s).tags(s)
        shown = {key for key, _ in (*near, *rest)}
        assert shown >= set(KEYS_BEFORE.values()), (s.role, s.domain)
        assert not {k for k, _ in near} & {k for k, _ in rest}
        assert not overlaps(dict(near), 0)
        assert all(0 <= b.x and b.right <= at.w and 0 <= b.y and b.bottom <= at.h for _, b in near)


def test_the_pointer_finds_what_it_points_at():
    at = Layout(*SMALLEST)
    for s in itertools.islice(states(), 0, None, 7):
        at.arrange(s)
        for k, b in at.controls(s).items():
            assert at.at(s, b.cx, b.cy) == ("button", k)
        for k, b in at.sliders(s).items():
            assert at.at(s, b.x + 0.3 * b.w, b.cy) == ("slider", k)
        assert at.at(s, at.globe.cx, at.globe.cy) == ("globe", None)
    assert at.at(s, *at.plot[:2]) == (None, None)


def test_the_drawing_needs_no_window():
    code = ("import sys; sys.modules['cupy'] = None; sys.modules['pyglet'] = None\n"
            "from tropoi.representation.visual.gpu_viewer import drops, globe, icons, layout, menus, theme, wording\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert set(SWITCHES.values()) <= set(KEYS.values())


# -- the icons of the coordinates --------------------------------------------------------

def test_the_icons_differ_as_shapes():
    """In grey, with any brightness: the best match of one icon by another still misses a fifth of its ink."""
    masks = {c: icons.mask(c).astype(float) for c in dim.EIGHT}
    for c, m in masks.items():
        assert m.shape == (icons.SIZE, icons.SIZE) and m.max() == 255
        assert not m[[0, -1], 0].any() and not m[[0, -1], -1].any()
    for a, b in itertools.permutations(dim.EIGHT, 2):
        m, other = masks[a], masks[b]
        fit = (m * other).sum() / (other * other).sum()
        assert np.abs(m - fit * other).sum() > 0.2 * m.sum(), (a, b)


def test_a_quarter_turn_would_confuse_two_icons():
    """Why the icon of a turned label stays upright: turned, latitude is nearer to longitude than to itself."""
    lat, lon = icons.mask("latitude").astype(float), icons.mask("longitude").astype(float)
    turned = np.rot90(lat)
    assert np.abs(turned - lon).sum() < np.abs(turned - lat).sum()


def test_each_coordinate_has_one_label_off_the_grid():
    at = Layout(*SMALLEST)
    for s in states():
        chips = at.arrange(s).chips(s)
        assert set(chips) == {c for c in COORDS if s.role[c] != "none"} <= set(theme.COORDINATE)
        assert all((b.h > b.w) == (s.role[c] == "y") for c, b in chips.items() if len(s.name(c)) > 1)


# -- numbers ---------------------------------------------------------------------------

@pytest.mark.parametrize("lo, hi, e", [(-4.5e-5, 4.5e-5, -5), (0, 1e-5, -5), (48942, 58613, 0), (200, 300, 0),
                                       (0, 0.02, 0), (0, 0.002, -3), (0, 3e6, 6), (0, 0, 0)])
def test_the_power_of_ten_of_a_quantity(lo, hi, e):
    assert figures.exponent(lo, hi) == e


def test_the_power_of_ten_holds_still_in_playback():
    held = None
    seen = set()
    for top in np.geomspace(2e-6, 5e-5, 40):               # frame limits that grow 25 times
        held = figures.exponent(-top, top, held)
        seen.add(held)
    assert len(seen) == 1
    assert figures.exponent(0, 200.0, -5) == 0             # another quantity's scale altogether


@pytest.mark.parametrize("v, e, text", [(48942.3, 0, "48\u2009942"), (-4.5e-5, -5, "−4.5"), (0, 0, "0"), (5123, 0, "5123"),
                                        (0.0123456, 0, "0.01235"), (-0.0000123, -5, "−1.23"), (1e-9, -5, "0.0001")])
def test_limits_are_written_without_e(v, e, text):
    assert figures.limit_text(v, e) == text


def test_ticks_and_units():
    assert [t for _, t in display.value_ticks(-4.5e-5, 4.5e-5, 400, e=-5)] == ["−4", "−2", "0", "2", "4"]
    assert [t for _, t in display.value_ticks(1.10170e5, 1.10330e5, 400, e=5)] == [f"{k / 1e4:.4f}" for k in range(11018, 11034, 2)], "no exponent in a narrow range"
    assert [t for _, t in display.value_ticks(0.09553, 0.09587, 400)] == ["0.0956", "0.0957", "0.0958"]
    assert [t for _, t in display.log_ticks(-6, 2, 300)] == ["10⁻⁶", "10⁻⁵", "10⁻⁴", "0.001", "0.01", "0.1", "1", "10",
                                                             "100"]
    assert [t for _, t in contours.bar_ticks((-40, 60, 7.5), 375)] == ["−30", "−15", "0", "15", "30", "45", "60"]
    assert figures.unit_text("s⁻¹", -5) == "10⁻⁵ s⁻¹" and figures.unit_text("1", 0) == ""
    assert figures.with_unit("2", "s⁻¹", -5) == "2 × 10⁻⁵ s⁻¹" and figures.with_unit("10", "m s⁻¹") == "10 m s⁻¹"
    assert figures.small(0.095) == "0.095" and figures.small(5.01e-4) == "5.01 × 10⁻⁴"


def test_a_label_leaves_the_field_around_its_text():
    shape = contours.sheet_shape(300, 180)
    sheet = np.full(shape, -1, np.int32)
    host = np.zeros((180, 300), np.uint32)                 # the frame, a line through every pixel
    mx, my = contours.LABEL_BOX
    sheet[0, 0, :3] = 60, 40, -2
    sheet[0, 0, 3:] = np.full(shape[2] - 3, 0xFF102030, np.uint32).view(np.int32)
    assert contours.stamp(host, sheet, 1e-5, -5) == 1
    b = contours.bitmap("-2")
    y, x = np.nonzero(host)
    assert (np.ptp(y) + 1, np.ptp(x) + 1) == b.shape, "a gap exactly as large as the text"
    assert set(np.unique(host[y, x]).tolist()) == {0xFF102030, 0xFFFFFFFF}, "white text on the dark field"
    assert (host == 0xFFFFFFFF).sum() == b.sum()


def test_a_label_wider_than_its_box_is_still_written():
    shape = contours.sheet_shape(300, 180)
    sheet = np.full(shape, -1, np.int32)
    sheet[0, 0, :3] = 60, 40, -1000001
    sheet[0, 1, :3] = 27, 40, -100000001                   # and one that would leave the frame is left out
    sheet[0, :2, 3:] = np.full(shape[2] - 3, 0xFF102030, np.uint32).view(np.int32)
    host = np.zeros((180, 300), np.uint32)
    b = contours.bitmap("-100.0001")
    assert b.shape[1] > 2 * contours.LABEL_BOX[0] + 1
    assert contours.stamp(host, sheet, 1e-4) == 1
    x = 60 - b.shape[1] // 2
    assert ((host[:, x:x + b.shape[1]] == 0xFFFFFFFF).sum(), (host == 0xFFFFFFFF).sum()) == (b.sum(), b.sum())


# -- texts -----------------------------------------------------------------------------

def test_the_description_says_what_every_coordinate_does():
    for s in states():
        text = wording.description(s, None)
        for c in COORDS:
            if c == "time" and s.periodic and s.role[c] == "reduce":
                assert wording.range_text(s, c) in text
            elif s.role[c] == "reduce":
                assert f"{s.name(c)} {wording.op_text(s, c)}" in text
            elif s.role[c] in ("x", "y"):
                assert s.name(c).lower() in text.lower()
            elif s.role[c] == "slice":
                assert wording.value_text(s, c)[0].replace(s.clock.unit.name, s.clock.unit.short).lower() in text.lower()
        assert not re.search(r"\de[-+]?\d", text), "no e-notation"


def test_texts_of_places_and_times():
    s = State(RUNS["THAI-Ben2-3d"])
    s.value["time"] = 2.0
    assert wording.value_text(s, "time")[1] == "saved state 2 of 24"
    s.value["time"] = 2.5
    assert wording.value_text(s, "time")[1] == "between states 2 and 3"
    assert wording.latitude_text(-12.5) == "12.5°S" and wording.longitude_text(-90) == "90°W"
    assert wording.longitude_text(180) == "180°" and wording.latitude_text(0) == "0°"
    s.set_role("longitude", "mean")
    assert wording.reduction_text(s, "longitude") == "whole circle"
    s.rng["longitude"] = [90.0, -90.0]
    assert wording.reduction_text(s, "longitude") == "90°E → 90°W, 33 of 64 nodes"
    assert dim.allowed(State(RUNS["W5"]), "vertical", "x") == (False, "this run has no vertical coordinate")


def test_a_gridded_slice_names_the_sample_it_reads():
    s = State(RUNS["THAI-Ben2-3d"])
    s.set_quantity("surface_temperature")
    s.set_role("latitude", "slice")
    s.set_role("longitude", "slice")
    lat, _, lon = gauss_nodes(s.info.nlat, s.info.nlon)
    for want in (30.0, -88.0, 0.4):
        s.value["latitude"] = want
        text, note = wording.value_text(s, "latitude")
        assert (text, note) == (wording.latitude_text(lat[np.argmin(np.abs(lat - want))], 2), "native node")
        assert text in wording.description(s, None)
    s.value["latitude"] = 30.0
    assert wording.value_text(s, "latitude")[0] == "30.46°N"
    s.value["longitude"] = 179.0
    assert wording.value_text(s, "longitude")[0] == "180°" and 180.0 in lon
    s.value["time"] = 2.4                                  # never blended: one saved state is read
    assert wording.value_text(s, "time")[1] == "saved state 2 of 24"
    s.set_quantity("lw_up")
    assert re.fullmatch(r"native interface \d+ of 41", wording.value_text(s, "vertical")[1])
