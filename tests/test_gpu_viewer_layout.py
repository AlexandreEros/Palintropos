"""Where the GPU viewer's controls are and what its texts say, without a window, a GPU or CuPy."""
from __future__ import annotations

import itertools
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tropoi.representation.visual.gpu_viewer import contours, display, figures, icons, theme, wording
from tropoi.representation.visual.gpu_viewer.archive import describe, gauss_nodes
from tropoi.representation.visual.gpu_viewer.catalog import COORDS, NATIVE, QUANTITIES, TWINS
from tropoi.representation.visual.gpu_viewer.controls import KEYS, SWITCHES
from tropoi.representation.visual.gpu_viewer.layout import SMALLEST, Layout
from tropoi.representation.visual.gpu_viewer.state import ROLE_BUTTONS, State

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
RUNS = {name: describe(EXAMPLES / f"{name}.trop") for name in ("W5", "THAI-Ben2-3d")}

#: the buttons of the window before the layout of #159 (window.py at 054e188), and what does their job now
BEFORE = {"arch_prev": "arch_prev", "arch_next": "arch_next", "lines": "lines", "smooth": "smooth", "mass": "mass",
          "sigma:linear": "sigma", "sigma:log": "sigma", "style:map": "style:map", "style:contours": "style:contours",
          "domain": "domain:spectral", "limits:sweep": "limits:sweep", "limits:frame": "limits:frame",
          "limits:manual": "limits:manual", "field:lo": "field:lo", "field:hi": "field:hi", "field:step": "field:step",
          **{f"c:{c}": f"c:{c}" for c in COORDS}, **{f"r:{c}:{b}": f"r:{c}:{b}" for c in COORDS for b in ROLE_BUTTONS},
          **{f"q:{q.id}": f"q:{q.id}" for q in QUANTITIES.values() if q.listed and q.id != "free_surface_geopotential" and q.id not in TWINS.values()}}
#: the keys its on_key_press handled, with Z for the vertical coordinate, F for frequency and T for its trend, and the label of each on its tag
KEYS_BEFORE = dict(T="T", SPACE="Space", LEFT="←", RIGHT="→", UP="↑↓", DOWN="↑↓", PLUS="+", EQUAL="+", NUM_ADD="+", MINUS="−",
                   NUM_SUBTRACT="−", ESCAPE="Esc", **{k: k for k in "QAINKWRVCOMBPDEGLSHZF"})


def states():
    """Every combination of roles the two runs allow, in both domains."""
    for info in RUNS.values():
        for domain, roles in itertools.product(("grid", "spectral"), itertools.product(("x", "y", "slice", "reduce"),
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


@pytest.mark.parametrize("size", [SMALLEST, (1920, 1080), (1400, 1200)])
def test_controls_are_inside_the_window_and_apart(size):
    at = Layout(*size)
    for s in states():
        boxes = {**at.controls(s), "plot": at.plot, **{f"slider {k}": b for k, b in at.sliders(s).items()}}
        for k, b in boxes.items():
            assert 0 <= b.x and b.right <= at.w and 0 <= b.y and b.bottom <= at.h, (k, b)
        for (j, a), (k, b) in itertools.combinations(boxes.items(), 2):
            assert not a.meets(b, -0.5), (j, k, a, b)


def test_a_map_is_exactly_two_to_one():
    for size in (SMALLEST, (1920, 1080), (1400, 1200)):
        plot = Layout(*size).plot
        assert plot.w == 2 * plot.h
    assert Layout(*SMALLEST).plot[2:] == (948, 474)
    with pytest.raises(ValueError):
        Layout(1300, 760)


def test_every_control_of_the_old_window_is_still_there():
    at = Layout(*SMALLEST)
    for info in RUNS.values():
        s = State(info)
        there = set(at.controls(s))
        assert set(BEFORE.values()) <= there
        s.set_domain("spectral")
        assert {"value:power", "value:amplitude", "log", "domain:grid"} <= set(at.controls(s))


def test_every_slice_can_be_played():
    at = Layout(*SMALLEST)
    for s in states():
        for c in COORDS:
            if s.role[c] == "slice":
                assert ("play" if c == s.track else "play:" + c) in at.controls(s)


def test_every_key_of_the_old_window_is_shown_by_h():
    assert set(KEYS_BEFORE) == set(KEYS)
    at = Layout(*SMALLEST)
    for s in states():
        tags, text = at.tags(s)
        shown = {key for key, _ in tags} | set(re.findall(r"(?:^|· )(\w+) ", text))
        assert shown >= set(KEYS_BEFORE.values()), (s.role, s.domain)
        for (j, a), (k, b) in itertools.combinations(tags, 2):
            assert not a.meets(b), (j, k)
        assert all(0 <= b.x and b.right <= at.w and 0 <= b.y and b.bottom <= at.h for _, b in tags)


def test_the_pointer_finds_what_it_points_at():
    at = Layout(*SMALLEST)
    for s in itertools.islice(states(), 0, None, 7):
        for k, b in at.controls(s).items():
            assert at.at(s, b.cx, b.cy) == ("button", k)
        for k, b in at.sliders(s).items():
            assert at.at(s, b.x + 0.3 * b.w, b.cy) == ("slider", k)
    assert at.at(s, *at.plot[:2]) == (None, None)


def test_the_drawing_needs_no_window():
    code = ("import sys; sys.modules['cupy'] = None; sys.modules['pyglet'] = None\n"
            "from tropoi.representation.visual.gpu_viewer import drops, icons, layout, theme, wording\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert set(SWITCHES.values()) <= set(KEYS.values())


# -- the icons of the coordinates --------------------------------------------------------

def test_the_icons_differ_as_shapes():
    """In grey, with any brightness: the best match of one icon by another still misses a fifth of its ink."""
    masks = {c: icons.mask(c).astype(float) for c in COORDS}
    for c, m in masks.items():
        assert m.shape == (icons.SIZE, icons.SIZE) and m.max() == 255
        assert not m[[0, -1], 0].any() and not m[[0, -1], -1].any()
    for a, b in itertools.permutations(COORDS, 2):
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
        chips = at.chips(s)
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
                assert wording.value_text(s, c)[0].lower() in text.lower()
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
    assert wording.row_text(State(RUNS["W5"]), "vertical") == "This run has no vertical coordinate"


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
