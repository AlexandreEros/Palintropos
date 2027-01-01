"""Vertical motion, streamfunctions in a plane, ranges of axes and the lines over sections: what needs no GPU."""
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tropoi.cli.main import main
from tropoi.representation.visual.gpu_viewer import display, launch, overlays
from tropoi.representation.visual.gpu_viewer.archive import describe
from tropoi.representation.visual.gpu_viewer.catalog import QUANTITIES, faces_shown, levels_shown
from tropoi.representation.visual.gpu_viewer.controls import Controls, session
from tropoi.representation.visual.gpu_viewer.opening import Opening
from tropoi.representation.visual.gpu_viewer.state import MOTION, State
from tropoi.representation.visual.gpu_viewer.wording import description, range_text, samples

BEN2 = Path(__file__).resolve().parents[1] / "examples" / "THAI-Ben2-3d.trop"
MEAN = dict(role="reduce", op="mean")


@pytest.fixture(scope="module")
def ben2():
    return describe(BEN2)


@pytest.fixture
def controls(ben2):
    class Jobs:
        def rearrange(self): pass
    return Controls(dict(session(), state=State(ben2), archive=0, interp=False, smooth=False, lines=False, style="map", layout="strided", disp={},
                         edit=None, drag=None, knob=None, carry=None, msg="", pending=None, sweep_due=0.0, speed={}), Jobs())


def axes(s):
    return {r: c for c, r in s.role.items() if r in ("x", "y")}


def test_the_mass_streamfunction_turns_a_map_into_a_section_and_gives_it_back(ben2):
    s = State(ben2)
    before = dict(s.chosen), dict(s.op)
    said = s.set_quantity("mass_streamfunction")
    assert axes(s) == dict(x="latitude", y="vertical") and s.selection()["longitude"] == MEAN
    assert "σ × latitude" in said, "roles never change in silence"
    s.set_quantity("temperature")
    assert (s.chosen, s.op) == before
    s.set_quantity("mass_streamfunction")
    s.set_role("time", "mean")
    s.set_quantity("u")
    assert axes(s) == dict(x="latitude", y="vertical"), "a role chosen meanwhile stays, and the others with it"


def test_a_streamfunction_keeps_its_plane(ben2):
    s = State(ben2)
    assert not s.set_quantity("flux_streamfunction"), "a map is a plane already"
    assert not s.allowed("latitude", "slice")[0] and not s.allowed("time", "x")[0] and not s.allowed("vertical", "max")[0]
    assert s.set_role("vertical", "y") == "" and axes(s) == dict(x="longitude", y="vertical") and s.role["latitude"] == "slice"
    assert s.set_role("latitude", "x") == "" and axes(s) == dict(x="latitude", y="vertical") and s.role["longitude"] == "slice"
    assert not overlays.plane_refusal(ben2, s.selection())
    s = State(ben2)
    s.set_role("time", "x")
    s.set_role("longitude", "mean")
    s.set_quantity("wind_streamfunction")
    assert not overlays.plane_refusal(ben2, s.selection()) and s.role["time"] == "slice"


def test_an_axis_can_show_part_of_its_range(ben2):
    s = State(ben2)
    s.rng["longitude"], s.rng["latitude"] = [170.0, -150.0], [-10.0, 50.0]
    sel = s.selection()
    assert (sel["longitude"]["first"], sel["longitude"]["last"]) == (170.0, -150.0)
    lay = display.build(ben2, sel, 400, 300)
    assert lay["x"]["range"] == (170.0, 210.0) and lay["y"]["range"] == (-10.0, 50.0)
    assert lay["x"]["positions"][0] == pytest.approx(170.05) and "170°W" in dict((t, x) for x, t in display.ticks(lay["x"], 400))
    i0, i1, w = lay["bx"]
    assert i0.min() == 0 and i1.max() == lay["x"]["positions"].size - 1 and not (i1 < i0).any(), "it does not go round"
    s.set_role("vertical", "y")
    s.rng["vertical"] = [0.5, 1.0]
    lay = display.build(ben2, s.selection(), 400, 300)
    assert lay["y"]["range"][0] == 1.0 and lay["y"]["range"][1] == 0.5
    full = ben2.full_levels
    assert lay["y"]["positions"].size == (full >= 0.5).sum() + 1, "the level above lies in it too"


@pytest.mark.parametrize("scale", ["linear", "log"])
def test_what_lies_at_interfaces_is_linear_in_sigma_between_them(ben2, scale):
    info = ben2.on(QUANTITIES["sigma_dot"])
    spec = display.axis_spec(info, dict(quantity="sigma_dot", vertical=dict(role="y")), "vertical", sigma_scale=scale)
    i0, i1, w = display.pixel_bracket(spec, 500)
    d0, d1 = spec["range"]
    d = d0 + (np.arange(500) + 0.5) / 500 * (d1 - d0)
    sigma = np.exp(d) if scale == "log" else d
    p = spec["positions"]
    assert np.allclose(p[i0] * (1 - w) + p[i1] * w, np.maximum(sigma, p[0]), atol=1e-6)
    assert p[-1] == 1.0 and (p[0] == 0.0 or scale == "log")


def test_samples_of_a_range_bracket_its_ends():
    faces, full = np.linspace(0, 1, 6), np.linspace(0.1, 0.9, 5)
    assert np.allclose(faces_shown(faces, dict(first=0.3, last=0.7)), [0.3, 0.4, 0.6, 0.7])
    assert levels_shown(full, dict(first=0.35, last=0.6)).tolist() == [1, 2, 3]
    assert levels_shown(full, {}).tolist() == [0, 1, 2, 3, 4]


def test_sides_are_closed_at_ends_and_open_at_cuts_until_chosen(controls):
    s = controls.s
    s.set_quantity("flux_streamfunction")
    s.set_role("vertical", "y")
    assert (s.side("vertical", 0), s.side("vertical", 1)) == ("closed", "closed") and "sides" not in s.selection()
    s.rng["vertical"] = [0.3, 1.0]
    assert (s.side("vertical", 0), s.side("vertical", 1)) == ("open", "closed")
    controls.click("side:vertical:0")
    assert s.selection()["sides"]["vertical"] == ("closed", None)
    s.sides["latitude"] = ["open", "open"]
    assert s.side("latitude", 0) == "closed", "a pole is a point"


def test_a_range_of_heights_cuts_the_picture_and_not_the_plane(controls):
    s = controls.s
    s.ps, s.heights = (9e4, 1.1e5, 1e5), (0.0, 5e4, tuple(np.linspace(5e4, 10.0, s.archive.nlev)))
    s.set_quantity("flux_streamfunction")
    s.set_role("vertical", "y")
    s.set_vertical("height")
    s.rng["vertical"] = [1e3, 9e3]
    assert (s.side("vertical", 0), s.side("vertical", 1)) == ("closed", "closed")
    controls.click("side:vertical:0")
    assert s.selection()["sides"]["vertical"] == ("open", None)


def test_other_lines_are_offered_where_they_can_be_drawn(controls):
    s = controls.s
    controls.key("J")                          # temperature on a map has no lines of its own
    assert controls.st["lines"] and controls.st["line_of"] == "flow" and not controls.no_lines()
    assert "latitude and the vertical" in controls.no_lines("overturning")
    s.set_role("vertical", "y")                # longitude by σ
    s.set_role("latitude", "x")                # latitude by σ, a slice of longitude
    assert not controls.no_lines("overturning") and not controls.no_lines("mass")
    assert overlays.drawn(s.selection(), "mass_streamfunction")["longitude"] == MEAN
    seen = []
    for _ in range(5):
        seen.append(controls.st["line_of"])
        controls.key("J")
    assert seen[:4] == ["flow", "mass", "wind", "overturning"] and seen[4] == "flow"
    s.set_role("time", "x")
    assert controls.no_lines("flow") and controls.no_lines("mass")


def test_every_quantity_of_motion_has_lines_on_every_plane(ben2):
    for q in (*MOTION, "u", "v", "wind_speed"):
        for a, b in (("latitude", "vertical"), ("longitude", "vertical"), ("longitude", "latitude")):
            s = State(ben2)
            s.chosen.update({"latitude": "slice", "longitude": "slice", "vertical": "slice", a: "x", b: "y"})
            if q == "mass_streamfunction" and "longitude" in (a, b):
                continue
            assert not overlays.refusal(q, s.selection(), "own", ben2), (q, a, b)


def test_contours_of_a_streamfunction_are_labelled_in_thousands():
    factor, unit = overlays.contour_unit("mass_streamfunction", None, 1.2e11)
    assert factor * 1.2e11 == pytest.approx(120) and unit == "× 10⁹ kg s⁻¹"


def test_a_run_without_levels_has_none_of_it():
    w5 = describe(BEN2.with_name("W5.trop"))
    s = State(w5)
    assert not {q.id for q in s.quantities()} & set(MOTION)
    assert not overlays.refusal("wind_speed", dict(s.selection(), quantity="wind_speed"), "own", w5)
    assert overlays.refusal("zeta", s.selection(), "mass", w5)


@pytest.fixture
def opened(monkeypatch):
    out = {}
    monkeypatch.setattr(launch, "launch", lambda runs, options, opening: out.update(options=options, opening=opening) or opening.check(describe(runs[0])) or 0)
    return out


def test_the_command_line_opens_sections_ranges_lines_and_sides(opened, ben2, capsys):
    assert main(["viewer", str(BEN2), "--quantity", "vertical_velocity", "--x", "longitude=170:-150", "--y", "height=0:9km", "--slice", "latitude=18.65",
                 "--lines", "flow", "--log-vertical", "--sides", "longitude=open,closed"]) == 0
    assert opened["options"]["line_of"] == "flow" and opened["options"]["lines"] and opened["options"]["sigma_scale"] == "log"
    s = State(ben2)
    s.ps, s.heights = (9e4, 1.1e5, 1e5), (0.0, 5e4, tuple(np.linspace(5e4, 10.0, ben2.nlev)))
    opened["opening"].apply(s)
    sel = s.selection()
    assert sel["vertical"] == dict(role="y", along="height", first=pytest.approx(10.0), last=9000.0) or sel["vertical"]["last"] == 9000.0
    assert sel["longitude"]["first"] == 170.0 and sel["sides"]["longitude"] == ("open", "closed")
    assert main(["viewer", str(BEN2), "--quantity", "mass_streamfunction", "--mean", "time"]) == 0
    s = State(ben2)
    opened["opening"].apply(s)
    assert axes(s) == dict(x="latitude", y="vertical") and s.selection()["time"]["role"] == "reduce"
    assert main(["viewer", str(BEN2), "--sides", "vertical=shut,open"]) != 0 and "open or closed" in capsys.readouterr().err


@pytest.mark.parametrize("kind, part, said", [("height", (-3000.0, 30000.0), "−3 to 30 km"), ("pressure", (1000.0, 50000.0), "10 to 500 hPa")])
def test_a_range_of_heights_or_pressures_is_written_in_their_unit(ben2, kind, part, said):
    s = State(ben2)
    s.ps, s.heights = (9e4, 1.1e5, 1e5), (-5e3, 5e4, tuple(np.linspace(5e4, 10.0, ben2.nlev)))
    s.set_vertical(kind)
    s.set_role("vertical", "y")
    s.rng["vertical"] = list(part)
    assert s.cut("vertical") and range_text(s, "vertical") == said
    assert f"only {said}" in description(s, None)


@pytest.mark.parametrize("quantity", ["mass_streamfunction", "vertical_velocity"])
def test_a_mean_is_as_fine_as_the_run_while_that_takes_seconds(ben2, quantity):
    s = State(replace(ben2, times=np.arange(200) * 3600.0))
    s.ps, s.heights = (9e4, 1.1e5, 1e5), (0.0, 5e4, tuple(np.linspace(5e4, 10.0, ben2.nlev)))
    s.set_quantity(quantity)
    s.chosen.update(time="reduce", longitude="reduce", latitude="x", vertical="y")
    s.op["time"] = s.op["longitude"] = "mean"
    s.set_vertical("pressure")
    counts = display.axis_counts(s.info, s.selection(), dict(x=800, y=480))
    assert counts["latitude"] >= ben2.nlat and counts["vertical"] >= 2 * ben2.nlev
    s = State(replace(ben2, times=np.arange(20000) * 3600.0))
    s.set_quantity(quantity)
    s.chosen.update(time="reduce", longitude="reduce", latitude="x", vertical="y")
    s.op["time"] = s.op["longitude"] = "mean"
    lay = display.build(s.info, s.selection(), 800, 480)
    assert lay["counts"]["latitude"] < ben2.nlat and "coarser than the run" in samples(lay, s.selection())


@pytest.mark.parametrize("quantity", ["wind_streamfunction", "flux_streamfunction"])
@pytest.mark.parametrize("surface", ["pressure", "height"])
@pytest.mark.parametrize("axes", [("longitude", None), ("latitude", None), (None, "longitude"), (None, "latitude")])
def test_the_command_line_opens_a_plane_on_pressure_or_height(ben2, quantity, surface, axes):
    x, y = (a or surface for a in axes)
    s = State(ben2)
    s.ps, s.heights = (9e4, 1.1e5, 1e5), (0.0, 5e4, tuple(np.linspace(5e4, 10.0, ben2.nlev)))
    opening = Opening.of(quantity=quantity, x=[x], y=[y])
    opening.check(ben2)
    opening.apply(s)
    assert (s.role[s.coord(x) if x != surface else "vertical"], s.role[s.coord(y) if y != surface else "vertical"]) == ("x", "y")
    assert s.info.vertical == surface


@pytest.mark.parametrize("quantity", ["wind_streamfunction", "flux_streamfunction", "mass_streamfunction"])
def test_a_streamfunction_has_no_frequencies(controls, quantity):
    s = controls.s
    s.set_quantity(quantity)
    controls.key("F")
    assert s.no_periods() and s.role["frequency"] == "none" and "frequency" not in s.selection()
