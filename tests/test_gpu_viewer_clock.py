"""The planet's own time in the GPU viewer, and the eight coordinates, without a window, a GPU or CuPy."""
from __future__ import annotations

import itertools
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tropoi.cli.main import main
from tropoi.representation.visual.gpu_viewer import dimensions as dim
from tropoi.representation.visual.gpu_viewer import wording
from tropoi.representation.visual.gpu_viewer.archive import describe
from tropoi.representation.visual.gpu_viewer.clock import Clock, Sky, read_time, sky_of
from tropoi.representation.visual.gpu_viewer.opening import Opening
from tropoi.representation.visual.gpu_viewer.state import State
from tropoi.representation.visual.views import parse_time

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
RUNS = {name: describe(EXAMPLES / f"{name}.trop") for name in ("W5", "THAI-Ben2-3d")}
BEN2, DAY = RUNS["THAI-Ben2-3d"], 527040.0            # its orbit and, one spin per orbit, its sidereal day


# -- the clock -------------------------------------------------------------------------

def test_the_day_is_that_of_the_dynamics():
    assert BEN2.sky.day == pytest.approx(DAY, rel=1e-12) and BEN2.sky.orbit == DAY and not BEN2.sky.note
    assert RUNS["W5"].sky.day == pytest.approx(23.934849862785647 * 3600) and RUNS["W5"].sky.orbit is None
    assert RUNS["W5"].sky.star(0.0) is None, "a run without a star has no substellar point"
    assert BEN2.sky.star(12345.0) == pytest.approx((0.0, 0.0), abs=1e-9), "locked: the star stands still"
    assert BEN2.sky.phase(1.5 * DAY) == pytest.approx(1.5)


@pytest.mark.parametrize("configuration, day, still, backwards", [
    ({}, None, False, False), (None, None, False, False), (dict(omega=0.0), None, True, False), (dict(day_hours=math.inf), None, True, False),
    (dict(omega=-2 * math.pi / 1000), 1000.0, False, True), (dict(day_hours=10), 36000.0, False, False),
    (dict(planet=dict(sidereal_day_s=500.0)), 500.0, False, False), (dict(planet="earth"), None, False, False)])
def test_what_a_run_says_of_its_rotation(configuration, day, still, backwards):
    sky = sky_of(configuration)
    assert (sky.day is None if day is None else sky.day == pytest.approx(day)) and (sky.still, sky.backwards) == (still, backwards)
    assert Clock(sky).unit.id == ("sidereal" if day else "s")
    assert bool(Clock(sky).why_seconds) == (day is None)


def test_a_star_with_another_rotation_is_told():
    light = dict(kind="orbital", stellar_constant=1.0, period=1000.0, spin=dict(sidereal_period=100.0))
    assert not sky_of(dict(omega=2 * math.pi / 100, insolation=light)).note
    assert "another rotation" in sky_of(dict(omega=2 * math.pi / 90, insolation=light)).note
    mean = sky_of(dict(omega=1.0, insolation=dict(kind="diurnal_mean", stellar_constant=1.0, period=1000.0)))
    assert mean.orbit == 1000.0 and mean.star(0.0) is None, "a mean over the day has no place of the star"
    assert "cannot be read" in sky_of(dict(insolation=dict(kind="orbital", flux=1))).note


def test_typed_times():
    here = Clock(BEN2.sky)
    for text, seconds in (("2.5T_sid", 2.5 * DAY), ("14.5earthd", 14.5 * 86400), ("12h", 43200), ("3600s", 3600), ("3600", 3600),
                          ("2T_orb", 2 * DAY), ("-1e3s", -1000)):
        assert read_time(text, here) == pytest.approx(seconds, rel=1e-12)
    with pytest.raises(ValueError, match=r"whose day.*5T_sid.*146\.4 h each.*5earthd.*120h"):
        read_time("5d", here)
    with pytest.raises(ValueError, match=r"does not record a rotation.*seconds"):
        read_time("5T_sid", Clock())
    with pytest.raises(ValueError, match="does not rotate"):
        read_time("5d", Clock(Sky(still=True)))
    with pytest.raises(ValueError, match="cannot read a time"):
        read_time("soon", here)
    assert parse_time("5d") == 5 * 86400, "tropoi plot --at keeps its own convention"


MARS = dict(omega=2 * math.pi / 88642.663, insolation=dict(kind="orbital", stellar_constant=589.0, period=686.98 * 86400, obliquity_deg=25.19,
                                                          spin=dict(sidereal_period=88642.663)))


def test_the_solar_day():
    """From noon to noon: the star itself returns to its meridian after it, whichever way it crosses the sky."""
    here = Clock(sky_of(MARS))
    assert here.sky.solar == pytest.approx(88775.244, abs=0.01)           # Allison & McEwen 2000: 88 775.244 s
    assert [u.id for u in here.units()] == ["sidereal", "solar", "s", "h", "earth", "orbit"] and here.unit.id == "sidereal"
    assert here.using("solar").text(2 * here.sky.solar) == "2.00 solar d" and here.using("solar").length(here.sky.solar, long=True) == "1 solar day"
    assert read_time("3T_sol", here) == read_time("3t_sol", here) == 3 * here.sky.solar
    assert read_time(here.using("solar").typed(12345.0), here) == pytest.approx(12345.0, rel=1e-5)
    with pytest.raises(ValueError, match=r"whose day.*2T_sid.*24\.62 h each.*2T_sol.*24\.66 h each"):
        read_time("2d", here)
    for tilt in (0.0, 180.0):                  # a spin slow enough for the two directions to differ much
        light = dict(kind="orbital", stellar_constant=1.0, period=1000.0, obliquity_deg=tilt, spin=dict(sidereal_period=300.0))
        sky = sky_of(dict(omega=2 * math.pi / 300, insolation=light))
        assert sky.solar == pytest.approx(1 / abs(1 / 300 - math.copysign(1, 90 - tilt) / 1000))
        assert (sky.star(sky.solar)[1] - sky.star(0.0)[1] + 180) % 360 - 180 == pytest.approx(0, abs=1e-6), tilt
    assert BEN2.sky.solar is None and RUNS["W5"].sky.solar is None
    with pytest.raises(ValueError, match="does not go round the sky"):
        read_time("2T_sol", Clock(BEN2.sky))
    with pytest.raises(ValueError, match="does not record where its star"):
        read_time("2T_sol", Clock(RUNS["W5"].sky))


def test_a_planet_that_does_not_rotate_is_written_in_seconds():
    """Its star still goes round the sky, once in each orbit: solar days can be chosen, and are not the default."""
    here = Clock(sky_of(dict(omega=0.0, insolation=dict(kind="orbital", stellar_constant=1.0, period=1000.0))))
    assert here.sky.still and here.sky.solar == pytest.approx(1000.0)
    assert here.unit.id == "s" and [u.id for u in here.units()] == ["s", "h", "earth", "solar", "orbit"]
    assert here.using("solar").text(1500.0) == "1.50 solar d"


def test_the_units_of_time():
    here = Clock(BEN2.sky)
    assert [u.id for u in here.units()] == ["sidereal", "s", "h", "earth", "orbit"] and [u.id for u in Clock().units()] == ["s", "h", "earth"]
    assert here.text(1.5 * DAY) == "1.50 sidereal d" and here.using("h").text(DAY) == "146.40 h" and here.using("s").text(DAY) == "527\u2009040 s"
    assert here.length(DAY, long=True) == "1 sidereal day" and Clock().length(DAY) == "5.27 × 10⁵ s"
    assert here.using("orbit").unit.id == "orbit" and Clock().using("orbit").unit.id == "s", "a unit the run lacks gives way"
    for u in here.units():
        assert read_time(here.using(u.id).typed(12345.0), here) == pytest.approx(12345.0, rel=1e-5)


def test_the_command_line_refuses_a_day_and_says_what_to_write(capsys):
    assert main(["viewer", str(EXAMPLES / "THAI-Ben2-3d.trop"), "--slice", "time=5d"]) != 0
    err = capsys.readouterr().err
    assert "5T_sid" in err and "5earthd" in err and "whose day" in err
    assert main(["viewer", str(EXAMPLES / "W5.trop"), "--slice", "frequency", "--window", "4d"]) != 0
    assert "4T_sid" in capsys.readouterr().err


def test_no_text_of_the_window_speaks_of_a_bare_day():
    for info in RUNS.values():
        s = State(info)
        for frequency, time in (("none", "slice"), ("slice", "reduce"), ("slice", "slice"), ("x", "reduce")):
            s.chosen.update(time=time, frequency=frequency, longitude="slice" if frequency == "x" else "x")
            text = " ".join((wording.description(s, None), *wording.value_text(s, "time")))
            assert "sidereal d" in text and " d " not in text.replace("sidereal d", "") and "Day" not in text, text


# -- the eight coordinates -------------------------------------------------------------

def values(s):
    return dict(s.value), {c: list(v) for c, v in s.rng.items()}, list(s.trange), s.window, {c: list(v) for c, v in s.band.items()}


def test_each_dimension_is_on_the_plot_in_one_view():
    for info, domain in itertools.product(RUNS.values(), ("grid", "spectral", "parallels")):
        s = State(info)
        s.set_domain(domain)
        for on in (False, True):
            s.set_frequency(on)
            p = dim.parts(s)
            for a, b in dim.PARTNERS.items():
                if a != "time" and p[a] != dim.NONE:
                    assert (p[a] == dim.OVER) == (p[b] != dim.REST), (a, p)


@pytest.mark.parametrize("c, role", [("degree", "x"), ("degree", "y"), ("degree", "sum")])
def test_a_degree_brings_the_order_and_leaves_the_others(c, role):
    s = State(BEN2)
    s.set_role("vertical", "x")                    # longitude is a slice now, latitude y
    said = dim.assign(s, c, role)
    p = dim.parts(s)
    assert s.spectral and p[c] == role and "comes with it" in said
    assert p["latitude"] == p["longitude"] == dim.OVER and p["time"] == "slice"
    assert p["vertical"] == ("x" if role != "x" else "y"), "it gets what the partner gave up"
    assert [r for r in p.values()].count("x") <= 1 and [r for r in p.values()].count("y") <= 1
    s.selection()


@pytest.mark.parametrize("role", ["x", "y", "slice", "sum", "max"])
def test_an_order_takes_the_place_of_longitude_alone(role):
    s = State(BEN2)
    s.set_role("vertical", "x")                    # longitude is a slice now, latitude y
    s.value["latitude"] = 35.0
    s.set_range("latitude", 0, 0.25)
    said = dim.assign(s, "order", role)
    p = dim.parts(s)
    assert s.domain == "parallels" and not said and p["order"] == role
    assert (p["longitude"], p["degree"], p["time"]) == (dim.OVER, dim.REST, "slice")
    assert (p["latitude"], p["vertical"]) == dict(x=("y", "slice"), y=("slice", "x")).get(role, ("y", "x"))
    assert s.value["latitude"] == 35.0 and s.rng["latitude"] == [-45.0, 90.0], "nothing of latitude has changed"
    sel = s.selection()
    assert sel["domain"] == "parallels" and "longitude" not in sel and sel["latitude"]["role"] in ("y", "fixed")


def test_the_way_round_the_horizontal_views():
    """Longitude, order, degree and back: a coordinate that stays keeps its role and place, and nothing is chosen unasked."""
    s = State(BEN2)
    s.value["latitude"] = 35.0
    assert not dim.exchange(s, "longitude") and s.domain == "parallels" and (dim.part(s, "latitude"), dim.part(s, "order")) == ("y", "x")
    dim.assign(s, "order", "slice")
    s.set_frac("longitude", 3 / s.info.l_max)
    s.spec_value = "amplitude"
    assert not dim.exchange(s, "latitude") and s.domain == "spectral", "the order is there already"
    assert (dim.part(s, "degree"), dim.part(s, "order"), s.value["longitude"], s.spec_value) == ("y", "slice", 3.0, "amplitude")
    assert not dim.exchange(s, "degree") and s.domain == "parallels" and s.value["latitude"] == 35.0 and dim.part(s, "latitude") == "y"
    dim.exchange(s, "latitude")
    assert "latitude comes with it" in dim.exchange(s, "order") and s.domain == "grid"
    assert (dim.part(s, "latitude"), s.value["latitude"]) == ("y", 35.0)


def test_a_wave_keeps_its_period_and_sense_by_degree_and_by_latitude():
    s = State(BEN2)
    s.set_frequency(True)
    dim.assign(s, "order", "x")
    s.value["frequency"] = -abs(s.value["frequency"])
    s.set_range("frequency", 0, 0.2)
    f, ends = s.frequency(), list(s.rng["frequency"])
    assert f < 0 and ends[0] < 0 and s.directed
    dim.exchange(s, "latitude")
    assert (s.domain, s.frequency(), s.rng["frequency"]) == ("spectral", f, ends)
    dim.exchange(s, "order")
    assert s.frequency() > 0 and s.rng["frequency"][0] == 0, "one place has no sense of travel"


def test_the_quantities_that_have_waves_round_a_parallel():
    s = State(BEN2, "u")
    assert not dim.assign(s, "order", "x") and s.quantity == "u" and wording.units(s) == "(m s⁻¹)²"
    here = {q.id for q in s.quantities()}
    assert {"u", "v", "temperature", "geopotential", "ln_ps", "kinetic_energy", "terrain"} <= here
    assert not here & {"wind_speed", "pressure", "surface_pressure", "density", "lw_up", "surface_temperature"}
    s.spec_value = "amplitude"
    assert "showing Kinetic energy" in dim.exchange(s, "latitude") and s.spec_value == "power", "an energy has no phase"
    assert "back to Eastward wind" in dim.exchange(s, "degree") and s.quantity == "u"
    s.set_quantity("kinetic_energy")
    assert wording.units(s) == "m² s⁻²" and "Energy of waves" in wording.shown_text(s)
    fast = State(BEN2, "wind_speed")
    assert "no waves round a parallel here: showing Kinetic energy" in dim.assign(fast, "order", "x")
    s.set_vertical("pressure")
    assert s.info.vertical == "σ"
    assert not s.allowed("latitude", "mean")[1]
    s.set_quantity("u")
    s.spec_value = "amplitude"
    assert s.allowed("latitude", "mean")[0] and not s.allowed("latitude", "max")[0] and not s.allowed("longitude", "mean")[0]


def test_no_role_is_given_twice_whatever_is_asked():
    for info in RUNS.values():
        for first, second in itertools.product(itertools.product(dim.EIGHT, ("x", "y", "slice", "mean", "sum", "rest", "filter")), repeat=2):
            s = State(info)
            for c, role in (first, second):
                before, kept = dim.parts(s), s.selection()
                ok, why = dim.allowed(s, c, role)
                said = dim.assign(s, c, role)
                p = list(dim.parts(s).values())
                assert p.count("x") <= 1 and p.count("y") <= 1, (first, second, p)
                if not ok:
                    assert why and why in said and dim.parts(s) == before and s.selection() == kept
                else:
                    role = "window" if c == "time" and role in ("mean", "sum") and s.periodic else role
                    assert dim.part(s, c) == ("mean" if role == "sum" and c in dim.PHYSICAL else "sum" if role == "mean" and c in dim.SPECTRAL else role), (first, second)
                s.selection()


def test_modes_are_refused_with_the_reason():
    s = State(BEN2)
    before = s.selection()
    for said in (dim.assign(s, "mode", "x"), dim.exchange(s, "vertical"), dim.exchange(s, "mode")):
        assert dim.NO_MODES in said and s.selection() == before


def test_an_exchange_selects_no_mode_by_itself():
    s = State(BEN2)
    s.set_role("longitude", "slice")
    s.value["longitude"] = 45.0
    dim.exchange(s, "longitude")
    assert dim.part(s, "order") == "sum", "all orders, until one is chosen"
    dim.assign(s, "order", "slice")
    s.set_frac("longitude", 7 / s.info.l_max)
    dim.exchange(s, "order")
    assert dim.part(s, "longitude") == "slice" and s.value["longitude"] == 45.0
    dim.exchange(s, "longitude")
    assert dim.part(s, "order") == "slice" and s.value["longitude"] == 7.0


def test_a_first_spectral_slice_is_announced_once():
    s = State(BEN2)
    before = dim.parts(s)
    dim.assign(s, "order", "slice")
    assert "order m starts at m = 0" in dim.first_places(s, before) and not dim.first_places(s, before)
    s.set_domain("grid")
    s.set_frequency(True)
    assert "a period of" in dim.first_places(s, before)
    chosen = State(BEN2)
    Opening.of(slice=["order=3"], sum=["degree"]).apply(chosen)
    assert not dim.first_places(chosen, before), "the command line chose it"


def test_going_and_coming_back_changes_no_value():
    s = State(BEN2)
    s.set_frequency(True)
    s.set_domain("spectral")
    s.value["frequency"] = -s.value["frequency"]             # a wave to the west
    s.value.update(latitude=5.0, longitude=3.0)
    s.set_range("frequency", 0, 0.2)
    spectral = values(s)
    s.set_domain("grid")
    s.value.update(latitude=30.0, longitude=-60.0, vertical=0.31, time=7.0)
    s.set_range("latitude", 0, 0.3)
    s.set_range("vertical", 0, 0.4)
    s.set_range("frequency", 1, 0.8)
    s.trange, s.window = [2, 20], 11
    grid = values(s)
    assert s.frequency() > 0, "one place has no sense of travel"
    s.set_domain("spectral")
    assert values(s)[0]["frequency"] == spectral[0]["frequency"] and values(s)[1]["frequency"] == spectral[1]["frequency"]
    assert (s.value["latitude"], s.value["longitude"]) == (5.0, 3.0)
    s.set_domain("grid")
    assert values(s) == grid
    s.set_frequency(False)
    s.set_frequency(True)
    assert values(s) == grid
    for q in ("lw_up", "surface_temperature", "ground_temperature", "zeta", "temperature"):
        s.set_quantity(q)
    assert values(s) == grid, "quantities on other times and levels leave the choice alone"
    s.ps, s.heights = (6e4, 1.1e5, 1e5), None
    s.set_vertical("pressure")
    s.set_vertical("σ")
    assert values(s) == grid
    s.set_vertical("pressure")
    s.set_frac("vertical", 0.5)
    s.set_vertical("σ")
    assert s.value["vertical"] != 0.31 and values(s)[1] == grid[1], "a level moved meanwhile stays where it was moved to"


def test_a_quantity_without_a_spectrum_returns():
    s = State(BEN2, "u")
    assert "kinetic" in s.set_domain("spectral").lower() and s.quantity == "kinetic_energy"
    assert "Eastward wind" in s.set_domain("grid") and s.quantity == "u"
    s.set_domain("spectral")
    s.set_quantity("zeta")
    s.set_domain("grid")
    assert s.quantity == "zeta"


def test_the_unit_and_the_choices_go_to_the_next_run():
    old = State(BEN2)
    old.clock = old.clock.using("h")
    old.set_range("latitude", 0, 0.25)
    old.band["degree"] = [2, 15]
    new = State(RUNS["W5"])
    new.keep(old)
    assert new.clock.unit.id == "h" and new.clock.sky is RUNS["W5"].sky
    assert new.rng["latitude"] == old.rng["latitude"] and new.band == dict(degree=[2, 15], order=[0, RUNS["W5"].l_max])
    old.clock = old.clock.using("orbit")
    new.keep(old)
    assert new.clock.unit.id == "sidereal", "W5 has no orbit on record"
    assert replace(new.clock, chosen="s").unit.id == "s"


def test_long_times_in_seconds_have_their_power_beside_the_axis():
    from tropoi.representation.visual.gpu_viewer import display, wording
    s = State(BEN2)
    seconds, axis = s.clock.using("s"), dict(coordinate="time", range=(s.info.times[0], s.info.times[-1]))
    marks = display.ticks(axis, 700, clock=seconds)
    assert wording.axis_note(axis, seconds) == "10⁶ seconds" and len(marks) > 3
    for x, text in marks:
        assert float(text) * 1e6 == pytest.approx(np.interp(x, (0, 700), axis["range"]), rel=1e-6)
    assert all(text.endswith(" × 10⁶") for _, text in display.ticks(axis, 700, clock=seconds, alone=True) if text != "0")
    assert wording.axis_note(axis, s.clock) == "sidereal days" and max(float(t) for _, t in display.ticks(axis, 700, clock=s.clock)) < 160
