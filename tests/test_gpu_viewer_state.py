"""The GPU viewer's roles, its playback track and the selection it opens on, without a GPU or CuPy.

The runs are the repository's two sample capsules, described from their metadata: Williamson 5
(shallow water, no vertical coordinate) and THAI Ben 2 (primitive equations, 40 levels).
"""
from __future__ import annotations

import itertools
import subprocess
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tropoi.cli.main import main
from tropoi.representation.visual.gpu_viewer import launch
from tropoi.representation.visual.gpu_viewer.archive import describe
from tropoi.representation.visual.gpu_viewer.catalog import COORDS, NATIVE, NOT_SPECTRAL, ZONAL, available, round_parallels
from tropoi.representation.visual.gpu_viewer.overlays import PLANES
from tropoi.representation.visual.gpu_viewer.opening import Opening
from tropoi.representation.visual.gpu_viewer.state import EDDIES, NO_SLICE, ROLE_BUTTONS, State
from tropoi.representation.visual.gpu_viewer.wording import title, units

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
W5, BEN2 = EXAMPLES / "W5.trop", EXAMPLES / "THAI-Ben2-3d.trop"


@pytest.fixture(scope="module")
def ben2():
    return describe(BEN2)


@pytest.fixture(scope="module")
def w5():
    return describe(W5)


@pytest.fixture
def s(ben2):
    return State(ben2)


def buttons(state):
    """The panel's lit button of each coordinate."""
    return {c: state.op[c] if r == "reduce" else r for c, r in state.role.items() if (c, r) != ("frequency", "none")}


def test_the_state_needs_no_cupy():
    code = ("import sys; sys.modules['cupy'] = None; sys.modules['pyglet'] = None\n"
            "from tropoi.representation.visual.gpu_viewer import catalog, launch, opening, state\n"
            f"print(state.State(launch.describe({str(W5)!r})).track)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "time"


# -- roles ---------------------------------------------------------------------------

def test_the_roles_are_one_slice_and_no_play_or_fixed(s):
    assert ROLE_BUTTONS == ("x", "y", "slice", "mean", "min", "max")
    assert buttons(s) == dict(time="slice", vertical="slice", latitude="y", longitude="x")
    assert s.track == "time" and s.playing is None                    # it opens paused


def test_a_slice_is_the_engines_fixed(s):
    sel = s.selection()
    assert sel == dict(quantity="temperature", time=dict(role="fixed", index=24.0),
                       vertical=dict(role="fixed", sigma=s.value["vertical"]), latitude=dict(role="y"), longitude=dict(role="x"))
    s.play("vertical")
    assert s.selection() == sel, "playing changes no role the engine sees"
    s.set_role("longitude", "mean")
    s.set_role("latitude", "x")
    s.set_role("time", "y")
    assert s.selection() == dict(quantity="temperature", time=dict(role="y", first=0, last=24), vertical=sel["vertical"],
                                 latitude=dict(role="x"), longitude=dict(role="reduce", op="mean"))


def test_slice_on_a_slice_changes_nothing(s):
    s.play("time")
    before = s.selection(), dict(s.value), list(s.played), s.track, s.playing
    for c in ("time", "vertical"):
        assert s.set_role(c, "slice") == ""
        assert (s.selection(), dict(s.value), list(s.played), s.track, s.playing) == before


# -- the track -----------------------------------------------------------------------

def test_the_last_slice_played_has_the_track_and_the_others_keep_their_values(s):
    s.set_role("latitude", "slice")
    s.set_role("longitude", "slice")
    values = dict(s.value)
    for c in ("vertical", "longitude", "latitude", "time", "vertical"):
        assert s.play(c) == ""
        assert s.track == s.playing == c
        assert s.value == values, "handing the track over moves nothing"
    s.advance("vertical", 0.1, 20.0, False)
    assert {c for c in COORDS if s.value[c] != values[c]} == {"vertical"}


def test_moving_selecting_and_pausing_leave_the_track(s):
    s.play("time")
    s.selected = "vertical"
    s.step("vertical", 3)
    s.set_frac("vertical", 0.9)
    assert s.track == s.playing == "time"
    assert s.toggle_play() == "" and s.playing is None and s.track == "time"
    assert s.toggle_play() == "" and s.playing == "time"
    s.toggle_play("vertical")
    assert s.playing == "vertical"                                    # another slice's button plays it
    s.toggle_play("vertical")
    assert s.playing is None and s.track == "vertical"


@pytest.mark.parametrize("button", ["mean", "min", "max", "x"])
def test_the_track_goes_to_the_most_recently_played_slice_left(s, button):
    for c in ("latitude", "longitude"):
        s.set_role(c, "slice")
    for c in ("longitude", "vertical", "latitude", "time"):
        s.play(c)
    for gone, heir in (("time", "latitude"), ("latitude", "vertical"), ("vertical", "longitude")):
        s.play(s.track)
        said = s.set_role(gone, button if gone == "time" else "mean")
        assert s.track == heir and s.playing is None, "the heir waits to be played"
        assert s.name(heir) in said
    s.play()
    assert "no coordinate" in s.set_role("longitude", "mean")
    assert s.track is None and s.play() == NO_SLICE and s.playing is None
    s.set_role("vertical", "slice")
    assert s.track == "vertical", "a slice alone has the track"


def test_only_a_slice_plays(s):
    assert "not a slice" in s.play("latitude")
    assert s.track == "time" and s.playing is None


@pytest.mark.parametrize("axis, holder", [("x", "longitude"), ("y", "latitude")])
def test_taking_an_axis_in_use_swaps_the_roles_and_the_track(s, axis, holder):
    s.play("time")
    s.set_role("time", axis)
    assert s.role["time"] == axis and s.role[holder] == "slice" and s.role["vertical"] == "slice"
    assert s.track == holder and s.playing is None, "ahead of the vertical, the slice left"
    s.set_role(holder, axis)
    assert buttons(s) == buttons(State(s.archive)) and s.track == "time", "the swap back restores both"


def test_a_slice_off_the_track_swaps_without_taking_it(s):
    s.play("time")
    s.set_role("vertical", "y")
    assert buttons(s) == dict(time="slice", vertical="y", latitude="slice", longitude="x")
    assert s.track == s.playing == "time", "time plays on"


def test_swapping_a_reduction_hands_over_its_operator(s):
    s.set_role("longitude", "max")
    s.set_role("longitude", "y")
    assert buttons(s) == dict(time="slice", vertical="slice", latitude="max", longitude="y")
    s.set_role("latitude", "x")
    s.set_role("vertical", "min")
    s.set_role("vertical", "x")
    assert buttons(s)["latitude"] == "min" and s.track == "time"


def test_some_slice_always_has_the_track(ben2, w5):
    """Every button from every state three presses away: the track is a slice's while there is one."""
    for info in (ben2, w5):
        for presses in itertools.product(itertools.product(COORDS, ROLE_BUTTONS), repeat=3):
            s = State(info)
            for c, b in presses:
                s.play()
                was = s.playing
                s.set_role(c, b)
                slices = [d for d in COORDS if s.role[d] == "slice"]
                assert (s.track in slices) if slices else s.track is None, presses
                assert s.playing in (None, was), presses
                assert all(list(s.role.values()).count(axis) <= 1 for axis in ("x", "y")), presses


def test_without_a_vertical_the_track_goes_to_another_slice_and_returns(s):
    s.play("vertical")
    said = s.set_quantity("ln_ps")
    assert s.role["vertical"] == "none" and s.track == "time" and s.playing is None and "time" in said
    s.set_quantity("temperature")
    assert s.track == s.playing == "vertical", "playback resumes with the coordinate it belongs to"
    s.set_quantity("ln_ps")
    s.play()
    s.set_quantity("temperature")
    assert s.track == s.playing == "time", "unless another slice was played meanwhile"
    s.set_role("time", "mean")
    s.play("vertical")
    s.set_quantity("ln_ps")
    assert s.track is None, "no other slice"


def test_each_domain_keeps_its_roles_and_its_track(s):
    s.set_role("longitude", "slice")
    s.play("longitude")
    s.set_domain("spectral")
    assert s.track == "time" and s.playing is None
    assert buttons(s) == dict(time="slice", vertical="slice", latitude="x", longitude="mean")
    s.set_role("longitude", "slice")
    s.play("longitude")
    assert s.selection()["order"] == dict(role="fixed", value=0)
    s.set_domain("grid")
    assert s.track == "longitude" and s.playing is None, "order m was playing, not longitude"


def test_another_run_keeps_the_perspective_and_the_track(s, w5, ben2):
    s.set_role("longitude", "slice")
    s.set_role("vertical", "x")
    s.play("longitude")
    new = State(w5)
    new.keep(s)
    assert new.track == new.playing == "longitude" and new.role["vertical"] == "none"
    s.play("time")
    assert new.playing == "longitude", "the old state is not shared"


# -- the opening selection -----------------------------------------------------------

def opened(info, *argv, quantity=None, value=None):
    options = {}
    for word in argv:
        option, _, text = word.partition(" ")
        options.setdefault(option.lstrip("-"), []).append(text)
    state, opening = State(info), Opening.of(quantity, value, **options)
    if opening is not None:
        opening.apply(state)
    return state


@pytest.mark.parametrize("domain", ["grid", "spectral", "parallels"])
def test_every_selection_of_the_grid_can_be_opened(ben2, domain):
    """Each assignment of roles the panel's buttons reach, spelt as options, opens that selection."""
    reached = 0
    for wanted in itertools.product(ROLE_BUTTONS, repeat=4):
        if wanted.count("x") > 1 or wanted.count("y") > 1:
            continue
        by_hand = State(ben2)
        by_hand.set_domain(domain)
        for c in NATIVE:
            by_hand.set_role(c, "slice")
        for c, b in zip(NATIVE, wanted):
            by_hand.set_role(c, b)
        assert tuple(buttons(by_hand).values()) == wanted
        words = []
        for c, b in zip(NATIVE, wanted):
            name = by_hand.coord(c)
            words.append(f"--{'sum' if b == 'mean' and name != c else b} {name}")
        state = opened(ben2, *words, quantity="temperature")
        assert state.selection() == by_hand.selection() and state.track == by_hand.track, words
        reached += 1
    assert reached == 4 ** 4 + 2 * 4 * 4 ** 3 + 4 * 3 * 4 ** 2       # no axis, one of the two, both


def test_values_and_ranges(ben2, w5):
    s = opened(ben2, "--slice time=0", "--slice vertical=0.25")
    assert buttons(s) == dict(time="slice", vertical="slice", latitude="y", longitude="x")
    assert s.selection()["time"]["index"] == 0 and s.selection()["vertical"]["sigma"] == 0.25
    assert opened(ben2, "--slice time=-2").value["time"] == 23
    assert opened(w5, "--slice time=5earthd").value["time"] == opened(w5, "--slice time=120h").value["time"] == 120
    s = opened(ben2, "--y vertical", "--mean longitude=90:-90", "--max latitude=-30:30", "--x time=2:10")
    assert s.selection()["longitude"] == dict(role="reduce", op="mean", first=90.0, last=-90.0)
    assert s.selection()["latitude"] == dict(role="reduce", op="max", first=-30.0, last=30.0)
    assert s.selection()["time"] == dict(role="x", first=2, last=10)
    assert opened(ben2, "--slice longitude=270").value["longitude"] == -90
    whole = opened(ben2, "--mean longitude=0:360", "--mean vertical=0:1").selection()
    assert "first" not in whole["longitude"] and "first" not in whole["vertical"]
    s = opened(ben2, "--x degree", "--slice order=3", quantity="kinetic_energy")
    assert s.spectral and s.selection()["order"] == dict(role="fixed", value=3)


def test_order_with_latitude_and_with_degree(ben2):
    s = opened(ben2, "--y latitude", "--x order", quantity="u", value="magnitude")
    assert s.domain == "parallels" and s.quantity == "u" and s.selection()["value"] == "amplitude"
    s = opened(ben2, "--slice order=3", "--x frequency", "--mean latitude=-30:30", quantity="temperature")
    assert s.selection()["order"] == dict(role="fixed", value=3) and s.selection()["latitude"] == dict(role="reduce", op="mean", first=-30.0, last=30.0)
    assert opened(ben2, "--sum order").domain == "spectral", "without latitude the order has its degrees, as before"


def test_naming_an_axis_states_the_plot(ben2):
    assert buttons(opened(ben2, "--x latitude")) == dict(time="slice", vertical="slice", latitude="x", longitude="slice")
    assert buttons(opened(ben2, "--mean longitude")) == dict(time="slice", vertical="slice", latitude="y", longitude="mean")
    assert buttons(opened(ben2, "--sum order")) == dict(time="slice", vertical="slice", latitude="x", longitude="mean")
    assert opened(ben2).selection() == State(ben2).selection()


def test_a_quantity_on_its_own_axes(ben2, w5):
    s = opened(ben2, "--x time", "--y vertical", "--mean latitude", "--mean longitude", quantity="ground_temperature")
    assert s.info.vertical == "depth" and s.selection()["vertical"] == dict(role="y")
    assert opened(w5, quantity="geopotential").quantity == "free_surface_geopotential"
    assert buttons(opened(ben2, "--x latitude", quantity="ln_ps"))["vertical"] == "none"


@pytest.mark.parametrize("words, why", [
    (["--x", "altitude"], "no coordinate 'altitude'"),
    (["--x", "time", "--x", "latitude"], "--x takes one coordinate"),
    (["--x", "latitude", "--mean", "latitude"], "more than one role: --x, --mean"),
    (["--x", "latitude", "--y", "degree"], "one pair or the other"),
    (["--x", "longitude", "--y", "order"], "one pair or the other"),
    (["--quantity", "wind_speed", "--x", "latitude", "--y", "order"], "not a spectral field"),
    (["--sum", "latitude"], "for degree and order and frequency"),
    (["--mean", "degree"], "use --sum degree"),
    (["--quantity", "nonsense"], "this run has zeta, delta"),
    (["--quantity", "psi"], "no quantity 'psi'"),
    (["--quantity", "phi"], "does not store phi"),
    (["--quantity", "u", "--x", "degree"], "not band-limited"),
    (["--quantity", "ln_ps", "--slice", "vertical"], "no vertical coordinate"),
    (["--quantity", "lw_up", "--mean", "vertical"], "no thickness"),
    (["--slice", "time=25"], "25 saved states"),
    (["--slice", "time=1.23earthd"], "the nearest is"),
    (["--slice", "vertical=2"], "σ here runs from"),
    (["--slice", "vertical="], "no value after"),
    (["--slice", "latitude=91"], "runs from -90 to 90"),
    (["--slice", "latitude=nan"], "runs from -90 to 90"),
    (["--slice", "order=1.5", "--x", "degree"], "whole number"),
    (["--x", "latitude=30:0"], "after the last"),
    (["--sides", "latitude=open"], "FIRST,LAST"),
    (["--quantity", "mass_streamfunction", "--slice", "longitude=0"], "whole circle"),
    (["--quantity", "flux_streamfunction", "--x", "latitude", "--y", "time"], "at one time"),
    (["--mean", "latitude=30"], "FIRST:LAST"),
    (["--mean", "latitude=30:-30"], "after the last"),
    (["--mean", "latitude=0.1:0.2"], "no sample"),
    (["--sum", "order=0:3"], "band"),
    (["--quantity", "zeta", "--slice", "pressure=250hPa"], "stays on them"),
    (["--slice", "pressure=high"], "not a pressure"),
    (["--quantity", "geopotential", "--slice", "height=5km"], "constant"),
    (["--mean", "pressure"], "no reduction over pressure"),
])
def test_what_cannot_be_opened_is_refused_before_any_gpu(words, why, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    assert main(["viewer", str(BEN2), *words]) != 0
    err = capsys.readouterr().err
    assert why in err and "cannot start" not in err


@pytest.fixture
def seen(monkeypatch):
    """The state a window opens on: the launcher runs up to the window, which is a stand-in without a GPU."""
    seen = {}

    def run(infos, options, start, opening):
        seen["state"] = State(infos[start])
        phi = np.tile(np.linspace(3e5, 1e3, 40), (25, 1))                # what the window reads of the run
        seen["state"].learn("height", types.SimpleNamespace(level_geopotential=lambda: (phi, phi), log_ps=lambda: (
            np.full(25, np.log(94700.0)), np.full(25, np.log(102200.0)))))
        opening.apply(seen["state"])
    window = types.ModuleType("window")
    window.Options, window.run = dict, run
    picker = types.ModuleType("picker")
    package = "tropoi.representation.visual.gpu_viewer"
    monkeypatch.setattr(launch, "require", lambda: None)
    for name, module in (("window", window), ("picker", picker)):
        monkeypatch.setitem(sys.modules, f"{package}.{name}", module)
        monkeypatch.setattr(sys.modules[package], name, module, raising=False)
    return seen


def test_the_command_line_opens_on_a_height(seen):
    assert main(["viewer", str(BEN2), "--quantity", "pressure", "--slice", "height=5km"]) == 0
    assert seen["state"].selection()["vertical"] == dict(role="fixed", height=pytest.approx(5000.0))


def test_the_command_line_opens_on_a_pressure(seen, capsys):
    """The selection is tried before the surface pressure is read, and applied after."""
    assert main(["viewer", str(BEN2), "--quantity", "u", "--slice", "pressure=250hPa"]) == 0
    assert seen["state"].selection()["vertical"] == dict(role="fixed", pressure=pytest.approx(25000.0))
    assert main(["viewer", str(BEN2), "--quantity", "u", "--slice", "pressure=2000hPa"]) != 0
    assert "has values from" in capsys.readouterr().err


def test_the_command_line_reaches_the_window(seen):
    assert main(["viewer", str(BEN2), "--quantity", "u", "--x", "latitude", "--y", "vertical", "--mean",
                 "longitude", "--slice", "time=970.5earthd"]) == 0
    s = seen["state"]
    assert buttons(s) == dict(time="slice", vertical="y", latitude="x", longitude="mean")
    assert s.quantity == "u" and s.info.times[int(s.value["time"])] == pytest.approx(970.5 * 86400)


def test_a_run_without_quadrature_has_no_horizontal_mean(w5):
    bare = replace(w5, grid=None)
    assert "Gaussian" in State(bare).set_role("latitude", "mean")
    with pytest.raises(ValueError, match="Gaussian"):
        opened(bare, "--mean latitude")
    s = State(w5)
    s.set_role("longitude", "mean")
    new = State(bare)
    new.keep(s)
    assert new.role["longitude"] == "slice" and new.track == "time"


# -- zonal anomalies and the products of them --------------------------------------------

def test_the_zonal_anomaly_is_a_choice_that_every_field_on_a_grid_keeps(s):
    s.set_quantity("temperature")
    assert not s.signed and "anomaly" not in s.selection()
    assert s.set_anomaly(True) == "" and s.signed and s.selection()["anomaly"] == ZONAL
    assert title(s) == ("Air temperature, zonal anomaly", "T′") and units(s) == "K"
    for q in s.quantities():
        s.set_quantity(q.id)
        assert ("anomaly" in s.selection()) == (q.id not in (*EDDIES, *PLANES)), q.id
        assert s.signed == (q.id not in ("eddy_kinetic_energy", "eddy_temperature_variance")), q.id
    s.set_quantity("temperature")
    other = State(s.archive)
    other.keep(s)
    assert other.departs, "the next run is shown the same way"
    s.set_domain("spectral")
    assert "order 0" in s.no_anomaly() and "anomaly" not in s.selection()
    s.set_domain("grid")
    assert s.departs, "back on the grid it is there again"


@pytest.mark.parametrize("quantity", ["temperature", *EDDIES])
def test_departures_from_the_zonal_mean_stay_on_native_levels(s, quantity):
    """On a pressure surface a parallel can meet the ground, where it has no mean."""
    s.ps, s.heights = (4e4, 1.2e5, 1e5), (0.0, 5e4, tuple(np.linspace(5e4, 0, s.archive.nlev)))
    s.set_quantity("temperature")
    s.set_vertical("pressure")
    assert s.info.vertical == "pressure"
    if quantity == "temperature":
        assert "ground" in s.set_anomaly(True)
    else:
        s.set_quantity(quantity)
    assert s.info.vertical == "σ" and "ground" in s.not_on("pressure") and "ground" in s.set_vertical("height")
    s.set_anomaly(False)
    s.set_quantity("temperature")
    assert s.info.vertical == "pressure", "the choice waits for the next quantity that has it"


def test_eddy_quantities_follow_from_what_a_run_stores(ben2, w5):
    assert [q.id for q in available(ben2) if q.eddy] == list(EDDIES)
    assert [q.id for q in available(w5) if q.eddy] == ["eddy_momentum_flux", "eddy_kinetic_energy"], "a shallow layer has winds"
    cold = replace(ben2, fields={k: v for k, v in ben2.fields.items() if k != "temperature"})
    assert [q.id for q in available(cold) if q.eddy] == ["eddy_momentum_flux", "eddy_kinetic_energy"]
    for q in EDDIES:                           # none has coefficients: a spectrum says what does
        assert q in NOT_SPECTRAL and round_parallels(q) == NOT_SPECTRAL[q]


@pytest.mark.parametrize("quantity", ["u", "temperature", *EDDIES])
def test_a_climate_section_is_an_ordinary_plot(seen, quantity):
    """Latitude by σ, with means over longitude and a range of time: no view of its own."""
    assert main(["viewer", str(BEN2), "--quantity", quantity, "--x", "latitude", "--y", "vertical", "--mean", "longitude",
                 "--mean", "time=4:20"]) == 0
    sel = seen["state"].selection()
    assert sel == dict(quantity=quantity, time=dict(role="reduce", op="mean", first=4, last=20), vertical=dict(role="y"),
                       latitude=dict(role="x"), longitude=dict(role="reduce", op="mean"))


def test_the_command_line_opens_an_anomaly_or_says_why_not(seen, capsys):
    assert main(["viewer", str(BEN2), "--quantity", "wind_speed", "--anomaly", "--slice", "vertical=0.5"]) == 0
    assert seen["state"].selection()["anomaly"] == ZONAL
    for words, why in ((["--quantity", "eddy_heat_flux"], "already"), (["--quantity", "temperature", "--x", "degree"], "order 0"),
                       (["--quantity", "temperature", "--slice", "pressure=500hPa"], "ground")):
        assert main(["viewer", str(BEN2), "--anomaly", *words]) != 0
        assert why in capsys.readouterr().err
