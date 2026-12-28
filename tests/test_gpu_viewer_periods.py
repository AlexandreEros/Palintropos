"""Frequencies in the GPU viewer: the mathematics of a window, the coordinate's roles and its options, without a
GPU or CuPy. The transforms on the GPU: ``tools/spectral_gpu_viewer/run.sh periods``.

The tolerances are of rounding in double precision; the identities are those of a Hann window of period-sampled
oscillations, whose transform has three terms.
"""
from __future__ import annotations

import builtins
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
from tropoi.representation.visual.gpu_viewer import display, periods, wording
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
    P = np.stack([w.rows() @ x[s - w.first:s - w.first + w.n] for s in w.starts])
    Z = periods.senses(P[:, :, 0], P[:, :, 1], w.f) if w.signed else P[:, :, 0] - 1j * P[:, :, 1]
    return Z * w.scale("amplitude") * w.turn(), np.abs(Z) ** 2 * w.scale("power")


T = 40 * DAY + np.arange(N) * DT               # a run need not start at 0


# -- one window ----------------------------------------------------------------------

def test_a_steady_oscillation_has_its_amplitude_and_phase():
    w = periods.windows(T, selection(T))
    j = 12
    f = w.f[j - 1]
    assert f == pytest.approx(j / (N * DT))
    amplitude, power = transform(3.0 * np.cos(2 * np.pi * f * (T - w.middle) + 0.7), w)
    assert amplitude[0, j - 1] == pytest.approx(3.0 * np.exp(0.7j), rel=2e-4)       # the trend takes a little of it
    assert power[0, j - 2:j + 1] == pytest.approx(np.array([9 / 12, 9 / 3, 9 / 12]), rel=2e-3)
    assert power.sum() == pytest.approx(9 / 2, rel=1e-3)


def test_a_constant_and_a_trend_have_no_oscillation():
    w = periods.windows(T, selection(T))
    amplitude, power = transform(2.5e2 + 3e-5 * (T - T[0]), w)
    assert np.abs(amplitude).max() < 1e-11 * 2.5e2


def test_power_adds_up_to_the_variance():
    """Parseval, for the detrended and tapered series, whose mean is what is left out."""
    x = np.random.default_rng(1).normal(size=N)
    w = periods.windows(T, selection(T))
    h = periods.taper(N)
    y = h * (x - np.polyval(np.polyfit(T - T[0], x, 1), T - T[0]))
    _, power = transform(x, w)
    assert power.sum() == pytest.approx(((y ** 2).sum() - y.sum() ** 2 / N) / (h ** 2).sum(), rel=1e-12)
    both = periods.windows(T, selection(T, domain="spectral"))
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
    other = power[0][(w.f * sense < 0) & (np.abs(w.f) > 3 / (N * DT))]        # the slowest have what the trend took
    assert other.max() < 1e-6 * power.max()


def test_between_two_frequencies_the_slice_is_exact():
    """A slice may lie between the frequencies of the window: it is the transform there, not a neighbour's."""
    f = 7.4 / (N * DT)
    w = periods.windows(T, selection(T, frequency=dict(role="fixed", value=f)))
    assert w.f.tolist() == [f]
    amplitude, _ = transform(np.cos(2 * np.pi * f * (T - w.middle)), w)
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


def test_what_has_no_frequencies():
    uneven = np.delete(T, 7)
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
    """Any three presses, in both domains and with any value: what the state offers, the windows accept."""
    for domain, value in (("grid", "power"), ("grid", "amplitude"), ("grid", "coherence"), ("spectral", "power")):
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
                assert wording.row_text(s, c)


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
    assert w.f.size == 125 and 1 / w.f[0] == pytest.approx(250 * 21081.6, rel=1e-4)
    assert wording.title(s) and all(wording.row_text(s, c) for c in s.coords())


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
    s.value["frequency"] = 5 * s.slowest()
    s.step("frequency", 1)
    assert s.frequency() == pytest.approx(6 * s.slowest())
    s.step("frequency", -10)
    assert s.frequency() == pytest.approx(s.slowest())
    s.set_domain("spectral")
    s.value["frequency"] = s.slowest()
    s.step("frequency", -1)
    assert s.frequency() == pytest.approx(-s.slowest()), "there is no 0"
    for f in np.linspace(0, 1, 23):
        s.set_frac("frequency", f)
        assert abs(s.frequency()) >= s.slowest() and s.frac("frequency") == pytest.approx(f, abs=1 / s.states)


def test_the_axis_has_a_cell_to_each_frequency_and_round_periods():
    s = State(W5)
    s.set_frequency(True)
    s.set_role("frequency", "x")
    s.spec_value = "power"
    lay = display.build(W5, s.selection(), 948, 474)
    assert lay["x"]["positions"].size == W5.times.size // 2 and lay["log"] and not lay["phase"]
    assert set(range(W5.times.size // 2)) >= set(lay["ix"].tolist()) and lay["ix"].min() == 0
    names = [t for _, t in display.ticks(lay["x"], 948)]
    assert {"10 d", "1 d", "5 h"} <= set(names) and "20 d" not in names
    at = [x for x, _ in display.ticks(lay["x"], 948)]
    assert np.diff(at).min() >= 38
    s.set_domain("spectral")
    s.set_role("frequency", "y")
    spec = display.build(W5, s.selection(), 948, 474)["y"]
    assert spec["signed"] and spec["range"][0] == pytest.approx(-spec["range"][1]) and (np.diff(spec["edges"]) > 0).all()


def test_the_dial_shows_a_narrow_peak():
    f = np.arange(1, 301) / 300.0
    v = np.where(np.arange(300) == 217, 5.0, 0.01)
    mask = display.dial(f, v, 100, 15, lambda a: a)
    assert mask.shape == (15, 100) and mask[0].max() == 255 and mask[0].argmax() == int(f[217] * 100)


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
    assert s.spec_value == "power"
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
    assert main(["viewer", str(EXAMPLES / "W5.trop"), "--quantity", "zeta", "--slice", "frequency=5d", "--mean", "time=48:-1"]) == 0
    sel = seen["state"].selection()
    assert sel["frequency"] == dict(role="fixed", value=pytest.approx(1 / (5 * DAY))) and sel["value"] == "amplitude"
    assert sel["time"] == dict(role="reduce", op="mean", first=48, last=360) and sel["latitude"] == dict(role="y")


def test_the_command_line_opens_a_spectrogram(seen):
    assert main(["viewer", str(EXAMPLES / "W5.trop"), "--quantity", "zeta", "--x", "time", "--y", "frequency=6h:3d", "--window",
                 "4d", "--slice", "latitude=50", "--value", "power"]) == 0
    s = seen["state"]
    sel = s.selection()
    assert sel["window"] == 96 and sel["time"]["role"] == "x" and s.role["longitude"] == "slice"
    assert (sel["frequency"]["first"], sel["frequency"]["last"]) == (pytest.approx(1 / (3 * DAY)), pytest.approx(1 / (6 * HOUR)))


def test_the_command_line_opens_coherence_and_waves(seen):
    run = ["viewer", str(EXAMPLES / "W5.trop"), "--quantity", "zeta"]
    assert main([*run, "--slice", "frequency=2d", "--value", "coherence", "--point", "45,-90", "--window", "4d"]) == 0
    assert seen["state"].selection()["reference"] == dict(latitude=dict(value=45.0), longitude=dict(value=-90.0))
    assert main([*run, "--x", "order", "--sum", "degree", "--slice", "frequency=-2d"]) == 0
    assert seen["state"].selection()["frequency"]["value"] == pytest.approx(-1 / (2 * DAY))


@pytest.mark.parametrize("words, why", [
    (["--slice", "frequency=fast"], "not a period"), (["--slice", "frequency=1h"], "tell periods of"),
    (["--slice", "frequency=-2d"], "has a sense"), (["--window", "2d"], "give frequency a role"),
    (["--mean", "frequency"], "use --sum frequency"), (["--quantity", "terrain", "--x", "frequency"], "does not change"),
    (["--x", "frequency", "--window", "2h"], "saved states: it can have"), (["--value", "power"], "of a spectrum"),
    (["--x", "frequency", "--point", "1,2"], "add --value coherence"),
    (["--x", "frequency", "--value", "coherence", "--point", "north"], "LATITUDE,LONGITUDE"),
    (["--sum", "frequency", "--value", "magnitude"], "taken of power"),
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
