"""Surfaces of constant pressure in the GPU viewer: the levels read, the state and the axes, without a GPU.

The values and masks are compared with ``diagnostics.pe_surfaces`` on the GPU by
``tools/spectral_gpu_viewer/check_surfaces.py``.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tropoi.representation.diagnostics.pe_surfaces import level_sigma_positions
from tropoi.representation.visual.gpu_viewer import display, surfaces, wording
from tropoi.representation.visual.gpu_viewer.archive import describe
from tropoi.representation.visual.gpu_viewer.catalog import QUANTITIES, has_vertical
from tropoi.representation.visual.gpu_viewer.controls import Controls
from tropoi.representation.visual.gpu_viewer.figures import pressure_text
from tropoi.representation.visual.gpu_viewer.opening import Opening
from tropoi.representation.visual.gpu_viewer.state import State
from tropoi.spatial.sigma_coordinate import SigmaGrid
from tropoi.spatial.transforms.host_synthesis import synthesize_latlon

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
#: extremes of ln pₛ as the engine gives them, one pair per saved state (about those of the run)
LOW, HIGH = np.full(25, np.log(94700.0)), np.full(25, np.log(102200.0))


@pytest.fixture(scope="module")
def ben2():
    return describe(EXAMPLES / "THAI-Ben2-3d.trop")


@pytest.fixture
def s(ben2):
    s = State(ben2)
    s.know_ps(LOW, HIGH)
    return s


def test_it_needs_no_cupy():
    code = "import sys; sys.modules['cupy'] = None\nfrom tropoi.representation.visual.gpu_viewer import surfaces\n"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# -- the levels read -------------------------------------------------------------------

def test_the_levels_stand_where_the_reference_puts_them(ben2):
    context = SimpleNamespace(sigma=SigmaGrid(tuple(ben2.interfaces)))
    assert np.array_equal(np.exp(surfaces.positions(ben2)), np.exp(np.log(level_sigma_positions(context))))


@pytest.mark.parametrize("L", [1, 5, 22, 42])
def test_no_place_is_farther_from_the_grid_than_it_says(L):
    lat, lon, d = surfaces.sampling(L)
    assert L * d <= 0.5 and lat[0] == -90 and lat[-1] == 90
    step = np.radians(max(np.diff(lat).max(), np.diff(lon).max(), lon[0] + 360 - lon[-1]))
    assert step / np.sqrt(2) <= d * (1 + 1e-12)           # the middle of a cell, on the equator


@pytest.mark.parametrize("seed", range(6))
def test_the_bounds_hold_between_the_nodes(seed):
    rng, L = np.random.default_rng(seed), 9
    lm = np.tril(rng.normal(size=(L + 1, L + 1)) + 1j * rng.normal(size=(L + 1, L + 1)))
    if seed % 2:                                          # one steep degree: the hardest case
        lm[:-1] = 0
    lm[:, 0] = lm[:, 0].real
    lat, lon, d = surfaces.sampling(L)
    f = synthesize_latlon(lm, lat, lon)
    low, high = surfaces.log_ps_bounds(f.min(), f.max(), L, d)
    fine = synthesize_latlon(lm, np.linspace(-90, 90, 361), np.arange(-180, 180, 0.5))
    assert low <= fine.min() and fine.max() <= high


def test_the_window_holds_every_pair_of_levels(ben2):
    x, rng = surfaces.positions(ben2), np.random.default_rng(1)
    for _ in range(300):
        low = np.log(9e4) + rng.uniform(-0.5, 0.5)
        high = low + rng.uniform(0, 1.5)
        log_p = np.sort(rng.uniform(x[0] + low - 0.5, high + 0.5, size=rng.integers(1, 4)))
        first, count = surfaces.window(x, log_p, low, high)
        assert count >= 2 and 0 <= first and first + count <= x.size
        d = (log_p[:, None] - np.linspace(low, high, 60)).ravel()
        d = d[(d >= x[0]) & (d <= x[-1])]
        k = np.clip(np.searchsorted(x, d, side="right") - 1, 0, x.size - 2)
        assert ((k >= first) & (k + 1 < first + count)).all()


def test_every_quantity_on_levels_is_interpolated_or_refused_with_a_reason(ben2):
    for q in QUANTITIES.values():
        if q.listed and q.grid is None and has_vertical(ben2, q):
            assert (q.id in surfaces.PARTS) != (q.id in surfaces.WHY_NOT), q.id
            assert bool(surfaces.refusal(ben2, q.id)) == (q.id in surfaces.WHY_NOT)
    assert surfaces.refusal(describe(EXAMPLES / "W5.trop"), "geopotential")


def test_round_pressures():
    got = surfaces.round_pressures(180.0, 1200.0)
    assert got.tolist() == [180, 200, 250, 300, 400, 500, 600, 700, 800, 900, 1000, 1200]


# -- the state -------------------------------------------------------------------------

def test_the_slice_stays_at_its_level(s):
    sigma = s.value["vertical"]
    assert s.set_vertical("pressure") == "" and s.info.vertical == "pressure"
    assert s.value["vertical"] == pytest.approx(sigma * np.sqrt(94700.0 * 102200.0))
    assert s.selection()["vertical"] == dict(role="fixed", pressure=s.value["vertical"])
    s.set_vertical("σ")
    assert s.value["vertical"] == pytest.approx(sigma) and "sigma" in s.selection()["vertical"]


def test_only_pressures_the_run_has(s, ben2):
    s.set_vertical("pressure")
    x = np.exp(surfaces.positions(ben2))
    s.set_frac("vertical", 0.0)
    assert s.value["vertical"] == pytest.approx(x[0] * 94700)
    s.set_frac("vertical", 1.0)
    assert s.value["vertical"] == pytest.approx(x[-1] * 102200)
    s.step("vertical", -1)
    assert s.value["vertical"] == pytest.approx(9e4)                 # a round one


def test_vorticity_stays_on_sigma_and_the_choice_comes_back(s):
    s.set_vertical("pressure")
    p = s.value["vertical"]
    for qid in ("zeta", "delta", "pressure"):
        s.set_quantity(qid)
        assert s.info.vertical == "σ" and s.vertical_choices() == ("σ",)
        assert s.value["vertical"] == pytest.approx(p / s.ps[2])
        assert "stays on them" in s.set_vertical("pressure") or qid == "pressure"
    s.set_quantity("u")
    assert s.info.vertical == "pressure" and s.value["vertical"] == pytest.approx(p)
    s.set_quantity("surface_pressure")
    assert s.vertical_choices() == () and s.role["vertical"] == "none"
    s.set_quantity("ground_temperature")
    assert s.info.vertical == "depth" and s.vertical_choices() == ("depth",)


def test_a_spectrum_is_on_sigma(s):
    s.set_vertical("pressure")
    p = s.value["vertical"]
    s.set_domain("spectral")
    assert s.info.vertical == "σ" and s.value["vertical"] == pytest.approx(p / s.ps[2]) and s.set_vertical("pressure")
    s.set_domain("grid")
    assert s.info.vertical == "pressure" and s.value["vertical"] == pytest.approx(p)


def test_a_reduction_over_the_column_becomes_a_slice(s):
    s.set_role("vertical", "max")
    s.set_vertical("pressure")
    assert s.role["vertical"] == "slice"
    for b in ("mean", "min", "max"):
        assert not s.allowed("vertical", b)[0] and s.set_role("vertical", b)
    s.mass = True
    s.set_role("longitude", "mean")
    assert "weighting" not in s.selection()


def test_the_next_run_keeps_the_choice_when_it_can(s, ben2):
    s.set_vertical("pressure")
    new = State(ben2)
    new.know_ps(LOW, HIGH)
    new.keep(s)
    assert new.info.vertical == "pressure"
    unknown = State(ben2)
    unknown.keep(s)
    assert unknown.info.vertical == "σ"


def test_the_picker_asks_for_the_surface_pressure_once(ben2):
    asked = []
    st = dict(state=State(ben2), disp={}, interp=False, lines=False, msg="", pending=None, edit=None, carry=None)
    c = Controls(st, SimpleNamespace(log_ps=lambda: (asked.append(1), (LOW, HIGH))[1], rearrange=lambda: None))
    c.click("vertical:pressure")
    assert c.s.info.vertical == "pressure" and c.disp()["mode"] == "sweep"
    c.show_quantity("geopotential")
    assert c.disp()["mode"] == "frame"                    # over all pressures its height hides the pattern
    c.click("vertical:σ")
    assert c.disp()["mode"] == "sweep"
    c.key("Z")
    assert c.s.info.vertical == "pressure" and asked == [1]


# -- axes and words --------------------------------------------------------------------

@pytest.mark.parametrize("scale", ["linear", "log"])
def test_an_axis_of_pressure(s, scale):
    s.set_vertical("pressure")
    s.set_role("vertical", "y")
    s.set_role("latitude", "x")
    sel = s.selection()
    assert sel["vertical"] == dict(role="y", along="pressure") and surfaces.on_pressure(sel)
    lay = display.build(s.info, sel, 300, 200, sigma_scale=scale)
    p, levels = lay["points"]["vertical"], s.info.full_levels
    assert p.size == 200 and levels[0] < p[0] < p[-1] < levels[-1] and (np.diff(p) > 0).all()
    assert lay["iy"][0] == 199 and lay["iy"][-1] == 0     # the greatest pressure at the bottom
    texts = [t for _, t in display.ticks(lay["y"], 200)]
    assert {"200", "400"} <= set(texts) if scale == "linear" else {"1", "10", "100"} <= set(texts)
    assert "hPa" in wording.axis_note(lay["y"]) and "smooth" not in lay


def test_a_mean_costs_every_state_and_its_levels(s):
    s.set_role("time", "mean")
    sel = s.selection()
    full = display.axis_counts(s.info, sel, dict(x=948, y=474))
    s.set_vertical("pressure")
    counts = display.axis_counts(s.info, s.selection(), dict(x=948, y=474))
    assert full == dict(latitude=474, longitude=948)
    assert counts["latitude"] * counts["longitude"] * 25 * 3 <= display.DEFAULT_BUDGET


def test_the_words_say_the_order(s):
    s.set_vertical("pressure")
    s.value["vertical"] = 25000.0
    assert "250 hPa" in wording.description(s, None) and "first" not in wording.description(s, None)
    s.set_role("time", "mean")
    assert wording.description(s, None).endswith("interpolated first, then averaged")
    assert pressure_text(1.9, 1e5) == "0.019 hPa" and pressure_text(101325, 1e5) == "1013 hPa"
    assert pressure_text(2.5e6, 1e7) == "25 bar"


# -- the command line ------------------------------------------------------------------

@pytest.mark.parametrize("text", ["250hPa", "25000", "0.25bar", "25kPa", "25000Pa"])
def test_it_opens_on_a_pressure(s, text):
    Opening.of("u", slice=[f"pressure={text}"]).apply(s)
    assert s.info.vertical == "pressure" and s.value["vertical"] == pytest.approx(25000.0)


def test_it_opens_on_an_axis_of_pressure(s):
    Opening.of("u", x=["latitude"], y=["pressure"], mean=["longitude"]).apply(s)
    assert s.role == dict(time="slice", vertical="y", latitude="x", longitude="reduce")
    assert s.selection()["vertical"] == dict(role="y", along="pressure")


@pytest.mark.parametrize("quantity, options, why", [
    ("zeta", dict(slice=["pressure=250hPa"]), "stays on them"),
    ("u", dict(slice=["pressure=2000hPa"]), "has values from"),
    ("u", dict(slice=["pressure=high"]), "not a pressure"),
    ("u", dict(mean=["pressure"]), "no reduction over pressure"),
    ("u", dict(slice=["pressure=250hPa", "vertical=0.3"]), "name one or the other"),
    ("kinetic_energy", dict(x=["degree"], slice=["pressure=250hPa"]), "belong to σ"),
])
def test_what_it_cannot_open_on(s, quantity, options, why):
    with pytest.raises(ValueError, match=why):
        Opening.of(quantity, **options).apply(s)
