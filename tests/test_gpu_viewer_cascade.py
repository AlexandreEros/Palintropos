"""The logarithmic wavenumber axes and the panels of the energy by degree, without a window or a GPU."""
from __future__ import annotations

import math
from types import SimpleNamespace as NS

from dataclasses import replace

import numpy as np
import pytest

from tropoi.representation.diagnostics.energy_flux import energy_flux, energy_transfer
from tropoi.representation.visual.gpu_viewer.clock import Clock, Sky
from tropoi.representation.visual.gpu_viewer import cascade, display
from tropoi.representation.visual.gpu_viewer.archive import triangle
from tropoi.representation.visual.gpu_viewer.theme import BACKGROUND, PLOT, pixel

DAY, RADIUS = 86400.0, 6.37122e6


def sel(quantity="kinetic_energy", **kw):
    return {**dict(domain="spectral", quantity=quantity, value="power", scale="log", time=dict(role="fixed", index=3.0),
                   vertical=dict(role="none"), degree=dict(role="x"), order=dict(role="reduce", op="sum")), **kw}


def axis(L, quantity="kinetic_energy", c="degree"):
    return display.axis_spec(NS(l_max=L), sel(quantity), c)


# -- the axes --------------------------------------------------------------------------
@pytest.mark.parametrize("L", [1, 10, 22, 63, 170])
def test_a_wavenumber_axis_is_logarithmic_with_a_cell_for_zero(L):
    for c, quantity in (("degree", "temperature"), ("order", "temperature"), ("order", "kinetic_energy")):
        sp = axis(L, quantity, c)
        assert np.allclose(np.diff(sp["display"][1:]), np.diff(np.log(np.arange(1, L + 1))))
        assert (np.diff(sp["edges"]) > 0).all() and sp["edges"].size == L + 2
        assert ((sp["edges"][:-1] < sp["display"]) & (sp["display"] < sp["edges"][1:])).all()
        assert sp["range"] == (sp["edges"][0], sp["edges"][-1]) and sp["apart"] == 1
        cells = display.pixel_map(sp, 948)
        assert cells[0] == 0 and cells[-1] == L and (np.diff(cells) >= 0).all(), "0 is on the axis, not dropped"


def test_the_energy_has_no_degree_zero():
    sp = axis(63)
    cells = display.pixel_map(sp, 948)
    assert cells.min() == 1 and sp["range"][0] == sp["edges"][1] and sp["apart"] == 1   # nothing leads to it
    assert "0" not in [t for _, t in display.ticks(sp, 948)]


def test_the_line_does_not_reach_from_zero_to_one():
    lay = display.build(NS(l_max=22, gridded=False, times=np.arange(5.0), nlev=0), sel("temperature"), 948, 474)
    assert lay["kind"] == "line" and lay["apart"] == 1


@pytest.mark.parametrize("L, npx", [(5, 948), (22, 474), (63, 948), (170, 948)])
def test_ticks_stand_on_their_numbers_and_apart(L, npx):
    sp = axis(L, "temperature")
    ticks = display.ticks(sp, npx)
    d0, d1 = sp["range"]
    for x, text in ticks:
        assert x == pytest.approx((sp["display"][int(text)] - d0) / (d1 - d0) * npx)
    assert {"0", "1"} <= {t for _, t in ticks} and min(np.diff([x for x, _ in ticks])) >= 26


@pytest.mark.parametrize("L, radius", [(63, RADIUS), (22, 5.798e6), (10, 1.0e5)])
def test_wavelengths_stand_at_two_pi_a_over_n(L, radius):
    sp = axis(L)
    ticks = display.wavelength_ticks(sp, 948, radius)
    d0, d1 = sp["range"]
    assert len(ticks) >= 3
    for x, text in ticks:
        n = math.exp(d0 + x / 948 * (d1 - d0))
        assert 2 * math.pi * radius / n / 1e3 == pytest.approx(float(text.replace("\u2009", "")))


# -- the panels ------------------------------------------------------------------------
def test_which_selections_have_panels():
    assert set(cascade.panels(sel(), 474)) == {"values", "flux", "run"}
    assert set(cascade.panels(sel("temperature"), 474)) == {"values"}
    assert set(cascade.panels(sel(order=dict(role="fixed", value=2)), 474)) == {"values"}
    assert set(cascade.panels(sel(order=dict(role="reduce", op="max")), 474)) == {"values"}
    assert not cascade.panels(sel(order=dict(role="y")), 474), "a triangle is one picture"
    assert not cascade.panels(sel(time=dict(role="y", first=0, last=3)), 474)
    assert not cascade.panels(sel(degree=dict(role="y")), 474)


@pytest.mark.parametrize("ph", [474, 700, 1000])
def test_the_panels_share_the_plot(ph):
    boxes = sorted(cascade.panels(sel(), ph).values())
    assert boxes[0][0] == cascade.HEAD and sum(boxes[-1]) == ph
    assert all(a + h + 20 <= b for (a, h), (b, _) in zip(boxes, boxes[1:])), "room for a line of text between them"


def test_the_earlier_lines_are_the_nearest_saved_states():
    hourly, spec = np.arange(0, 15 * 24 + 1) * 3600.0, cascade.Earlier()
    assert spec.groups(hourly, 240, DAY) == [[240 - 24 * k] for k in range(7, 0, -1)]
    assert spec.groups(hourly, 60, DAY) == [[12], [36]] and spec.groups(hourly, 0, DAY) == []
    assert spec.groups(np.arange(6) * 5 * DAY, 3, DAY) == [[2]], "saved every five days: each state once"
    assert spec.groups(np.array([0.0]), 0, DAY) == []
    assert replace(spec, on=False).groups(hourly, 240, DAY) == []


def test_an_earlier_mean_takes_every_state_of_its_interval_once():
    hourly, spec = np.arange(0, 15 * 24 + 1) * 3600.0, cascade.Earlier(count=3, mean=True)
    groups = spec.groups(hourly, 240, DAY)
    assert groups == [list(range(168, 192)), list(range(192, 216)), list(range(216, 240))]
    assert spec.groups(hourly, 60, DAY) == [list(range(12, 36)), list(range(36, 60))], "an interval cut by the start is left out"


def test_the_earlier_lines_say_what_they_are():
    day = Clock(Sky(day=527040.0))
    spec = cascade.Earlier()
    assert spec.spacing(day, 3600.0) == 527040.0 and spec.spacing(Clock(), 3600.0) == 3600.0
    assert spec.text(day, 3600.0, 7) == "Faint: 7 earlier states, 1 sidereal d apart"
    assert spec.text(day, 3600.0, 2) == "Faint: 2 earlier states, 1 sidereal d apart (2 of 7 in the run)"
    assert spec.text(day, 3600.0, 0) == "No saved state lies 1 sidereal d before this one"
    mean = cascade.Earlier(count=3, every=12.0, unit="h", mean=True)
    assert mean.spacing(day, 1.0) == 43200.0 and mean.text(day, 1.0, 3) == "Faint: means over each of the 3 intervals of 12 h before"


def test_the_guides_have_the_slopes_they_name():
    sp, npx, h, lims = axis(63), 948, 220, (-6.0, 2.5)
    lines = cascade.guides(sp, npx, h, lims)
    d0, d1 = sp["range"]
    logn = (d0 + (np.arange(npx) + 0.5) / npx * (d1 - d0)) / math.log(10)
    for (slope, name), (text, y) in zip(cascade.SLOPES, lines):
        there = ~np.isnan(y)
        assert text == name and there.sum() > 100
        assert np.polyfit(logn[there], y[there] / h * (lims[1] - lims[0]), 1)[0] == pytest.approx(slope)


def test_both_flux_panels_use_the_same_two_colours_and_scale():
    L, h = 10, 81
    cells = display.pixel_map(axis(L), 948)
    flux = np.zeros(L + 1)
    flux[3], flux[7], flux[8] = -1.0, 1.0, 0.25
    picture = cascade.bars(flux, 1.0, cells, h)
    down, up = pixel(cascade.DOWNSCALE), pixel(cascade.UPSCALE)
    col = {n: picture[:, np.flatnonzero(cells == n)[3]] for n in range(1, L + 1)}
    assert (col[7][h // 2 + 1:-4] == down).all() and not (col[7][:h // 2] == down).any(), "to smaller scales: above zero"
    assert (col[3][4:h // 2] == up).all() and not (col[3][h // 2 + 1:] == up).any()
    assert (col[8] == down).sum() == pytest.approx((col[7] == down).sum() / 2, abs=1.5), "a quarter of the flux is half as high"
    info = NS(times=np.arange(3) * DAY, gridded=False)
    run = np.stack([flux, np.full(L + 1, np.nan), -flux])
    table = cascade.history(run, 1.0, cells, info, 30)
    at = [np.flatnonzero(cells == n)[3] for n in (3, 7, 5)]
    assert list(table[2, at]) == [up, down, pixel(PLOT)] and list(table[27, at[:2]]) == [down, up], "time upwards"
    assert (table[15] == pixel(BACKGROUND)).all(), "not computed yet"
    assert cascade.scaled(-0.25, 1.0) == -0.5 and (cascade.scaled(np.zeros(3), 0.0) == 0).all()


def test_the_run_is_marked_at_the_time_shown():
    info = NS(times=np.arange(11) * DAY, gridded=False)
    assert cascade.marks(sel(time=dict(role="fixed", index=5.0)), info, 110) == [55]
    a, b = cascade.marks(sel(time=dict(role="reduce", op="mean", first=0, last=10)), info, 110)
    assert a == 5 and b == 105


# -- the flux --------------------------------------------------------------------------
class Device(np.ndarray):
    def get(self):
        return np.asarray(self)


@pytest.fixture
def arch():
    L, S, K = 8, 5, 3
    _, tl, tm = triangle(L)
    rng = np.random.default_rng(1)
    A = (rng.normal(size=(S, K + 1, tl.size)) + 1j * rng.normal(size=(S, K + 1, tl.size))) * 1e-5
    return NS(info=NS(radius=RADIUS, vertical="σ", fields=dict(zeta=dict(row0=1)), times=np.arange(S), basis=None), L=L, tri_l=tl, tri_m=tm,
              A=A.view(Device), states=lambda row, first=0, end=None: A[first:end, row])


def plan(ts=(2,), tw=(1.0,), kl=(1,), kw=(1.0,), time=("fixed", None), vertical=("fixed", None), weights=None, functions=None):
    return NS(taps=NS(functions=functions, ts=np.array(ts), tw=np.array(tw), kl=np.array(kl), kw=np.array(kw)),
              coords=dict(time=NS(role=time[0], op=time[1], weights=weights), vertical=NS(role=vertical[0], op=vertical[1])))


def direct(arch, packed):
    z = np.zeros((arch.L + 1, arch.L + 1), complex)
    z[arch.tri_l, arch.tri_m] = packed
    return energy_flux(energy_transfer(z, radius=RADIUS))


def close(a, b):
    return np.allclose(a, b, rtol=0, atol=1e-12 * np.abs(b).max()) and np.abs(b).max() > 0


def test_a_compact_file_has_the_flux_of_its_functions_at_the_time_shown(arch):
    """Between two states the clocks are at that time: neither a blend of states nor the saved state named beside it."""
    A, W = np.asarray(arch.A), np.array([[0.2, -0.5, 1.5, 0.1, 0.4], [1.0, 0.3, 0.0, -0.7, 0.2]], np.float32)
    arch.states = lambda row, first=0, end=None, functions=None: (A[first:end] if functions is None else np.tensordot(functions, A, 1))[:, row]
    made = [direct(arch, np.tensordot(w, A, 1)[2]) for w in W]
    flux = cascade.Flux(arch)
    got = flux.at(plan(ts=(2, 3), tw=(0.5, 0.5), functions=W[:1]))
    assert close(got["now"], made[0]) and got["done"] == 0
    assert close(flux.at(plan(ts=(0,), functions=W[:1]))["now"], made[0]), "a phase of the clocks is not the state 0"
    assert close(flux.at(plan(ts=(0, 0), tw=(1, 1), time=("reduce", "mean"), functions=W))["now"], np.mean(made, axis=0))


def test_the_flux_shown_is_that_of_the_state_and_level(arch):
    flux, A = cascade.Flux(arch), np.asarray(arch.A)
    first = flux.at(plan())
    assert close(first["now"], direct(arch, A[2, 2])) and first["done"] == 1, "the state shown does not wait for the run"
    flux.at(plan())
    flux.finish()
    got = flux.at(plan())
    assert got["done"] == 5 and all(close(got["run"][t], direct(arch, A[t, 2])) for t in range(5))
    assert got["limit"] == np.abs(got["run"]).max()
    between = flux.at(plan(kl=(0, 1), kw=(0.25, 0.75)))
    assert close(between["now"], direct(arch, 0.25 * A[2, 1] + 0.75 * A[2, 2])) and between["done"] == 1


def test_a_layer_without_levels_has_a_flux(arch):
    got = cascade.Flux(arch).at(plan(kl=(), kw=()))
    assert close(got["now"], direct(arch, np.asarray(arch.A)[2, 1]))


def test_between_two_states_it_is_the_flux_of_the_blend(arch):
    A = np.asarray(arch.A)
    got = cascade.Flux(arch).at(plan(ts=(2, 3), tw=(0.5, 0.5)))["now"]
    assert close(got, direct(arch, 0.5 * (A[2, 2] + A[3, 2])))
    assert not close(got, 0.5 * (direct(arch, A[2, 2]) + direct(arch, A[3, 2])))


def test_a_time_mean_is_the_mean_of_the_fluxes_once_they_are_there(arch):
    flux, w = cascade.Flux(arch), np.array([1.0, 2.0, 1.0])
    mean = plan(ts=(1, 2, 3), tw=(1.0,) * 3, time=("reduce", "mean"), weights=w)
    assert flux.at(mean)["now"] is None
    flux.at(mean)
    flux.finish()
    A = np.asarray(arch.A)
    assert close(flux.at(mean)["now"], np.average([direct(arch, A[t, 2]) for t in (1, 2, 3)], axis=0, weights=w))


@pytest.mark.parametrize("kw, word", [(dict(vertical=("reduce", "mean")), "mean over σ"), (dict(time=("reduce", "max")), "max over time")])
def test_what_has_no_flux_says_why(arch, kw, word):
    assert word in cascade.Flux(arch).at(plan(**kw))["why"]


def test_another_level_ends_the_work_on_the_one_before(arch):
    flux = cascade.Flux(arch)
    flux.at(plan())
    old = np.full((5, arch.L + 1), np.nan)
    flux.go(flux.packed(slice(None), ((1, 1.0),)), old, np.zeros(5, bool), 0)
    assert np.isnan(old).all()
