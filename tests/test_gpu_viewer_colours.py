"""The maps of values to colours: what each quantity has, and the properties that make a map readable (no GPU)."""
from __future__ import annotations

import numpy as np
import pytest

from tropoi.representation.visual.gpu_viewer import contours, display, theme
from tropoi.representation.visual.gpu_viewer.catalog import QUANTITIES
from tropoi.representation.visual.gpu_viewer.theme import MAPS, MASKED, PALE, PLOT, SIZE, THEMES, VOID, channels, colour_map, oklab, pixel, rgb

SEQUENTIAL = ("temperature", "magnitude", "mass", "elevation")


@pytest.fixture(params=THEMES, autouse=True)
def worn(request):
    """Every property holds in every theme, if in that theme's direction."""
    with theme.using(request.param):
        yield request.param


def lab(name):
    return oklab(channels(colour_map(name)))


def argument(radians):
    """The colour engine.present_phase takes for an argument: it has it in degrees from -180 to 180."""
    degrees = np.degrees(np.angle(np.exp(1j * np.asarray(radians, dtype=float))))
    return colour_map("argument")[(((degrees + 180) / 360) % 1 * SIZE).astype(int)]


def test_oklab_gives_the_published_values_of_white_and_red():
    """https://bottosson.github.io/posts/oklab/ and CSS Color 4, section 9: white is (1, 0, 0), red (0.62796, 0.22486, 0.12585)."""
    np.testing.assert_allclose(oklab([[255, 255, 255], [255, 0, 0]]), [[1, 0, 0], [0.62796, 0.22486, 0.12585]], atol=2e-4)


@pytest.mark.parametrize("name", MAPS)
def test_a_map_is_a_table_of_opaque_colours(name):
    table = colour_map(name)
    assert table.shape == (SIZE,) and table.dtype == np.uint32 and (table >> 24 == 255).all()


def test_every_quantity_has_the_map_of_its_kind():
    kinds = dict(temperature="temperature", surface_temperature="temperature", ground_temperature="temperature", terrain="elevation",
                 ln_ps="mass", surface_pressure="mass", pressure="mass", density="mass", layer_depth="mass", geopotential="mass",
                 free_surface_geopotential="mass", wind_speed="magnitude", kinetic_energy="magnitude",
                 eddy_kinetic_energy="magnitude", thickness="magnitude", eddy_temperature_variance="magnitude", lw_up="magnitude",
                 lw_down="magnitude", sw_up="magnitude", sw_down="magnitude", sw_down_direct="magnitude")
    for q in QUANTITIES.values():
        same = q.id.removeprefix("external_")
        assert q.signed == (same not in kinds), q.id           # those about zero have the diverging map
        assert q.signed or q.colours == kinds[same], q.id


@pytest.mark.parametrize("name", SEQUENTIAL)
def test_a_greater_value_is_lighter_and_on_paper_a_greater_amount_darker(name, worn):
    light = lab(name)[:, 0] * (-1 if (worn, name) == ("plate", "magnitude") else 1)
    assert (np.diff(light[::8]) > 0).all() and light[0] < light[-1]


def test_zero_is_the_neutral_colour_and_the_two_signs_differ_in_hue_not_in_lightness():
    v, away = lab("signed"), 1 if theme.current() == "night" else -1              # from the dark of the page, or from near white
    middle, red, blue = v[SIZE // 2 - 1:SIZE // 2 + 1], v[SIZE // 2:], v[:SIZE // 2][::-1]
    assert np.hypot(*middle[:, 1:].T).max() < np.hypot(*v[[0, -1], 1:].T).min() and (away * np.diff(red[::8, 0]) > 0).all()
    assert (red[8:, 2] > 0).all() and (blue[8:, 2] < 0).all()
    assert np.abs(red[:, 0] - blue[:, 0]).max() < np.ptp(red[:, 0]) / 8          # a tick apart at most
    # with unequal limits zero keeps it
    part = contours.centred(colour_map("signed"), -1.0, 3.0)
    assert contours.colour(part, 0.0, -1.0, 3.0) in colour_map("signed")[SIZE // 2 - 2:SIZE // 2 + 2]


def test_the_argument_is_red_at_zero_green_at_a_third_and_blue_at_two_thirds_of_a_turn():
    colours = channels(argument([0, 2 * np.pi / 3, 4 * np.pi / 3]))
    assert colours.argmax(1).tolist() == [0, 1, 2]
    hue = np.degrees(np.arctan2(*oklab(colours)[:, :0:-1].T)) % 360
    np.testing.assert_allclose(hue, [29, 143, 264], atol=1.5)                    # one entry of the table is 1.4 degrees
    turn = channels(argument(np.linspace(0, 2 * np.pi, SIZE, endpoint=False)))
    light = oklab(turn)[:, 0]
    assert np.ptp(light) < 0.01, "one lightness, to the rounding of a colour"
    step = np.linalg.norm(np.diff(np.vstack([oklab(turn), oklab(turn[:1])]), axis=0), axis=1)
    assert step[-1] <= step[:-1].max(), "no seam where the turn closes"


def test_weak_power_recedes_into_the_plot_and_the_strongest_is_a_magnitude(worn):
    first, last = channels(colour_map("power"))[[0, -1]]
    assert first.tolist() == list(rgb(PLOT)) if worn != "plate" else oklab(first)[0] > 0.95
    assert last.tolist() == channels(colour_map("magnitude"))[-1].tolist()


def test_what_has_no_value_has_a_colour_of_its_own():
    """Neither a masked sample nor a place without one looks like a value, a weak one above all, or like the other."""
    for role in (MASKED, VOID):
        assert all(pixel(role) not in colour_map(k) for k in MAPS if k != "argument")
    assert pixel(MASKED) != pixel(VOID)


def test_one_family_of_colours_is_of_one_kind_of_quantity():
    """Amounts and masses, both blue once: the colours of the one are far from any of the other, as steps of value go."""
    a, b = lab("magnitude"), lab("mass")
    step = np.linalg.norm(np.diff(a[::16], axis=0), axis=1).mean()
    assert np.linalg.norm(a[:, None] - b[None], axis=-1).min(1).mean() > step


@pytest.mark.parametrize("name, dark", [(k, d) for k, d in (("signed", dict(plate=True, instrument=True)), ("magnitude", dict(plate=True)),
                                                            ("temperature", {}), ("mass", {}), ("elevation", {}))])
def test_lines_stand_out_from_zero_or_the_least_value(name, dark, worn):
    least = colour_map(name)[SIZE // 2 if name == "signed" else 0]
    assert (contours.ink(least) == contours.BLACK) == dark.get(worn, False)


def test_a_theme_is_left_as_it_was_found(worn):
    with pytest.raises(KeyError), theme.using("plate"):
        raise KeyError
    assert theme.current() == worn
    with pytest.raises(ValueError, match="no such theme"):
        theme.use("sepia")
    assert all(set(roles) == set(THEMES["night"]) for roles in THEMES.values())


def test_the_key_of_complex_values_runs_from_the_pale_ground_to_each_hue():
    hues = argument([0, 2 * np.pi / 3, 4 * np.pi / 3])
    key = display.phase_key(hues, 400)
    assert key.shape == (400, 3)
    assert np.abs(channels(key[0]) - channels(pixel(PALE))).max() <= 1 and np.abs(channels(key[-1]) - channels(hues)).max() <= 1
