"""The lines over the GPU viewer's maps: what each quantity draws, where, and in which unit (no GPU)."""
from types import SimpleNamespace

import numpy as np
import pytest

from tropoi.representation.visual.gpu_viewer import overlays
from tropoi.representation.visual.gpu_viewer.overlays import CONTOURS, LINES, STREAMLINES


def map_of(quantity, **roles):
    return dict(dict(quantity=quantity, time=dict(role="fixed", index=0), vertical=dict(role="fixed", level=3),
                     latitude=dict(role="y"), longitude=dict(role="x")), **roles)


def test_each_quantity_has_its_own_lines():
    assert {q: line.kind for q, line in LINES.items()} == dict(
        zeta=CONTOURS, delta=STREAMLINES, geopotential=CONTOURS, free_surface_geopotential=CONTOURS,
        ln_ps=CONTOURS, pressure=CONTOURS, wind_speed=STREAMLINES,
        **dict.fromkeys(("u", "v", "sigma_dot", "omega", "vertical_velocity"), STREAMLINES), **dict.fromkeys(overlays.PLANES, CONTOURS))
    assert LINES["wind_speed"].draws == ("u", "v") and LINES["delta"].draws == ("u_div", "v_div")


def test_lines_are_for_maps_and_the_wind_has_no_extremes():
    top = dict(role="reduce", op="max")
    assert not overlays.refusal("zeta", map_of("zeta"))
    assert not overlays.refusal("zeta", map_of("zeta", latitude=dict(role="x"), longitude=dict(role="y")))
    assert not overlays.refusal("wind_speed", map_of("wind_speed", time=dict(role="reduce", op="mean")))
    assert "maps" in overlays.refusal("zeta", map_of("zeta", latitude=dict(role="fixed", value=0.0)))
    assert "maps" in overlays.refusal("zeta", map_of("zeta", domain="spectral"))
    assert "max" in overlays.refusal("wind_speed", map_of("wind_speed", vertical=top))
    assert not overlays.refusal("geopotential", map_of("geopotential", time=top))    # contours of the field shown
    assert overlays.refusal("temperature", map_of("temperature"))


@pytest.mark.parametrize("quantity, high, value, unit, shown", [
    ("geopotential", 9e4, 98066.5, "km", 10.0),
    ("free_surface_geopotential", 6e4, 49033.25, "km", 5.0),
    ("ln_ps", 1.02e5, 1.0e5, "hPa", 1000.0),
    ("ln_ps", 9.2e6, 9.2e6, "bar", 92.0),
])
def test_contours_are_labelled_in_physical_units(quantity, high, value, unit, shown):
    factor, name = overlays.contour_unit(quantity, SimpleNamespace(gravity=9.80665), high)
    assert name == unit and value * factor == pytest.approx(shown)


def test_interval_is_round_and_a_uniform_field_has_none():
    assert overlays.interval(4.99, 5.98) == 0.1
    assert overlays.interval(944.0, 1026.0) == 10.0
    assert overlays.interval(3.0, 3.0) == 0.0


def test_seeds_are_fixed_uniform_on_the_map_and_share_no_latitude():
    s = overlays.seeds()
    assert np.array_equal(s, overlays.seeds()) and s.shape == (overlays.SEEDS, 2)
    assert np.unique(s[:, 1]).size == len(s)
    assert np.abs(s[:, 1]).max() < 89 and s[:, 0].min() >= -180 and s[:, 0].max() < 180
    count, *_ = np.histogram2d(s[:, 0], s[:, 1], bins=(6, 5), range=((-180, 180), (-88, 88)))
    assert count.min() >= 13 and count.max() <= 17                  # 15 in each cell on average
