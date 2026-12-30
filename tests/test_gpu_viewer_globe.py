"""The globe and the orbit beside the plot, without a window, a GPU or CuPy."""
from __future__ import annotations

import itertools
import math
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from tropoi.physics.insolation import illumination_from_spec
from tropoi.representation.visual.gpu_viewer import dimensions as dim
from tropoi.representation.visual.gpu_viewer import globe, wording
from tropoi.representation.visual.gpu_viewer.archive import describe
from tropoi.representation.visual.gpu_viewer.clock import sky_of
from tropoi.representation.visual.gpu_viewer.pieces import Planet
from tropoi.representation.visual.gpu_viewer.state import State

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
W5, BEN2 = (describe(EXAMPLES / f"{name}.trop") for name in ("W5", "THAI-Ben2-3d"))
SIZE = 160


def words(rgb):
    """Colours as the RGBA words of a frame."""
    r, g, b = (np.asarray(v).astype(np.uint32) for v in rgb)
    return 0xFF000000 | b << 16 | g << 8 | r


@pytest.mark.parametrize("view", [(0.0, 0.0), (18.0, 25.0), (-70.0, 130.0), (90.0, 0.0)])
def test_places_and_directions_are_each_others_inverse(view):
    lat, lon = np.meshgrid(np.linspace(-85, 85, 9), np.linspace(-170, 170, 9))
    x, y, z = globe.vector(lat, lon, view)
    assert np.allclose(x * x + y * y + z * z, 1)
    back = globe.place(x, y, z, view)
    assert np.allclose(back[0], lat) and np.allclose(back[1], lon)
    assert np.allclose(globe.vector(*view, view), (0, 0, 1)), "the view faces the eye"


def test_a_map_is_laid_where_its_places_are():
    """A picture whose red is the latitude and whose green the longitude is read off the globe again."""
    h, w = 180, 360
    lat, lon = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij")
    picture, view = words((np.rint(255 * lat), np.rint(255 * lon), np.full((h, w), 7))), (20.0, -40.0)
    for scene, pixels in ((globe.Scene(surface="map"), picture), (globe.Scene(True, "map", level=0.5), picture),
                          (globe.Scene(surface="turned"), picture.T)):
        out, wrong, seen = globe.draw(SIZE, view, scene, pixels), 0, 0
        for px, py in itertools.product(range(20, SIZE - 20, 7), repeat=2):
            there = globe.under(SIZE, scene, view, px + 0.5, py + 0.5)
            if there is None:
                continue
            seen += 1
            want = 255 * (there[0] + 90) / 180, 255 * (there[1] + 180) / 360
            wrong += np.abs(out[py, px, :2] - want).max() > 2.5
        assert seen > 100 and wrong < 0.35 * seen, "all but the pixels of the graticule"


def test_a_harmonic_has_the_zeros_of_its_degree_and_order():
    lat, lon = np.linspace(-89.9, 89.9, 4001), np.linspace(-180, 180, 4000, endpoint=False) + 0.01
    for n, m in ((0, 0), (1, 0), (5, 3), (22, 22), (63, 10), (170, 85)):
        along = globe.harmonic(n, m, lat, np.zeros_like(lat))
        assert np.count_nonzero(np.diff(np.sign(along[np.abs(along) > 1e-9]))) == n - m
        top = lat[np.abs(along).argmax()]
        around = globe.harmonic(n, m, np.full_like(lon, top), lon)
        assert np.count_nonzero(np.diff(np.sign([*around, around[0]]))) == 2 * m
        assert np.abs(globe.harmonic(n, m, lat, np.zeros_like(lat))).max() == pytest.approx(1, abs=1e-3)
    x = np.sin(np.radians(lat))
    assert np.allclose(globe.harmonic(2, 0, lat, 0 * lat), (3 * x * x - 1) / 2, atol=1e-4), "P2"


def test_a_section_stands_on_its_meridian():
    view, lon = (0.0, 0.0), 60.0
    picture = np.full((64, 128), words((10, 200, 30)), np.uint32)
    out = globe.draw(SIZE, view, globe.Scene(True, wall="meridian", longitude=lon), picture)
    green = (np.abs(out[..., :3].astype(int) - (10, 200, 30)).max(axis=-1) < 3)
    y, x = np.nonzero(green)
    R = globe.scale(SIZE, True)
    far = np.hypot(x + 0.5 - SIZE / 2, y + 0.5 - SIZE / 2) / R
    assert green.sum() > 50 and (x + 0.5 > SIZE / 2 - 1).all() and far.max() <= 1 + globe.AIR + 0.02
    row = green[SIZE // 2]
    assert np.flatnonzero(row).max() + 0.5 - SIZE / 2 == pytest.approx((1 + globe.AIR) * math.sin(math.radians(lon)) * R, abs=1.5)


def test_the_orbit_turns_anticlockwise_and_its_day_side_faces_the_star():
    out = globe.orbit(72, 0.25)
    lit = (out[..., :3].astype(int) - (222, 220, 212)).__abs__().max(axis=-1) < 3
    y, x = np.nonzero(lit)
    assert y.mean() < 16 and abs(x.mean() - 35.5) < 1, "a quarter of an orbit after the right, seen from the north: at the top"
    dark = (out[..., :3].astype(int) - (70, 70, 66)).__abs__().max(axis=-1) < 3
    assert np.nonzero(dark)[0].mean() < y.mean(), "the night side is away from the star"


def test_every_state_has_a_scene_and_a_sentence():
    for info in (W5, BEN2):
        for modes, domain, roles in itertools.product((False, True)[:1 + (info is BEN2)], ("grid", "spectral", "parallels"),
                                                      itertools.product(("x", "y", "slice", "reduce"), repeat=4)):
            if roles.count("x") > 1 or roles.count("y") > 1:
                continue
            s = State(info)
            s.set_domain(domain)
            s.chosen.update(zip(("longitude", "latitude", "vertical", "time"), roles))
            s.set_modes(modes)
            for drawn in (True, False):
                scene, text = globe.scene(s, drawn)
                assert text and text == dim.capital(text)
                assert not (scene.surface and scene.wall) and (drawn or scene.surface in ("", "wave") and not scene.wall)
                assert (scene.surface == "wave") == s.spectral
                for v in (scene.level, *(scene.layer or ())):
                    assert v is None or 0 <= v <= 1
            assert all(wording.part_text(s, c) for c in dim.EIGHT) and wording.shown_text(s)


def test_an_example_is_called_one():
    s = State(BEN2)
    s.set_domain("spectral")
    assert globe.scene(s)[1].startswith("For example")
    s.set_role("latitude", "slice")
    s.set_role("longitude", "slice")
    s.value.update(latitude=4.0, longitude=2.0)
    assert globe.scene(s)[1] == "The shape of the harmonic n = 4, m = 2"
    s.value["longitude"] = 9.0
    scene, text = globe.scene(s)
    assert scene.surface == "" and text.startswith("No harmonic")


def test_heights_follow_the_plot():
    s = State(BEN2)
    s.value["vertical"] = float(s.info.full_levels[0])
    assert globe.height(s) == 1.0
    s.value["vertical"] = float(s.info.full_levels[-1])
    assert globe.height(s) == 0.0
    s.ps, s.heights = (6e4, 1.1e5, 1e5), (0.0, 5e4, tuple(np.linspace(5e4, 0, s.archive.nlev).tolist()))
    for kind in ("pressure", "height"):
        s.set_vertical(kind)
        lv = s.info.full_levels
        up = 1 if kind == "height" else -1
        s.value["vertical"] = float(lv.max() if up > 0 else lv.min())
        assert globe.height(s) == pytest.approx(1.0), kind
        s.value["vertical"] = float(lv.min() if up > 0 else lv.max())
        assert globe.height(s) == pytest.approx(0.0), kind


def test_the_star_is_only_where_it_is_on_record():
    assert globe.star(State(W5)) is None
    s = State(BEN2)
    assert globe.star(s) == (0.0, 0.0)
    s.set_role("time", "x")
    assert globe.star(s) == pytest.approx((0.0, 0.0), abs=1e-6), "locked: it stands still at any time"


# -- skies that turn: the place of the star against physics.insolation itself ---------------------

DAY = 86400.0
SKIES = dict(eccentric=dict(period=20 * DAY, eccentricity=0.3, time_of_perihelion=3 * DAY, spin=dict(sidereal_period=DAY)),
             oblique=dict(period=50 * DAY, obliquity_deg=30.0, spin=dict(sidereal_period=2 * DAY)),
             retrograde=dict(period=50 * DAY, obliquity_deg=177.0, spin=dict(sidereal_period=5 * DAY)),
             locked_eccentric=dict(period=6 * DAY, eccentricity=0.2, spin=dict(spins_per_orbit=1)))


@pytest.mark.parametrize("name", SKIES)
def test_the_star_and_the_orbit_of_a_planet_that_is_not_locked_on_a_circle(name):
    spec = dict(SKIES[name], kind="orbital", stellar_constant=1000.0)
    light = illumination_from_spec(spec)
    sky = sky_of(dict(omega=light.rotation.angular_speed, insolation=spec))
    assert sky.turning and not sky.note and sky.orbit == light.period_s and sky.backwards == (name == "retrograde")
    s = State(replace(BEN2, sky=sky))
    seen = set()
    for i in range(0, s.info.times.size, 5):
        s.value["time"] = float(i)
        t = float(s.info.times[i])
        lat, lon = (math.degrees(v) for v in light.subsolar_point(t))
        got = globe.star(s)
        assert got[0] == pytest.approx(lat, abs=0.006) and (got[1] - lon + 180) % 360 - 180 == pytest.approx(0, abs=0.006)
        seen.add(got)
        phase = Planet.phase(s)
        turned = Planet.angle(sky, phase)
        travelled = light.true_anomaly(t) - light.true_anomaly(0.0)
        assert (turned is None) == (light.eccentricity == 0)
        assert turned is None or math.cos(2 * math.pi * turned - travelled) == pytest.approx(1, abs=1e-4)
        assert globe.orbit(72, phase, got[1], turned).shape == (72, 72, 4)
        text = Planet.sky_text(s)
        assert text[0].startswith("Phase") and text[1].startswith("Substellar") and text[-1] == "Not to scale"
        assert ("Retrograde rotation" in text) == sky.backwards
        assert globe.draw(SIZE, (18.0, 25.0), *globe.scene(s, False)[:1], None).shape == (SIZE, SIZE, 4)
    assert len(seen) > 1, "it moves"
    s.set_role("time", "x")
    assert globe.star(s) is None and "Substellar point: at one time only" in Planet.sky_text(s)


def test_a_star_that_comes_back_to_the_same_places_is_not_still():
    """101 spins per orbit: at whole hundredths of the orbit the star is always over the same point."""
    for spins, still in ((101, False), (1, True)):
        spec = dict(kind="orbital", stellar_constant=1000.0, period=100 * DAY, spin=dict(spins_per_orbit=spins, subsolar_longitude_at_epoch_deg=0.0))
        s = State(replace(BEN2, sky=sky_of(dict(omega=2 * math.pi * spins / (100 * DAY), insolation=spec))))
        s.set_role("time", "x")
        assert (globe.star(s) is not None) == still


def test_the_globe_is_drawn_again_for_another_run():
    """Two runs of one planet, with the same times, selection and limits."""
    s, lay = State(BEN2), dict(kind="field", panels=None)
    st = dict(on_globe=True, last_lims=(0.0, 1.0), style="fill", lines=False, smooth=False, view=(20.0, 30.0), orbit=True, archive=0)
    piece = Planet(None, SimpleNamespace(open=True, panel=None, globe=None), SimpleNamespace(s=s, st=st))
    fr = dict(lay=lay, sel=s.selection())
    first = piece.signature(fr, None)
    assert piece.signature(fr, None) == first
    st["archive"] = 1
    assert piece.signature(fr, None) != first
