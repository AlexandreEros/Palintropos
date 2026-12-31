"""The GPU viewer's host-side terrain and hydrostatic weights (no GPU needed)."""
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tropoi.representation.visual.gpu_viewer.archive import describe
from tropoi.representation.visual.gpu_viewer.terrain import Terrain, hydrostatic_weights, terrain_of
from tropoi.spatial.sigma_coordinate import SigmaGrid, hydrostatic_geopotential
from tropoi.spatial.transforms.host_synthesis import synthesize_latlon

RUNS = Path(__file__).resolve().parents[1] / "docs" / "runs"
W5 = RUNS / "20260730T011700Z_williamson5_rot23p93h_r4_l63_dt120h_45406d82_668e6c9a"
OROGRAPHIC = next(RUNS.glob("*_orographic-thermal-wave_*"))


def test_hydrostatic_weights_are_the_models_own_sum():
    grid = SigmaGrid.stretched(12, sigma_top=1e-3)
    T = np.random.default_rng(1).normal(250.0, 20.0, (12, 5))
    full, _ = hydrostatic_geopotential(grid, T, 700.0, 188.9)
    assert np.allclose(700.0 + 188.9 * hydrostatic_weights(grid.interfaces) @ T, full, rtol=1e-13)


@pytest.mark.parametrize("solver, physics, known, flat", [
    ("pe", {}, True, True),
    ("pe", {"topography": "flat"}, True, True),
    ("swe", {"topography": "flat"}, True, True),
    ("swe", {}, False, False),                                      # not recorded: not assumed
    ("pe", {"topography": "mountain"}, False, False),               # coefficients never saved
    ("pe", {"topography": "imported", "terrain_digest": "x"}, False, False),   # terrain missing
    ("bve", {}, False, False),
])
def test_elevation_is_known_flat_or_refused_with_a_reason(solver, physics, known, flat):
    t = terrain_of(solver, physics, {}, 5)
    assert (t.known, t.flat) == (known, flat) and t.text


def test_prepared_terrain_is_read_and_checked_against_its_digest():
    info = describe(OROGRAPHIC)
    lm = info.terrain.coefficients(info.l_max)
    assert np.array_equal(lm, np.load(OROGRAPHIC / "terrain" / "topography_elevation_lm.npy"))
    from tropoi.representation.archive.prepared_terrain import load_prepared_terrain
    wrong = terrain_of("pe", {"terrain_digest": "sha256:0"}, {}, info.l_max,
                       lambda: load_prepared_terrain(OROGRAPHIC / "terrain"))
    with pytest.raises(ValueError, match="digest"):
        wrong.coefficients(info.l_max)


def test_only_the_retained_degrees_are_described_and_nothing_above_them_is_lost():
    from tropoi.representation.visual.gpu_viewer.archive import GpuArchive, retained
    assert (retained(22, 21), retained(22, None), retained(22, 30)) == (21, 22, 22)
    lm = np.zeros((23, 23), dtype=complex)
    lm[21, 3] = 2.0
    kept = Terrain("relief", lambda: lm).coefficients(21)
    assert kept.shape == (22, 22) and kept[21, 3] == 2.0
    a = object.__new__(GpuArchive)
    a.L, a.info = 21, SimpleNamespace(label="run")
    a._zero_above(lm[None])
    lm[22, 3] = 1.0
    with pytest.raises(ValueError, match="above degree 21"):
        a._zero_above(lm[None])
    with pytest.raises(ValueError, match="do not match"):
        Terrain("relief", lambda: lm).coefficients(21)


def test_the_williamson5_free_surface_starts_without_a_trace_of_the_mountain():
    """phi + g h_s is the published eta = h0 - (C / g) sin^2(lat): one zonal mode and a mean."""
    info = describe(W5)
    path = W5 / (info.state["paths"][0] if "paths" in info.state else info.state["path"])
    data = np.load(path, mmap_mode="r")
    phi = np.asarray(data if "paths" in info.state else data[0])[info.fields["phi"]["row0"]]
    hs = info.terrain.coefficients(info.l_max)
    lat, lon = np.linspace(-90, 90, 37), np.arange(0, 360, 5.0)
    eta = info.mean_depth + synthesize_latlon(phi / info.gravity + hs, lat, lon)
    mountain = synthesize_latlon(hs, lat, lon)
    C = info.radius * 7.292e-5 * 20.0 + 0.5 * 20.0 ** 2
    published = 5960.0 - C / info.gravity * np.sin(np.radians(lat))[:, None] ** 2
    assert mountain.max() > 1700
    # the archive's mean depth uses the closed-form cone mean, the terrain its own projection's:
    # their difference is a constant, not a shape
    assert np.abs((eta - published) - (eta - published).mean()).max() < 1e-3
    assert math.isclose(float((eta - published).mean()), 0.0, abs_tol=1.0)
