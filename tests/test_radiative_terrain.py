"""Prepared terrain under the radiative model: the ``[terrain]`` section of a
document, the balanced start, the runner's own copy and the archive.

Host-only tests run on CPU CI; the rest need CUDA and skip without it."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from tropoi.representation.archive.prepared_terrain import (SavedTerrain,
                                                            load_prepared_terrain,
                                                            save_prepared_terrain)
from tropoi.run.experiment import configure
from tropoi.run.experiment.document import DocumentError
from tropoi.run.radiative.config import PRESETS
from tropoi.spatial.specification import DiscretizationSpec, PlanetSpec, TopographySpec

from test_radiative_dynamical import _sand_surface, _tiny, needs_cuda

MARS = "dev-mars-gray-mola"


def _terrain(path, *, lmax=10, cut=9, amplitude=400.0):
    """Smooth random relief of a few hundred metres, saved in ``path``."""
    rng = np.random.default_rng(5)
    lm = np.zeros((lmax + 1, lmax + 1), dtype=np.complex128)
    for l in range(1, cut + 1):
        lm[l, :l + 1] = (rng.normal(size=l + 1) + 1j * rng.normal(size=l + 1)) / l
    lm[:, 0] = lm[:, 0].real
    spec = TopographySpec.imported({"source_name": "test.nc", "source_sha256": "a" * 64,
                                    "format": "netcdf"})
    return save_prepared_terrain(
        SavedTerrain(PlanetSpec.earth_like(), DiscretizationSpec.gauss_latlon(lmax, 16, 32),
                     spec, amplitude * lm, l_cut=cut, label="test relief"), path)


def test_the_mars_definition_finds_its_terrain_from_any_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = configure(MARS)
    assert cfg.terrain_digest.startswith("sha256:")
    assert (cfg.l_max, cfg.retained_truncation, len(cfg.vertical["sigma"])) == (43, 42, 26)
    # two complete orbits fit in the duration, and a step is 1/480 of a sol
    assert cfg.stop == {"kind": "orbits", "orbits": 2}
    assert cfg.total_steps * cfg.dt >= 2 * cfg.insolation["period"]
    assert cfg.dt == pytest.approx(cfg.insolation["spin"]["mean_solar_day"] / 480, rel=1e-14)
    # the stated solar day is the one the stated rotation and orbit make
    solar = 1.0 / (cfg.omega / (2 * math.pi) - 1.0 / cfg.insolation["period"])
    assert solar == pytest.approx(cfg.insolation["spin"]["mean_solar_day"], abs=0.01)


def test_the_drag_variant_has_no_boundary_layer_and_resolves_the_day():
    base, cfg = configure(MARS), configure("dev-mars-gray-mola-drag")
    assert cfg.boundary_layer is None and "boundary_layer" not in cfg.to_dict()
    assert cfg.drag == {"kind": "held_suarez", "k_f_per_day": 1.0, "sigma_b": 0.7}
    assert (cfg.l_max, cfg.retained_truncation, cfg.precision) == (22, 21, "single")
    # nothing else of the physics differs, the implicit heat exchange included
    for name in ("sensible", "convection", "sponge", "longwave", "shortwave", "insolation",
                 "surface", "frictional_heating", "vertical", "dt", "stop"):
        assert getattr(cfg, name) == getattr(base, name), name
    sol = cfg.insolation["spin"]["mean_solar_day"]
    assert cfg.state_every_steps * cfg.dt == pytest.approx(sol / 6, rel=1e-14)
    # the fluxes belong to states that are saved
    assert all(s % cfg.state_every_steps == 0 for s in cfg.radiation_steps)


def test_terrain_is_identified_by_its_content_and_a_flat_run_does_not_mention_it(tmp_path):
    a = _terrain(tmp_path / "a", lmax=43, cut=42)
    b = _terrain(tmp_path / "elsewhere", lmax=43, cut=42)
    other = _terrain(tmp_path / "other", lmax=43, cut=42, amplitude=300.0)
    hashes = [configure(MARS, f'terrain.path="{p}"').sha256() for p in (a, b, other)]
    assert hashes[0] == hashes[1] != hashes[2]
    assert "terrain_digest" not in PRESETS["earth-gray-dry"]().to_dict()


@pytest.mark.parametrize("lmax, cut, match", [(10, 9, "prepared for l_max 10"),
                                              (43, 43, "band limit 43")])
def test_a_terrain_of_another_truncation_is_refused(tmp_path, lmax, cut, match):
    path = _terrain(tmp_path / "t", lmax=lmax, cut=cut)
    with pytest.raises(DocumentError, match=match):
        configure(MARS, f'terrain.path="{path}"')


def test_a_missing_terrain_is_refused(tmp_path):
    with pytest.raises(DocumentError, match="terrain.path"):
        configure(MARS, f'terrain.path="{tmp_path / "none"}"')
    with pytest.raises(DocumentError, match="terrain.kind"):
        configure(MARS, 'terrain.kind="mountain"')


def test_the_command_line_reads_an_elevation_file_and_refuses_options_that_do_not_apply(
        tmp_path, capsys):
    from tropoi.cli.main import main
    from test_terrain_import import write_netcdf
    lat, lon = -89.0 + 2.0 * np.arange(90), 1.0 + 2.0 * np.arange(180)
    height = 1000.0 * np.sin(np.radians(lat))[:, None] * np.ones(180)
    path = write_netcdf(tmp_path / "relief.nc", lat, lon, height)
    argv = ["terrain", "prepare", "--solver", "pe", "--out", str(tmp_path / "out"),
            "--sample-only"]
    assert main([*argv, "--elevation", str(path)]) == 0
    assert "relief.nc" in capsys.readouterr().out
    assert main([*argv, "--expression", "1", "--units", "km"]) == 2
    assert "--elevation only" in capsys.readouterr().err


def _config(terrain, **changes):
    base = PRESETS["earth-gray-dry"](days=2)
    return _tiny(base, experiment_id="terrain-test", vertical={"kind": "frierson", "nlev": 10},
                 checkpoint_every_days=1, state_every_days=1, surface=_sand_surface(),
                 sensible=dict(base.sensible, implicit=True), sponge=None, drag=None,
                 convection=None, initial={"kind": "isothermal", "temperature": 285.0},
                 boundary_layer={"roughness_length": 3.21e-5, "gustiness": 1.0},
                 terrain_digest=load_prepared_terrain(terrain).digest, **changes)


@needs_cuda
def test_the_isothermal_start_is_in_balance_with_the_terrain(tmp_path):
    """``ln p_s = ln p_ref - g h / (R T)`` cancels the pressure gradient of an
    isothermal atmosphere exactly, so its tendency is round-off."""
    import cupy as cp
    from tropoi.run.radiative.model import build_model, initial_state
    path = _terrain(tmp_path / "t")
    cfg = _config(path, perturbation_wind=0.0)
    lm = load_prepared_terrain(path).topography_lm
    model = build_model(cfg, lm)
    x, _, _ = initial_state(cfg, lm)
    K = model.nlev
    scale = float(cp.abs(x[2 * K]).max()) / 86400.0          # K per day
    balanced = float(cp.abs(model.tendency(x)).max())
    assert balanced <= 1e-9 * scale
    # the same atmosphere with a uniform surface pressure is not
    x[3 * K, 1:] = 0.0
    assert float(cp.abs(model.tendency(x)).max()) > 1e3 * max(balanced, 1e-300)
    with pytest.raises(ValueError, match="terrain_digest"):
        build_model(cfg)


@needs_cuda
def test_a_run_over_terrain_closes_its_ground_budget_resumes_and_is_archived_with_it(tmp_path):
    """The ground's enthalpy identity holds over terrain as over a flat
    surface; stopping and resuming, without the terrain's source, gives the
    same bits; and the archive's elevation is the terrain's."""
    from tropoi.representation.archive.capsule import open_storage
    from tropoi.run.radiative.experiment import RadiativeRun, RunError
    path = _terrain(tmp_path / "t")
    cfg = _config(path)
    with pytest.raises(RunError, match="was not given"):
        RadiativeRun(cfg, tmp_path / "none", allow_dirty=True, log=lambda s: None)
    full = RadiativeRun(cfg, tmp_path / "full", allow_dirty=True, log=lambda s: None,
                        terrain=path)
    assert full.run()["status"] == "completed"
    series = json.loads((tmp_path / "full" / "series.json").read_text())
    for i, day in enumerate((1, 2)):
        assert abs(series["substrate_energy_residual"][i]
                   - series["substrate_newton_residual"][day]) < 1e-9
    RadiativeRun(cfg, tmp_path / "split", allow_dirty=True, log=lambda s: None,
                 terrain=path).run(until_day=1)
    resumed = RadiativeRun(cfg, tmp_path / "split", allow_dirty=True, log=lambda s: None)
    assert resumed.run()["status"] == "completed"
    a, b = (np.load(tmp_path / n / "states" / "state-d00002.npy") for n in ("full", "split"))
    assert np.array_equal(a, b)
    context = open_storage(tmp_path / "full").pe_context()
    assert np.array_equal(context.surface_elevation_lm, load_prepared_terrain(path).topography_lm)
