"""``integration.precision`` from the experiment document to a run: its place in
the configuration (CPU), and runs, resumes, continuations and forks with it
(CUDA). The step itself is tested in test_leapfrog_precision."""
from __future__ import annotations

import json

import numpy as np
import pytest

from test_continuation import CODE, _tiny_run_config, needs_cuda
from tropoi.run.experiment import configure
from tropoi.run.held_suarez.checkpoint import list_checkpoints, read_checkpoint
from tropoi.run.held_suarez.config import HeldSuarezConfig, smoke_config
from tropoi.run.radiative.config import RadiativeConfig

MODES = ("mixed", "single")
RUNS = ("held-suarez", "dev-thai-ben2-ck-layer-linear-sand")


@pytest.mark.parametrize("name", RUNS)
def test_the_options_keep_recorded_hashes(name):
    """Without ``hold_mass`` in a file, FP64 did not hold the mass and FP32 did."""
    base = configure(name, 'integration.precision="double"')
    assert base.precision == "double" and "precision" not in base.to_dict()
    kind = type(base)
    free = configure(name, 'integration.precision="double"', "integration.hold_mass=false")
    assert base.hold_mass and base.to_dict() == {**free.to_dict(), "hold_mass": True}
    assert not kind.from_dict(free.to_dict()).hold_mass
    assert kind.from_dict(json.loads(base.canonical_json())) == base
    assert kind in (HeldSuarezConfig, RadiativeConfig)
    for mode in MODES:
        cfg = configure(name, f'integration.precision="{mode}"')
        assert cfg.hold_mass and cfg.to_dict() == {**free.to_dict(), "precision": mode}
        with pytest.raises(ValueError, match="hold_mass"):
            configure(name, f'integration.precision="{mode}"', "integration.hold_mass=false")
        assert cfg.sha256() != base.sha256()
        assert kind.from_dict(json.loads(cfg.canonical_json())) == cfg
    for bad in ("half", "FP32", "control"):
        with pytest.raises(ValueError, match="precision"):
            configure(name, f'integration.precision="{bad}"')


@pytest.mark.parametrize("name, overrides, resolved, reason", [
    ("held-suarez", [], "single", "T42L20"),
    ("held-suarez-smoke", [], "single", "T42L20"),
    ("held-suarez", ["discretization.levels=30"], "double", "T42L30"),
    ("held-suarez", ["integration.hold_mass=false"], "double", "hold_mass"),
    ("held-suarez", ['discretization.product_quadrature="coarse"'], "double", "exact products"),
    ("dev-thai-ben2-ck-layer-linear-sand", [], "double", "no radiative configuration"),
    ("rh4", [], "double", "FP64 only")])
def test_auto_is_the_default_and_the_record_says_what_it_became(name, overrides, resolved, reason):
    from tropoi.run.experiment.catalog import resolve
    from tropoi.run.experiment.record import experiment_record
    _, run = resolve(name, overrides)
    record = experiment_record(run)["precision"]
    assert (record["requested"], record["resolved"]) == ("auto", resolved)
    assert reason in record["reason"]
    assert getattr(run.config, "precision", "double") == resolved


def test_the_configuration_holds_the_resolved_value_and_never_auto():
    """So a resume or a continuation cannot resolve it again, and a file
    without the key is FP64, whatever "auto" means today."""
    from tropoi.run.experiment.catalog import resolve
    auto = configure("held-suarez")
    assert auto.precision == "single" == auto.to_dict()["precision"]
    assert auto == configure("held-suarez", 'integration.precision="single"')
    assert auto == configure("held-suarez", 'integration.precision="auto"')
    old = {k: v for k, v in auto.to_dict().items() if k != "precision"}
    assert HeldSuarezConfig.from_dict(old).precision == "double"
    _, asked = resolve("held-suarez", ['integration.precision="double"'])
    assert asked.precision() == {"requested": "double", "resolved": "double"}


def test_a_changed_configuration_chooses_again_unless_it_was_asked():
    from tropoi.run.held_suarez.config import production_config
    auto = production_config()
    assert auto.precision == "single"
    for change in ({"nlev": 30}, {"product_quadrature": "coarse"}, {"hold_mass": False}):
        assert auto.with_(**change).precision == "double", change
    assert auto.with_(nlev=30).with_(nlev=20).precision == "single"
    assert auto.with_(precision="double").with_(nlev=20).precision == "double"
    asked = auto.with_(precision="single")
    assert asked == auto and asked.with_(nlev=30).precision == "single"
    with pytest.raises(ValueError, match="hold the mass"):
        asked.with_(hold_mass=False)
    assert HeldSuarezConfig.from_dict(auto.to_dict()).with_(nlev=30).precision == "single"


def test_held_suarez_refuses_it_on_a_grid_without_exact_products():
    for change in (dict(product_quadrature="coarse"), dict(batched_transforms=False)):
        with pytest.raises(ValueError, match="precision"):
            smoke_config().with_(precision="mixed", **change)


def _final(run_dir):
    return read_checkpoint(list_checkpoints(run_dir / "checkpoints")[-1][1])


def _same(a, b):
    (x, mx), (y, my) = _final(a), _final(b)
    assert set(x) == set(y)
    for k in x:
        assert x[k].tobytes() == y[k].tobytes(), k
    assert mx["stepper"] == my["stepper"]
    return mx["stepper"]


@needs_cuda
@pytest.mark.parametrize("mode", MODES)
def test_a_stopped_held_suarez_run_resumes_bit_for_bit(tmp_path, mode):
    from tropoi.run.held_suarez.experiment import HeldSuarezRun
    cfg = smoke_config().with_(precision=mode)
    quiet = dict(code=CODE, log=lambda s: None)
    assert HeldSuarezRun(cfg, tmp_path / "full", **quiet).run()["status"] == "completed"
    HeldSuarezRun(cfg, tmp_path / "split", **quiet).run(until_day=1)
    second = HeldSuarezRun(cfg, tmp_path / "split", **quiet)
    assert second.step == 72 and second.stepper.precision == mode
    second.run()
    saved = _same(tmp_path / "full", tmp_path / "split")["precision"]
    assert saved["name"] == mode and len(saved["reference"]["temperature"]) == cfg.nlev
    assert (saved["means"]["x_curr"] is None) == (mode == "mixed")


@needs_cuda
@pytest.mark.parametrize("mode", MODES)
def test_a_radiative_run_forks_into_it_and_then_continues_bit_for_bit(tmp_path, monkeypatch,
                                                                      mode):
    """A gray-Earth run over sand in FP64; a fork from day 1 with the option
    starts from the parent's own arrays; a continuation of the fork from its
    middle is the fork, and a double run refuses to continue it."""
    from tropoi.run.fork import HELD_FLUXES
    from tropoi.run.radiative import experiment as rx
    monkeypatch.setattr(rx, "code_identity", lambda: dict(CODE))
    quiet = dict(allow_dirty=True, log=lambda s: None)
    parent = _tiny_run_config(days=1)
    rx.RadiativeRun(parent, tmp_path / "parent", **quiet).run()
    start = list_checkpoints(tmp_path / "parent" / "checkpoints")[-1][1]
    cfg = parent.with_(days=3, precision=mode)
    fork = rx.RadiativeRun(cfg, tmp_path / "fork", fork_from=start, **quiet)
    arrays, _ = read_checkpoint(start)
    assert fork.stepper.state.get().tobytes() == arrays["x_curr"].tobytes()
    assert fork.run()["status"] == "completed"
    record = json.loads((tmp_path / "fork" / "fork.json").read_text())
    assert record["config_differences"] == {"days": [1, 3], "precision": [None, mode],
                                            "hold_mass": [True, None]}
    assert HELD_FLUXES in record["restarted"]
    middle = list_checkpoints(tmp_path / "fork" / "checkpoints")[-2][1]
    assert read_checkpoint(middle)[1]["day"] == 2
    rx.RadiativeRun(cfg, tmp_path / "child", continue_from=middle, **quiet).run()
    _same(tmp_path / "fork", tmp_path / "child")
    with pytest.raises(rx.RunError, match="precision"):
        rx.RadiativeRun(cfg.with_(precision="double"), tmp_path / "refused",
                        continue_from=middle, **quiet)
    rates = json.loads((tmp_path / "fork" / "series.json").read_text())["energy_rate"]
    assert np.isfinite(rates).all()
