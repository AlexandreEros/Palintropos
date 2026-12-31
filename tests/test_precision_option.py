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
    base = configure(name)
    assert base.precision == "double" and "precision" not in base.to_dict()
    assert configure(name, 'integration.precision="double"').sha256() == base.sha256()
    kind = type(base)
    free = configure(name, "integration.hold_mass=false")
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
