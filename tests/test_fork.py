"""Forking a new radiative trajectory from a checkpoint (tropoi.run.fork).

The conditions, the record and the names are checked on the CPU; a fork run
to its end, made a capsule and continued needs CUDA and skips without it."""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pytest

from test_radiative_dynamical import _sand_surface
from test_continuation import CODE, ENV, _cfg, _parent, _tiny_run_config, needs_cuda
from tropoi.run.continuation import ContinuationError, ParentCheckpoint
from tropoi.run.fork import HELD_FLUXES, ForkCheckpoint, _ground, fork_directory
from tropoi.run.held_suarez.checkpoint import read_checkpoint, write_checkpoint

OTHER = {"git_commit": "b" * 40, "git_dirty": False}
ELSEWHERE = dict(ENV, device="another GPU")


def _fork(rd, cfg, **kw):
    return ForkCheckpoint(rd / "checkpoints" / "checkpoint-s000000010.npz", cfg.to_dict(),
                          **dict(dict(physics=True, code=OTHER, environment=ELSEWHERE), **kw))


def _hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def test_a_fork_is_admitted_where_a_replay_is_refused_and_says_what_it_is(tmp_path):
    cfg = _cfg()
    rd = _parent(tmp_path, cfg)
    before = _hashes(rd)
    fork = _fork(rd, cfg.with_(state_every_steps=5))
    with pytest.raises(ContinuationError, match="device"):
        ParentCheckpoint(fork.path, cfg.to_dict(), physics=True, code=OTHER,
                         environment=ELSEWHERE)
    record = fork.record()
    assert record["basis"] == "fork" and record["verified_replay"] is False
    assert "fork" in record["classification"] and "reference" not in record
    assert record["checkpoint_sha256"] == hashlib.sha256(fork.path.read_bytes()).hexdigest()
    assert record["step"] == 10
    assert (record["parent_code"], record["code"]) == (CODE, OTHER)
    assert (record["parent_environment"], record["environment"]) == (ENV, ELSEWHERE)
    assert record["environment_differences"] == ["device"]
    assert _hashes(rd) == before


def test_a_fork_may_change_the_experiment_but_not_the_layout_of_its_state(tmp_path):
    cfg = _cfg()
    rd = _parent(tmp_path, cfg)
    longer = _fork(rd, cfg.with_(days=3))
    assert longer.record()["config_differences"] == {"days": [2, 3]}
    assert (longer.modified, longer.restarted) == (False, ["time means"])
    heavier = _fork(rd, cfg.with_(gravity=cfg.gravity * 1.01))
    assert heavier.modified and "held radiative fluxes" in heavier.record()["restarted"]
    assert not _fork(rd, cfg.with_(seed=1)).restarted
    slab = dict(cfg.surface, heat_capacity=2 * cfg.surface["heat_capacity"])
    assert _fork(rd, cfg.with_(surface=slab)).modified
    for change, name in ((dict(dt=cfg.dt / 2), "dt"), (dict(nlat=cfg.nlat + 2), "nlat"),
                         (dict(vertical=dict(cfg.vertical, nlev=5)), "vertical"),
                         (dict(surface=_sand_surface()), "ground's cells")):
        with pytest.raises(ContinuationError, match=f"cannot be used.*{name}"):
            _fork(rd, cfg.with_(**change))
    sand = _sand_surface()
    a, b = ({"surface": dict(sand, **c)} for c in ({}, {"albedo": 0.9}))
    assert _ground(a) == _ground(b) != _ground({"surface": dict(sand, mesh={"kind": "other"})})


def test_a_fork_keeps_the_integrity_checks(tmp_path):
    cfg = _cfg()
    rd = _parent(tmp_path, cfg)
    path = rd / "checkpoints" / "checkpoint-s000000010.npz"
    with np.load(path) as z:
        members = {k: z[k] for k in z.files}
    members["x_prev"] = members["x_prev"] + 1.0
    np.savez(path, **members)
    with pytest.raises(ContinuationError, match="x_prev"):
        _fork(rd, cfg)


def test_the_first_checkpoint_must_hold_the_whole_restart_state(tmp_path):
    cfg = _cfg()
    fork = _fork(_parent(tmp_path, cfg), cfg)
    arrays, meta = read_checkpoint(fork.path)
    assert fork.check_start(arrays, meta) == []
    more = copy.deepcopy(meta)
    more["series"]["new"] = [None]
    assert fork.check_start(arrays, more) == ["series/new"]
    lost = copy.deepcopy(meta)
    del lost["series"]["day"]
    with pytest.raises(ContinuationError, match="lost.*series.*day"):
        fork.check_start(arrays, lost)
    moved = copy.deepcopy(meta)
    moved["stepper"]["step"] = 11
    with pytest.raises(ContinuationError, match="stepper/step"):
        fork.check_start(arrays, moved)
    with pytest.raises(ContinuationError, match="x_prev.*1 of"):
        level = arrays["x_prev"].copy()
        level[0, 0] = np.nextafter(level[0, 0], 1.0)
        fork.check_start(dict(arrays, x_prev=level), meta)
    with pytest.raises(ContinuationError, match="holds"):
        fork.check_start({"x_curr": arrays["x_curr"]}, meta)


def test_a_fork_has_its_own_directory(tmp_path):
    rd = _parent(tmp_path, _cfg())
    a, b = (fork_directory("runs/x-12345678", rd / "checkpoints" / f"checkpoint-s{s:09d}.npz")
            for s in (10, 20))
    assert a != b and a.name.startswith("x-12345678-fork-")
    with pytest.raises(ContinuationError, match="no such checkpoint"):
        fork_directory("runs/x", tmp_path / "absent.npz")


def test_the_command_line_takes_one_start_and_radiative_models_only(tmp_path, capsys):
    from tropoi.cli.experiment import run_command
    for argv, message in (
            (["earth-gray-dry", "--fork-from", "a", "--continue-from", "b"], "not allowed with"),
            (["held-suarez-smoke", "--fork-from", "a"], "available for radiative models")):
        with pytest.raises(SystemExit):
            run_command(argv)
        assert message in capsys.readouterr().err


@needs_cuda
def test_a_fork_completes_as_a_capsule_and_continues_exactly(tmp_path, monkeypatch):
    """The parent's code recorded neither the geothermal budget nor its daily
    series, as before e288275. Forked from day 1 on another commit, the run
    ends as a capsule holding both its ends; continued from its own interior
    checkpoint, it gives its own bits."""
    from tropoi.representation.archive.trop import Trop
    from tropoi.run.finalize import finalize_run
    from tropoi.run.radiative import experiment as rx
    monkeypatch.setattr(rx, "code_identity", lambda: dict(CODE))
    quiet = dict(allow_dirty=True, log=lambda s: None)
    cfg = _tiny_run_config(days=3, state_every_steps=6, radiation_every_steps=3)
    rx.RadiativeRun(cfg, tmp_path / "parent", **quiet).run()
    ckpt = sorted((tmp_path / "parent" / "checkpoints").glob("*.npz"))[1]
    arrays, meta = read_checkpoint(ckpt)
    del meta["coupling"]["budget"]["substrate_geothermal"], meta["series"]["substrate_geothermal"]
    write_checkpoint(ckpt.parent, meta["stepper"]["step"], arrays,
                     {k: v for k, v in meta.items() if k not in ("schema", "arrays", "meta_sha256")})
    before = _hashes(tmp_path / "parent")

    monkeypatch.setattr(rx, "code_identity", lambda: dict(OTHER))
    with pytest.raises(rx.RunError, match="coupling|diverged"):         # the gate is as strict as ever
        try:
            rx.RadiativeRun(cfg, tmp_path / "replay", continue_from=ckpt, **quiet)
        except ContinuationError as exc:
            raise rx.RunError(str(exc)) from None
    run = rx.RadiativeRun(cfg, tmp_path / "fork", fork_from=ckpt, **quiet)
    assert not (tmp_path / "fork" / "parent.json").exists()
    assert run.run(2)["status"] == "reached"
    resumed = rx.RadiativeRun(cfg, tmp_path / "fork", fork_from=ckpt, **quiet)
    assert resumed.run()["status"] == "completed"
    other = sorted(ckpt.parent.glob("*.npz"))[2]
    with pytest.raises(rx.RunError, match="another checkpoint"):
        rx.RadiativeRun(cfg, tmp_path / "fork", fork_from=other, **quiet)

    series = json.loads((tmp_path / "fork" / "series.json").read_text())
    assert series["substrate_geothermal"][:2] == [None, None]
    assert len(series["substrate_geothermal"]) == len(series["day"]) == 4
    assert len(series["energy_rate"]) == 3
    with Trop(finalize_run(tmp_path / "fork", keep_intermediates=True, log=lambda s: None)) as t:
        t.verify()
        steps = t.arrays["atmosphere"]["steps"]
        assert (steps[0], steps[-1]) == (meta["stepper"]["step"], cfg.total_steps)
        frames = list(t.frames("atmosphere"))
        n = frames[0].shape[-1]
        assert frames[0].tobytes() == arrays["x_curr"][:-1].reshape(3, -1, n, n).tobytes()
        assert t.metadata["fork"]["verified_replay"] is False
        assert t.metadata["fork"]["not_in_parent"] == ["coupling/budget/substrate_geothermal"]
        assert t.metadata["fork"] == json.loads(t.record("fork.json"))
    events = [json.loads(x)["event"] for x in
              (tmp_path / "fork" / "events.jsonl").read_text().splitlines()]
    assert events[0] == "forked" and "continued" not in events

    middle = sorted((tmp_path / "fork" / "checkpoints").glob("*.npz"))[1]
    child = rx.RadiativeRun(cfg, tmp_path / "child", continue_from=middle, **quiet)
    assert child.parent.basis == "same-commit" and child.run()["status"] == "completed"
    done = json.loads((tmp_path / "child" / "verification.json").read_text())
    assert done["status"] == "ok" and sorted(done["finals"]) == ["means.npz", "series.json"]
    assert _hashes(tmp_path / "parent") == before


@needs_cuda
def test_a_fork_runs_a_changed_experiment_from_the_saved_state(tmp_path, monkeypatch):
    """Codex review of #153: a completed run extended, with other physics, with
    the other spherical-harmonic evaluator, and with no checkpoint retained."""
    from tropoi.representation.archive.trop import Trop
    from tropoi.run.finalize import finalize_run
    from tropoi.run.radiative import experiment as rx
    monkeypatch.setattr(rx, "code_identity", lambda: dict(CODE))
    quiet = dict(allow_dirty=True, log=lambda s: None)
    cfg = _tiny_run_config(days=1, state_every_steps=6, radiation_every_steps=3)
    monkeypatch.setenv("TROPOI_SH_BACKEND", "dense")
    rx.RadiativeRun(cfg, tmp_path / "parent", **quiet).run()
    ckpt = sorted((tmp_path / "parent" / "checkpoints").glob("*.npz"))[-1]
    arrays, meta = read_checkpoint(ckpt)
    monkeypatch.delenv("TROPOI_SH_BACKEND")
    with pytest.raises(rx.RunError, match="longer time.duration"):
        rx.RadiativeRun(cfg, tmp_path / "ended", fork_from=ckpt, **quiet)

    def fork(name, **changes):
        run = rx.RadiativeRun(cfg.with_(days=2, **changes), tmp_path / name, fork_from=ckpt,
                              **quiet)
        assert run.step == meta["stepper"]["step"]
        assert run.stepper.state.get().tobytes() == arrays["x_curr"].tobytes()
        assert run.stepper.x_prev.get().tobytes() == arrays["x_prev"].tobytes()
        assert run.run()["status"] == "completed"
        series = json.loads((tmp_path / name / "series.json").read_text())
        assert len(series["day"]) == 3 and len(series["energy_rate"]) == 2
        return json.loads((tmp_path / name / "fork.json").read_text()), series

    record, plain = fork("longer", keep_checkpoints=0)
    assert record["restarted"] == ["time means"]
    assert record["parent_transform"]["transform_backend"] == "dense"
    assert record["transform"]["transform_backend"] == "separable"
    assert not list((tmp_path / "longer" / "checkpoints").glob("*.npz"))
    record, changed = fork("changed", gravity=cfg.gravity * 1.1, raw_nu=0.2,
                           radiation_interval=5)
    assert set(record["config_differences"]) == {"days", "gravity", "raw_nu",
                                                  "radiation_interval"}
    assert HELD_FLUXES in record["restarted"]
    assert changed["energy_total"][:2] == plain["energy_total"][:2]
    assert changed["energy_total"][2] != plain["energy_total"][2]
    with Trop(finalize_run(tmp_path / "changed", keep_intermediates=True,
                           log=lambda s: None)) as t:
        t.verify()
        start = meta["stepper"]["step"]
        sampled, computed = (t.arrays["radiation"][k] for k in ("steps", "state_steps"))
        assert start % 5 and computed[0] == start - 1 > (sampled[0] - 1) // 5 * 5 - 1
    # descendants of the fork's first checkpoint inherit that source time
    first = sorted((tmp_path / "changed" / "checkpoints").glob("*.npz"))[0]
    same = cfg.with_(days=2, gravity=cfg.gravity * 1.1, raw_nu=0.2, radiation_interval=5)
    for name, how in (("child", "continue_from"), ("second", "fork_from")):
        rx.RadiativeRun(same, tmp_path / name, **{how: first}, **quiet).run()
        with Trop(finalize_run(tmp_path / name, keep_intermediates=True,
                               log=lambda s: None)) as t:
            assert t.arrays["radiation"]["state_steps"] == computed
