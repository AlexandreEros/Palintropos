"""Continuing a run from another run's checkpoint (tropoi.run.continuation).

The gates and the bitwise comparison are checked on the CPU with synthetic
run directories; the end-to-end continuation of a radiative run (a changed
snapshot cadence reproducing the parent bit for bit, a tampered parent
output stopping it, a replay across commits) needs CUDA and skips without it.
"""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from tropoi.run.continuation import (OBSERVATION_FIELDS, ContinuationError, ParentCheckpoint,
                                     ReferenceComparison, numerical_difference)
from tropoi.run.held_suarez.checkpoint import write_checkpoint
from tropoi.run.radiative.config import CONFIG_SCHEMA, PRESETS, RadiativeConfig

ENV = {"cupy": "14.0.1", "device": "Tesla T4", "python": "3.13.18"}
CODE = {"git_commit": "a" * 40, "git_dirty": False}


def _has_cuda() -> bool:
    try:
        import cupy
        return bool(cupy.is_available())
    except Exception:
        return False


needs_cuda = pytest.mark.skipif(not _has_cuda(), reason="needs CuPy and a CUDA GPU")


def _parent(tmp_path, cfg: RadiativeConfig, *, steps=(0, 10, 20), code=CODE, env=ENV):
    """A synthetic parent run directory with checkpoints at ``steps``."""
    rd = tmp_path / "parent"
    (rd / "states").mkdir(parents=True)
    doc = {"config": cfg.to_dict(), "config_sha256": cfg.sha256(), "physics": True}
    (rd / "config.json").write_text(json.dumps(doc))
    for s in steps:
        arrays = {"x_curr": np.full((3, 2), float(s)), "x_prev": np.zeros((3, 2))}
        meta = {"day": s / 10, "stepper": {"step": s}, "series": {"day": [s]},
                "config_sha256": cfg.sha256(), "code": code, "environment": env}
        write_checkpoint(rd / "checkpoints", s, arrays, meta)
    np.save(rd / "states" / "state-s0000010.npy", np.arange(4.0))
    (rd / "samples").mkdir()
    np.save(rd / "samples" / "radiation-s0000010.npy", np.arange(6.0))
    return rd


def _cfg(**changes) -> RadiativeConfig:
    return PRESETS["earth-gray-dry"](days=2).with_(**changes)


# -- which fields may change ------------------------------------------------------

def test_every_observation_field_exists_and_nothing_else_is_ignored():
    names = {f.name for f in dataclasses.fields(RadiativeConfig)}
    assert OBSERVATION_FIELDS[CONFIG_SCHEMA] <= names
    base = _cfg().to_dict()
    for field in OBSERVATION_FIELDS[CONFIG_SCHEMA]:
        changed = dict(base, **{field: 7})
        assert numerical_difference(changed, base) == [], field
    # a numerical field, the duration and a field the code does not know
    assert numerical_difference(dict(base, dt=1.0), base) == ["dt"]
    assert numerical_difference(dict(base, days=3), base) == ["days"]
    assert numerical_difference(dict(base, novel=1), base) == ["novel"]
    assert numerical_difference(dict(base, experiment_id="other"), base) == []


def test_a_parent_with_another_cadence_is_admitted_on_the_same_commit(tmp_path):
    parent_cfg = _cfg(state_every_steps=122)
    rd = _parent(tmp_path, parent_cfg)
    mine = _cfg(state_every_steps=30, keep_checkpoints=9)
    p = ParentCheckpoint(rd / "checkpoints" / "checkpoint-s000000010.npz", mine.to_dict(),
                         physics=True, code=CODE, environment={})
    assert (p.basis, p.step, p.last_step) == ("same-commit", 10, 20)
    assert p.record()["config_sha256"] == parent_cfg.sha256()


def test_a_numerical_change_is_refused(tmp_path):
    rd = _parent(tmp_path, _cfg())
    with pytest.raises(ContinuationError, match="omega"):
        ParentCheckpoint(rd / "checkpoints" / "checkpoint-s000000010.npz",
                         _cfg(omega=-7.292e-5).to_dict(), physics=True, code=CODE,
                         environment=ENV)


def test_a_tampered_parent_is_refused(tmp_path):
    rd = _parent(tmp_path, _cfg())
    doc = json.loads((rd / "config.json").read_text())
    doc["config"]["dt"] = 1.0                       # no longer hashes to config_sha256
    (rd / "config.json").write_text(json.dumps(doc))
    with pytest.raises(ContinuationError, match="does not hash"):
        ParentCheckpoint(rd / "checkpoints" / "checkpoint-s000000010.npz", _cfg().to_dict(),
                         physics=True, code=CODE, environment=ENV)
    path = rd / "checkpoints" / "checkpoint-s000000020.npz"
    path.write_bytes(path.read_bytes()[:-50])
    with pytest.raises(ContinuationError):
        ParentCheckpoint(path, _cfg().to_dict(), physics=True, code=CODE, environment=ENV)


def test_a_modified_tree_is_a_development_replay(tmp_path):
    dirty = dict(CODE, git_dirty=True)
    rd = _parent(tmp_path, _cfg(), code=dirty)
    path = rd / "checkpoints" / "checkpoint-s000000010.npz"
    with pytest.raises(ContinuationError, match="modified source tree"):
        ParentCheckpoint(path, _cfg().to_dict(), physics=True, code=dirty, environment=ENV)
    p = ParentCheckpoint(path, _cfg().to_dict(), physics=True, code=dirty, environment=ENV,
                         allow_dirty=True)
    assert p.basis == "verified-replay"
    with pytest.raises(ContinuationError, match="environment"):
        ParentCheckpoint(path, _cfg().to_dict(), physics=True, code=dirty, environment={},
                         allow_dirty=True)


def test_another_commit_needs_the_recorded_environment(tmp_path):
    rd = _parent(tmp_path, _cfg())
    path = rd / "checkpoints" / "checkpoint-s000000010.npz"
    other = {"git_commit": "b" * 40, "git_dirty": False}
    with pytest.raises(ContinuationError, match="cupy"):
        ParentCheckpoint(path, _cfg().to_dict(), physics=True, code=other,
                         environment=dict(ENV, cupy="14.1.0"))
    p = ParentCheckpoint(path, _cfg().to_dict(), physics=True, code=other, environment=ENV)
    assert p.basis == "verified-replay"


def test_unidentified_code_never_establishes_the_same_commit(tmp_path):
    """Codex review of #136: with no Git metadata on either side, None ==
    None must not grant same-commit status; nor may a tree whose state is
    unknown. Both are held to the replay conditions."""
    unknown = {"git_commit": None, "git_dirty": None}
    rd = _parent(tmp_path, _cfg(), code=unknown)
    path = rd / "checkpoints" / "checkpoint-s000000010.npz"
    p = ParentCheckpoint(path, _cfg().to_dict(), physics=True, code=dict(unknown),
                         environment=ENV, allow_dirty=True)
    assert p.basis == "verified-replay"
    with pytest.raises(ContinuationError, match="unidentified source.*cupy"):
        ParentCheckpoint(path, _cfg().to_dict(), physics=True, code=dict(unknown),
                         environment=dict(ENV, cupy="14.1.0"), allow_dirty=True)
    # the same commit on both sides, but the parent's tree state unknown
    half = {"git_commit": CODE["git_commit"], "git_dirty": None}
    rd = _parent(tmp_path / "half", _cfg(), code=half)
    path = rd / "checkpoints" / "checkpoint-s000000010.npz"
    p = ParentCheckpoint(path, _cfg().to_dict(), physics=True, code=CODE, environment=ENV)
    assert p.basis == "verified-replay"
    # and an identified parent continued by unidentified code
    rd = _parent(tmp_path / "known", _cfg())
    path = rd / "checkpoints" / "checkpoint-s000000010.npz"
    p = ParentCheckpoint(path, _cfg().to_dict(), physics=True, code=dict(unknown),
                         environment=ENV, allow_dirty=True)
    assert p.basis == "verified-replay"


# -- the bitwise comparison ---------------------------------------------------------

def _comparison(tmp_path, *, required=True):
    rd = _parent(tmp_path, _cfg())
    p = ParentCheckpoint(rd / "checkpoints" / "checkpoint-s000000000.npz", _cfg().to_dict(),
                         physics=True, code=CODE, environment=ENV)
    out = tmp_path / "child"
    out.mkdir()
    return ReferenceComparison(out, p.record(), required=required), out


def _meta(step):
    return {"day": step / 10, "stepper": {"step": step}, "series": {"day": [step]}}


def test_identical_outputs_are_recorded_and_a_difference_stops_the_run(tmp_path):
    ref, out = _comparison(tmp_path)
    ref.file("states/state-s0000010.npy", np.arange(4.0))
    ref.file("states/state-s0000030.npy", np.ones(2))      # the parent has none: skipped
    ref.checkpoint(10, {"x_curr": np.full((3, 2), 10.0), "x_prev": np.zeros((3, 2))},
                   _meta(10))
    ver = json.loads((out / "verification.json").read_text())
    assert (ver["status"], ver["checkpoints"], ver["files"]) == \
        ("ok", [10], ["states/state-s0000010.npy"])
    bad = np.arange(4.0)
    bad[2] = np.nextafter(bad[2], 9.0)                      # one unit in the last place
    with pytest.raises(ContinuationError, match="1 of 4 values differ"):
        ref.file("states/state-s0000010.npy", bad)
    assert json.loads((out / "verification.json").read_text())["status"] == "mismatch"
    (out / "parent.json").write_text(json.dumps(ref.parent))
    with pytest.raises(ContinuationError, match="already diverged"):
        ReferenceComparison.load(out)


def test_checkpoint_metadata_and_skipped_checkpoints_are_differences(tmp_path):
    ref, _ = _comparison(tmp_path)
    arrays = {"x_curr": np.full((3, 2), 10.0), "x_prev": np.zeros((3, 2))}
    with pytest.raises(ContinuationError, match="series"):
        ref.checkpoint(10, arrays, dict(_meta(10), series={"day": [11]}))
    ref, _ = _comparison(tmp_path / "again")
    with pytest.raises(ContinuationError, match=r"\[10\] were not compared"):
        ref.checkpoint(15, arrays, _meta(15))               # the parent's step 10 skipped
    ref, _ = _comparison(tmp_path / "same-commit", required=False)
    ref.checkpoint(15, arrays, _meta(15))                   # same commit: no coverage rule


def test_a_replay_across_commits_may_not_outrun_its_parent(tmp_path):
    ref, _ = _comparison(tmp_path)
    ref.check_end(20)
    with pytest.raises(ContinuationError, match="last checkpoint is step 20"):
        ref.check_end(21)
    _comparison(tmp_path / "same", required=False)[0].check_end(10 ** 6)


def test_resuming_a_replay_rechecks_the_environment(tmp_path):
    """Codex review of #136: a verified replay stopped and resumed after
    the environment changed must be refused, not only at admission."""
    ref, out = _comparison(tmp_path)
    (out / "parent.json").write_text(json.dumps(dict(ref.parent, basis="verified-replay")))
    again = ReferenceComparison.load(out)
    assert again.required
    again.check_environment(dict(ENV))
    with pytest.raises(ContinuationError, match="cannot be resumed here.*cupy"):
        again.check_environment(dict(ENV, cupy="14.1.0"))
    with pytest.raises(ContinuationError, match="device"):
        again.check_environment({k: v for k, v in ENV.items() if k != "device"})
    # a same-commit continuation resumes as an ordinary run does
    same, _ = _comparison(tmp_path / "same", required=False)
    same.check_environment({})


def test_resuming_a_same_commit_continuation_rechecks_the_code(tmp_path):
    """Codex review of #134: a continuation admitted on the same commit and
    resumed from a modified tree, or on another commit, would keep that
    basis and skip the replay conditions; it is refused instead."""
    same, out = _comparison(tmp_path, required=False)
    (out / "parent.json").write_text(json.dumps(same.parent))
    again = ReferenceComparison.load(out)
    assert again.parent["basis"] == "same-commit" and not again.required
    again.check_code(dict(CODE))
    for code in (dict(CODE, git_dirty=True), dict(CODE, git_dirty=None),
                 dict(CODE, git_commit="d" * 40), {}):
        with pytest.raises(ContinuationError, match="cannot be resumed on that basis"):
            again.check_code(code)
    # a verified replay is held to its references instead, whatever the code
    replay, _ = _comparison(tmp_path / "replay")
    replay.parent = dict(replay.parent, basis="verified-replay")
    replay.check_code(dict(CODE, git_dirty=True))


def test_a_replay_must_write_each_parent_checkpoint_whatever_its_cadence(tmp_path):
    """Codex review of #134: a verified replay with a sparser checkpoint
    cadence than its parent must still write, and compare, a checkpoint at
    every parent checkpoint after its start; a same-commit continuation
    keeps its own cadence."""
    ref, _ = _comparison(tmp_path)                 # parent checkpoints 0, 10, 20; start 0
    assert [s for s in range(25) if ref.requires_checkpoint(s)] == [10, 20]
    same, _ = _comparison(tmp_path / "same", required=False)
    assert not any(same.requires_checkpoint(s) for s in range(25))


def test_a_missing_or_changed_parent_reference_fails_a_replay(tmp_path):
    """Codex review of #136: which references a replay must compare is
    fixed when it is admitted; one that disappears or changes later is a
    failure, never a skipped comparison."""
    arrays = {"x_curr": np.full((3, 2), 10.0), "x_prev": np.zeros((3, 2))}
    ref, out = _comparison(tmp_path)
    assert ref.parent["reference"]["checkpoints"].keys() == {"10", "20"}
    assert ref.parent["reference"]["states"] == ["states/state-s0000010.npy"]
    assert ref.parent["reference"]["samples"] == ["samples/radiation-s0000010.npy"]
    parent_dir = tmp_path / "parent"

    # a checkpoint pruned (or the whole parent moved) during the replay
    (parent_dir / "checkpoints" / "checkpoint-s000000010.npz").unlink()
    with pytest.raises(ContinuationError, match="checkpoint-s000000010.*missing"):
        ref.checkpoint(10, arrays, _meta(10))
    assert json.loads((out / "verification.json").read_text())["status"] == "mismatch"
    # ... and the coverage rule still counts it, from the recorded inventory
    ref, _ = _comparison(tmp_path / "pruned")
    (tmp_path / "pruned" / "parent" / "checkpoints" / "checkpoint-s000000010.npz").unlink()
    with pytest.raises(ContinuationError, match=r"\[10\] were not compared"):
        ref.checkpoint(15, arrays, _meta(15))

    # a checkpoint replaced after admission
    ref, _ = _comparison(tmp_path / "replaced")
    write_checkpoint(tmp_path / "replaced" / "parent" / "checkpoints", 10,
                     {"x_curr": np.full((3, 2), 10.0), "x_prev": np.zeros((3, 2))},
                     {"day": 1.0, "stepper": {"step": 10}, "series": {"day": [10]},
                      "config_sha256": _cfg().sha256(), "code": CODE, "environment": {}})
    with pytest.raises(ContinuationError, match="changed after the replay was admitted"):
        ref.checkpoint(10, arrays, _meta(10))

    # a state file and a whole-run file that were there at admission
    ref, _ = _comparison(tmp_path / "states")
    (tmp_path / "states" / "parent" / "states" / "state-s0000010.npy").unlink()
    with pytest.raises(ContinuationError, match="state-s0000010.*missing"):
        ref.file("states/state-s0000010.npy", np.arange(4.0))
    # a sample file likewise (Codex review of #152)
    ref, _ = _comparison(tmp_path / "samples")
    (tmp_path / "samples" / "parent" / "samples" / "radiation-s0000010.npy").unlink()
    with pytest.raises(ContinuationError, match="radiation-s0000010.*missing"):
        ref.file("samples/radiation-s0000010.npy", np.arange(6.0))
    rd = _parent(tmp_path / "finals", _cfg())
    (rd / "series.json").write_text("{}")
    p = ParentCheckpoint(rd / "checkpoints" / "checkpoint-s000000000.npz", _cfg().to_dict(),
                         physics=True, code=CODE, environment=ENV)
    (tmp_path / "finals" / "child").mkdir()
    ref = ReferenceComparison(tmp_path / "finals" / "child", p.record(), required=True)
    (rd / "series.json").unlink()
    with pytest.raises(ContinuationError, match="series.json.*missing"):
        ref.final("series.json", b"{}")
    ref.final("means.npz", b"")                     # absent at admission: not required

    # a same-commit continuation keeps comparing only what exists
    same, _ = _comparison(tmp_path / "same", required=False)
    (tmp_path / "same" / "parent" / "states" / "state-s0000010.npy").unlink()
    same.file("states/state-s0000010.npy", np.arange(4.0))


def test_a_replay_record_without_an_inventory_cannot_be_resumed(tmp_path):
    ref, out = _comparison(tmp_path)
    record = {k: v for k, v in ref.parent.items() if k != "reference"}
    record["basis"] = "verified-replay"
    (out / "parent.json").write_text(json.dumps(record))
    with pytest.raises(ContinuationError, match="no inventory"):
        ReferenceComparison.load(out)


# -- end to end on the GPU -------------------------------------------------------------

def _tiny_run_config(**changes) -> RadiativeConfig:
    from test_radiative_dynamical import _sand_surface, _tiny
    base = PRESETS["earth-gray-dry"](days=2)
    settings = dict(experiment_id="continuation-test",
                    vertical={"kind": "frierson", "nlev": 10}, checkpoint_every_days=1,
                    state_every_days=1, keep_checkpoints=10, radiation_interval=3,
                    surface=_sand_surface())
    return _tiny(base, **dict(settings, **changes))


@needs_cuda
def test_a_continuation_with_another_cadence_reproduces_its_parent(tmp_path, monkeypatch):
    """Parent: 2 days of gray Earth over the THAI sand, held radiation,
    snapshots every 4 steps. Child: from the day-1 checkpoint, snapshots
    every 6 steps. Every coincident state, surface, substrate and
    checkpoint, the final series and means are the parent's bits. A tampered
    parent snapshot stops a second child; a third, on a pretend other
    commit, is a verified replay."""
    from tropoi.run.radiative import experiment as rx
    real_environment = rx.environment_identity
    clean = {"git_commit": "c" * 40, "git_dirty": False}
    monkeypatch.setattr(rx, "code_identity", lambda: dict(clean))
    quiet = dict(allow_dirty=True, log=lambda s: None)
    parent = rx.RadiativeRun(_tiny_run_config(state_every_steps=4), tmp_path / "parent", **quiet)
    assert parent.run()["status"] == "completed"
    ckpt = sorted((tmp_path / "parent" / "checkpoints").glob("checkpoint-*.npz"))[1]

    # every observation field changed at once
    child_cfg = _tiny_run_config(state_every_steps=6, state_every_days=2,
                                 radiation_every_steps=5,
                                 checkpoint_every_days=2, keep_checkpoints=3)
    assert set(numerical_difference(child_cfg.to_dict(), parent.cfg.to_dict())) == set()
    assert {k for k, v in child_cfg.to_dict().items()
            if parent.cfg.to_dict().get(k) != v} == OBSERVATION_FIELDS[CONFIG_SCHEMA]
    child = rx.RadiativeRun(child_cfg, tmp_path / "child", continue_from=ckpt, **quiet)
    assert child.parent.basis == "same-commit"
    assert child.run()["status"] == "completed"
    ver = json.loads((tmp_path / "child" / "verification.json").read_text())
    assert ver["status"] == "ok"
    assert len(ver["checkpoints"]) == 2                       # its start and day 2
    assert sorted(ver["finals"]) == ["means.npz", "series.json"]
    names = [f.split("/")[1] for f in ver["files"]]
    for kind in ("state", "surface", "substrate"):
        assert any(n.startswith(f"{kind}-s") for n in names), kind
        assert f"{kind}-d00002.npy" in names, kind
        # its initial state is the parent's state at the checkpoint
        assert f"{kind}-d00001.npy" in names, kind

    # and so are the native ground samples and the fluxes at common steps
    assert {n.split("-")[0] for f, n in (x.split("/") for x in ver["files"]) if f == "samples"} \
        == {"substrate_anomaly", "surface_anomaly", "radiation"}

    # one unit in the last place of one flux: the states still agree
    flux = tmp_path / "parent" / "samples" / next(n for n in names if n.startswith("radiation-"))
    original = flux.read_bytes()
    values = np.load(flux)
    values.flat[0] = np.nextafter(values.flat[0], np.inf)
    np.save(flux, values)
    with pytest.raises(ContinuationError, match="samples/radiation-s.*1 of"):
        rx.RadiativeRun(child_cfg, tmp_path / "fluxes", continue_from=ckpt, **quiet).run()
    flux.write_bytes(original)

    # one unit in the last place of one sand cell of one parent snapshot
    tampered = tmp_path / "parent" / "states" / next(
        n for n in names if n.startswith("substrate-s"))
    original = tampered.read_bytes()
    cells = np.load(tampered)
    cells[0, 0] = np.nextafter(cells[0, 0], 0.0)
    np.save(tampered, cells)
    broken = rx.RadiativeRun(child_cfg, tmp_path / "broken", continue_from=ckpt, **quiet)
    with pytest.raises(ContinuationError, match="substrate-s.*1 of"):
        broken.run()
    with pytest.raises(rx.RunError, match="already diverged"):
        rx.RadiativeRun(child_cfg, tmp_path / "broken", continue_from=ckpt, **quiet)
    tampered.write_bytes(original)

    # another commit, same environment: a verified replay, held to every
    # parent checkpoint and refused past the parent's end
    monkeypatch.setattr(rx, "code_identity", lambda: {"git_commit": "d" * 40,
                                                      "git_dirty": False})
    replay = rx.RadiativeRun(child_cfg, tmp_path / "replay", continue_from=ckpt, **quiet)
    assert replay.parent.basis == "verified-replay"
    assert replay.run()["status"] == "completed"
    assert json.loads((tmp_path / "replay" / "verification.json").read_text())["status"] == "ok"
    # from day 0 with a two-day cadence: it still writes and compares the
    # parent's day-1 checkpoint (Codex review of #134)
    first = sorted((tmp_path / "parent" / "checkpoints").glob("checkpoint-*.npz"))[0]
    sparse = rx.RadiativeRun(child_cfg, tmp_path / "sparse", continue_from=first, **quiet)
    assert sparse.parent.basis == "verified-replay"
    assert sparse.run()["status"] == "completed"
    ver = json.loads((tmp_path / "sparse" / "verification.json").read_text())
    assert ver["status"] == "ok" and len(ver["checkpoints"]) == 3     # days 0, 1 and 2
    # resumed in another environment: refused (Codex review of #136)
    monkeypatch.setattr(rx, "environment_identity",
                        lambda: dict(real_environment(), cupy="0.0.0-other"))
    with pytest.raises(rx.RunError, match="cannot be resumed here.*cupy"):
        rx.RadiativeRun(child_cfg, tmp_path / "replay", **quiet)
    monkeypatch.setattr(rx, "environment_identity", real_environment)
    longer = _tiny_run_config(state_every_steps=6, days=3)
    with pytest.raises(rx.RunError, match="different numerical experiment.*days"):
        rx.RadiativeRun(longer, tmp_path / "longer", continue_from=ckpt, **quiet)


@needs_cuda
def test_a_finished_capsule_is_continued_replayed_and_forked(tmp_path, monkeypatch):
    """The run directory is gone: only the capsule is left. Continued on the
    same commit and replayed on another, the run gives the capsule's bits,
    the last checkpoint and the whole-run files included."""
    from tropoi.representation.archive.trop import Trop
    from tropoi.run.finalize import finalize_run
    from tropoi.run.radiative import experiment as rx
    monkeypatch.setattr(rx, "code_identity", lambda: dict(CODE))
    quiet = dict(allow_dirty=True, log=lambda s: None)
    cfg = _tiny_run_config(state_every_steps=6, radiation_every_steps=3)
    rx.RadiativeRun(cfg, tmp_path / "parent", **quiet).run()
    capsule = finalize_run(tmp_path / "parent", log=lambda s: None)
    assert not (tmp_path / "parent").exists()
    start = capsule / "checkpoints" / f"checkpoint-s{cfg.step_at(86400.0):09d}.npz"
    for name, basis, commit in (("child", "same-commit", CODE["git_commit"]),
                                ("replay", "verified-replay", "d" * 40)):
        monkeypatch.setattr(rx, "code_identity",
                            lambda c=commit: {"git_commit": c, "git_dirty": False})
        run = rx.RadiativeRun(cfg, tmp_path / name, continue_from=start, **quiet)
        assert run.parent.basis == basis and run.run()["status"] == "completed"
        done = json.loads((tmp_path / name / "verification.json").read_text())
        assert done["status"] == "ok" and len(done["checkpoints"]) == 2
        assert sorted(done["finals"]) == ["means.npz", "series.json"]
        written = {f"{d}/{p.name}" for d in ("states", "samples")
                   for p in (tmp_path / name / d).glob("*.npy")}
        assert written == set(done["files"])          # every file was compared
    fork = rx.RadiativeRun(cfg, tmp_path / "fork", fork_from=start, **quiet)
    assert fork.parent.basis == "fork" and fork.run()["status"] == "completed"
    with Trop(finalize_run(tmp_path / "fork", log=lambda s: None)) as t:
        assert t.metadata["fork"]["run_dir"] == str(capsule)
