"""The semi-implicit PE driver's experiment lifecycle (GPU), on the
composition of docs/validation/held-suarez-public/RECONSTRUCTED-INVOCATION.json
reduced to T21L10 and four days (spin-up one day, one-day blocks).

Ported from the retired Held-Suarez driver's tests: a stop and a crash after
a checkpoint resume bitwise; the RK4 start-up runs once per experiment; the
online block statistics equal an offline recomputation from the daily
samples; a resume refuses another configuration, another commit, a modified
tree and a corrupt checkpoint; checkpoints without a configuration are not
started over; a backup directory receives the checkpoints and states,
refuses another experiment, and a failing copy does not stop the run. Not
ported: the mid-day stop (this driver stops only at reporting days).
"""
from __future__ import annotations

import json
import pathlib
import shutil

import numpy as np
import pytest

from tropoi.run.checkpoint import CheckpointError, list_checkpoints, read_checkpoint

DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs" / "validation" / "held-suarez-public"
CODE = {"git_commit": "test-commit", "git_dirty": False}


def _has_cuda():
    try:
        import cupy as cp
        return cp.is_available()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_cuda(), reason="CUDA/CuPy not available")


def _argv():
    argv = list(json.loads((DOCS / "RECONSTRUCTED-INVOCATION.json").read_text())["argv"])
    sub = {"nlat": "32", "nlon": "64", "l_max": "22", "retained_truncation": "21",
           "nlev": "10", "reference_degree": "21"}
    out = []
    for tok in argv:
        k, sep, _ = tok.partition("=")
        out.append(f"{k}={sub[k]}" if sep and k in sub else tok)
    i = out.index("--duration")
    out[i + 1] = "345600s"
    i = out.index("--statistics")
    out[i + 2:i + 5] = ["sample_interval=86400s", "spinup=86400s", "block=86400s"]
    i = out.index("--checkpoints")
    out[i + 2:i + 4] = ["interval=86400s", "keep=5"]
    i = out.index("--states")
    out[i + 2] = "interval=86400s"
    return out


def _cfg(**changes):
    import dataclasses
    from tropoi.cli.compose import expand, to_config
    cfg = to_config(*expand(_argv()))
    return dataclasses.replace(cfg, experiment_id="t", **changes)


def _driver(cfg, rd, monkeypatch, code=CODE, **kw):
    import tropoi.run.radiative.experiment as ex
    monkeypatch.setattr(ex, "code_identity", lambda: dict(code))
    return ex.RadiativeRun(cfg, rd, log=lambda s: None, **kw)


def _final(rd):
    _, newest = list_checkpoints(rd / "checkpoints")[-1]
    return read_checkpoint(newest)


@pytest.fixture(scope="module")
def uninterrupted(tmp_path_factory):
    import tropoi.run.radiative.experiment as ex
    mp = pytest.MonkeyPatch()
    samples = {}
    real = ex.daily_sample

    def recording(model, state, x_prev):
        s = real(model, state, x_prev)
        samples[len(samples)] = s
        return s
    mp.setattr(ex, "daily_sample", recording)
    rd = tmp_path_factory.mktemp("pe") / "full"
    run = _driver(_cfg(), rd, mp)
    res = run.run()
    mp.undo()
    return rd, res, samples, run


def test_stop_and_crash_resume_bitwise_with_one_startup(uninterrupted, tmp_path, monkeypatch):
    from tropoi.temporal.semi_implicit import SemiImplicitLeapfrogStepper
    calls = []
    orig = SemiImplicitLeapfrogStepper._startup

    def counting(self):
        calls.append(self.step_count)
        return orig(self)
    monkeypatch.setattr(SemiImplicitLeapfrogStepper, "_startup", counting)
    full_dir, res, _, _ = uninterrupted
    assert res["status"] == "completed"
    rd = tmp_path / "split"
    first = _driver(_cfg(), rd, monkeypatch)
    assert first.run(until_day=2)["status"] == "reached"
    for _ in range(10):                       # a crash: steps after the checkpoint are lost
        first.stepper.step()
    del first
    second = _driver(_cfg(), rd, monkeypatch)
    assert second.step == 240
    assert second.run()["status"] == "completed"
    assert calls == [0]
    a_arr, a_meta = _final(full_dir)
    b_arr, b_meta = _final(rd)
    assert set(a_arr) == set(b_arr)
    for k in sorted(a_arr):
        assert a_arr[k].tobytes() == b_arr[k].tobytes(), k
    events = [json.loads(x) for x in (rd / "events.jsonl").read_text().splitlines()]
    resumed = [e for e in events if e["event"] == "resumed"]
    assert len(resumed) == 1 and set(resumed[0]["verified_arrays"]) == set(b_arr)
    assert resumed[0]["config_sha256"] == _cfg().sha256()
    assert resumed[0]["git_commit"] == CODE["git_commit"]


def test_online_statistics_equal_offline_recomputation(uninterrupted):
    from tropoi.run.zonal_statistics import SQUARE_KEYS, ZONAL_KEYS
    rd, _, samples, run = uninterrupted
    assert sorted(samples) == [0, 1, 2, 3, 4]         # daily samples, day 0 included
    day_of = {i: i for i in samples}
    bm = run.stats.block_means()
    assert run.stats.n_blocks == 3
    worst = 0.0
    for b in range(run.stats.n_blocks):
        days = [i for i in samples if run.stats.block_of(day_of[i]) == b]
        assert days
        for k in ZONAL_KEYS:
            off = np.mean([samples[i][k] for i in days], axis=0)
            worst = max(worst, float(np.abs(bm[k][b] - off).max() / np.abs(off).max()))
        for k in SQUARE_KEYS:
            off = np.mean([samples[i][k] ** 2 for i in days], axis=0)
            worst = max(worst, float(np.abs(bm[f"{k}_sq"][b] - off).max() / np.abs(off).max()))
    assert worst <= 1e-12
    with np.load(rd / "statistics.npz") as z:
        assert np.array_equal(z["block_u"], bm["u"])
        assert np.array_equal(z["counts"], run.stats.counts)


def test_resume_refuses_configuration_commit_dirt_and_corruption(uninterrupted, tmp_path,
                                                                 monkeypatch):
    from tropoi.run.provenance import RunError
    rd = tmp_path / "copy"
    shutil.copytree(uninterrupted[0], rd)
    with pytest.raises(RunError, match="different experiment"):
        _driver(_cfg(dt=900.0), rd, monkeypatch)
    with pytest.raises(RunError, match="commit"):
        _driver(_cfg(), rd, monkeypatch, code={"git_commit": "other", "git_dirty": False})
    with pytest.raises(RunError, match="modified source tree"):
        _driver(_cfg(), rd, monkeypatch, code={"git_commit": "test-commit", "git_dirty": True})
    _, newest = list_checkpoints(rd / "checkpoints")[-1]
    raw = bytearray(newest.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    newest.write_bytes(bytes(raw))
    with pytest.raises(CheckpointError):
        _driver(_cfg(), rd, monkeypatch)


def test_orphaned_checkpoints_are_not_started_over(uninterrupted, tmp_path, monkeypatch):
    from tropoi.run.provenance import RunError
    rd = tmp_path / "orphan"
    shutil.copytree(uninterrupted[0], rd)
    (rd / "config.json").unlink()
    with pytest.raises(RunError, match="config.json is missing"):
        _driver(_cfg(), rd, monkeypatch)


def test_backup_directory(uninterrupted, tmp_path, monkeypatch):
    """Checkpoints and states reach the backup; a backup of another
    experiment is refused; a failing copy (a dropped drive mount) is logged
    and the run completes."""
    import tropoi.run.radiative.experiment as ex
    from tropoi.run.provenance import RunError
    good = tmp_path / "drive"
    run = _driver(_cfg(), tmp_path / "ok", monkeypatch, backup_dir=good)
    run.run(until_day=1)
    assert (good / "states" / "state-d00001.npy").exists()
    assert [s for s, _ in list_checkpoints(good / "checkpoints")] == [0, 120]
    assert json.loads((good / "config.json").read_text())["config_sha256"] == _cfg().sha256()
    with pytest.raises(RunError, match="another configuration"):
        _driver(_cfg(dt=900.0), tmp_path / "other", monkeypatch, backup_dir=good)

    def broken(*a, **k):
        raise OSError(107, "Transport endpoint is not connected")
    monkeypatch.setattr(ex, "backup_files", broken)
    run2 = _driver(_cfg(), tmp_path / "bad", monkeypatch, backup_dir=tmp_path / "drive2")
    assert run2.run()["status"] == "completed"
    events = [json.loads(x)["event"] for x in
              (tmp_path / "bad" / "events.jsonl").read_text().splitlines()]
    assert "backup_failed" in events and "aborted" not in events
