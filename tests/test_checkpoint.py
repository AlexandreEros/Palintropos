"""Atomic, hash-verified checkpoints (CPU): round trip, tampering and
truncation, schema, listing that ignores temporaries, pruning and backup
copies."""
from __future__ import annotations

import numpy as np
import pytest

from tropoi.run.checkpoint import (CHECKPOINT_SCHEMA, CheckpointError, backup_files,
                                   list_checkpoints, prune_checkpoints, read_checkpoint,
                                   write_checkpoint)


def _arrays(seed=0):
    rng = np.random.default_rng(seed)
    return {"x_curr": rng.standard_normal((5, 4, 4)) + 1j * rng.standard_normal((5, 4, 4)),
            "stats_counts": np.arange(3, dtype=np.int64), "series_day": np.arange(4.0)}


def test_checkpoint_round_trip_verifies_every_array(tmp_path):
    arrays = _arrays()
    p = write_checkpoint(tmp_path, 72, arrays, {"day": 1.0, "note": "x"})
    assert p.name == "checkpoint-s000000072.npz"
    got, meta = read_checkpoint(p)
    assert meta["schema"] == CHECKPOINT_SCHEMA and meta["day"] == 1.0
    assert set(meta["arrays"]) == set(arrays)
    for k, a in arrays.items():
        assert got[k].tobytes() == a.tobytes() and got[k].dtype == a.dtype
    assert not list(tmp_path.glob("*.tmp"))                         # temp file renamed


def test_checkpoint_tampering_and_truncation_are_detected(tmp_path):
    p = write_checkpoint(tmp_path, 1, _arrays(), {"day": 0.0})
    raw = bytearray(p.read_bytes())
    # flip one byte inside the x_curr payload
    arrays, meta = read_checkpoint(p)
    needle = arrays["x_curr"].tobytes()[:16]
    i = bytes(raw).find(needle)
    assert i > 0
    raw[i + 3] ^= 0xFF
    bad = tmp_path / "checkpoint-s000000002.npz"
    bad.write_bytes(bytes(raw))
    with pytest.raises(CheckpointError, match="SHA-256|unreadable"):
        read_checkpoint(bad)
    trunc = tmp_path / "checkpoint-s000000003.npz"
    trunc.write_bytes(p.read_bytes()[: len(raw) // 2])
    with pytest.raises(CheckpointError):
        read_checkpoint(trunc)


def test_checkpoint_schema_is_enforced(tmp_path, monkeypatch):
    import tropoi.run.checkpoint as ck
    monkeypatch.setattr(ck, "CHECKPOINT_SCHEMA", "palintropos.held_suarez.checkpoint/0")
    p = ck.write_checkpoint(tmp_path, 5, _arrays(), {"day": 0.0})
    monkeypatch.undo()
    with pytest.raises(CheckpointError, match="schema"):
        read_checkpoint(p)


def test_listing_ignores_temporaries_pruning_and_backup(tmp_path):
    d = tmp_path / "ck"
    for s in (72, 144, 216, 288):
        write_checkpoint(d, s, _arrays(s), {"day": s / 72})
    (d / "checkpoint-s000000360.npz.tmp").write_bytes(b"partial")
    assert [s for s, _ in list_checkpoints(d)] == [72, 144, 216, 288]
    deleted = prune_checkpoints(d, 3)
    assert [p.name for p in deleted] == ["checkpoint-s000000072.npz"]
    bdir = tmp_path / "drive"
    extra = tmp_path / "series.json"
    extra.write_text("{}")
    for s, p in list_checkpoints(d):
        backup_files(p, [extra], bdir, keep=2)
    assert [s for s, _ in list_checkpoints(bdir / "checkpoints")] == [216, 288]
    assert (bdir / "series.json").read_text() == "{}"
