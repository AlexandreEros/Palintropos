"""The ``.trop`` capsule and its finalization (CPU).

Synthetic radiative run directories, laid out as ``RadiativeRun`` leaves
them, become capsules: what goes in comes out bit for bit, the directory is
deleted only after a verified capsule is in place, an interruption at any
point loses nothing, and anything incomplete, damaged or foreign is refused.
"""
from __future__ import annotations

import json
import shutil
import zipfile

import numpy as np
import pytest

from tropoi.physics.materials import Stratum
from tropoi.representation.archive.capsule import open_storage
from tropoi.representation.archive.trop import (ARRAYS, METADATA, Trop, TropError, TropWriter,
                                                assets_directory, is_trop, unpacked)
from tropoi.run import finalize
from tropoi.run.continuation import ContinuationError
from tropoi.run.finalize import FinalizeError, capsule_path, completed_capsule, finalize_run
from tropoi.run.invocation import command_line, invocation
from tropoi.run.radiative.config import PRESETS, RadiativeConfig

SAND = {"kind": "conductive", "albedo": 0.3, "emissivity": 1.0, "geothermal_flux": 0.0,
        "initial_temperature": 285.0, "max_iterations": 50,
        "mesh": {"kind": "interfaces", "interfaces": [0.0, 0.1, 0.5, 3.0]},
        "strata": [Stratum.volumetric(3.0, 2.0e6, 2.0, name="sand", source="test").to_dict()]}
K, N, NLAT, NLON = 3, 5, 8, 16
STEPS = (0, 30, 60, 72, 90, 120, 144)       # the start, every 30 steps, the ends of days 1 and 2


def config(**changes) -> RadiativeConfig:
    return PRESETS["earth-gray-dry"](days=2).with_(
        experiment_id="synthetic", l_max=N - 1, retained_truncation=N - 2, nlat=NLAT, nlon=NLON,
        vertical={"kind": "uniform", "nlev": K}, state_every_days=1, state_every_steps=30,
        radiation_interval=5, surface=SAND,
        sensible={**PRESETS["earth-gray-dry"]().sensible, "implicit": True}).with_(**changes)


def make_run(run_dir, cfg=None, *, ground=True, status="completed"):
    """What a finished ``RadiativeRun`` leaves, with random fields."""
    cfg = cfg or config()
    rng = np.random.default_rng(3)
    for name in ("states", "samples", "checkpoints"):
        (run_dir / name).mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(
        {"config": cfg.to_dict(), "config_sha256": cfg.sha256(), "physics": True,
         "code": {"git_commit": "a" * 40, "git_dirty": False}, "invocation": invocation()}))
    events = [{"event": "created"}] + ([{"event": status}] if status else [])
    (run_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (run_dir / "series.json").write_text(json.dumps({"day": [0, 1, 2], "seconds": [0, 86400, 172800]}))
    (run_dir / "checkpoints" / "checkpoint-s000000144.npz").write_bytes(b"recovery state")
    for step in STEPS:
        tags = [f"s{step:07d}"] if step and step % 30 == 0 else []
        tags += [f"d{step // 72:05d}"] if step % 72 == 0 else []
        state = rng.normal(size=(3 * K + 1, N, N)) + 1j * rng.normal(size=(3 * K + 1, N, N))
        soil = rng.normal(size=(3, NLAT * NLON)) / 3
        skin = rng.normal(size=NLAT * NLON) / 3
        for tag in tags:
            np.save(run_dir / "states" / f"state-{tag}.npy", state)
            np.save(run_dir / "states" / f"surface-{tag}.npy", 300.0 + skin)
            if ground:
                np.save(run_dir / "states" / f"substrate-{tag}.npy", 300.0 + soil)
                np.save(run_dir / "samples" / f"substrate_anomaly-{tag}.npy", soil)
                np.save(run_dir / "samples" / f"surface_anomaly-{tag}.npy", skin)
    (run_dir / "samples" / "radiation.json").write_text('{"variables": ["lw_up", "lw_down"]}')
    for step in cfg.radiation_sample_steps():
        np.save(run_dir / "samples" / f"radiation-s{step:07d}.npy",
                rng.normal(size=(2, K + 1, NLAT * NLON)))
    return run_dir


def contents(root) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def run_dir(tmp_path):
    return make_run(tmp_path / "run")


# -- what is in it ----------------------------------------------------------------------

def test_a_finished_run_becomes_one_file_that_numpy_reads(run_dir):
    before = contents(run_dir)
    capsule = finalize_run(run_dir)
    assert capsule == run_dir.with_name("run.trop") and is_trop(capsule)
    assert [p.name for p in run_dir.parent.iterdir()] == ["run.trop"]
    with np.load(capsule) as z:
        shapes = {name: z[name].shape for name in ARRAYS}
        atmosphere, surface, substrate = z["atmosphere"], z["surface"], z["substrate"]
    assert shapes == {"atmosphere": (7, 3, K, N, N), "surface": (7, 2, 1, NLAT, NLON),
                      "substrate": (7, 1, 3, NLAT, NLON), "radiation": (2, 2, K + 1, NLAT, NLON)}

    def saved(name):
        import io
        return np.load(io.BytesIO(before[name]))
    state = saved("states/state-s0000060.npy")
    assert np.array_equal(atmosphere[2].reshape(-1, N, N), state[:-1])
    assert np.array_equal(surface[2, 0, 0, :N, :N], state[-1])
    assert np.array_equal(surface[2, 1, 0].real.ravel(), saved("samples/surface_anomaly-s0000060.npy"))
    assert np.array_equal(substrate[2, 0].reshape(3, -1), saved("samples/substrate_anomaly-s0000060.npy"))


def test_metadata_describes_every_axis_without_the_directory(run_dir):
    with Trop(finalize_run(run_dir)) as t:
        meta = t.metadata
        times = {name: t.times(name).tolist() for name in ARRAYS}
        t.verify()
    assert times["atmosphere"] == times["surface"] == [1200.0 * s for s in STEPS]
    radiation = meta["arrays"]["radiation"]
    # every fourth atmospheric sample, and the last step
    assert radiation["steps"] == [120, 144] and times["radiation"] == [144000.0, 172800.0]
    # calls after 0, 5, ... steps; each on the state two steps before the step it is used in
    assert radiation["state_steps"] == [114, 139]
    for name in ARRAYS:
        for v in meta["arrays"][name]["variables"]:
            assert v["units"] and v["representation"] in ("grid", "spectral") and v["extent"]
    ground, = meta["arrays"]["substrate"]["variables"]
    assert ground["offset"] == 300.0
    assert meta["substrate"]["interfaces"] == [0.0, 0.1, 0.5, 3.0]
    assert len(meta["horizontal"]["latitudes_deg"]) == NLAT
    assert len(meta["vertical"]["interfaces"]) == K + 1
    assert meta["constants"]["radius_m"] == 6.376e6
    assert str(run_dir.parent) not in json.dumps(meta)


def test_the_unpacked_directory_is_what_the_file_readers_had(run_dir):
    before = contents(run_dir)
    times = open_storage(run_dir).times
    capsule = finalize_run(run_dir)
    after = contents(unpacked(capsule))
    # one file per state (a step can have had two tags, with the same bytes)
    for name, data in after.items():
        assert data == before[name], name
    dropped = {n for n in before if n not in after}
    assert all(n.startswith(("checkpoints/", "samples/")) or "s0000" in n for n in dropped)
    assert np.array_equal(open_storage(capsule).times, times)
    assert assets_directory(unpacked(capsule)) == capsule.with_name("run-assets")


def test_the_original_command_line_is_kept_exactly(tmp_path):
    argv = ["tropoi", "run", "my world.toml", "--set", 'planet.radius_m=3.4e6', "--duration", "2 d"]
    with command_line(argv):
        run = make_run(tmp_path / "run")
    (run / "invocations.jsonl").write_text(
        json.dumps({"time": "t0", "argv": argv, "command": "x"}) + "\n"
        + json.dumps({"time": "t1", "argv": argv + ["--allow-dirty"], "command": "y"}) + "\n")
    with Trop(finalize_run(run)) as t:
        assert t.metadata["invocation"]["argv"] == argv
        assert t.metadata["invocation"]["command"] == \
            "tropoi run 'my world.toml' --set planet.radius_m=3.4e6 --duration '2 d'"
        assert [x["time"] for x in t.metadata["later_invocations"]] == ["t1"]
        assert RadiativeConfig.from_dict(t.metadata["configuration"]) == config()
    assert invocation()["argv"] is None


def test_files_the_run_did_not_write_are_carried_along(run_dir):
    (run_dir / "notes").mkdir()
    (run_dir / "notes" / "mine.txt").write_text("keep me")
    with Trop(finalize_run(run_dir)) as t:
        assert t.record("notes/mine.txt") == b"keep me"
        # and so are the checkpoints the run kept, byte for byte
        assert t.record("checkpoints/checkpoint-s000000144.npz") == b"recovery state"


def test_infinite_values_stay_standard_json(tmp_path):
    w = TropWriter(tmp_path / "x.trop")
    for name in ARRAYS:
        w.array(name, (0, 0, 0, 0), float, (), 0, {"times_s": [], "variables": []})
    w.close({"day_hours": float("inf")})
    with Trop(w.publish()) as t:
        assert float(t.metadata["day_hours"]) == float("inf")
    json.loads(zipfile.ZipFile(tmp_path / "x.trop").read(METADATA),
               parse_constant=lambda c: pytest.fail(c))


# -- nothing is deleted before the capsule is safe ----------------------------------------

def test_retention_is_explicit(run_dir):
    before = contents(run_dir)
    capsule = finalize_run(run_dir, keep_intermediates=True)
    assert contents(run_dir) == before
    assert completed_capsule(run_dir, "config_sha256", config().sha256()) == capsule
    assert contents(run_dir) == before               # and stays so on a rerun


@pytest.mark.parametrize("fail_at", ["array", "record", "close", "_compare", "publish"])
def test_a_failure_before_publication_leaves_the_run_as_it_was(run_dir, monkeypatch, fail_at):
    before = contents(run_dir)

    def boom(*a, **k):
        raise OSError("disk full")
    owner = finalize if fail_at == "_compare" else TropWriter
    monkeypatch.setattr(owner, fail_at, boom)
    with pytest.raises((FinalizeError, OSError), match="disk full"):
        finalize_run(run_dir)
    assert contents(run_dir) == before and not capsule_path(run_dir).exists()
    monkeypatch.undo()
    assert finalize_run(run_dir).is_file()           # the same call succeeds afterwards


def test_a_capsule_that_differs_from_its_source_is_not_published(run_dir, monkeypatch):
    before = contents(run_dir)
    frames = Trop.frames

    def corrupted(self, name):
        for frame in frames(self, name):
            yield frame + 1 if name == "substrate" else frame
    monkeypatch.setattr(Trop, "frames", corrupted)
    with pytest.raises(FinalizeError, match="substrate.npy differs from its source at sample 0"):
        finalize_run(run_dir)
    assert contents(run_dir) == before
    assert [p.name for p in run_dir.parent.iterdir()] == ["run"]


@pytest.mark.parametrize("deleted", [0, 5])
def test_an_interrupted_removal_is_finished_by_the_next_run(run_dir, monkeypatch, deleted):
    """``deleted`` files were gone when the process died; 0: before the rename."""
    def killed(path, *a, **k):
        for p in sorted(p for p in path.rglob("*") if p.is_file())[:deleted]:
            p.unlink()
        raise KeyboardInterrupt
    if deleted:
        monkeypatch.setattr(finalize.shutil, "rmtree", killed)
    else:
        monkeypatch.setattr(finalize, "_remove", killed)
    with pytest.raises(KeyboardInterrupt):
        finalize_run(run_dir)
    monkeypatch.undo()
    assert capsule_path(run_dir).is_file()
    done = completed_capsule(run_dir, "config_sha256", config().sha256())
    assert [p.name for p in run_dir.parent.iterdir()] == [done.name]
    with Trop(done) as t:
        t.verify()


def test_a_damaged_capsule_does_not_cost_the_directory(run_dir):
    copy = run_dir.with_name("copy")
    shutil.copytree(run_dir, copy)
    capsule = finalize_run(run_dir)
    shutil.move(copy, run_dir)                       # published, removal still to do
    data = bytearray(capsule.read_bytes())
    data[len(data) // 3] ^= 0xFF
    capsule.write_bytes(data)
    with pytest.raises(FinalizeError, match="was kept"):
        completed_capsule(run_dir, "config_sha256", config().sha256())
    assert (run_dir / "states").is_dir()


def test_a_capsule_holds_the_initial_state_or_is_not_made(run_dir):
    (run_dir / "states" / "state-d00000.npy").unlink()
    with pytest.raises(FinalizeError, match=r"initial state \(step 0\) was not saved"):
        finalize_run(run_dir)
    assert run_dir.is_dir() and not capsule_path(run_dir).exists()


@pytest.mark.parametrize("times,missing", [
    ([], "initial"), ([86400.0], "initial"), ([0.0], "final"), ([0.0, 21600.0], "final")])
def test_a_stacked_run_needs_both_ends(times, missing):
    config = {"duration_days": 1.0, "dt_snapshots": 21600.0}
    with pytest.raises(FinalizeError, match=f"the {missing} state"):
        finalize._require_both_ends(times, config)
    finalize._require_both_ends([0.0, 86400.0 - 1e-3], config)


def test_a_missing_sample_is_refused(run_dir):
    (run_dir / "states" / "state-s0000060.npy").unlink()
    with pytest.raises(FinalizeError, match="atmosphere sample.*step 60"):
        finalize_run(run_dir)
    assert run_dir.is_dir()


@pytest.mark.parametrize("status", [None, "aborted", "diverged"])
def test_only_completed_runs_are_finalized(tmp_path, status):
    run = make_run(tmp_path / "run", status=status)
    with pytest.raises(FinalizeError, match="not a completed run"):
        finalize_run(run)
    assert run.is_dir() and not capsule_path(run).exists()


def test_a_directory_that_is_not_a_run_is_refused(tmp_path, capsys):
    from tropoi.cli.main import main
    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / "a.jpg").write_bytes(b"x")
    assert main(["finalize", str(tmp_path / "photos")]) == 2
    assert "not a run directory" in capsys.readouterr().err
    assert (tmp_path / "photos" / "a.jpg").exists()


def test_a_directory_from_before_the_native_ground_samples_is_refused(run_dir):
    shutil.rmtree(run_dir / "samples")
    with pytest.raises(FinalizeError, match="sample"):
        finalize_run(run_dir)
    assert (run_dir / "states" / "substrate-d00001.npy").exists()


def test_a_capsule_of_another_experiment_is_not_taken_for_this_one(run_dir):
    finalize_run(run_dir)
    with pytest.raises(FinalizeError, match="holds another experiment"):
        completed_capsule(run_dir, "config_sha256", "0" * 64)


@pytest.mark.parametrize("kept", [False, True])
def test_a_capsule_of_the_other_physics_mode_is_not_taken_for_this_one(run_dir, kept, capsys):
    """``--adiabatic`` is not in the configuration hash (Codex review of #152)."""
    from tropoi.run.radiative.__main__ import main
    capsule = finalize_run(run_dir, keep_intermediates=kept)
    before = capsule.read_bytes()
    cfg = run_dir.parent / "cfg.json"
    cfg.write_text(json.dumps(config().to_dict()))
    argv = ["run", "--config", str(cfg), "--run-dir", str(run_dir)]
    assert main(argv) == 0 and "already completed" in capsys.readouterr().out
    with pytest.raises(FinalizeError, match="physics=True, this one has physics=False"):
        main(argv + ["--adiabatic"])
    assert capsule.read_bytes() == before and run_dir.exists() == kept


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("absolute", [False, True])
def test_finalizing_by_hand_moves_the_latest_run_pointer(tmp_path, nested, absolute, capsys):
    """Codex review of #152: the pointer named a directory that was deleted."""
    from tropoi.cli.main import main
    base = tmp_path / "runs"
    run = make_run(base / "exp" / "run" if nested else base / "run")
    pointer = base / "latest_run.txt"
    pointer.write_text(f"{run if absolute else run.relative_to(base)}\n")
    assert main(["finalize", str(run)]) == 0 and not run.exists()
    assert base / pointer.read_text().strip() == capsule_path(run)
    assert main(["inspect", str(base)]) == 0, capsys.readouterr().err
    # a pointer to another run stays
    other = make_run(run.with_name("other"))
    assert main(["finalize", str(other)]) == 0
    assert base / pointer.read_text().strip() == capsule_path(run)


def test_the_backup_directory_receives_the_finished_capsule(run_dir, tmp_path):
    """What the Held-Suarez command passes as ``published``: called with the verified capsule
    while the run directory still exists."""
    seen = []

    def published(capsule):
        seen.append((is_trop(capsule), run_dir.is_dir()))
    finalize_run(run_dir, published=published)
    assert seen == [(True, True)] and not run_dir.exists()


def test_the_gpu_viewer_reads_the_axes_of_every_quantity(run_dir):
    """Host side only: no array is loaded and CuPy is not imported."""
    from tropoi.representation.visual.gpu_viewer.archive import describe, is_run
    capsule = finalize_run(run_dir)
    info = describe(capsule)
    assert is_run(capsule) and info.solver == "pe" and info.rows == 3 * K + 1
    assert info.times.tolist() == [1200.0 * s for s in STEPS]
    assert info.grids["lw_up"].times.tolist() == [144000.0, 172800.0]
    assert info.grids["lw_up"].levels.size == K + 1
    assert info.grids["ground_temperature"].faces.tolist() == [0.0, 0.1, 0.5, 3.0]
    assert info.grids["surface_temperature"].levels is None


def test_the_gpu_viewer_refuses_a_grid_it_would_draw_in_the_wrong_place(run_dir):
    from tropoi.representation.visual.gpu_viewer.archive import describe
    capsule = finalize_run(run_dir)
    turned = capsule.with_name("turned.trop")
    with zipfile.ZipFile(capsule) as a, zipfile.ZipFile(turned, "w") as b:
        for name in a.namelist():
            data = a.read(name)
            if name == METADATA:
                meta = json.loads(data)
                meta["horizontal"]["latitudes_deg"].reverse()
                data = json.dumps(meta)
            b.writestr(name, data)
    with pytest.raises(ValueError, match="latitudes"):
        describe(turned)


# -- refusals of the reader ---------------------------------------------------------------

def test_unknown_formats_and_other_files_are_refused(tmp_path):
    bad = tmp_path / "x.trop"
    bad.write_bytes(b"not a zip")
    with pytest.raises(TropError, match="not a readable"):
        Trop(bad)
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr(METADATA, json.dumps({"format": "palintropos.trop/99"}))
    with pytest.raises(TropError, match="trop/99"):
        Trop(bad)


def test_records_cannot_escape_the_unpacked_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("TROPOI_CACHE_DIR", str(tmp_path / "cache"))
    w = TropWriter(tmp_path / "evil.trop")
    for name in ARRAYS:
        w.array(name, (0, 0, 0, 0), float, (), 0, {"times_s": [], "variables": []})
    source = tmp_path / "source"
    source.write_text("x")
    w.record("../../escaped", source)
    w.close({"directory": {}})
    with pytest.raises(ValueError):
        unpacked(w.publish())
    assert not list(tmp_path.rglob("escaped"))


def test_copies_left_by_a_killed_process_are_removed(run_dir, tmp_path, monkeypatch):
    import subprocess
    import sys
    from pathlib import Path
    cache = tmp_path / "cache"
    monkeypatch.setenv("TROPOI_CACHE_DIR", str(cache))
    capsule = finalize_run(run_dir)
    script = ("import os, sys\nfrom tropoi.representation.archive.trop import unpacked\n"
              "print(unpacked(sys.argv[1]), flush=True)\nos._exit(9)")
    left = subprocess.run([sys.executable, "-c", script, str(capsule)], capture_output=True,
                          text=True, check=False).stdout.strip()
    assert [p.name for p in cache.iterdir()] == [Path(left).parent.name]
    mine = unpacked(capsule)
    assert mine.is_dir() and [p.name for p in cache.iterdir()] == [mine.parent.name]


# -- starting a run from a capsule ----------------------------------------------------------

def with_checkpoints(run_dir, steps=(72, 144)):
    """The synthetic run with readable checkpoints."""
    from tropoi.run.held_suarez.checkpoint import write_checkpoint
    for step in steps:
        write_checkpoint(run_dir / "checkpoints", step, {"x_curr": np.full((3, 2), float(step))},
                         {"day": step / 72, "stepper": {"step": step}, "series": {"day": [0]},
                          "config_sha256": config().sha256(), "code": CODE, "environment": {}})
    return run_dir


CODE = {"git_commit": "a" * 40, "git_dirty": False}
START = "checkpoints/checkpoint-s000000072.npz"


def parent(path, **changes):
    from tropoi.run.continuation import ParentCheckpoint
    return ParentCheckpoint(path, config(**changes).to_dict(), physics=True, code=CODE,
                            environment={})


def test_a_capsule_gives_back_every_output_of_the_run_bit_for_bit(run_dir):
    from tropoi.run.parent_files import parent_files
    directory = parent_files(with_checkpoints(run_dir))
    capsule = parent_files(finalize_run(run_dir, keep_intermediates=True))
    names = directory.samples("states") + directory.samples("samples")
    assert {n.split("-")[0] for n in names} == {
        "states/state", "states/surface", "states/substrate", "samples/surface_anomaly",
        "samples/substrate_anomaly", "samples/radiation"}
    for name in names + names[::-1]:                 # in any order
        a, b = directory.array(name), capsule.array(name)
        assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes()), name
    assert set(capsule.samples("states") + capsule.samples("samples")) <= set(names)
    assert capsule.checkpoints() == directory.checkpoints()
    assert not capsule.has("states/state-s0000031.npy") and not capsule.has("states/x.npy")


def test_a_run_starts_from_a_capsule_as_from_its_directory(run_dir):
    from tropoi.run.continuation import ReferenceComparison
    from tropoi.run.fork import fork_directory
    with_checkpoints(run_dir)
    a = parent(run_dir / START)
    x, fork = a.record(), fork_directory("x", run_dir / START)
    capsule = finalize_run(run_dir)
    b = parent(capsule / START)
    assert not run_dir.exists() and fork_directory("x", capsule / START) == fork
    assert (a.meta, a.step, a.last_step, a.basis) == (b.meta, b.step, b.last_step, b.basis)
    assert a.arrays["x_curr"].tobytes() == b.arrays["x_curr"].tobytes()
    y = b.record()
    assert x["checkpoint_sha256"] == y["checkpoint_sha256"] and x["run_name"] == y["run_name"]
    assert x["reference"]["checkpoints"] == y["reference"]["checkpoints"]
    # the comparison is as strict: one unit in the last place of one flux
    child = run_dir.with_name("child")
    child.mkdir()
    ref = ReferenceComparison(child, y, required=True)
    name = y["reference"]["samples"][0]
    values = ref.files_of_parent.array(name).copy()
    ref.file(name, values)
    values.flat[0] = np.nextafter(values.flat[0], np.inf)
    with pytest.raises(ContinuationError, match="1 of"):
        ref.file(name, values)


def test_a_replay_whose_parent_capsule_is_gone_is_refused(run_dir):
    from tropoi.run.continuation import ReferenceComparison
    capsule = finalize_run(with_checkpoints(run_dir))
    record = parent(capsule / START).record()
    capsule.rename(capsule.with_name("moved.trop"))
    with pytest.raises(ContinuationError, match="no such capsule"):
        ReferenceComparison(run_dir, record, required=True)


def test_naming_a_capsule_alone_lists_its_checkpoints(run_dir):
    capsule = finalize_run(with_checkpoints(run_dir))
    with pytest.raises(ContinuationError, match="steps 72, 144"):
        parent(capsule)
    with pytest.raises(ContinuationError, match="no such checkpoint.*steps 72, 144"):
        parent(capsule / "checkpoints" / "checkpoint-s000000073.npz")


def test_a_capsule_without_checkpoints_says_so(run_dir):
    (run_dir / "checkpoints" / "checkpoint-s000000144.npz").unlink()
    with pytest.raises(ContinuationError, match="holds no checkpoints"):
        parent(finalize_run(run_dir))


def test_a_run_does_not_continue_into_its_parents_own_capsule(run_dir):
    from types import SimpleNamespace

    from tropoi.run.experiment.record import RunDirectoryError, prepare_run_directory
    capsule = finalize_run(with_checkpoints(run_dir))
    resolved = SimpleNamespace(run_directory=lambda base: run_dir)
    control = SimpleNamespace(out=None, fork_from=None, continue_from=str(capsule / START))
    with pytest.raises(RunDirectoryError, match="choose another --out"):
        prepare_run_directory(resolved, "runs", control)


# -- cadences -------------------------------------------------------------------------------

def test_the_flux_cadence_does_not_change_existing_configurations():
    base = PRESETS["earth-gray-dry"](days=2)
    assert "radiation_every_steps" not in base.to_dict()
    assert base.with_(radiation_every_steps=7).sha256() != base.sha256()
    assert RadiativeConfig.from_dict(base.to_dict()) == base


def test_flux_samples_follow_steps_not_days():
    cfg = config(dt=7000.0)                          # does not divide a day
    assert cfg.radiation_sample_steps() == {cfg.total_steps}
    assert cfg.with_(radiation_every_steps=7).radiation_sample_steps() == \
        {7, 14, 21, cfg.total_steps}
    daily = config().with_(state_every_steps=0, days=9)
    assert daily.radiation_sample_steps() == {4 * 72, 8 * 72, 9 * 72}
