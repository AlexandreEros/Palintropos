"""Experiment identity: the name, the document fingerprint, the execution
fingerprint and the record each new run keeps (CPU only, no solver run).

* The **name** (``id``, by default the definition's name) is a label.
* The **document fingerprint** hashes the merged document as written: it
  is provenance, and changes with spelling.
* The **execution fingerprint** hashes what the run computes: the model,
  the resolved configuration without its name, and the execution
  specification held outside it (an airless run's mode and step count). It
  names the run directory, is unchanged by how a quantity is spelled, and
  is untouched by stopping controls (``--until``, ``--max-wall-hours``),
  workers or the output location.
* The **record** (``experiment.json`` and ``invocations.jsonl``) is
  written with each new run; a directory is reused only when its record
  holds the same full execution fingerprint.
"""
import json
import pathlib

import numpy as np
import pytest

from tropoi.run.experiment import DocumentError, resolve


def _directory(name, *overrides):
    return resolve(name, list(overrides))[1].plan["run_directory"]


# -- the airless execution specification is part of the identity ---------------------------

def test_periodic_and_transient_airless_runs_have_different_directories():
    periodic = _directory("mercury-vpw99")
    one_day = _directory("mercury-vpw99", 'time.duration="1 d"')
    two_days = _directory("mercury-vpw99", 'time.duration="2 d"')
    assert len({periodic, one_day, two_days}) == 3


def test_an_airless_duration_resolves_the_same_however_it_is_spelled():
    assert _directory("mercury-vpw99", 'time.duration="1 d"') == \
        _directory("mercury-vpw99", 'time.duration="86400 s"') == \
        _directory("mercury-vpw99", 'time.duration="24 h"')


def test_durations_giving_the_same_step_count_are_the_same_execution():
    """A transient stops at the first step reaching the requested time
    (dt = 3518.78 s here), so 86 000 s and 1 d both run 25 steps; what was
    asked for is kept in the record, not in the identity."""
    a = resolve("mercury-vpw99", ['time.duration="86000 s"'])[1]
    b = resolve("mercury-vpw99", ['time.duration="1 d"'])[1]
    assert a.execution["steps"] == b.execution["steps"] == 25
    assert a.execution_fingerprint() == b.execution_fingerprint()
    assert a.document_fingerprint() != b.document_fingerprint()


def test_the_execution_specification_has_one_home():
    resolved = resolve("mercury-vpw99", ['time.duration="1 d"'])[1]
    assert resolved.execution == {"mode": "transient", "steps": 25}
    assert resolve("mercury-vpw99")[1].execution == {"mode": "periodic"}
    assert resolve("earth-gray-dry")[1].execution == {}
    assert resolved.plan["run_directory"] == str(resolved.run_directory("runs"))


# -- names, fingerprints and what they ignore ----------------------------------------------

def test_the_name_is_not_part_of_the_execution_fingerprint():
    a = resolve("held-suarez-smoke")[1]
    b = resolve("held-suarez-smoke", ['id="my-smoke"'])[1]
    assert a.experiment_id != b.experiment_id
    assert a.execution_fingerprint() == b.execution_fingerprint()
    assert pathlib.Path(b.plan["run_directory"]).name.startswith("my-smoke-")


def test_spelling_changes_the_document_fingerprint_only():
    a = resolve("held-suarez-smoke", ['integration.step="20 min"'])[1]
    b = resolve("held-suarez-smoke", ['integration.step="1200 s"'])[1]
    assert a.execution_fingerprint() == b.execution_fingerprint()
    assert a.document_fingerprint() != b.document_fingerprint()


def test_the_output_location_is_not_part_of_the_execution_fingerprint():
    a = resolve("rh4")[1]
    b = resolve("rh4", ['output.directory="elsewhere"'])[1]
    assert a.execution_fingerprint() == b.execution_fingerprint()


@pytest.mark.parametrize("name", ["held-suarez-smoke", "earth-gray-dry", "mercury-vpw99",
                                  "rh4", "williamson2", "pe-thermal-wave"])
def test_every_model_has_full_fingerprints(name):
    resolved = resolve(name)[1]
    for fingerprint in (resolved.execution_fingerprint(), resolved.document_fingerprint()):
        assert len(fingerprint) == 64 and int(fingerprint, 16) >= 0


# -- reusing a directory -------------------------------------------------------------------

def _prepare(resolved, base, control=None):
    from tropoi.run.experiment.models import RunControl
    from tropoi.run.experiment.record import prepare_run_directory
    return prepare_run_directory(resolved, base, control or RunControl())


def test_stopping_controls_do_not_change_the_run_directory(tmp_path):
    from tropoi.run.experiment.models import RunControl
    from tropoi.run.experiment.record import write_record
    resolved = resolve("held-suarez-smoke")[1]
    run_dir, state = _prepare(resolved, tmp_path, RunControl(until="1 d"))
    assert state == "new"
    run_dir.mkdir(parents=True)
    write_record(run_dir, resolved, RunControl(until="1 d"), code={"git_commit": "x"})
    again, state = _prepare(resolved, tmp_path,
                            RunControl(until="2 d", max_wall_hours=1.0, workers=4))
    assert (again, state) == (run_dir, "resume")


def test_a_differently_spelled_document_resumes_the_same_run(tmp_path):
    from tropoi.run.experiment.models import RunControl
    from tropoi.run.experiment.record import write_record
    first = resolve("held-suarez-smoke", ['integration.step="20 min"'])[1]
    run_dir, _ = _prepare(first, tmp_path)
    run_dir.mkdir(parents=True)
    write_record(run_dir, first, RunControl(), code={})
    second = resolve("held-suarez-smoke", ['integration.step="1200 s"'])[1]
    assert _prepare(second, tmp_path) == (run_dir, "resume")
    write_record(run_dir, second, RunControl(until="2 d"), code={})
    lines = (run_dir / "invocations.jsonl").read_text().splitlines()
    assert [json.loads(x)["document_sha256"] for x in lines] == \
        [first.document_fingerprint(), second.document_fingerprint()]
    assert json.loads(lines[1])["control"]["until"] == "2 d"
    record = json.loads((run_dir / "experiment.json").read_text())
    assert record["document_sha256"] == first.document_fingerprint()   # never rewritten


def test_a_directory_with_another_full_fingerprint_is_refused(tmp_path):
    """The directory name carries 8 hex digits; reuse needs all 64."""
    from tropoi.run.experiment.record import RunDirectoryError
    resolved = resolve("held-suarez-smoke")[1]
    run_dir = resolved.run_directory(tmp_path)
    run_dir.mkdir(parents=True)
    fingerprint = resolved.execution_fingerprint()
    forged = fingerprint[:8] + ("0" if fingerprint[8] != "0" else "1") + fingerprint[9:]
    (run_dir / "experiment.json").write_text(json.dumps({"execution_sha256": forged}))
    with pytest.raises(RunDirectoryError, match="another experiment"):
        _prepare(resolved, tmp_path)


def test_a_non_empty_directory_without_a_record_is_refused(tmp_path):
    from tropoi.run.experiment.record import RunDirectoryError
    resolved = resolve("held-suarez-smoke")[1]
    run_dir = resolved.run_directory(tmp_path)
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text("{}")
    with pytest.raises(RunDirectoryError, match="no experiment.json"):
        _prepare(resolved, tmp_path)


def test_an_empty_directory_is_new(tmp_path):
    resolved = resolve("held-suarez-smoke")[1]
    resolved.run_directory(tmp_path).mkdir(parents=True)
    assert _prepare(resolved, tmp_path)[1] == "new"


def test_the_record_is_never_written_over_another_experiment(tmp_path):
    from tropoi.run.experiment.models import RunControl
    from tropoi.run.experiment.record import RunDirectoryError, write_record
    a = resolve("held-suarez-smoke")[1]
    b = resolve("held-suarez-smoke", ['integration.step="900 s"'])[1]
    write_record(tmp_path, a, RunControl(), code={})
    with pytest.raises(RunDirectoryError):
        write_record(tmp_path, b, RunControl(), code={})


# -- the saved document stands alone ---------------------------------------------------------

@pytest.mark.parametrize("name,overrides", [
    ("dev-thai-ben2-ck-layer-linear-sand", ['physics.frictional_heating=true']),  # an extends chain
    ("mercury-vpw99", ['time.duration="1 d"']),
    ("held-suarez-smoke", ['id="renamed"', 'integration.step="20 min"']),
    ("rh4", [])])
def test_the_saved_document_resolves_to_the_same_execution(name, overrides, tmp_path):
    from tropoi.run.experiment.models import RunControl
    from tropoi.run.experiment.record import write_record
    resolved = resolve(name, overrides)[1]
    write_record(tmp_path, resolved, RunControl(), code={"git_commit": "abc"})
    record = json.loads((tmp_path / "experiment.json").read_text())
    assert "extends" not in record["document"]
    assert record["name"] == resolved.experiment_id
    assert record["execution_sha256"] == resolved.execution_fingerprint()
    assert record["document_sha256"] == resolved.document_fingerprint()
    assert record["sources"] and all("sha256" in s for s in record["sources"])
    assert record["overrides"] == overrides
    saved = tmp_path / "saved.json"
    saved.write_text(json.dumps(record["document"]))
    again = resolve(str(saved))[1]
    assert again.experiment_id == resolved.experiment_id
    assert again.execution_fingerprint() == resolved.execution_fingerprint()


# -- the flag models' capsules -------------------------------------------------------------

def _capsule_config(out, overwrite=False):
    """A real resolved BVE configuration, written under ``out``."""
    import dataclasses
    cfg = resolve("two-vortices-quick")[1].config
    return dataclasses.replace(cfg, out=str(out), overwrite=overwrite)


def _lifecycle(cfg, record):
    from tropoi.run.lifecycle import execute_with_provenance
    seen = {}

    def solver(c, run_dir, run_config):
        seen["dir"] = run_dir.path
        seen["run_config"] = dict(run_config)
        n = run_config["lmax"] + 1
        np.save(run_dir.path / "vorticity_coeffs.npy", np.zeros((2, n, n), complex))
        np.save(run_dir.path / "bve_snapshot_times.npy",
                np.array([0.0, run_config["duration_days"] * 86400.0]))
    execute_with_provenance(cfg, solver=solver, clean_artifacts=lambda d: None,
                            resolve_base_dir=lambda out: (pathlib.Path(out), False),
                            experiment_record=record, keep_intermediates=True)
    return seen


def test_a_flag_capsule_keeps_the_record_outside_its_run_config(tmp_path):
    record = {"experiment.json": {"name": "fake"}, "invocations.jsonl": [{"n": 1}]}
    seen = _lifecycle(_capsule_config(tmp_path), record)
    capsule = seen["dir"]
    assert json.loads((capsule / "experiment.json").read_text()) == {"name": "fake"}
    assert [json.loads(x) for x in (capsule / "invocations.jsonl").read_text().splitlines()] \
        == [{"n": 1}]
    config = json.loads((capsule / "config.json").read_text())
    assert "name" not in config and not any("record" in k for k in config)
    assert not any("record" in k for k in seen["run_config"])
    plain = _lifecycle(_capsule_config(tmp_path / "b"), None)["run_config"]
    differs = {k for k in plain if plain[k] != seen["run_config"].get(k)}
    assert set(plain) == set(seen["run_config"]) and differs <= {"out", "run_id"}


def test_an_overwritten_flag_capsule_does_not_keep_a_stale_record(tmp_path, monkeypatch):
    # The run's name holds the time to the second: both runs are given the same one.
    import datetime
    from tropoi.representation.archive import writer
    make, now = writer.make_run_id, datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    monkeypatch.setattr(writer, "make_run_id", lambda config, **kw: make(config, **{**kw, "now": now}))
    capsule = _lifecycle(_capsule_config(tmp_path), {"experiment.json": {"name": "fake"},
                                                     "invocations.jsonl": [{}]})["dir"]
    again = _lifecycle(_capsule_config(tmp_path, overwrite=True), None)["dir"]
    assert again == capsule
    assert not (capsule / "experiment.json").exists()
    assert not (capsule / "invocations.jsonl").exists()


def test_every_definition_has_an_execution_fingerprint():
    """The fingerprint serializes the configuration strictly (no fallback
    to repr), so an unexpected type fails here rather than hashing
    unstably."""
    from tropoi.run.experiment import definitions
    fingerprints = {name: resolve(name)[1].execution_fingerprint() for name in definitions()}
    assert len(set(fingerprints.values())) == len(fingerprints)


# -- refusals through the public command, before any solver is imported ----------------------

@pytest.mark.parametrize("name", ["held-suarez-smoke", "earth-gray-dry", "mercury-vpw99"])
@pytest.mark.parametrize("record", [None, "forged"])
def test_tropoi_run_refuses_a_foreign_directory_without_cuda(name, record, tmp_path, capsys):
    import sys
    from tropoi.cli.main import main
    resolved = resolve(name)[1]
    run_dir = resolved.run_directory(tmp_path)
    run_dir.mkdir(parents=True)
    if record is None:
        (run_dir / "stray.txt").write_text("x")
    else:
        (run_dir / "experiment.json").write_text(json.dumps(
            {"execution_sha256": resolved.execution_fingerprint()[:8] + "0" * 56}))
    before = set(sys.modules)
    assert main(["run", name, "--out", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert ("holds no experiment.json" if record is None else "holds another experiment") in err
    assert sorted(m for m in set(sys.modules) - before
                  if m.split(".")[0] in ("cupy", "matplotlib")) == []
    assert sorted(p.name for p in run_dir.iterdir()) == \
        (["stray.txt"] if record is None else ["experiment.json"])
