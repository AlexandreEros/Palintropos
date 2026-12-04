"""Exit status of the candidate 1 Colab phase driver
(docs/validation/pe-candidate1/t4/vm_phase.py).

A phase must not report success when a required command fails; a failure
must not stop the remaining commands; the archive is written before the phase
exits; and a non-zero return code is accepted only where a command declares
it as expected and its artifact exists.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tarfile

import pytest

DRIVER = (pathlib.Path(__file__).resolve().parents[1]
          / "docs/validation/pe-candidate1/t4/vm_phase.py")


@pytest.fixture(scope="module")
def vm():
    spec = importlib.util.spec_from_file_location("vm_phase", DRIVER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod            # dataclasses resolve their module
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(spec.name, None)


@pytest.fixture
def root(tmp_path):
    (tmp_path / "w" / "main").mkdir(parents=True)
    return tmp_path / "w"


def _py(code: str) -> str:
    return f'"{sys.executable}" -c "{code}"'


def _phase(vm, root, commands, comparisons=()):
    out = root / "out"
    archive = root.parent / "out-test.tgz"
    status = vm.run_phase("test", commands, root, out, archive, comparisons)
    doc = json.loads((out / "phase-test-outcomes.json").read_text())
    return status, doc, archive


def test_run_returns_the_return_code(vm, root):
    (root / "out").mkdir()
    assert vm.run(root, root / "out", vm.Command("main", _py("raise SystemExit(7)"), "a.log")) == 7
    assert vm.run(root, root / "out", vm.Command("main", _py("pass"), "b.log")) == 0


def test_a_failure_fails_the_phase_but_not_the_remaining_commands(vm, root):
    status, doc, archive = _phase(vm, root, [
        vm.Command("main", _py("raise SystemExit(3)"), "first.log"),
        vm.Command("main", _py("open('after.txt', 'w').write('ran')"), "second.log"),
    ])
    assert status != 0 and doc["ok"] is False
    assert [o["rc"] for o in doc["outcomes"]] == [3, 0]
    assert (root / "main" / "after.txt").read_text() == "ran"
    assert archive.is_file()
    with tarfile.open(archive) as t:
        assert "out/phase-test-outcomes.json" in t.getnames()


def test_all_successful_commands_pass(vm, root):
    status, doc, archive = _phase(vm, root, [vm.Command("main", _py("pass"), "a.log")])
    assert status == 0 and doc["ok"] is True and archive.is_file()


def test_an_expected_code_counts_only_with_its_artifact(vm, root):
    made = root / "made.rep"
    missing = root / "missing.rep"
    made.write_text("report")
    expected = lambda p: {143: ("stop-shutdown", vm._file(p))}  # noqa: E731
    status, doc, _ = _phase(vm, root, [
        vm.Command("main", _py("raise SystemExit(143)"), "ok.log", expected=expected(made)),
    ])
    assert status == 0 and doc["outcomes"][0]["artifact_verified"] is True
    status, doc, _ = _phase(vm, root, [
        vm.Command("main", _py("raise SystemExit(143)"), "bad.log", expected=expected(missing)),
    ])
    assert status != 0 and doc["outcomes"][0]["artifact_verified"] is False


def test_an_expected_code_is_scoped_to_its_command(vm, root):
    """143 is accepted for the command that declares it, not for another."""
    status, doc, _ = _phase(vm, root, [
        vm.Command("main", _py("raise SystemExit(143)"), "plain.log"),
    ])
    assert status != 0 and doc["outcomes"][0]["ok"] is False


def test_pytest_failures_need_a_summary_line(vm, root):
    expected = {1: ("tests failed", vm._pytest_ran)}
    status, _, _ = _phase(vm, root, [vm.Command(
        "main", _py("print('FAILED t.py::a - x'); print('1 failed, 3 passed in 0.10s'); "
                    "raise SystemExit(1)"), "suite.log", expected=expected)])
    assert status == 0
    status, _, _ = _phase(vm, root, [vm.Command(
        "main", _py("print('collection interrupted'); raise SystemExit(1)"), "suite.log",
        expected=expected)])
    assert status != 0


def test_suite_comparison_requires_identical_failing_ids(vm, root):
    out = root / "out"
    out.mkdir()
    (out / "suite-main.log").write_text("FAILED t.py::a - boom\nERROR t.py::b\n")
    (out / "suite-cand.log").write_text("FAILED t.py::a - other\nERROR t.py::b\n")
    assert vm._same_failing_ids(out)[0] is True
    (out / "suite-cand.log").write_text("FAILED t.py::a - x\nFAILED t.py::c - y\n")
    ok, detail = vm._same_failing_ids(out)
    assert ok is False and detail["only_main"] == ["ERROR t.py::b"]
    status, doc, _ = _phase(vm, root, [],
                            comparisons=(("ids", vm._same_failing_ids),))
    assert status != 0 and doc["outcomes"][0]["comparison"] == "ids"


def test_a_comparison_that_raises_fails_the_phase(vm, root):
    def broken(out):
        raise FileNotFoundError("suite-main.log")
    status, doc, _ = _phase(vm, root, [], comparisons=(("broken", broken),))
    assert status != 0 and "FileNotFoundError" in doc["outcomes"][0]["detail"]


def test_every_phase_declares_its_commands(vm, root):
    for phase in ("traj", "perf", "fine", "suite"):
        commands, _ = vm.commands_for(phase, root, root / "out")
        assert commands
    nsys = [c for c in vm.commands_for("fine", root, root / "out")[0] if c.cmd.startswith("nsys profile")]
    assert nsys and all(set(c.expected) == {143} for c in nsys)
    others = [c for p in ("traj", "perf") for c in vm.commands_for(p, root, root / "out")[0]]
    assert all(not c.expected for c in others)
