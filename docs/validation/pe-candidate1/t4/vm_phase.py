"""Colab phase driver of the candidate 1 T4 evidence.

    colab exec -s SESSION -f vm_phase.py --env PHASE=traj|perf|fine|suite

Runs one phase's commands in the ``main`` and ``cand`` trees under
``/content/w`` (vm_setup.py), logs each to ``out/``, archives ``out/`` to
``/content/out-<phase>.tgz`` and exits with a non-zero status if any required
command failed.

Exit status (corrected after the T4 run; see the provenance note in
../README.md):

* every command's return code is recorded in ``out/phase-<phase>-outcomes.json``;
* a failing command does not stop the phase: the remaining commands still run,
  so the evidence is collected in full, and the archive is written before the
  phase exits;
* a non-zero return code counts as success only where a command declares that
  code as expected *and* the artifact that proves its work was done exists
  (nsys's 143 at the end of its capture range; pytest's 1 when tests fail,
  with a summary line in the log). Nothing is suppressed globally;
* the suite phase also requires the failing node IDs of ``main`` and ``cand``
  to be identical.
"""
from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import re
import subprocess
import sys
import time
from typing import Callable

CASES = ["hs-t42l20", "earth-t21", "thai-ck-t21"]


@dataclasses.dataclass
class Command:
    tree: str
    cmd: str
    log: str
    env: dict | None = None
    #: expected non-zero return codes: rc -> (reason, check(out_dir, log_path) -> bool)
    expected: dict = dataclasses.field(default_factory=dict)


def run(root: pathlib.Path, out: pathlib.Path, command: Command) -> int:
    """Run one command in its tree, logging to out/<log>; return its return code."""
    t = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {command.tree}: {command.cmd}", flush=True)
    with open(out / command.log, "w") as f:
        p = subprocess.Popen(command.cmd, shell=True, cwd=root / command.tree,
                             env=command.env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            f.write(line)
            f.flush()
            if any(k in line for k in ('"after_steps"', "passed", "failed", "Error", "error:",
                                       'bare_seconds_per_step"', 'seconds_per_step"')):
                print("   ", line.rstrip()[:300], flush=True)
        rc = p.wait()
    print(f"    rc={rc} {time.time() - t:.0f}s", flush=True)
    return rc


def judge(command: Command, rc: int, out: pathlib.Path) -> dict:
    """The outcome of one command: ok only for rc 0, or for an expected rc
    whose artifact check passes."""
    doc = {"tree": command.tree, "cmd": command.cmd, "log": command.log, "rc": rc}
    if rc == 0:
        return {**doc, "ok": True}
    if rc in command.expected:
        reason, check = command.expected[rc]
        verified = bool(check(out, out / command.log))
        return {**doc, "ok": verified, "expected": reason, "artifact_verified": verified}
    return {**doc, "ok": False}


def execute(commands: list, root: pathlib.Path, out: pathlib.Path) -> list:
    """Run every command (a failure does not stop the others); outcomes in order."""
    outcomes = []
    for command in commands:
        try:
            rc = run(root, out, command)
        except OSError as exc:                       # the command could not start
            outcomes.append({"tree": command.tree, "cmd": command.cmd, "log": command.log,
                             "rc": None, "ok": False, "error": str(exc)})
            continue
        outcomes.append(judge(command, rc, out))
    return outcomes


def run_phase(phase: str, commands: list, root: pathlib.Path, out: pathlib.Path,
              archive: pathlib.Path, comparisons: tuple = ()) -> int:
    """Execute, compare, record, archive; return the phase's exit status."""
    out.mkdir(parents=True, exist_ok=True)
    outcomes = execute(commands, root, out)
    for name, compare in comparisons:
        try:
            ok, detail = compare(out)
        except Exception as exc:                     # noqa: BLE001  (recorded as a failure)
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        outcomes.append({"comparison": name, "ok": bool(ok), "detail": detail})
    failed = [o for o in outcomes if not o["ok"]]
    (out / f"phase-{phase}-outcomes.json").write_text(
        json.dumps({"phase": phase, "ok": not failed, "outcomes": outcomes}, indent=1))
    archived = subprocess.run(["tar", "czf", str(archive), out.name], cwd=out.parent).returncode
    for o in failed:
        print("FAILED:", o.get("cmd") or o.get("comparison"), "rc=", o.get("rc"), flush=True)
    print("DONE", phase, "ok" if not failed and archived == 0 else "FAILED", flush=True)
    return 1 if failed or archived != 0 else 0


# -- artifact checks for the expected non-zero return codes ------------------------------------

def _file(path: pathlib.Path) -> Callable:
    return lambda out, log: path.is_file() and path.stat().st_size > 0


_PYTEST_SUMMARY = re.compile(r"\b\d+ (failed|passed)\b.* in [\d.]+s")


def _pytest_ran(out: pathlib.Path, log: pathlib.Path) -> bool:
    """pytest's return code 1 means tests ran and some failed: accepted only
    with its summary line in the log (an interrupted run has none)."""
    return log.is_file() and bool(_PYTEST_SUMMARY.search(log.read_text(errors="replace")))


def failing_ids(log: pathlib.Path) -> list:
    return sorted({line.split(" - ")[0].strip()
                   for line in log.read_text(errors="replace").splitlines()
                   if line.startswith(("FAILED ", "ERROR "))})


def _same_failing_ids(out: pathlib.Path):
    main, cand = failing_ids(out / "suite-main.log"), failing_ids(out / "suite-cand.log")
    only_main, only_cand = sorted(set(main) - set(cand)), sorted(set(cand) - set(main))
    return (not only_main and not only_cand,
            {"main": len(main), "cand": len(cand), "only_main": only_main, "only_cand": only_cand})


def commands_for(phase: str, root: pathlib.Path, out: pathlib.Path):
    """(commands, comparisons) of a phase."""
    env = dict(os.environ, PYTHONPATH="src:.", TROPOI_OPACITY_PATH=str(root / "opacity"))
    commands, comparisons = [], ()
    if phase == "traj":
        for c in CASES:
            for tree in ("main", "cand"):
                tool = "tools/colab/pe_trajectory.py" if tree == "cand" else \
                    "../cand/tools/colab/pe_trajectory.py"
                commands.append(Command(tree, f"python {tool} {out}/traj-{tree}-{c}.json {c} "
                                              f"--warm 6 --steps 72", f"traj-{tree}-{c}.log", env))
    elif phase == "perf":
        for c in CASES:
            for i, tree in enumerate(("main", "cand", "cand", "main")):
                commands.append(Command(tree, f"python ../pe_profile.py {out}/perf-{tree}-{i} "
                                              f"throughput {c}", f"perf-{tree}-{i}-{c}.log", env))
    elif phase == "fine":
        fine = dict(env, PE_PROFILE_FINE="1")
        for c in CASES:
            for tree in ("main", "cand"):
                commands.append(Command(tree, f"python ../pe_profile.py {out}/fine-{tree} sync {c}",
                                        f"fine-{tree}-{c}.log", fine))
        for c in ("hs-t42l20", "earth-t21"):
            for tree in ("main", "cand"):
                rep = out / f"nsys-{tree}-{c}.nsys-rep"
                # nsys ends the application when the capture range closes
                # (--capture-range-end=stop-shutdown): 143, with the report written
                commands.append(Command(
                    tree, f"nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi "
                          f"-o {out}/nsys-{tree}-{c} -f true python ../pe_profile.py "
                          f"{out}/nvtx-{tree} nvtx {c}", f"nsys-{tree}-{c}.log", env,
                    expected={143: ("nsys stop-shutdown at the end of the capture range",
                                    _file(rep))}))
                commands.append(Command(
                    tree, f"nsys stats -q -r cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum -f csv "
                          f"-o {out}/stats-{tree}-{c} {rep}", f"stats-{tree}-{c}.log", env))
    elif phase == "suite":
        for tree in ("main", "cand"):
            commands.append(Command(tree, "python -m pytest -q -m 'not slow' -p no:cacheprovider -rfE",
                                    f"suite-{tree}.log", env,
                                    expected={1: ("pytest: tests ran and some failed",
                                                  _pytest_ran)}))
        comparisons = (("identical failing node IDs (main, cand)", _same_failing_ids),)
    else:
        raise SystemExit(f"unknown PHASE {phase!r}")
    return commands, comparisons


def main(phase: str, root: str = "/content/w") -> int:
    root = pathlib.Path(root)
    out = root / "out"
    out.mkdir(parents=True, exist_ok=True)
    commands, comparisons = commands_for(phase, root, out)
    return run_phase(phase, commands, root, out, root.parent / f"out-{phase}.tgz", comparisons)


if __name__ == "__main__":
    status = main(os.environ["PHASE"], os.environ.get("PE_PHASE_ROOT", "/content/w"))
    if status:
        sys.exit(status)
