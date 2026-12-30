"""Colab phase driver of the spectral curl/divergence evidence.

    colab exec -s SESSION -f vm_phase.py --env PHASE=gate|tests|ab|perf|fine|limit|thai|suite|prod

Trees under /content/w: vm_setup.py. The executor is the one of
docs/validation/pe-candidate1/t4/vm_phase.py: every return code is recorded,
a failure does not stop the remaining commands, and the phase fails if a
required command or comparison failed. The untimed phases (gate, limit, suite)
run two commands at a time; the timed ones run alone.
"""
from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

W = pathlib.Path(os.environ.get("PE_PHASE_ROOT", "/content/w"))
_spec = importlib.util.spec_from_file_location(
    "vm1", W / "cand/docs/validation/pe-candidate1/t4/vm_phase.py")
vm1 = importlib.util.module_from_spec(_spec)
sys.modules["vm1"] = vm1
_spec.loader.exec_module(vm1)
Command = vm1.Command

CASES = ["hs-t42l20", "earth-t21", "thai-ck-t21"]
TREES = ["main", "control", "cand"]
PARTS = 4
OPERATORS = "src/tropoi/spatial/operators/spectral_operators.py"
PROFILE = "../cand/tools/colab/pe_profile.py"
TESTS = ("tests/test_spectral_curl_div.py tests/test_sigma_column_native.py "
         "tests/test_batched_spectral_derivatives.py tests/test_pe_tendency.py "
         "tests/test_pe_structure.py")


def _same_trajectories(out):
    detail, ok = {}, True
    for c in CASES:
        docs = [json.loads((out / f"traj-{t}-{c}.json").read_text()) for t in TREES]
        hashes = [d["after_steps"]["all"] for d in docs]
        same = (len(set(hashes)) == 1 and len({d["after_warm"]["all"] for d in docs}) == 1
                and len({d["config_sha256"] for d in docs}) == 1)
        detail[c] = {**{t: h[:16] for t, h in zip(TREES, hashes)}, "identical": same}
        ok = ok and same
    return ok, detail


def _same_limit(out):
    a, b = (json.loads((out / f"limit-{t}.json").read_text()) for t in ("main", "cand"))
    same = a["stopped_at_step"] == b["stopped_at_step"] and a["states"] == b["states"]
    return same, {t: {"stopped_at_step": d["stopped_at_step"], "message": d.get("message")}
                  for t, d in (("main", a), ("cand", b))}


def _versions():
    return " ".join(f"{n}=../{t}/{OPERATORS}"
                    for n, t in (("main", "main"), ("control", "control"), ("native", "cand")))


def _same_failing_ids(out):
    ids = {t: set().union(*(vm1.failing_ids(out / f"suite-{t}-{p}.log") for p in range(PARTS)))
           for t in ("main", "cand")}
    return ids["main"] == ids["cand"], {
        "main": len(ids["main"]), "cand": len(ids["cand"]),
        "only_main": sorted(ids["main"] - ids["cand"]), "only_cand": sorted(ids["cand"] - ids["main"]),
        "both": sorted(ids["main"] & ids["cand"])}


def commands_for(phase, out):
    env = dict(os.environ, PYTHONPATH="src:.", TROPOI_OPACITY_PATH=str(W / "opacity"))
    cmds, comparisons = [], ()
    if phase == "gate":
        cmds.append(Command("cand", f"python -m pytest -q -p no:cacheprovider -rfEs {TESTS}",
                            "gate-tests.log", env))
        for c in reversed(CASES):
            for t in TREES:
                cmds.append(Command(t, f"python ../cand/tools/colab/pe_trajectory.py "
                                       f"{out}/traj-{t}-{c}.json {c} --warm 6 --steps 72",
                                    f"traj-{t}-{c}.log", env))
        comparisons = (("trajectories identical (6 + 72 steps; main, control, cand)",
                        _same_trajectories),)
    elif phase == "tests":
        # the gate's tests again, after the correction of their planetary radius
        cmds.append(Command("cand", "git fetch -q && git checkout -q cc8db75 && "
                                    "git diff --stat 9454800 HEAD -- src tools", "tests-checkout.log", env))
        cmds.append(Command("cand", f"python -m pytest -q -p no:cacheprovider -rfEs {TESTS}",
                            "gate-tests.log", env))
    elif phase == "ab":
        for c in CASES:
            cmds.append(Command("cand", f"python tools/colab/curl_div_ab.py {out}/ab-{c}.json {c} {_versions()}",
                                f"ab-{c}.log", env))
    elif phase == "limit":
        # the ab phase stopped on THAI after some 600 steps: does main alone?
        for t in ("main", "cand"):
            cmds.append(Command(t, f"python /content/thai_limit.py {out}/limit-{t}.json",
                                f"limit-{t}.log", env))
        comparisons = (("the case stops at the same step in the same state", _same_limit),)
    elif phase == "thai":
        c = "thai-ck-t21"
        cmds.append(Command("cand", f"python tools/colab/curl_div_ab.py {out}/ab-{c}.json {c} "
                                    f"{_versions()} --rounds 16 --block 6", f"ab-{c}.log", env))
    elif phase == "perf":
        for c in CASES:
            for i, t in enumerate(TREES + TREES[::-1]):
                cmds.append(Command(t, f"python {PROFILE} {out}/perf-{t}-{i} throughput {c}",
                                    f"perf-{t}-{i}-{c}.log", env))
    elif phase == "prod":
        # the production loop again, control against cand, 6 alternated pairs
        short = dict(env, PE_PROFILE_STEPS="3")
        for c in CASES:
            for i, t in enumerate(("control", "cand", "cand", "control") * 3):
                cmds.append(Command(t, f"python {PROFILE} {out}/prod-{t}-{i} throughput {c}",
                                    f"prod-{t}-{i}-{c}.log", short))
    elif phase == "fine":
        for c in CASES:
            for t in TREES:
                cmds.append(Command(t, f"python {PROFILE} {out}/fine-{t} sync {c}",
                                    f"fine-{t}-{c}.log", env))
                rep = out / f"nsys-{t}-{c}.nsys-rep"
                short = dict(env, PE_PROFILE_STEPS="12")
                cmds.append(Command(
                    t, f"nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi "
                       f"-o {out}/nsys-{t}-{c} -f true python {PROFILE} {out}/nvtx-{t} nvtx {c}",
                    f"nsys-{t}-{c}.log", short,
                    expected={143: ("nsys stop-shutdown at the end of the capture range",
                                    vm1._file(rep))}))
                cmds.append(Command(
                    t, f"nsys stats -q -r cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum -f csv "
                       f"-o {out}/stats-{t}-{c} {rep}", f"stats-{t}-{c}.log", env))
    elif phase == "suite":
        files = sorted(p.name for p in (W / "main/tests").glob("test_*.py"))
        for p in range(PARTS):
            part = " ".join(f"tests/{f}" for f in files[p::PARTS])
            for t in ("main", "cand"):
                cmds.append(Command(
                    t, f"python -m pytest -q -m 'not slow' -p no:cacheprovider -rfE {part}",
                    f"suite-{t}-{p}.log", env,
                    expected={1: ("pytest: tests ran and some failed", vm1._pytest_ran)}))
        comparisons = (("identical failing node IDs (main, cand)", _same_failing_ids),)
    else:
        raise SystemExit(f"unknown PHASE {phase!r}")
    return cmds, comparisons


def main(phase):
    out = W / f"out-{phase}"
    out.mkdir(parents=True, exist_ok=True)
    cmds, comparisons = commands_for(phase, out)
    if phase in ("gate", "limit", "suite"):
        one = vm1.execute

        def execute(commands, root, out):
            with ThreadPoolExecutor(2) as pool:
                return [o for r in pool.map(lambda c: one([c], root, out), commands) for o in r]
        vm1.execute = execute
    return vm1.run_phase(phase, cmds, W, out, W.parent / f"out-{phase}.tgz", comparisons)


if __name__ == "__main__":
    status = main(os.environ["PHASE"])
    if status:
        sys.exit(status)
