"""Colab phase driver of the candidate 2 T4 evidence.

    colab exec -s SESSION -f vm_phase.py --env PHASE=gate|suite|perf|fine|ncu

Trees under /content/w (vm_setup.py): base (a143ebd), main (89f9242, with
candidate 1), cand (candidate 2). The executor is the corrected candidate 1
driver (docs/validation/pe-candidate1/t4/vm_phase.py): every return code is
recorded, a failure does not stop the remaining commands, the archive is
written, and the phase exits non-zero if a required command or comparison
failed; non-zero codes are accepted only where declared with their artifact.
"""
from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import sys

W = pathlib.Path(os.environ.get("PE_PHASE_ROOT", "/content/w"))
_spec = importlib.util.spec_from_file_location(
    "vm1", W / "cand/docs/validation/pe-candidate1/t4/vm_phase.py")
vm1 = importlib.util.module_from_spec(_spec)
sys.modules["vm1"] = vm1
_spec.loader.exec_module(vm1)
Command = vm1.Command

CASES = ["hs-t42l20", "earth-t21", "thai-ck-t21"]
PROFILE = "../cand/tools/colab/pe_profile.py"      # one profiler for all three trees
TESTS = ("tests/test_sigma_column_native.py tests/test_numerics_native.py "
         "tests/test_batched_spectral_derivatives.py tests/test_pe_tendency.py "
         "tests/test_sigma_coordinate.py tests/test_substrate_native.py")


def _same_trajectories(out):
    detail, ok = {}, True
    for c in CASES:
        a = json.loads((out / f"traj-main-{c}.json").read_text())
        b = json.loads((out / f"traj-cand-{c}.json").read_text())
        same = (a["after_warm"]["all"] == b["after_warm"]["all"]
                and a["after_steps"]["all"] == b["after_steps"]["all"]
                and a["config_sha256"] == b["config_sha256"])
        detail[c] = {"main": a["after_steps"]["all"][:16], "cand": b["after_steps"]["all"][:16],
                     "identical": same}
        ok = ok and same
    return ok, detail


def _shadow_bitwise(out):
    docs = {c: json.loads((out / f"shadow-{c}.json").read_text()) for c in CASES}
    return all(d["bitwise"] for d in docs.values()), {
        c: {"grid_calls": d["grid_calls"], "hydrostatic_calls": d["hydrostatic_calls"],
            "mismatched_calls": d["mismatched_calls"]} for c, d in docs.items()}


def commands_for(phase, out):
    env = dict(os.environ, PYTHONPATH="src:.", TROPOI_OPACITY_PATH=str(W / "opacity"))
    cmds, comparisons = [], ()
    if phase == "gate":
        cmds.append(Command("cand", f"python -m pytest -q -p no:cacheprovider -rfEs {TESTS}",
                            "gate-tests.log", env))
        for c in CASES:
            cmds.append(Command("cand", f"python tools/colab/sigma_shadow.py {out}/shadow-{c}.json "
                                        f"{c} --steps 78", f"shadow-{c}.log", env))
        for c in CASES:
            for tree in ("main", "cand"):
                cmds.append(Command(tree, f"python tools/colab/pe_trajectory.py "
                                          f"{out}/traj-{tree}-{c}.json {c} --warm 6 --steps 72",
                                    f"traj-{tree}-{c}.log", env))
        comparisons = (("shadow gate bitwise (every call, every output)", _shadow_bitwise),
                       ("trajectories identical to main (6 + 72 steps)", _same_trajectories))
    elif phase == "suite":
        for tree in ("main", "cand"):
            cmds.append(Command(tree, "python -m pytest -q -m 'not slow' -p no:cacheprovider -rfE",
                                f"suite-{tree}.log", env,
                                expected={1: ("pytest: tests ran and some failed", vm1._pytest_ran)}))
        comparisons = (("identical failing node IDs (main, cand)", vm1._same_failing_ids),)
    elif phase == "perf":
        for c in CASES:
            for i, tree in enumerate(("base", "main", "cand", "cand", "main", "base")):
                cmds.append(Command(tree, f"python {PROFILE} {out}/perf-{tree}-{i} throughput {c}",
                                    f"perf-{tree}-{i}-{c}.log", env))
    elif phase == "fine":
        fine = dict(env, PE_PROFILE_FINE="1")
        for c in CASES:
            for tree in ("base", "main", "cand"):
                cmds.append(Command(tree, f"python {PROFILE} {out}/fine-{tree} sync {c}",
                                    f"fine-{tree}-{c}.log", fine))
        for c in CASES:
            for tree in ("main", "cand"):
                rep = out / f"nsys-{tree}-{c}.nsys-rep"
                cmds.append(Command(
                    tree, f"nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi "
                          f"-o {out}/nsys-{tree}-{c} -f true python {PROFILE} {out}/nvtx-{tree} nvtx {c}",
                    f"nsys-{tree}-{c}.log", env,
                    expected={143: ("nsys stop-shutdown at the end of the capture range",
                                    vm1._file(rep))}))
                cmds.append(Command(
                    tree, f"nsys stats -q -r cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum -f csv "
                          f"-o {out}/stats-{tree}-{c} {rep}", f"stats-{tree}-{c}.log", env))
    elif phase == "ncu":
        script = "docs/validation/pe-candidate2/t4/ncu_kernels.py"
        metrics = ",".join((
            "launch__registers_per_thread", "launch__block_size", "launch__grid_size",
            "launch__occupancy_limit_registers", "launch__occupancy_limit_warps",
            "sm__maximum_warps_per_active_cycle_pct", "sm__warps_active.avg.pct_of_peak_sustained_active",
            "gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
            "l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum", "l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum",
            "l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum", "l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum",
            "lts__t_bytes_equiv_l1sectormiss_pipe_lsu_mem_local_op_ld.sum",
            "smsp__inst_executed.sum", "sm__throughput.avg.pct_of_peak_sustained_elapsed",
            "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"))
        cmds.append(Command("cand", f"ncu -k regex:pt_sigma --metrics {metrics} --csv python {script}",
                            "ncu-metrics.csv", env))
        cmds.append(Command("cand", f"ncu -k regex:pt_sigma --set full -f -o {out}/ncu-sigma "
                                    f"python {script}", "ncu-full.log", env))
        cmds.append(Command("cand", f"ncu --import {out}/ncu-sigma.ncu-rep --csv --page details",
                            "ncu-details.csv", env))
    else:
        raise SystemExit(f"unknown PHASE {phase!r}")
    return cmds, comparisons


def main(phase):
    out = W / "out"
    out.mkdir(parents=True, exist_ok=True)
    cmds, comparisons = commands_for(phase, out)
    return vm1.run_phase(phase, cmds, W, out, W.parent / f"out-{phase}.tgz", comparisons)


if __name__ == "__main__":
    status = main(os.environ["PHASE"])
    if status:
        sys.exit(status)
