"""Shadow gate of the native sigma-coordinate column operators on real states.

Runs a case and, on every call the batched tendency makes to
``tropoi.spatial.sigma_native`` (grid operators and hydrostatic recursion),
also evaluates the Python operators of ``tropoi.spatial.sigma_coordinate`` on
the same inputs and compares the bytes of every output: ``dlnps_dt``,
``sigma_dot``, ``omega_over_p``, the three vertical advections, ``phi_full``
and ``phi_below``. The model continues with the native results, so the
inputs are the states of the native trajectory itself. Read-only: nothing in
the package is changed.

    python tools/colab/sigma_shadow.py OUT.json CASE [--steps 78]

CASE as in tools/colab/pe_trajectory.py (hs-t42l20, earth-t21, thai-ck-t21);
run from the repository root with ``PYTHONPATH=src:.``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
import tempfile

sys.path[:0] = ["src", "."]

GRID_OUTPUTS = ("dlnps_dt", "sigma_dot", "omega_over_p", "adv_u", "adv_v", "adv_t")
HYDRO_OUTPUTS = ("phi_full", "phi_below")


def _trajectory_tool():
    spec = importlib.util.spec_from_file_location("pe_trajectory", "tools/colab/pe_trajectory.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bytes_equal(a, b) -> bool:
    import cupy as cp
    return a.shape == b.shape and a.dtype == b.dtype and bool(
        cp.all(cp.ascontiguousarray(a).view(cp.uint64) == cp.ascontiguousarray(b).view(cp.uint64)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("case")
    ap.add_argument("--steps", type=int, default=78)
    args = ap.parse_args(argv)
    from tropoi.spatial import sigma_coordinate as sc
    from tropoi.spatial import sigma_native as sn
    stats = {"grid_calls": 0, "hydrostatic_calls": 0,
             "mismatched_calls": {k: 0 for k in GRID_OUTPUTS + HYDRO_OUTPUTS}, "shapes": set()}
    native_grid, native_hydro = sn.grid_operators, sn.hydrostatic_geopotential

    def grid(g, g_full, v_grad_lnps, u, v, temperature):
        got = native_grid(g, g_full, v_grad_lnps, u, v, temperature)
        sdot = sc.interface_sigma_dot(g, g_full)
        ref = (sc.column_mass_tendency(g, g_full), sdot, sc.omega_over_p(g, g_full, v_grad_lnps),
               sc.vertical_advection(g, sdot, u), sc.vertical_advection(g, sdot, v),
               sc.vertical_advection(g, sdot, temperature))
        stats["grid_calls"] += 1
        stats["shapes"].add(("grid", tuple(g_full.shape)))
        for name, a, b in zip(GRID_OUTPUTS, got, ref):
            stats["mismatched_calls"][name] += not _bytes_equal(a, b)
        return got

    def hydro(g, temperature, phi_surface, r_dry):
        got = native_hydro(g, temperature, phi_surface, r_dry)
        ref = sc.hydrostatic_geopotential(g, temperature, phi_surface, r_dry)
        stats["hydrostatic_calls"] += 1
        stats["shapes"].add(("hydrostatic", tuple(temperature.shape)))
        for name, a, b in zip(HYDRO_OUTPUTS, got, ref):
            stats["mismatched_calls"][name] += not _bytes_equal(a, b)
        return got

    sn.grid_operators, sn.hydrostatic_geopotential = grid, hydro
    tool = _trajectory_tool()
    with tempfile.TemporaryDirectory() as tmp:
        run = tool.build(args.case, pathlib.Path(tmp) / "run")
        for _ in range(args.steps):
            run.stepper.step()
    stats["shapes"] = sorted(map(list, stats["shapes"]))
    doc = {"case": args.case, "steps": args.steps, **stats,
           "bitwise": not any(stats["mismatched_calls"].values())
           and stats["grid_calls"] > 0 and stats["hydrostatic_calls"] > 0}
    pathlib.Path(args.out).write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc))
    return 0 if doc["bitwise"] else 1


if __name__ == "__main__":
    sys.exit(main())
