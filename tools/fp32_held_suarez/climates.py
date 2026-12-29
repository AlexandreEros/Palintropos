"""Compares 1200-day climates: every RUN against every other one.

    PYTHONPATH=src:. python -m tools.fp32_held_suarez.climates OUT.json NAME=RUN_DIR ...

For each pair, the RMSE of the time-mean zonal means over days 200-1200 divided
by its sampling error (``tools/held_suarez/compare_runs.py``: near 1 or below,
the pair is indistinguishable at this sampling). For each run, mass drift, the
tier-B quantities of the Held-Suarez report, and the tail of the kinetic-energy
spectrum. These are diagnostics: the report's criteria were set for FP64 runs.
"""
from __future__ import annotations

import itertools
import json
import pathlib
import sys

import numpy as np

from tools.held_suarez.compare_runs import compare
from tropoi.run.held_suarez.report import load_run, tier_b


def main(argv):
    out, runs = argv[0], dict(a.split("=", 1) for a in argv[1:])
    doc = {"runs": {}, "pairs": {}}
    for name, d in runs.items():
        r = load_run(pathlib.Path(d))
        s = r["stats"]
        ps, day = s["series_mean_ps"], s["series_day"]
        late = day >= 200
        doc["runs"][name] = {
            "days": float(day[-1]), "ps_drift_relative": float(ps[-1] / ps[0] - 1),
            "ps_drift_max_relative": float(np.abs(ps / ps[0] - 1).max()),
            "ps_drift_day200": float(ps[200] / ps[0] - 1) if len(ps) > 200 else None,
            "ps_trend_per_day_after_200": float(np.polyfit(day[late], ps[late] / ps[0], 1)[0]),
            "mean_T": float(s["series_mean_T"][late].mean()),
            "mean_ke": float(s["series_ke"][late].mean()),
            "max_abs_u": float(s["series_max_abs_u"].max()),
            "comp_mode": float(s["series_comp_mode"][late].mean()),
            "ke_spectrum": s["block_ke_spectrum"].mean(axis=0).tolist(),
            "tier_B_quantities": {
                c["id"]: {k: v for k, v in c.items() if k not in ("id", "detail", "verdict")}
                for c in tier_b(r)["criteria"]}}
    for a, b in itertools.combinations(runs, 2):
        c = compare(pathlib.Path(runs[a]), pathlib.Path(runs[b]))
        doc["pairs"][f"{a} | {b}"] = {
            **{k: {"rmse": v["rmse"], "over_sampling": v["rmse_over_sampling"], "corr": v["corr"]}
               for k, v in c["fields"].items()},
            "jet_difference_ms": {h: j["diff_ms"] for h, j in c["jets"].items()}}
    pathlib.Path(out).write_text(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
