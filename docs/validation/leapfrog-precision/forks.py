"""Compare the Ben 2 forks of the precision study, from the run directories.

    python forks.py OUT.json PARENT_SERIES.json REFERENCE NAME=DIR [NAME=DIR ...]

REFERENCE is one of the names, or ``parent``: the archived FP64 run C, which did not
restart its held fluxes and budgets at the fork. For each daily series and run, over the
days from the fork to the run's last: the means of the run and of the reference, the
reference's standard deviation in time, the largest difference, and the slope per day of a
line fitted to the difference. It judges nothing.
"""
import json
import pathlib
import sys

import numpy as np


def days(series, key, start, last):
    # rates have no entry for day 0, so the lists are aligned at their ends
    v = series[key]
    return np.array([x for t, x in zip(series["day"][-len(v):], v) if start < t <= last], float)


def main(out, parent, reference, *named):
    runs = {n: next(pathlib.Path(d).rglob("fork.json")).parent
            for n, d in (a.split("=", 1) for a in named)}
    series = {n: json.loads((d / "series.json").read_text()) for n, d in runs.items()}
    series["parent"] = json.loads(pathlib.Path(parent).read_text())
    ref, doc = series[reference], {"reference": reference, "runs": {}}
    for n, d in runs.items():
        if n == reference:
            continue
        fork = json.loads((d / "fork.json").read_text())
        start, last = fork["step"] // 120, series[n]["day"][-1]
        rows = {}
        for k, v in series[n].items():
            if k in ("day", "seconds") or k not in ref or not isinstance(v[-1], (int, float)):
                continue
            a, b = days(series[n], k, start, last), days(ref, k, start, last)
            assert len(a) == len(b) == last - start, (n, k, len(a), len(b))
            rows[k] = {"mean": float(a.mean()), "reference_mean": float(b.mean()),
                       "reference_std": float(b.std()),
                       "max_difference": float(np.abs(a - b).max()),
                       "trend_of_difference_per_day": float(
                           np.polyfit(np.arange(len(a)), a - b, 1)[0])}
        doc["runs"][n] = {"days": [start, last], "restarted": fork["restarted"],
                          "config_differences": fork["config_differences"], "series": rows}
        print(n, start, last)
        for k, r in rows.items():
            print(f"  {k:32s}" + " ".join(f"{q} {x:.7g}" for q, x in r.items()))
    pathlib.Path(out).write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
