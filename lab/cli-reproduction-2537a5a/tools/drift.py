"""Relative drifts (X_end - X_0) / |X_0| from a run's diagnostics/timeseries.csv.

Pure CSV arithmetic: imports nothing from Palintropos and runs nothing.
    python3 -I tools/drift.py RUN_DIR [COLUMN ...]
Default columns: whichever of total_mass, total_energy, energy, enstrophy_abs exist.
"""
import csv
import pathlib
import sys

run = pathlib.Path(sys.argv[1])
rows = list(csv.DictReader(open(run / "diagnostics" / "timeseries.csv", encoding="utf-8")))
cols = sys.argv[2:] or [c for c in ("total_mass", "total_energy", "energy", "enstrophy_abs") if c in rows[0]]
first, last = rows[0], rows[-1]
print(f"{run.name}: {last['step']} steps to t = {float(last['time_s']):g} s")
for c in cols:
    x0, x1 = float(first[c]), float(last[c])
    print(f"  {c:16s} relative drift {(x1 - x0) / abs(x0):+.4e}")
