"""Compare the last checkpoints of two forks of one Ben 2 checkpoint.

    python compare_forks.py OUT.json RUN_A RUN_B

For every array: the largest absolute difference, and that difference over the
largest absolute value of the array in RUN_B. The spectral state is split into
its blocks. It judges nothing.
"""
import json
import pathlib
import sys

import numpy as np


def last(run):
    path = sorted(pathlib.Path(run).rglob("checkpoint-s*.npz"))[-1]
    with np.load(path) as z:
        return path.name, {k: z[k] for k in z.files if k != "__meta__"}


def main(out, a, b):
    (name_a, x), (name_b, y) = last(a), last(b)
    assert name_a == name_b and sorted(x) == sorted(y), (name_a, name_b)
    rows = {}
    for k in sorted(y):
        parts = {k: (x[k], y[k])}
        if k in ("x_prev", "x_curr"):
            n = (len(y[k]) - 1) // 3
            blocks = {"zeta": slice(0, n), "delta": slice(n, 2 * n), "T": slice(2 * n, 3 * n),
                      "ln_ps": slice(3 * n, None)}
            parts = {f"{k}.{q}": (x[k][s], y[k][s]) for q, s in blocks.items()}
        for q, (u, v) in parts.items():
            d, scale = float(np.abs(u - v).max()), float(np.abs(v).max())
            rows[q] = {"max_difference": d, "max_value": scale,
                       "relative": d / scale if scale else None}
    doc = {"checkpoint": name_b, "a": pathlib.Path(a).name, "b": pathlib.Path(b).name,
           "bitwise_equal": all(r["max_difference"] == 0 for r in rows.values()), "arrays": rows}
    pathlib.Path(out).write_text(json.dumps(doc, indent=1) + "\n")
    print(doc["a"], doc["b"], doc["checkpoint"], "bitwise equal:", doc["bitwise_equal"])
    for q, r in rows.items():
        print(f"  {q:28s} {r['max_difference']:.3e} of {r['max_value']:.3e}")


if __name__ == "__main__":
    main(*sys.argv[1:])
