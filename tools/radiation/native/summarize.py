"""Summarize an evidence directory of colab_t4.sh as Markdown tables.

    python3 tools/radiation/native/summarize.py docs/validation/radiation-native/t4-<commit>
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys


def _j(path):
    with open(path) as fh:
        return json.load(fh)


def gates(d):
    rows = ["| Gate | Columns | Bitwise (every per-point value and output) | Dirty |",
            "| --- | --- | --- | --- |"]
    for f in sorted(glob.glob(f"{d}/gate-t4-*.json")):
        g = _j(f)
        name = os.path.basename(f)[len("gate-t4-"):-5]
        ok = all(v["bitwise"] for s in ("per_point", "fluxes") for v in g[s].values())
        rows.append(f"| {name} | {g.get('columns')} | {ok} | {g['provenance']['dirty']} |")
    for f in sorted(glob.glob(f"{d}/coverage-t4-*.json")):
        c = _j(f)
        rows.append(f"| coverage (synthetic and THAI cases, {c['backend']}) | {c.get('columns')} | "
                    f"{sum(c['summary'].values())} / {len(c['summary'])} | "
                    f"{c['provenance']['dirty']} |")
    return "\n".join(rows)


def fluxes(d):
    rows = ["| Case | Implementation | Median s per call (min-max, n) | Peak pool above warm baseline |",
            "| --- | --- | --- | --- |"]
    for f in sorted(glob.glob(f"{d}/bench-t4-fluxes-*.json")):
        b = _j(f)
        case = os.path.basename(f)[len("bench-t4-fluxes-"):-5]
        for impl, t in b["fluxes_call"].items():
            mem = b.get("memory_pool_bytes", {}).get(impl, {})
            m = mem.get("peak_used_above_baseline_bytes") if isinstance(mem, dict) else mem
            ms = "" if m is None else f"{m / 1e6:.0f} MB"
            rows.append(f"| {case} | {impl} | {t['median_s']:.4f} "
                        f"({t['min_s']:.4f}-{t['max_s']:.4f}, {t['n']}) | {ms} |")
    rows += ["", "| Case | Kernel (native) | Median s | Calls per fluxes |", "| --- | --- | --- | --- |"]
    for f in sorted(glob.glob(f"{d}/bench-t4-fluxes-*.json")):
        b = _j(f)
        case = os.path.basename(f)[len("bench-t4-fluxes-"):-5]
        for k, v in b.get("kernels_native", {}).items():
            rows.append(f"| {case} | {k} | {v['median_s']:.5f} | {v['calls_per_fluxes']} |")
    return "\n".join(rows)


def step(d):
    rows = ["| Preset | Implementation | s/step (each run) | Pool (MB, each run) | End-state SHA-256 |",
            "| --- | --- | --- | --- | --- |"]
    for f in sorted(glob.glob(f"{d}/bench-t4-step-*.json")):
        s = _j(f)
        for impl, r in s["runs"].items():
            rows.append(f"| {s['preset']} | {impl} | {', '.join(f'{x:.4f}' for x in r['s_per_step'])} | "
                        f"{', '.join(str(round(x / 1e6)) for x in r['pool_bytes'])} | "
                        f"{', '.join(h[:12] for h in r['state_sha256'])} |")
        rows.append(f"| {s['preset']} | end states bitwise | {s['end_state_bitwise']} | | |")
    return "\n".join(rows)


def nsys(d):
    def api(f):
        return {r["Name"]: int(r["Num Calls"]) for r in csv.DictReader(open(f))}
    rows = ["| Implementation | Kernel launches per call | Stream synchronizations per call | Device copies per call |",
            "| --- | --- | --- | --- |"]
    for impl in ("reference", "native"):
        try:
            a, b = api(f"{d}/nsys-{impl}-2_cuda_api_sum.csv"), api(f"{d}/nsys-{impl}-6_cuda_api_sum.csv")
        except FileNotFoundError:
            continue
        per = lambda k: (b.get(k, 0) - a.get(k, 0)) / 4                    # noqa: E731
        rows.append(f"| {impl} | {per('cuLaunchKernel') + per('cudaLaunchKernel'):g} | "
                    f"{per('cudaStreamSynchronize') + per('cudaDeviceSynchronize'):g} | "
                    f"{per('cudaMemcpyAsync') + per('cudaMemcpy'):g} |")
    return "\n".join(rows)


def compile_(d):
    f = f"{d}/bench-t4-compile.json"
    if not os.path.exists(f):
        return ""
    c = _j(f)
    return "Compile: " + ", ".join(f"{k} {v:.2f} s" for r in c["runs"] for k, v in r.items()) + \
        f" ({c.get('note', '')})"


if __name__ == "__main__":
    d = sys.argv[1]
    print(gates(d), "", fluxes(d), "", step(d), "", nsys(d), "", compile_(d), sep="\n")
