"""Whole-step and isolated timing of several versions of the spectral curl and
divergence, alternated in one process.

    python tools/colab/curl_div_ab.py OUT.json CASE NAME=SPECTRAL_OPERATORS.py [NAME=...]
        [--rounds 12] [--block STEPS]

Each NAME is one version of ``tropoi/spatial/operators/spectral_operators.py``
(for example taken with ``git show COMMIT:PATH``). Its ``SpectralOperators``
replaces ``model.so`` of one running model while that version is timed;
everything else (transforms, state, physics, memory pool) is shared, so the
versions differ in that file only. Run it from a checkout that has every
module those files import.

Whole steps: after 6 warm steps per version, each round times one block of
real model steps per version, synchronized at the block's ends only, in an
order that rotates and reverses from round to round. Successive blocks see the
same machine, so the differences within a round are not affected by slow drift.

Isolated: the same alternation on ``vector_curl_div_spectral_batch`` alone,
on random fields of the case's shape, with the host's time to issue the calls
recorded beside the synchronized time.

All raw block times are written. The summary gives medians and quartiles, of
the times and of the differences within a round; it judges nothing. CASE is a
case of ``pe_profile.py``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time

sys.path[:0] = ["src", "."]
BLOCK = {"hs": 36, "earth": 36, "thai": 18}         # a multiple of THAI's radiation interval (3)
CALLS = 200


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _order(names, r):
    k = (r // 2) % len(names)
    turned = names[k:] + names[:k]
    return turned[::-1] if r % 2 else turned


def _summary(rows, names):
    """rows: one {name: value} per round. Values in ms."""
    def quartiles(x):
        q = statistics.quantiles(x, n=4, method="inclusive") if len(x) > 1 else [x[0]] * 3
        return {"q1": q[0], "median": q[1], "q3": q[2], "min": min(x), "n": len(x)}
    out = {n: quartiles([r[n] for r in rows]) for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = [r[a] - r[b] for r in rows]
            out[f"{a} - {b}"] = {**quartiles(d), "rounds_positive": sum(x > 0 for x in d)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("case")
    ap.add_argument("versions", nargs="+", metavar="NAME=FILE")
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--block", type=int, default=None)
    args = ap.parse_args(argv)
    import cupy as cp
    import numpy as np
    pp = _load("pe_profile", "tools/colab/pe_profile.py")
    files = dict(v.split("=", 1) for v in args.versions)
    names = list(files)
    with tempfile.TemporaryDirectory() as tmp:
        run, kind = pp.build(args.case, pathlib.Path(tmp) / "run")
        block = args.block or BLOCK[kind]
        so = run.model.so
        versions = {n: _load(f"spectral_operators_{i}", f).SpectralOperators(
                        so.sh, so.R, so.grid, product_quadrature=so.product_quadrature,
                        backend=so.backend)
                    for i, (n, f) in enumerate(files.items())}
        for n in names:
            run.model.so = versions[n]
            for _ in range(6):
                run.stepper.step()
        steps = []
        for r in range(args.rounds):
            row = {}
            for n in _order(names, r):
                run.model.so = versions[n]
                pp.sync()
                t = time.perf_counter()
                for _ in range(block):
                    run.stepper.step()
                pp.sync()
                row[n] = 1e3 * (time.perf_counter() - t) / block
            steps.append(row)
        K, points = run.model.nlev, so._product_space.coslat.shape[0]
        rng = np.random.default_rng(0)
        east, north = (cp.asarray(rng.standard_normal((K, points))) for _ in range(2))
        calls, host = [], []
        for r in range(args.rounds + 1):
            row, issued = {}, {}
            for n in _order(names, r):
                f = versions[n].vector_curl_div_spectral_batch
                pp.sync()
                t = time.perf_counter()
                for _ in range(CALLS):
                    f(east, north, truncate=False)
                issued[n] = 1e3 * (time.perf_counter() - t) / CALLS
                pp.sync()
                row[n] = 1e3 * (time.perf_counter() - t) / CALLS
            if r:                                              # round 0 warms up
                calls.append(row)
                host.append(issued)
        doc = {**pp.describe(run, args.case), "cupy": cp.__version__,
               "head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                      text=True).stdout.strip(),
               "versions": names, "rounds": args.rounds, "steps_per_block": block,
               "calls_per_block": CALLS, "batch_shape": [K, points],
               "whole_step_ms": {"summary": _summary(steps, names), "rounds": steps},
               "isolated_call_ms": {"summary": _summary(calls, names), "rounds": calls},
               "isolated_host_ms": {"summary": _summary(host, names), "rounds": host}}
    args.out.write_text(json.dumps(doc, indent=1))
    for key in ("whole_step_ms", "isolated_call_ms", "isolated_host_ms"):
        print(key)
        for n, q in doc[key]["summary"].items():
            print(f"  {n:20s} median {q['median']:8.3f}  quartiles {q['q1']:8.3f} {q['q3']:8.3f}"
                  + (f"  positive {q['rounds_positive']}/{q['n']}" if "rounds_positive" in q else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
