"""Measure the order in which CuPy (CUB) and NumPy sum short last-axis rows.

    python tools/radiation_native/probes/reduction_order.py OUT.json

Candidates: a running sum, the adjacent pairwise tree (pt::blocked_pairwise_sum
within a block), a strided tree, and NumPy's eight-way unrolled pairwise sum.
Fractions of byte-identical results over random signed lognormal rows.
"""
import json
import sys

import numpy as np


def running(a):
    s = np.zeros(a.shape[:-1])
    for i in range(a.shape[-1]):
        s = s + a[..., i]
    return s


def adjacent_tree(a):
    v = [a[..., i].copy() for i in range(a.shape[-1])]
    n, off = len(v), 1
    while off < n:
        for i in range(0, n, 2 * off):
            if i + off < n:
                v[i] = v[i] + v[i + off]
        off *= 2
    return v[0]


def strided_tree(a):
    v = [a[..., i].copy() for i in range(a.shape[-1])]
    n = 1
    while n < len(v):
        n *= 2
    half = n // 2
    while half >= 1:
        for i in range(half):
            if i + half < len(v):
                v[i] = v[i] + v[i + half]
        half //= 2
    return v[0]


def numpy_unrolled8(a):
    n = a.shape[-1]
    if n < 8:
        s = -0.0
        for i in range(n):
            s = s + a[..., i]
        return s
    r = [a[..., j].copy() for j in range(8)]
    i = 8
    while i + 8 <= n:
        for j in range(8):
            r[j] = r[j] + a[..., i + j]
        i += 8
    res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
    while i < n:
        res = res + a[..., i]
        i += 1
    return res


def same(u, v):
    return float((np.ascontiguousarray(u).view(np.int64) == np.ascontiguousarray(v).view(np.int64)).mean())


rng = np.random.default_rng(7)
out = {"numpy": np.__version__, "cupy": {}, "numpy_sum": {}}
cands = (running, adjacent_tree, strided_tree, numpy_unrolled8)
try:
    import cupy as cp
    out["cupy_version"] = cp.__version__
    out["device"] = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
except ImportError:
    cp = None
for w in (16, 10, 8, 5):
    a = rng.lognormal(0, 3, (41, 2048, w)) * rng.choice([1, 1, 1, -1], (41, 2048, w))
    host = a.sum(axis=-1)
    out["numpy_sum"][w] = {f.__name__: same(f(a), host) for f in cands}
    if cp is not None:
        dev = cp.asnumpy(cp.asarray(a).sum(axis=-1))
        out["cupy"][w] = {f.__name__: same(f(a), dev) for f in cands}
print(json.dumps(out, indent=1))
open(sys.argv[1], "w").write(json.dumps(out, indent=1))
