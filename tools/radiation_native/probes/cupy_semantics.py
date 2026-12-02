"""Measure the CuPy semantics the native transcription must reproduce.

    python tools/radiation_native/probes/cupy_semantics.py OUT.json

``x ** n`` against libdevice ``pow(x, double(n))`` and against products;
``clip``/``maximum`` with NaN; ``searchsorted`` side; ``astype(int64)``.
"""
import json
import sys

import cupy as cp
import numpy as np

rng = np.random.default_rng(1)
x = cp.asarray(np.concatenate([rng.uniform(50, 3000, 10**6), rng.uniform(0, 1, 10**6),
                               rng.uniform(0, 2, 10**6)]))
k = cp.ElementwiseKernel(
    "float64 x", "float64 a, float64 b, float64 c",
    "a = pow(x, 4.0); b = __dmul_rn(__dmul_rn(x, x), __dmul_rn(x, x)); "
    "c = __dmul_rn(__dmul_rn(__dmul_rn(x, x), x), x);", "probe_pow")
a, b, c = k(x)
p4 = x ** 4
bits = lambda u, v: int((u.view(cp.int64) != v.view(cp.int64)).sum())   # noqa: E731
out = {"n": int(x.size),
       "x**4 != pow(x,4.0)": bits(p4, a), "x**4 != (xx)(xx)": bits(p4, b),
       "x**4 != ((xx)x)x": bits(p4, c), "x**4.0 != pow(x,4.0)": bits(x ** 4.0, a),
       "x**1 != x": bits(x ** 1, x), "x**2 != x*x": bits(x ** 2, x * x)}
y = cp.asarray([cp.nan, -1.0, 0.5, 2.0, cp.inf])
out["clip([nan,-1,.5,2,inf],0,1)"] = [float(v) for v in cp.clip(y, 0.0, 1.0).get()]
out["maximum([nan,...],0)"] = [float(v) for v in cp.maximum(y, 0.0).get()]
g = cp.asarray(np.log(np.geomspace(1, 1e5, 20)))
out["searchsorted(grid, grid values)[:5] (left gives 0..4)"] = [int(v) for v in cp.searchsorted(g, g)[:5].get()]
out["astype(int64) of [2.9999999, 0.0]"] = [int(v) for v in cp.asarray([2.9999999, 0.0]).astype(np.int64).get()]
out["cupy"] = cp.__version__
out["device"] = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
print(json.dumps(out, indent=1))
open(sys.argv[1], "w").write(json.dumps(out, indent=1))
