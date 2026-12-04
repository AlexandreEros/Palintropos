"""One launch of each native sigma-column kernel at the production shapes,
for Nsight Compute (run from the cand tree with PYTHONPATH=src):

    ncu -k regex:pt_sigma ... python ncu_kernels.py

Grid operators: (20, 8450) HS T42, (25, 2278) Earth T21, (40, 2278) THAI T21;
hydrostatic: (20, 44, 44), (25, 23, 23), (40, 23, 23). Inputs are random:
the kernels' work does not depend on values.
"""
import cupy as cp
import numpy as np

from tropoi.spatial import sigma_coordinate as sc
from tropoi.spatial import sigma_native as sn

rng = np.random.default_rng(0)
cases = [(sc.SigmaGrid.uniform(20), 8450, 44), (sc.SigmaGrid.frierson(25), 2278, 23),
         (sc.SigmaGrid.stretched(40, 1e-3, 0.1), 2278, 23)]
for g, N, n in cases:
    K = g.nlev
    sn._module(K)                                   # compile before profiling
    args = [cp.asarray(rng.standard_normal((K, N))) for _ in range(5)]
    t = cp.asarray(rng.standard_normal((K, n, n)) + 1j * rng.standard_normal((K, n, n)))
    p = cp.asarray(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    sn.grid_operators(g, *args)
    sn.hydrostatic_geopotential(g, t, p, 287.04)
    cp.cuda.Device().synchronize()
    print(K, N, n, flush=True)
