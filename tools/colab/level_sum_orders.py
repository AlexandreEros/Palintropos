"""CuPy level-axis summation orders (evidence for docs/validation/pe-performance).

Checks that x.sum(axis=0) of a contiguous (K, N) float64 array equals a 16-lane strided
sum with a halving tree, and x.cumsum(axis=0) a Brent-Kung inclusive scan padded to a
power of two, bitwise, at the production shapes and at small edge shapes.
    python tools/colab/level_sum_orders.py
"""
import cupy as cp, numpy as np, itertools, sys
rng = np.random.default_rng(5)
def strided16(w):
    K = w.shape[0]; s = []
    for t in range(16):
        a = cp.zeros_like(w[0])
        for i in range(t, K, 16): a = a + w[i]
        s.append(a)
    j = 8
    while j:
        for t in range(j): s[t] = s[t] + s[t + j]
        j //= 2
    return s[0]
def brent_kung(w):
    K = w.shape[0]; n = 1
    while n < K: n *= 2
    x = [w[k] if k < K else cp.zeros_like(w[0]) for k in range(n)]
    d = 1
    while d < n:
        for k in range(2*d-1, n, 2*d): x[k] = x[k-d] + x[k]
        d *= 2
    d = n // 4
    while d:
        for k in range(3*d-1, n, 2*d): x[k] = x[k-d] + x[k]
        d //= 2
    return cp.stack(x[:K])
prod = [(20, 2278), (20, 8450), (20, 33670), (25, 2278), (25, 8450), (40, 2278)]
small = list(itertools.product((1, 2, 5, 10, 15, 16, 17, 20, 40), (1, 8, 31, 32, 33)))
fails = []
for K, N in prod + small:
    for rep in range(3):
        w = cp.asarray(rng.standard_normal((K, N)) * 10.0 ** rng.integers(-8, 8, (K, N)))
        a = bool((w.sum(axis=0) == strided16(w)).all()); b = bool((w.cumsum(axis=0) == brent_kung(w)).all())
        if not (a and b): fails.append((K, N, a, b))
print(cp.__version__, "production shapes:", prod, "small shapes:", len(small), "x3 repeats; failures:", sorted(set(fails)))
