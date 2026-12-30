"""Hashes of the default step's two time levels after 40 steps, for seven configurations of
tests/test_leapfrog_native.py. Run from the root of each checkout to compare:

    PYTHONPATH=src:. python docs/validation/leapfrog-precision/default_bitwise.py > OUT
"""
import hashlib
import sys

import cupy as cp

sys.path[:0] = ["src", "tests"]
import test_leapfrog_native as t  # noqa: E402

for case in (dict(), dict(damping="lagged"), dict(mountain=True),
             dict(relaxation=True, physics=False),
             dict(relaxation=True, damping="lagged", mountain=True), dict(physics=False),
             dict(retained=False)):
    _, st = t._steppers(**case)
    for _ in range(40):
        st.step()
    data = cp.asnumpy(st.state).tobytes() + cp.asnumpy(st.x_prev).tobytes()
    print(case, hashlib.sha256(data).hexdigest())
