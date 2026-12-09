"""Hash of a substrate trajectory on one backend: the evidence that a change
leaves the substrate's arithmetic unchanged.

Mercury VPW99 columns (12 x 24 latitude-longitude), insolation varied per
column and per step, N backward-Euler steps of 4 h from the initial state.
Prints one SHA-256 over the bytes of every state of the trajectory (each
array of each step, in order). Run it from two checkouts with the same
interpreter and compare the hashes:

    PYTHONPATH=src:. python tools/colab/substrate_trajectory.py numpy 300
    PYTHONPATH=src:. python tools/colab/substrate_trajectory.py cupy 300

The CPU run needs the native CPU substrate library of that checkout
(``python setup.py build_ext --inplace``).
"""
import hashlib
import sys

import numpy as np


def main(backend: str, nsteps: int) -> str:
    xp = np if backend == "numpy" else __import__("cupy")
    from tropoi.physics.substrate import SubstrateState
    from tools.planet_one.configs import mercury_vpw99
    from tropoi.run.airless.experiment import build_substrate
    from tropoi.temporal.substrate import BackwardEulerSubstrate
    sub = build_substrate(mercury_vpw99(columns={"kind": "latlon", "nlat": 12, "nlon": 24}))
    be = BackwardEulerSubstrate(sub)
    n = 12 * 24
    s0 = sub.initial_state(n)
    state = SubstrateState(xp.asarray(s0.anomaly), xp.asarray(s0.surface_anomaly))
    h = hashlib.sha256()
    for k in range(nsteps):
        sw = xp.asarray(np.maximum(0.0, 9000.0 * np.cos(np.linspace(-3, 3, n) + 0.05 * k)))
        state, _ = be.step(state, 4 * 3600.0, shortwave_down=sw)
        for a in state:
            a = a if backend == "numpy" else xp.asnumpy(a)
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    backend, nsteps = sys.argv[1], int(sys.argv[2])
    print(backend, nsteps, main(backend, nsteps))
