"""The dry adjustment's GPU kernel (pt/physics/convection.h, pooling adjacent
violators) against the min-max closed form in extended precision: the two
formulas of the same, unique isotonic regression."""
from __future__ import annotations

import numpy as np
import pytest

from tropoi.physics.convection import neutral_profile

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.skipif(not cp.is_available(), reason="needs a CUDA GPU")

EPS = np.finfo(np.float64).eps
KAPPA = 0.257


def _columns(K, n=400, seed=1):
    """Columns from strongly unstable to stable, over uneven layers."""
    rng = np.random.default_rng(seed)
    dp = rng.uniform(0.1, 60.0, (K, n))
    edge = np.concatenate([np.zeros((1, n)), np.cumsum(dp, axis=0)])
    p = 0.5 * (edge[1:] + edge[:-1])
    lapse = np.linspace(-0.2, 2.0, n) * KAPPA
    t = 220.0 * (p / p[-1]) ** lapse + rng.normal(0.0, 1.5, (K, n))
    return t, p, dp


def _gpu(t, p, dp, **kw):
    return cp.asnumpy(neutral_profile(cp.asarray(t), cp.asarray(p), cp.asarray(dp), KAPPA, **kw))


@pytest.mark.parametrize("K", [1, 2, 7, 25, 40])
@pytest.mark.parametrize("fraction", [1.0, 0.7])
def test_it_is_the_closed_form(K, fraction):
    t, p, dp = _columns(K)
    exact = neutral_profile(*(a.astype(np.longdouble) for a in (t, p, dp)), KAPPA,
                            lapse_fraction=fraction)
    got = _gpu(t, p, dp, lapse_fraction=fraction)
    # K additions of positive terms, one quotient, two products and pow
    assert np.abs(got / exact - 1.0).max() < (K + 8) * EPS
    if K > 2:
        assert (np.abs(got - t) > 1e-3).any(axis=0).mean() > 0.5     # most columns were mixed


def test_it_conserves_enthalpy_and_leaves_no_instability():
    t, p, dp = _columns(25)
    got = _gpu(t, p, dp)
    assert np.abs((got * dp).sum(0) / (t * dp).sum(0) - 1.0).max() < 40 * EPS
    theta = got / (p / p[-1]) ** KAPPA
    assert (theta[:-1] / theta[1:] - 1.0).min() > -40 * EPS          # never falls upward


def test_a_layer_that_is_not_mixed_keeps_its_bits():
    t, p, dp = _columns(25)
    t[12:] = 200.0 * (p[12:] / p[-1]) ** (1.5 * KAPPA)      # unstable below
    t[:12] = 400.0 + np.arange(12)[::-1, None]              # stable and much warmer above
    got = _gpu(t, p, dp)
    assert got[:12].tobytes() == t[:12].tobytes()
    assert (np.abs(got[12:] - t[12:]) > 1e-3).any(axis=0).all()
