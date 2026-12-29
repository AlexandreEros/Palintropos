"""The experimental precision stepper (tools/fp32_held_suarez) at T21L10.

Its FP64 build must reproduce the production step, whatever the reference: the
study compares precisions, so the formulations have to agree first. The FP32
tests check what follows from the number format, not a tolerance on climate.
"""
import dataclasses
import math

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if not cp.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

from tools.fp32_held_suarez.common import make_stepper                       # noqa: E402

U64 = 2.0 ** -53
K = 10


@pytest.fixture(scope="module")
def spun_up(tmp_path_factory):
    """A FP64 run of 4 days: jets and a surface-pressure field have formed."""
    from tropoi.run.held_suarez.config import development_config
    from tropoi.run.held_suarez.experiment import HeldSuarezRun
    cfg = dataclasses.replace(development_config(days=5, retained=True), damping_scheme="centred",
                              perturbation_amplitude=1e-5)
    run = HeldSuarezRun(cfg, tmp_path_factory.mktemp("hs") / "run", allow_dirty=True,
                        log=lambda s: None)
    for _ in range(4 * cfg.steps_per_day):
        run.stepper.step()
    return run, run.stepper.x_prev.copy(), run.stepper.state.copy()


def _fresh(spun_up):
    run, prev, curr = spun_up
    run.stepper._x_prev, run.stepper._x_curr = prev.copy(), curr.copy()
    return run


def _relative(a, b):
    """Largest error of each block, relative to its largest coefficient."""
    rows = (slice(0, K), slice(K, 2 * K), slice(2 * K, 3 * K), slice(3 * K, None))
    return [float(cp.abs(a[r] - b[r]).max() / cp.abs(b[r]).max()) for r in rows]


@pytest.mark.parametrize("ref", ["none", "constant", "profile"])
def test_fp64_build_is_the_production_step(spun_up, ref):
    """Every coefficient of a step is a sum of O(100) terms per stage, so
    agreement to 1e4 units of rounding of the block's largest coefficient means
    the same formulas; a wrong or missing term is larger by ten orders."""
    run = _fresh(spun_up)
    st = make_stepper(run, f"64/64/{ref}")
    for _ in range(3):
        st.step()
        run.stepper.step()
    assert max(_relative(st.state, run.stepper.state)) < 1e4 * U64
    assert max(_relative(st.x_prev, run.stepper.x_prev)) < 1e4 * U64


@pytest.mark.parametrize("name", ["cast32", "32/32/none", "32/32/profile", "64/32/profile"])
def test_fp32_steps_keep_their_types_and_the_state_layout(spun_up, name):
    run = _fresh(spun_up)
    st = make_stepper(run, name)
    for _ in range(3):
        st.step()
    x = st.state
    assert x.dtype == np.complex128 and bool(cp.isfinite(x).all())
    if name != "cast32":
        assert st._curr.dtype == (np.complex64 if name.startswith("32") else np.complex128)
        assert st._g.dtype == st._o.dtype == np.float32
        assert st._ao.dtype == np.complex64
    cut = run.model._trunc_cut
    assert not cp.any(x[:, cut + 1:, :]) and not cp.any(x[:, :, cut + 1:])
    assert not cp.any(x[:2 * K, 0, :]), "circulation and mean divergence stay exactly zero"


def test_the_reference_is_carried_in_fp64(spun_up):
    """FP32 holds the mean of ln p_s to 2^-24 of its size, about 7e-7; as an
    anomaly it is held to 2^-24 of the anomaly."""
    run = _fresh(spun_up)
    mean = lambda x: float(x[3 * K, 0, 0].real) / math.sqrt(4 * math.pi)     # noqa: E731
    true = mean(run.stepper.state)
    full = abs(mean(make_stepper(run, "32/32/none").state) - true)
    anomaly = abs(mean(make_stepper(run, "32/32/profile").state) - true)
    assert full <= 2.0 ** -24 * abs(true)
    assert anomaly <= 2.0 ** -24 * abs(true - math.log(run.cfg.ps_init)) + 8 * U64 * abs(true)


def test_the_cast_leaves_production_in_fp64(spun_up):
    import tropoi.spatial.operators.spectral_operators as spectral
    run = _fresh(spun_up)
    run.stepper.step()
    want = run.stepper.state.copy()
    run = _fresh(spun_up)
    make_stepper(run, "cast32").step()
    run.stepper.step()
    assert spectral.cp is cp
    assert bool((run.stepper.state == want).all())
