"""The experimental FP32 modes of the native leapfrog step
(``tropoi.temporal.leapfrog_native``; SEMI_IMPLICIT.md, section 11).

"control" is the anomaly form in FP64: it must be the default step to rounding,
as the default step is the array form's (test_leapfrog_native). The bounds on
the FP32 modes follow from the number format (U32) and are no statement about
the climate of a run.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if not cp.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

from test_leapfrog_native import (CUT, DT, K, L_MAX, U64, _difference, _Lagged,   # noqa: E402
                                  _model, _random)
from tropoi.temporal.leapfrog_native import Anomalies, _MassFixer                  # noqa: E402
from tropoi.temporal.semi_implicit import (SemiImplicitLeapfrogStepper,           # noqa: E402
                                           SemiImplicitOperator)
from tropoi.temporal.tendencies import held_suarez as hs                          # noqa: E402
from tropoi.temporal.tendencies.drag import (MomentumSinkHeating,                 # noqa: E402
                                             rayleigh_sponge_damping)

U32 = 2.0 ** -24
MODES = ("mixed", "single")
CASES = [dict(), dict(damping="lagged"), dict(mountain=True), dict(relaxation=True, physics=False),
         dict(relaxation=True, damping="lagged", mountain=True), dict(physics=False)]


def _case_name(case):
    return ",".join(f"{k}={v}" for k, v in case.items()) or "ben2-like"


def _stepper(precision, *, damping="centred", physics=True, relaxation=False, mountain=False,
             free=False, hold_mass=False, quadrature="fine"):
    """One stepper two time levels into a run; ``free``: no damping or forcing."""
    model = _model(mountain, True, quadrature)
    dampers, explicit = (), ()
    if not free:
        dampers = (rayleigh_sponge_damping(model.sigma.full_levels_array(), L_MAX + 1,
                                           reference_pressure=1e5, bottom_pressure=2e4,
                                           efold_days=0.5),
                   hs.hyperdiffusion_damping(K, L_MAX, model.R, 8640.0, CUT))
    if physics and not free:
        explicit += (MomentumSinkHeating(model, [d.tendency for d in dampers], model.cp_dry),)
    if relaxation:
        explicit += (hs.NewtonianRelaxation(model, hs.HeldSuarezParameters()),)
    st = SemiImplicitLeapfrogStepper(
        model.tendency, SemiImplicitOperator.from_model(model, t_ref=300.0), DT,
        explicit_terms=explicit, dampers=dampers, damping_scheme=damping, startup_substeps=1,
        lagged_terms=(_Lagged(CUT),) if physics and not free else (), model=model,
        precision=precision, hold_mass=hold_mass)
    rng = np.random.default_rng(5)
    levels = []
    for _ in range(2):
        x = np.concatenate([_random(rng, 2 * K, 4e-6, CUT), _random(rng, K, 10.0, CUT),
                            _random(rng, 1, 0.02, CUT)])
        x[2 * K:3 * K, 0, 0] = np.linspace(210.0, 290.0, K) * np.sqrt(4 * np.pi)
        x[3 * K, 0, 0] = np.log(1e5) * np.sqrt(4 * np.pi)
        levels.append(cp.asarray(x))
    st._x_prev, st._x_curr = levels[0], levels[0] + 1e-3 * (levels[1] - levels[0])
    st._t, st._n = DT, 1
    return st


def _fixed_fp64(**case):
    """The FP64 step with the mass fixer of the FP32 modes."""
    st = _stepper("control", **case)
    st._native._mass = _MassFixer(st._native.model)
    return st


def _mean_ps(st, x=None):
    """The area mean of p_s that runs report."""
    from tropoi.temporal.column_coupling import global_energy
    return global_energy(st.tendency.__self__, st.state if x is None else x, 9.8)[
        "mean_surface_pressure"]


def _anomalous(x):
    """The coefficients without the global means of T and ln p_s."""
    x = x.copy()
    x[2 * K:, 0, 0] = 0.0
    return x


@pytest.mark.parametrize("case", CASES, ids=_case_name)
def test_the_anomaly_form_is_the_default_step(case):
    default, control = _stepper("double", **case), _stepper("control", **case)
    for _ in range(3):
        default.step()
        control.step()
        assert _difference(control.state, default.state) < 1e4 * U64
        assert _difference(control.x_prev, default.x_prev) < 1e4 * U64


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", CASES, ids=_case_name)
def test_an_fp32_step_differs_by_fp32_rounding(case, mode):
    """The bound of the default step's test with the FP32 unit of rounding,
    relative to the largest coefficient of the anomalies; the FP64 step holds
    the mass too."""
    default, st = _fixed_fp64(**case), _stepper(mode, **case)
    for _ in range(3):
        default.step()
        st.step()
    d = _difference(_anomalous(st.state), _anomalous(default.state))
    assert U64 * 1e4 < d < 1e4 * U32
    means = cp.abs(st.state - default.state)[2 * K:, 0, 0]
    assert float(means[:K].max()) < 1e4 * U32 * 10.0 and float(means[K]) < 1e4 * U32 * 0.02
    assert not cp.any(st.state[:, CUT + 1:]) and not cp.any(cp.triu(cp.abs(st.state[0]), 1))


@pytest.mark.parametrize("mode", MODES)
def test_the_arrays_have_the_types_the_mode_names(mode):
    st = _stepper(mode)
    st.step()
    native = st._native
    assert native._coefficients.dtype == np.complex64 and native._terms.dtype == np.float32
    assert native._levels.dtype == native._inv_coslat.dtype == np.float32
    transform = native._synthesize.__self__
    for name in ("_half_in", "_half_out", "_coefficients"):
        assert getattr(transform, name).dtype == np.complex64
    assert transform._fields.dtype == transform._synthesis_table.dtype == np.float32
    assert st.state.dtype == st.x_prev.dtype == np.complex128
    if mode == "mixed":
        assert isinstance(st._x_curr, cp.ndarray) and native._zonal.dtype == np.float64
    else:
        assert isinstance(st._x_curr, Anomalies) and st._x_curr.data.dtype == np.complex64
        assert native._zonal.dtype == np.float32
        assert all(a.dtype != np.float64 for a in native._implicit if isinstance(a, cp.ndarray))


def test_the_fp32_transform_is_the_separable_transform():
    """Each output is a sum over degrees or latitudes and an FFT; the bound is
    the standard one for a sum of n terms, n U32 sum |terms|."""
    from tropoi.spatial.transforms.single_gauss_sh import SingleGaussTransform
    sh = _model(False, True)._ps.sh.sh
    x = cp.asarray(_random(np.random.default_rng(2), 5, 1.0, L_MAX))
    f64 = sh.inv_transform_batch(x)
    t = SingleGaussTransform(sh, 5, 5)
    f32 = t.synthesize(x.astype(np.complex64))
    terms = 4 * (sh.n_lm + sh.nlon)
    size = float(cp.abs(sh._P_syn / sh.nlon).max() * cp.abs(x).sum(axis=(1, 2)).max())
    assert 0 < float(cp.abs(f32 - f64).max()) < terms * U32 * size
    a64, a32 = sh.transform_batch(f64), t.analyze(f64.astype(np.float32))
    size = float(cp.abs(sh._P_ana).sum(axis=0).max() * cp.abs(f64).max() * sh.nlon)
    assert 0 < float(cp.abs(a32 - a64).max()) < terms * U32 * size
    with pytest.raises(ValueError, match="complex64"):
        t.synthesize(x)


# -- the references and conservation --------------------------------------------------

def test_the_global_means_are_carried_beside_an_fp64_reference():
    """ln p_s near 11.5 in FP32 is held to 7e-7; the anomaly about its own mean
    is held to U32 of the anomaly."""
    st = _stepper("single")
    full = st.x_prev
    st.step()
    native = st._native
    mean = native._mean
    assert mean.dtype == np.float64
    held = Anomalies.of(full, mean).full
    error = cp.abs(held - full)[2 * K:, 0, 0]
    size = cp.abs(full[2 * K:, 0, 0].real - mean)
    assert bool((error <= U32 * size + 2 * U64 * cp.abs(mean)).all())


def _mass_bound(st):
    """Relative rounding of the mass that the fixer leaves: 32 FP64 units of
    ln p_s for the transform, the sum and the logarithm, and the rounding of
    the FP32 mean anomaly with "single". It does not grow with the steps."""
    bound = 32 * U64 * np.log(1e5)
    if st.precision == "single":
        bound += 2 * U32 * abs(st._x_curr.exact[-1]) / np.sqrt(4 * np.pi)
    return bound


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", [*CASES, dict(free=True)], ids=_case_name)
def test_every_step_holds_the_mass(mode, case):
    st = _stepper(mode, **case)
    start = _mean_ps(st)
    for _ in range(20):
        st.step()
        assert abs(_mean_ps(st) / start - 1.0) < _mass_bound(st)


@pytest.mark.parametrize("mode", MODES)
def test_mass_is_held_and_energy_changes_as_in_fp64(mode):
    """Without forcing or damping, 150 steps. The energy is compared with FP64
    that holds the mass too: the difference stays below one FP32 rounding."""
    from tropoi.temporal.column_coupling import global_energy
    change = {}
    for st in (_fixed_fp64(free=True), _stepper(mode, free=True)):
        start = global_energy(st._native.model, st.state, 9.8)
        for _ in range(150):
            st.step()
        end = global_energy(st._native.model, st.state, 9.8)
        assert bool(cp.isfinite(st.state).all())
        assert abs(end["mean_surface_pressure"] / start["mean_surface_pressure"] - 1.0) \
            < _mass_bound(st)
        change[st.precision] = end["total"] / start["total"] - 1.0
    assert abs(change[mode] - change["control"]) < U32, change


def test_the_fixer_shifts_the_global_mean_of_ln_ps_alone():
    st = _stepper("mixed")
    fixer, before = st._native._mass, st.state[3 * K].copy()
    target = float(fixer.log_mean(before)) + 1e-3
    after = before.copy()
    fixer.apply(after, target)
    change = after - before
    assert float(change[0, 0].real) == pytest.approx(1e-3 * np.sqrt(4 * np.pi), rel=1e-10)
    change[0, 0] = 0.0
    assert not cp.any(change)
    assert np.log(_mean_ps(st, cp.concatenate([st.state[:3 * K], after[None]]))) \
        == pytest.approx(target, abs=32 * U64 * target)


@pytest.mark.parametrize("mode", MODES)
def test_the_mass_held_is_the_recorded_one_and_not_the_current_one(mode):
    """A continuation takes the mass from the checkpoint, and refuses a
    checkpoint without one."""
    a = _stepper(mode)
    a.step()
    start = np.exp(a.state_dict()["precision"]["reference"]["log_mean_ps"])
    saved = _through_a_checkpoint(a)
    saved["precision"]["reference"]["log_mean_ps"] += 1e-4
    b = _stepper(mode)
    b.load_state_dict(saved)
    b.step()
    assert _mean_ps(b) / start == pytest.approx(np.exp(1e-4), abs=_mass_bound(b))
    del saved["precision"]["reference"]["log_mean_ps"]
    with pytest.raises(ValueError, match="log_mean_ps"):
        _stepper(mode).load_state_dict(saved)


@pytest.mark.parametrize("quadrature", ["fine", "coarse"])   # the native step, the array form
def test_fp64_holds_the_mass_and_changes_nothing_else(quadrature):
    """One step with ``hold_mass`` is the step without it but for the global
    mean of ln p_s; over many steps the mass stays, and drifts without it."""
    case = dict(mountain=True, quadrature=quadrature)
    held, loose = _stepper("double", hold_mass=True, **case), _stepper("double", **case)
    assert (held._native is not None) == (quadrature == "fine")
    start = _mean_ps(held)
    for n in range(20):
        held.step(), loose.step()
        if n == 0:
            change = held.state - loose.state
            assert change[3 * K, 0, 0] != 0
            change[3 * K, 0, 0] = 0.0
            assert not cp.any(change)
            assert not cp.any(held.x_prev - loose.x_prev)
        assert abs(_mean_ps(held) / start - 1.0) < 1e-13
    assert abs(_mean_ps(loose) / start - 1.0) > 1e-10


def test_fp64_restarts_with_its_mass_bit_for_bit():
    a = _stepper("double", hold_mass=True, mountain=True)
    for _ in range(3):
        a.step()
    saved = _through_a_checkpoint(a)
    b = _stepper("double", hold_mass=True, mountain=True)
    b.load_state_dict(saved)
    for _ in range(3):
        a.step(), b.step()
    assert a.state.get().tobytes() == b.state.get().tobytes()
    assert a.state_dict()["log_mean_ps"] == b.state_dict()["log_mean_ps"]
    with pytest.raises(ValueError, match="hold_mass"):
        _stepper("double", mountain=True).load_state_dict(saved)
    del saved["log_mean_ps"]
    with pytest.raises(ValueError, match="hold_mass"):
        b.load_state_dict(saved)
    saved["log_mean_ps"] = None                 # a fork: the mass of the state it starts from
    b.load_state_dict(saved)
    b.step()
    assert np.log(_mean_ps(b)) == pytest.approx(np.log(_mean_ps(a)), abs=1e-13)


def test_double_and_control_have_no_fixer():
    assert all(_stepper(p)._native._mass is None for p in ("double", "control"))


def test_no_circulation_or_mean_divergence_appears():
    for mode in MODES:
        st = _stepper(mode, physics=False)
        before = st.state[:2 * K, 0, 0].copy()
        for _ in range(5):
            st.step()
        assert bool((st.state[:2 * K, 0, 0] == before).all()) and not cp.any(before)


# -- restart --------------------------------------------------------------------------

def _through_a_checkpoint(st):
    """The state dictionary as a run writes and reads it: arrays apart, the
    rest through JSON."""
    sd = st.state_dict()
    arrays = {k: cp.asarray(cp.asnumpy(sd.pop(k))) for k in ("x_prev", "x_curr")}
    return {**json.loads(json.dumps(sd)), **arrays}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", [dict(), dict(relaxation=True, physics=False)], ids=_case_name)
def test_a_restart_is_the_uninterrupted_run_bit_for_bit(mode, case):
    a = _stepper(mode, **case)
    for start in (0, 1, 4):                    # before the first FP32 step, and after some
        for _ in range(start):
            a.step()
        b = _stepper(mode, **case)
        b.load_state_dict(_through_a_checkpoint(a))
        assert bool((b.state == a.state).all()) and bool((b.x_prev == a.x_prev).all())
        saved = a._x_prev, a._x_curr, a._t, a._n
        for _ in range(5):
            a.step()
            b.step()
        for x, y in ((a.state, b.state), (a.x_prev, b.x_prev)):
            assert cp.asnumpy(x).tobytes() == cp.asnumpy(y).tobytes()
        a._x_prev, a._x_curr, a._t, a._n = saved


def test_small_mean_anomalies_survive_a_checkpoint():
    """A mean anomaly far below the FP64 spacing of the full field is lost in
    the full field; the saved means give it back."""
    mean = cp.asarray(np.append(np.full(K, 900.0), 40.8))
    data = cp.zeros((3 * K + 1, L_MAX + 1, L_MAX + 1), cp.complex64)
    data[2 * K:, 0, 0] = 1.2345e-9
    level = Anomalies(data, mean)
    exact = json.loads(json.dumps(level.exact))
    assert bool((Anomalies.of(level.full, mean, exact).data == data).all())
    assert not bool((Anomalies.of(level.full, mean).data == data).all())


@pytest.mark.parametrize("mode", MODES)
def test_an_fp64_state_is_held_unrounded_until_the_first_step(mode):
    """So a fork's first checkpoint holds its parent's arrays."""
    st = _stepper(mode)
    prev, curr = st.x_prev.copy(), st.state.copy()
    sd = st.state_dict()
    assert sd["precision"]["reference"] is None and sd["precision"]["means"]["x_curr"] is None
    assert bool((sd["x_prev"] == prev).all()) and bool((sd["x_curr"] == curr).all())
    held = st.x_prev, st.state
    st.step()
    assert bool((held[0] == prev).all()) and bool((held[1] == curr).all())


def test_a_checkpoint_of_another_precision_is_refused():
    for a, b in (("double", "mixed"), ("mixed", "single"), ("single", "double")):
        saved = _stepper(a).state_dict()
        with pytest.raises(ValueError, match="precision"):
            _stepper(b).load_state_dict(saved)
    assert "precision" not in _stepper("double").state_dict()


# -- refusals: never a silent FP64 run ------------------------------------------------

@pytest.mark.parametrize("mode", MODES)
def test_an_inexact_product_grid_is_refused(mode):
    from tropoi.spatial.environment import PlanetaryParameters
    from tropoi.spatial.planet import Planet
    from tropoi.spatial.sigma_coordinate import SigmaGrid
    from tropoi.temporal.tendencies.primitive_equations import PrimitiveEquationsModel
    planet = Planet.generate(params=PlanetaryParameters.ideal_sphere(6.0e6, 86400.0),
                             grid_type="geodesic", grid_resolution=3, l_max=8)
    geodesic = PrimitiveEquationsModel(planet, SigmaGrid.uniform(3), batched_transforms=True)
    assert geodesic.so.product_quadrature == "fine"
    for model in (geodesic, _model(False, True, "coarse"), None):
        some = model or geodesic
        with pytest.raises(ValueError, match="exact Gauss-Legendre"):
            SemiImplicitLeapfrogStepper(some.tendency, SemiImplicitOperator.from_model(some),
                                        DT, model=model, precision=mode)


def test_the_dense_evaluator_is_refused(monkeypatch):
    monkeypatch.setenv("TROPOI_SH_BACKEND", "dense")
    with pytest.warns(DeprecationWarning):
        model = _model(False, True)
    with pytest.raises(ValueError, match="separable"):
        SemiImplicitLeapfrogStepper(model.tendency, SemiImplicitOperator.from_model(model),
                                    DT, model=model, precision="mixed")


def test_single_refuses_a_damping_of_the_global_mean():
    from tropoi.temporal.hooks import DiagonalDamping
    model = _model(False, True)
    rates = np.zeros((3 * K + 1, L_MAX + 1))
    rates[2 * K, 0] = 1e-6
    damping = DiagonalDamping("mean", rates)
    for scheme in ("centred", "lagged"):
        def build(precision):
            return SemiImplicitLeapfrogStepper(
                model.tendency, SemiImplicitOperator.from_model(model), DT, model=model,
                dampers=(damping,), damping_scheme=scheme, precision=precision)
        with pytest.raises(ValueError, match="global mean"):
            build("single")
        build("mixed")
