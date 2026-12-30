"""The native semi-implicit leapfrog step (``tropoi.temporal.leapfrog_native``)
against its reference, the array form of ``SemiImplicitLeapfrogStepper``.

Both evaluate the same formulas in a different order, so they agree to
rounding. One step sums a few hundred terms per coefficient; a relative
difference of 1e4 units of rounding of a block's largest coefficient leaves
room for that and for cancellation, while a wrong or missing term is larger by
ten orders of magnitude (the last test shows it).
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if not cp.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

from tropoi.spatial.environment import PlanetaryParameters                       # noqa: E402
from tropoi.spatial.planet import Planet                                         # noqa: E402
from tropoi.spatial.sigma_coordinate import SigmaGrid                            # noqa: E402
from tropoi.temporal.semi_implicit import (SemiImplicitLeapfrogStepper,          # noqa: E402
                                           SemiImplicitOperator)
from tropoi.temporal.tendencies import held_suarez as hs                         # noqa: E402
from tropoi.temporal.tendencies.drag import (MomentumSinkHeating,                # noqa: E402
                                             rayleigh_sponge_damping)
from tropoi.temporal.tendencies.primitive_equations import PrimitiveEquationsModel   # noqa: E402

U64, K, L_MAX, CUT, DT = 2.0 ** -53, 8, 22, 21, 600.0


def _random(rng, rows, scale, cut, slope=1.5):
    """Smooth random real fields: rows of coefficients up to degree ``cut``."""
    n = L_MAX + 1
    l, m = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    c = rng.standard_normal((rows, n, n)) + 1j * rng.standard_normal((rows, n, n))
    c *= scale / (1.0 + l) ** slope * ((m <= l) & (l <= cut) & (l > 0))
    c[:, :, 0] = c[:, :, 0].real
    return c


def _model(mountain, retained, quadrature="fine"):
    planet = Planet.generate(params=PlanetaryParameters.ideal_sphere(6.0e6, 86400.0),
                             grid_type="latlon", nlat=32, nlon=64, l_max=L_MAX,
                             product_quadrature=quadrature)
    surface = None
    if mountain:
        surface = cp.asarray(_random(np.random.default_rng(3), 1, 4.0e3,
                                     CUT if retained else 14)[0])
    return PrimitiveEquationsModel(planet, SigmaGrid.stretched(K, 1e-3, 0.3), batched_transforms=True,
                                   retained_truncation=CUT if retained else None,
                                   surface_geopotential_lm=surface)


class _Lagged:
    """A lagged term with every row filled, like a boundary layer's."""

    def __init__(self, cut):
        rng = np.random.default_rng(11)
        scale = np.concatenate([np.full(2 * K, 1e-10), np.full(K, 1e-4), [1e-9]])
        self.rows = cp.asarray(_random(rng, 3 * K + 1, 1.0, cut) * scale[:, None, None])

    def __call__(self, x, t, window):
        return self.rows * (1.0 + 1e-6 * window) + 1e-7 * x

    def signature(self):
        return {"kind": "test"}


def _steppers(*, damping="centred", physics=True, relaxation=False, mountain=False, retained=True):
    """The reference and the native stepper at the same two time levels."""
    model = _model(mountain, retained)
    cut = model.retained_truncation
    sigma = model.sigma.full_levels_array()
    dampers = (rayleigh_sponge_damping(sigma, L_MAX + 1, reference_pressure=1e5,
                                       bottom_pressure=2e4, efold_days=0.5),
               hs.hyperdiffusion_damping(K, L_MAX, model.R, 8640.0, cut))
    explicit = ()
    if physics:
        explicit += (MomentumSinkHeating(model, [d.tendency for d in dampers], model.cp_dry),)
    if relaxation:
        explicit += (hs.NewtonianRelaxation(model, hs.HeldSuarezParameters()),)
    rng = np.random.default_rng(5)
    levels = []
    for _ in range(2):
        x = np.concatenate([_random(rng, 2 * K, 4e-5, cut), _random(rng, K, 20.0, cut),
                            _random(rng, 1, 0.1, cut)])
        x[2 * K:3 * K, 0, 0] = np.linspace(210.0, 290.0, K) * np.sqrt(4 * np.pi)
        x[3 * K, 0, 0] = np.log(1e5) * np.sqrt(4 * np.pi)
        levels.append(cp.asarray(x))
    out = []
    for native in (None, model):
        st = SemiImplicitLeapfrogStepper(
            model.tendency, SemiImplicitOperator.from_model(model, t_ref=300.0), DT,
            explicit_terms=explicit, dampers=dampers, damping_scheme=damping, startup_substeps=1,
            lagged_terms=(_Lagged(cut),) if physics else (), model=native)
        # the second level is near the first, as in a run
        st._x_prev, st._x_curr = levels[0].copy(), levels[0] + 1e-3 * (levels[1] - levels[0])
        st._t, st._n = DT, 1
        out.append(st)
    assert out[0]._native is None and out[1]._native is not None
    return out


def _difference(a, b):
    """The largest error of a block of rows relative to its largest coefficient."""
    rows = (slice(0, K), slice(K, 2 * K), slice(2 * K, 3 * K), slice(3 * K, None))
    return max(float(cp.abs(a[r] - b[r]).max() / cp.abs(b[r]).max()) for r in rows)


@pytest.mark.parametrize("case", [
    dict(), dict(damping="lagged"), dict(mountain=True), dict(relaxation=True, physics=False),
    dict(relaxation=True, damping="lagged", mountain=True), dict(physics=False),
    dict(retained=False)], ids=lambda c: ",".join(f"{k}={v}" for k, v in c.items()) or "ben2-like")
def test_the_native_step_is_the_reference_step(case):
    reference, native = _steppers(**case)
    for _ in range(3):
        reference.step()
        native.step()
        assert _difference(native.state, reference.state) < 1e4 * U64
        assert _difference(native.x_prev, reference.x_prev) < 1e4 * U64
    x = native.state
    cut = native.operator.fast_cut
    assert not cp.any(cp.triu(cp.ones(x.shape[1:]), 1).astype(bool)[None] & (x != 0))
    assert not cp.any(x[:, cut + 1:])


def test_isothermal_rest_is_preserved_bit_for_bit():
    from tropoi.spatial.states.primitive_equations import isothermal_rest_state
    _, native = _steppers(physics=False)
    rest = isothermal_rest_state(L_MAX, K, temperature=280.0, surface_pressure=1e5).coeffs
    native._x_prev, native._x_curr = rest.copy(), rest.copy()
    for _ in range(3):
        native.step()
    assert bool((native.state == rest).all()) and bool((native.x_prev == rest).all())


def test_a_step_makes_new_arrays_and_keeps_its_inputs():
    """Recorders and physics may hold the arrays of a step."""
    _, native = _steppers()
    prev, curr = native.x_prev, native.state
    before = prev.copy(), curr.copy()
    native.step()
    assert bool((prev == before[0]).all()) and bool((curr == before[1]).all())


@pytest.mark.parametrize("grid", ["coarse", "geodesic"])
def test_an_inexact_product_grid_keeps_the_array_form(grid):
    """There the quadrature error of a product differs between the two forms."""
    if grid == "coarse":
        model = _model(False, True, "coarse")
    else:
        planet = Planet.generate(params=PlanetaryParameters.ideal_sphere(6.0e6, 86400.0),
                                 grid_type="geodesic", grid_resolution=3, l_max=10)
        model = PrimitiveEquationsModel(planet, SigmaGrid.uniform(K), batched_transforms=True)
        assert model.so.product_quadrature == "fine"
    stepper = SemiImplicitLeapfrogStepper(
        model.tendency, SemiImplicitOperator.from_model(model, t_ref=300.0), DT, model=model)
    assert stepper._native is None


def test_checkpoints_pass_between_the_two_forms():
    """The state dictionary names the scheme and its operators, not the
    implementation: a checkpoint of either form loads in the other."""
    reference, native = _steppers()
    reference.step()
    saved = reference.state_dict()
    native.load_state_dict(saved)
    assert bool((native.state == reference.state).all())
    assert native.state_dict()["hooks"] == saved["hooks"]
    a, b = (s.step() for s in (reference, native))
    assert a == b and _difference(native.state, reference.state) < 1e4 * U64


def test_the_tolerance_sees_a_missing_term():
    reference, native = _steppers()
    native.lagged_terms = ()
    reference.step()
    native.step()
    assert _difference(native.state, reference.state) > 1e10 * U64
