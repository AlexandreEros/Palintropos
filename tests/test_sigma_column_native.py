"""Native sigma-coordinate column operators (tropoi.spatial.sigma_native).

Equivalence requirements of candidate 2 (docs/validation/pe-performance):

* GPU: bitwise the Python operators of tropoi.spatial.sigma_coordinate on
  CuPy arrays, in every output, on random columns at 20, 25 and 40 levels
  and the T21, T42 and T85 column counts (and a few edge grids), signed
  zeros included;
* CPU library: bitwise the CUDA build; against the Python operators on NumPy
  arrays only characterized (NumPy sums levels in another order), not gated;
* the structural identities stay exact: impermeability (top row zero, bottom
  row bitwise +0), constant-field advection zero;
* the two CuPy behaviours the bitwise result rests on are guarded: the
  promoted-scalar complex product, and (in test_numerics_native) the level
  sum and scan orders at the production shapes.

Bytes are compared, never values (array_equal would hide signed zeros).
"""
from __future__ import annotations

import numpy as np
import pytest

from tropoi.numerics.native.build import NativeLibraryUnavailable
from tropoi.spatial import sigma_coordinate as sc
from tropoi.spatial import sigma_native as sn

R_DRY = 287.04
GRIDS = {"uniform20": sc.SigmaGrid.uniform(20), "frierson25": sc.SigmaGrid.frierson(25),
         "stretched40": sc.SigmaGrid.stretched(40, 1e-3, 0.1), "uniform1": sc.SigmaGrid.uniform(1),
         "uniform2": sc.SigmaGrid.uniform(2), "uniform17": sc.SigmaGrid.uniform(17)}
# (grid columns, spectral size n = l_max + 1) at T21, T42 and T85: the
# flattened product-grid column counts of the production runs (HS T42 calls
# the operators on (20, 8450), Earth T21 on (25, 2278); tools/colab/
# sigma_shadow.py records the shapes)
COLUMNS = {"T21": (2278, 23), "T42": (8450, 44), "T85": (33670, 87)}
PRODUCTION = [("uniform20", "T21"), ("uniform20", "T42"), ("uniform20", "T85"),
              ("frierson25", "T21"), ("frierson25", "T42"), ("stretched40", "T21")]


def _cupy():
    try:
        import cupy as cp
        if cp.is_available():
            return cp
    except Exception:            # noqa: BLE001
        pass
    pytest.skip("CUDA/CuPy not available")


def _host():
    try:
        return sn.host_library()
    except NativeLibraryUnavailable as exc:
        pytest.skip(str(exc))


def _rnd(rng, shape):
    x = rng.standard_normal(shape) * 10.0 ** rng.integers(-6, 6, shape)
    m = rng.random(shape)
    x[m < 0.05] = 0.0
    x[m > 0.95] = -0.0
    return x


def _bits(a):
    a = a.get() if hasattr(a, "get") else a
    return np.ascontiguousarray(a).view(np.uint64)


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(_bits(a), _bits(b))


def _grid_inputs(rng, K, N):
    return tuple(_rnd(rng, (K, N)) for _ in range(5))


def _complex_inputs(rng, K, n):
    t = np.empty((K, n, n), np.complex128)
    t.real, t.imag = _rnd(rng, (K, n, n)), _rnd(rng, (K, n, n))
    p = np.empty((n, n), np.complex128)
    p.real, p.imag = _rnd(rng, (n, n)), _rnd(rng, (n, n))
    return t, p


def _python_grid(g, G, A, U, V, T):
    sdot = sc.interface_sigma_dot(g, G)
    return (sc.column_mass_tendency(g, G), sdot, sc.omega_over_p(g, G, A),
            sc.vertical_advection(g, sdot, U), sc.vertical_advection(g, sdot, V),
            sc.vertical_advection(g, sdot, T))


# -- GPU: bitwise the CuPy path --------------------------------------------------------------------

@pytest.mark.parametrize("grid,res", PRODUCTION + [("uniform1", "T21"), ("uniform2", "T21"),
                                                   ("uniform17", "T42")])
def test_gpu_grid_operators_are_the_python_operators_bitwise(grid, res):
    cp = _cupy()
    g, (N, _) = GRIDS[grid], COLUMNS[res]
    rng = np.random.default_rng(hash((grid, res)) % 2**32)
    args = tuple(cp.asarray(a) for a in _grid_inputs(rng, g.nlev, N))
    got = sn.grid_operators(g, *args)
    for name, a, b in zip(("dlnps_dt", "sigma_dot", "omega_over_p", "adv_u", "adv_v", "adv_t"),
                          got, _python_grid(g, *args)):
        assert _same(a, b), name


@pytest.mark.parametrize("grid,res", PRODUCTION + [("uniform1", "T21"), ("uniform2", "T21")])
def test_gpu_hydrostatic_is_the_python_recursion_bitwise(grid, res):
    cp = _cupy()
    g, (_, n) = GRIDS[grid], COLUMNS[res]
    t, p = (cp.asarray(a) for a in _complex_inputs(np.random.default_rng(7), g.nlev, n))
    for a, b in zip(sn.hydrostatic_geopotential(g, t, p, R_DRY),
                    sc.hydrostatic_geopotential(g, t, p, R_DRY)):
        assert _same(a, b)


def test_trailing_dimensions_are_kept():
    cp = _cupy()
    g = GRIDS["uniform20"]
    args = tuple(cp.asarray(a).reshape(20, 2, 1139) for a in
                 _grid_inputs(np.random.default_rng(3), 20, 2278))
    for a, b in zip(sn.grid_operators(g, *args), _python_grid(g, *args)):
        assert _same(a, b)


def test_cupy_multiplies_a_complex_array_by_a_python_float_as_a_promoted_complex():
    """The hydrostatic recursion reproduces CuPy only if CuPy evaluates
    c * z and z * 0.0 with c promoted to (c, 0.0), as the header does. A
    change of CuPy here must fail loudly, not diverge silently."""
    cp = _cupy()
    rng = np.random.default_rng(11)
    z = cp.asarray(_complex_inputs(rng, 1, 300)[0][0])
    a, b = cp.ascontiguousarray(z.real), cp.ascontiguousarray(z.imag)
    for c in (0.0, R_DRY * 0.6931471805599453, -3.5):
        got = z * c if c == 0.0 else c * z
        re, im = ((a * c - b * 0.0, a * 0.0 + b * c) if c == 0.0
                  else (c * a - 0.0 * b, c * b + 0.0 * a))
        assert _same(cp.ascontiguousarray(got.real), re)
        assert _same(cp.ascontiguousarray(got.imag), im)


# -- CPU library: bitwise the CUDA build ------------------------------------------------------------

@pytest.mark.parametrize("grid,res", PRODUCTION + [("uniform1", "T21"), ("uniform2", "T21")])
def test_cpu_library_is_the_cuda_build_bitwise(grid, res):
    cp = _cupy()
    _host()
    g, (N, n) = GRIDS[grid], COLUMNS[res]
    rng = np.random.default_rng(5)
    host = _grid_inputs(rng, g.nlev, N)
    for a, b in zip(sn.grid_operators(g, *host),
                    sn.grid_operators(g, *(cp.asarray(x) for x in host))):
        assert _same(a, b)
    t, p = _complex_inputs(rng, g.nlev, n)
    for a, b in zip(sn.hydrostatic_geopotential(g, t, p, R_DRY),
                    sn.hydrostatic_geopotential(g, cp.asarray(t), cp.asarray(p), R_DRY)):
        assert _same(a, b)


# -- structural identities (CPU library; GPU where available) -----------------------------------------

def _backends():
    out = [("cpu", np)]
    try:
        import cupy as cp
        if cp.is_available():
            out.append(("gpu", cp))
    except Exception:            # noqa: BLE001
        pass
    return out


@pytest.mark.parametrize("grid", ["uniform20", "frierson25", "stretched40", "uniform1"])
def test_structural_identities_are_exact(grid):
    g = GRIDS[grid]
    rng = np.random.default_rng(13)
    for name, xp in _backends():
        if name == "cpu":
            _host()
        G, A, U, V, T = (xp.asarray(a) for a in _grid_inputs(rng, g.nlev, 2278))
        const = xp.full((g.nlev, 2278), 251.5)
        dlnps, sdot, wp, *_ = sn.grid_operators(g, G, A, U, V, T)
        assert not xp.any(sdot[0])                                      # top: zero
        assert np.all(_bits(sdot[g.nlev]) == 0)                         # bottom: +0 exactly
        *_, adv_c, _, _ = sn.grid_operators(g, G, A, const, V, T)
        assert not xp.any(adv_c)                                        # constant field


def test_cpu_library_against_numpy_is_characterized_not_gated():
    """NumPy sums levels in another order: the CPU library differs from the
    Python operators on NumPy arrays by rounding only (owner decision 5).
    Recorded here as a bound on the relative difference, not as equality."""
    _host()
    g = GRIDS["frierson25"]
    rng = np.random.default_rng(17)
    args = tuple(rng.standard_normal((g.nlev, 2278)) for _ in range(5))
    for a, b in zip(sn.grid_operators(g, *args), _python_grid(g, *args)):
        scale = np.max(np.abs(b)) or 1.0
        assert np.max(np.abs(a - b)) <= 1e-13 * scale


# -- refusals --------------------------------------------------------------------------------------

def test_inputs_that_are_not_level_major_contiguous_float64_are_refused():
    g = GRIDS["uniform20"]
    good = np.zeros((20, 64))
    with pytest.raises(ValueError):
        sn.grid_operators(g, good[:, ::2], good[:, ::2], good[:, ::2], good[:, ::2], good[:, ::2])
    with pytest.raises(TypeError):
        sn.grid_operators(g, good.astype(np.float32), good, good, good, good)
    with pytest.raises(ValueError):
        sn.grid_operators(g, np.zeros((19, 64)), good, good, good, good)
    with pytest.raises(TypeError):
        sn.hydrostatic_geopotential(g, np.zeros((20, 4, 4)), np.zeros((4, 4), complex), R_DRY)


def test_coefficients_are_sigma_grid_values():
    g = GRIDS["frierson25"]
    c = sn.coefficients(g, R_DRY)
    K = g.nlev
    assert tuple(c[:K]) == g.thickness
    assert tuple(c[K:2 * K + 1]) == g.interfaces
    assert tuple(c[2 * K + 1:3 * K + 1]) == g.alpha
    assert np.isnan(c[3 * K + 1]) and np.isnan(c[5 * K + 1])        # never read


# -- the batched tendency ----------------------------------------------------------------------------

def test_batched_tendency_is_bitwise_the_python_column_operators(monkeypatch):
    """The whole batched tendency with the native operators equals the same
    tendency with the Python operators substituted, bit for bit."""
    cp = _cupy()
    from tropoi.spatial.environment import PlanetaryParameters
    from tropoi.spatial.planet import Planet
    from tropoi.spatial.states.primitive_equations import isothermal_rest_state
    from tropoi.temporal.tendencies.primitive_equations import PrimitiveEquationsModel
    planet = Planet.generate(params=PlanetaryParameters.from_earth_like(day_hours=24.0),
                             grid_type="latlon", nlat=32, nlon=64, l_max=22, grid_resolution=3)
    n = 23
    rng = np.random.default_rng(19)
    lower = np.tril(np.ones((n, n)))

    def spectral(amp):
        z = amp * (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        z[:, 0] = z[:, 0].real
        z[15:, :] = 0.0                                  # within the 2/3 cut (l <= 14)
        return cp.asarray(z * lower)

    phi_s = spectral(50.0)
    phi_s[0, 0] = 700.0 * np.sqrt(4.0 * np.pi)
    model = PrimitiveEquationsModel(planet, sc.SigmaGrid.frierson(25),
                                    surface_geopotential_lm=phi_s, batched_transforms=True)
    state = isothermal_rest_state(model.l_max, model.nlev, temperature=260.0,
                                  surface_pressure=101325.0)
    for k in range(model.nlev):
        state.zeta[k] += spectral(2e-6)
        state.delta[k] += spectral(2e-6)
        state.temperature[k] += spectral(0.5)
    state.ln_ps[:] += spectral(1e-3)
    native = model.tendency(state.coeffs)
    monkeypatch.setattr(sn, "grid_operators", lambda g, *a: _python_grid(g, *a))
    monkeypatch.setattr(sn, "hydrostatic_geopotential", sc.hydrostatic_geopotential)
    assert _same(native, model.tendency(state.coeffs))
