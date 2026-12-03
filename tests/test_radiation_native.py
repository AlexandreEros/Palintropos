"""The native radiative transfer: its migration gate on the GPU, and its
guards on both backends.

Correctness against independent references (line-by-line spectra, numerical
solutions of the two-stream equations, closed forms) is tested in
test_radiation_kdist.py, test_radiation_twostream.py and
test_physics_columns.py, which now run the native implementation (the CPU
library on NumPy arrays). Here:

* on the GPU, the native implementation is bitwise its Python reference
  (tropoi.physics.radiation._reference) in every per-point flux and every
  output of Radiation.fluxes, on cases covering every optics kind, closure,
  thermal source, boundary and table-bounds policy (the full gates on
  captured THAI and Earth states are in docs/validation/radiation-native/);
* a provider with no native form, or a subclass overriding what the native
  code evaluates, is refused when the Radiation is built;
* the CPU library is verified on load and refuses columns beyond its
  capacity;
* the CPU result follows the canonical spectral sum (owner decision A): it
  is not required to reproduce NumPy's reduction order, so the comparison
  with the reference is a characterization (gate tools), not a test here.
"""
from __future__ import annotations

import numpy as np
import pytest

from tropoi.numerics.native import build
from tropoi.physics.native.library import LIBRARY
from tropoi.physics.radiation import native
from tropoi.physics.radiation._reference import CHUNK, reference_fluxes
from tropoi.physics.radiation.gray import (GrayLongwave, GrayShortwave, OpticalDepthProfile,
                                           SemiInfiniteScatteringShortwave, frierson_longwave)
from tropoi.physics.radiation.kdist import CorrelatedKLongwave, CorrelatedKShortwave, KTable
from tropoi.physics.radiation.scheme import Column, LowerBoundary, Radiation

OUTPUTS = ("lw_up", "lw_down", "sw_up", "sw_down", "sw_down_direct", "heating")


def _cupy():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception:                                               # noqa: BLE001
        pytest.skip("no CUDA device")
    return cp


def _table(species="gas", seed=0, n_band=5, n_g=8):
    """A smooth synthetic k-table: 37 points in 5 bands (two blocks of 16 and
    a partial one)."""
    rng = np.random.default_rng(seed)
    p = np.logspace(0.5, 5.2, 9)
    t = np.array([150.0, 200.0, 250.0, 300.0, 350.0])
    g = np.full((n_band, n_g), 1.0 / n_g)
    g[-1, 5:] = 0.0                                  # padding (dropped points)
    g[-1, :5] = 0.2
    base = 10 ** rng.uniform(-4, 1, (1, 1, n_band, n_g))
    k = base * (p[:, None, None, None] / 1e4) ** 0.7 * (t[None, :, None, None] / 250.0) ** 1.3
    return KTable(species, p, t, np.linspace(200.0, 2600.0, n_band + 1), g, k)


def _columns(xp, K=24, ncol=67, seed=3):
    rng = np.random.default_rng(seed)
    s = np.linspace(0.0, 1.0, K + 1) ** 2
    p = 10.0 + (1.0e5 * (0.6 + 0.4 * rng.random(ncol)))[None, :] * s[:, None]
    t = 190.0 + 110.0 * s[1:, None] + 10.0 * rng.standard_normal((K, ncol))
    t[::2, :12] += 20.0                              # alternating profiles
    return Column(xp.asarray(p), xp.asarray(t), 9.81, 1004.0,
                  latitude=xp.asarray(np.linspace(-1.5, 1.5, ncol)))


def _cases(xp):
    col = _columns(xp)
    ncol = col.ncol
    toa = xp.asarray(np.linspace(0.0, 1360.0, ncol))
    mu = np.linspace(-0.3, 1.0, ncol)
    mu[5:9] = 1.0 / 3.0 ** 0.5                       # k mu0 = 1 for ssa = 0, quadrature
    mu = xp.asarray(mu)
    surf = LowerBoundary("surface", temperature=xp.asarray(np.linspace(200, 320, ncol)),
                         emissivity=0.85, albedo=0.25)
    surf_alb = LowerBoundary("surface", temperature=xp.asarray(np.linspace(200, 320, ncol)),
                             emissivity=1.0, albedo=xp.asarray(np.linspace(0.0, 0.9, ncol)))
    closed = LowerBoundary("closed")
    prof = OpticalDepthProfile([(0.1, 1.0), (0.9, 4.0)], equator=6.0, pole=1.5)
    a, b = _table("a", 1), _table("b", 2)
    q_prof = lambda p: 0.02 * (0.3 + 0.7 * p / 1.0e5)               # noqa: E731
    kd = lambda bounds="clamp", fr=None: Radiation(                  # noqa: E731
        CorrelatedKLongwave([a, b], fr or {"a": 0.02, "b": q_prof}, gravity=9.81, bounds=bounds),
        CorrelatedKShortwave([a, b], fr or {"a": 0.02, "b": q_prof}, gravity=9.81, bounds=bounds,
                             stellar_temperature=5000.0), source="layer-linear")
    out = []
    for source in ("linear", "layer-linear", "isothermal"):
        out.append((f"gray-lw-{source}", Radiation(frierson_longwave(), None, source=source),
                    col, surf, None, None))
    for closure in ("eddington", "quadrature", "hemispheric"):
        out.append((f"gray-sw-{closure}-delta",
                    Radiation(None, GrayShortwave(prof, ssa=0.8, asym=0.6, closure=closure,
                                                  delta_scale=True)), col, surf_alb, toa, mu))
        out.append((f"gray-sw-{closure}-diffuse",
                    Radiation(None, GrayShortwave(prof, ssa=0.8, asym=0.6, closure=closure,
                                                  diffuse_incidence=True)), col, surf, toa, None))
    out.append(("gray-sw-absorbing-kmu1",
                Radiation(None, GrayShortwave(prof, closure="quadrature")), col, surf, toa, mu))
    out.append(("analytic-sw-native-lw-closed",
                Radiation(GrayLongwave(OpticalDepthProfile([(1.0, 2.0)], equator=8.0)),
                          SemiInfiniteScatteringShortwave(OpticalDepthProfile([(1.0, 1.0)],
                                                                              equator=3.0),
                                                          ssa=0.9, asym=0.1)),
                col, closed, toa, None))
    out.append(("kdist-two-tables-profile-surface", kd(), col, surf, toa, mu))
    out.append(("kdist-closed", kd(), col, closed, toa, mu))
    return out


# -- GPU: the migration gate ---------------------------------------------------------------------

def _blocks(a, K, ncol, n):
    a = a.get()
    return np.concatenate([a[s * (K + 1) * ncol:(s + min(CHUNK, n - s)) * (K + 1) * ncol]
                           for s in range(0, n, CHUNK)])


@pytest.mark.parametrize("case", range(len(_cases(np))))
def test_native_is_bitwise_the_reference_on_the_gpu(case):
    cp = _cupy()
    name, rad, col, bd, toa, mu = _cases(cp)[case]
    record = []
    ref = reference_fluxes(rad, col, bd, toa_flux=toa, mu0=mu, record=record)
    new = rad.fluxes(col, bd, toa_flux=toa, mu0=mu)
    for k in OUTPUTS:
        assert np.array_equal(cp.asnumpy(getattr(ref, k)).view(np.int64),
                              cp.asnumpy(getattr(new, k)).view(np.int64)), (name, k)
    # per spectral point (the gate layout keeps each chunk's points together)
    rad._native.fluxes(col, bd, toa, mu, cp, per_point=True)
    K, ncol = col.nlay, col.ncol
    for stream, n_out, d in (("stellar", 3, rad._native.sw), ("thermal", 2, rad._native.lw)):
        rec = [r for s, r in record if s == stream]
        if not rec:
            continue
        for i in range(n_out):
            want = np.concatenate([cp.asnumpy(r[i]).ravel() for r in rec])
            got = _blocks(rad._native.per_point[stream][i], K, ncol, d["n"])
            assert np.array_equal(want.view(np.int64), got.view(np.int64)), (name, stream, i)


def test_table_bounds_are_refused_or_clamped_as_the_reference_does():
    xp = np
    try:
        xp = _cupy()
    except pytest.skip.Exception:
        pass
    a = _table("a", 1)
    col = _columns(xp)
    t = col.temperature.copy()
    t[0, :10] = 20.0
    t[-1, 10:15] = 900.0
    hot = Column(col.pressure_interfaces, t, col.gravity, col.cp)
    bd = LowerBoundary("surface", temperature=xp.asarray(np.full(col.ncol, 280.0)))
    toa, mu = xp.asarray(np.full(col.ncol, 1000.0)), xp.asarray(np.full(col.ncol, 0.5))

    def build(bounds):
        return Radiation(CorrelatedKLongwave([a], {"a": 0.02}, gravity=9.81, bounds=bounds),
                         CorrelatedKShortwave([a], {"a": 0.02}, gravity=9.81, bounds=bounds))

    msgs = []
    for fn in (lambda r: reference_fluxes(r, hot, bd, toa_flux=toa, mu0=mu),
               lambda r: r.fluxes(hot, bd, toa_flux=toa, mu0=mu)):
        with pytest.raises(ValueError, match="outside the k-table") as e:
            fn(build("error"))
        msgs.append(str(e.value))
    assert msgs[0] == msgs[1]
    ref, nat = build("clamp"), build("clamp")
    reference_fluxes(ref, hot, bd, toa_flux=toa, mu0=mu)
    nat.fluxes(hot, bd, toa_flux=toa, mu0=mu)
    assert nat.longwave.clamped_layers == ref.longwave.clamped_layers > 0
    assert nat.shortwave.clamped_layers == ref.shortwave.clamped_layers > 0


# -- refusal at construction --------------------------------------------------------------------

def test_a_provider_without_a_native_form_is_refused_when_built():
    class Custom:
        n_points = 1

        def optical_properties(self, column, points):
            raise AssertionError("never called")

    with pytest.raises(NotImplementedError, match="no native form"):
        Radiation(Custom(), None)
    with pytest.raises(NotImplementedError, match="no native form"):
        Radiation(None, Custom())


def test_a_subclass_overriding_what_the_native_code_evaluates_is_refused():
    a = _table("a", 1)

    class Scattering(CorrelatedKLongwave):
        def optical_properties(self, column, points):
            tau, _, _ = super().optical_properties(column, points)
            return tau, 0.1 + 0.0 * tau, 0.0 * tau

    with pytest.raises(NotImplementedError, match="overrides optical_properties"):
        Radiation(Scattering([a], {"a": 0.02}, gravity=9.81), None)

    class OtherPlanck(GrayLongwave):
        def planck(self, temperature, points):
            return 2.0 * super().planck(temperature, points)

    with pytest.raises(NotImplementedError, match="overrides planck"):
        Radiation(OtherPlanck(OpticalDepthProfile([(1.0, 1.0)], equator=1.0)), None)

    # a gray provider's optics are its own (Python) definition: overriding them is fine
    class Thicker(GrayLongwave):
        def optical_properties(self, column, points):
            tau, ssa, asym = super().optical_properties(column, points)
            return 2.0 * tau, ssa, asym

    Radiation(Thicker(OpticalDepthProfile([(1.0, 1.0)], equator=1.0)), None)


def test_a_direct_beam_without_mu0_is_refused():
    col = _columns(np)
    bd = LowerBoundary("surface", temperature=np.full(col.ncol, 280.0))
    rad = Radiation(None, GrayShortwave(OpticalDepthProfile([(1.0, 1.0)], equator=1.0)))
    with pytest.raises(ValueError, match="mu0"):
        rad.fluxes(col, bd, toa_flux=np.full(col.ncol, 1000.0), mu0=None)


# -- the CPU library ----------------------------------------------------------------------------

def test_the_cpu_library_is_verified_and_refuses_columns_beyond_its_capacity():
    lib = native.host_library()
    assert lib.digest == LIBRARY.digest()
    assert "-ffp-contract=off" in lib.flags
    K = lib.layer_capacity + 1
    p = np.linspace(10.0, 1.0e5, K + 1)[:, None]
    col = Column(p, np.full((K, 1), 250.0), 9.81, 1004.0)
    with pytest.raises(ValueError, match="never truncated"):
        Radiation(frierson_longwave(), None).fluxes(
            col, LowerBoundary("surface", temperature=np.array([280.0])))


def test_cpu_and_gpu_run_the_same_sources_and_record_them():
    d = Radiation(frierson_longwave(), None).describe("numpy")
    assert d["source_digest_host"] == LIBRARY.digest()
    assert d["source_digest_device"] == LIBRARY.digest(device=True)
    assert d["host_build"]
    rel = lambda p: p.relative_to(build.TROPOI).as_posix()           # noqa: E731
    shared = ({rel(p) for p in LIBRARY.sources(LIBRARY.host)}
              & {rel(p) for p in LIBRARY.sources(LIBRARY.device)})
    assert {"physics/native/pt/physics/radiation/twostream.h",
            "physics/native/pt/physics/radiation/kdist.h",
            "physics/native/drivers/radiation_column.h",
            "numerics/native/pt/numerics/summation.h"} <= shared
