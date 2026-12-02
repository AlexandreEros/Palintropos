"""pytest plugin: route ``Radiation.fluxes`` through the native implementation.

    PYTHONPATH=src:tools/radiation_native python -m pytest -p native_pytest_plugin \
        tests/test_radiation_kdist.py tests/test_radiation_twostream.py [--native-backend cuda|host]

The repository's radiation tests compare ``Radiation.fluxes`` with
expectations computed independently of it (line-by-line spectra, numerical
solutions of the two-stream equations, closed forms, refinement studies).
With this plugin every ``Radiation.fluxes`` call that the native prototype
supports is evaluated natively instead, so those tests verify the native
implementation against the same independent references. NumPy inputs are
moved to the device and back for the CUDA backend. Calls the prototype does
not support (analytic stellar providers, chunk sizes the fused tree cannot
hold) fall back to the Python implementation and are counted, so the report
says exactly which tests exercised native code. Tests that call the
``twostream`` layer functions directly are unaffected and still test only
the Python implementation.
"""
from __future__ import annotations

import collections

import pytest

STATS = collections.Counter()
PER_TEST = collections.defaultdict(collections.Counter)
_CURRENT = {"node": None}


def pytest_addoption(parser):
    parser.addoption("--native-backend", default="cuda", choices=("cuda", "host"))


def _to(xp, v):
    if v is None or isinstance(v, (int, float)):
        return v
    return xp.asarray(v)


def pytest_configure(config):
    import numpy as np
    from tropoi.physics.radiation import scheme

    original = scheme.Radiation.fluxes
    backend = config.getoption("--native-backend")

    def fluxes(self, column, boundary, *, toa_flux=None, mu0=None):
        node = _CURRENT["node"]
        try:
            if backend == "host":
                import native_host
                out = native_host.HostRadiation(self).fluxes(column, boundary, toa_flux=toa_flux,
                                                             mu0=mu0)
            else:
                import cupy as cp
                from native_radiation import NativeRadiation
                on_host = isinstance(column.temperature, np.ndarray)
                if on_host:
                    column = scheme.Column(cp.asarray(column.pressure_interfaces),
                                           cp.asarray(column.temperature), _to(cp, column.gravity),
                                           _to(cp, column.cp), latitude=_to(cp, column.latitude))
                    boundary = scheme.LowerBoundary(boundary.kind, _to(cp, boundary.temperature),
                                                    boundary.emissivity,
                                                    _to(cp, boundary.albedo))
                    toa_flux, mu0 = _to(cp, toa_flux), _to(cp, mu0)
                out = NativeRadiation(self, mode="fused").fluxes(column, boundary,
                                                                 toa_flux=toa_flux, mu0=mu0)
                if on_host:
                    for k in ("lw_up", "lw_down", "sw_up", "sw_down", "heating",
                              "sw_down_direct"):
                        v = getattr(out, k)
                        if v is not None:
                            setattr(out, k, cp.asnumpy(v))
            STATS["native"] += 1
            PER_TEST[node]["native"] += 1
            return out
        except NotImplementedError as exc:
            STATS["fallback"] += 1
            PER_TEST[node]["fallback: " + str(exc)[:60]] += 1
            return original(self, column, boundary, toa_flux=toa_flux, mu0=mu0)

    scheme.Radiation.fluxes = fluxes


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    _CURRENT["node"] = item.nodeid
    yield
    _CURRENT["node"] = None


def pytest_terminal_summary(terminalreporter):
    tr = terminalreporter
    tr.write_sep("=", "native radiation plugin")
    tr.write_line(f"Radiation.fluxes calls: native {STATS['native']}, "
                  f"fallback {STATS['fallback']}")
    for node, c in sorted(PER_TEST.items()):
        tr.write_line(f"  {node}: {dict(c)}")
