"""pytest plugin: evaluate ``Radiation.fluxes`` of NumPy columns on the GPU.

    PYTHONPATH=src:tools/radiation/native python -m pytest -p cuda_pytest_plugin \
        tests/test_radiation_kdist.py tests/test_radiation_twostream.py ...

The repository's radiation tests compare ``Radiation.fluxes`` with
expectations computed independently of it (line-by-line spectra, numerical
solutions of the two-stream equations, closed forms, refinement studies),
mostly on NumPy arrays, so on the CPU they exercise the native host build.
With this plugin every such call moves its inputs to the device, runs the
native CUDA build, and returns NumPy arrays, so the same independent
references verify the CUDA build. The report counts the calls per test.
"""
from __future__ import annotations

import collections

import pytest

STATS = collections.Counter()
PER_TEST = collections.defaultdict(collections.Counter)
_CURRENT = {"node": None}


def _to(xp, v):
    if v is None or isinstance(v, (int, float)):
        return v
    return xp.asarray(v)


def pytest_configure(config):
    import numpy as np
    from tropoi.physics.radiation import scheme

    original = scheme.Radiation.fluxes

    def fluxes(self, column, boundary, *, toa_flux=None, mu0=None):
        import cupy as cp
        node = _CURRENT["node"]
        if not isinstance(column.temperature, np.ndarray):
            STATS["already on the device"] += 1
            PER_TEST[node]["already on the device"] += 1
            return original(self, column, boundary, toa_flux=toa_flux, mu0=mu0)
        col = scheme.Column(cp.asarray(column.pressure_interfaces), cp.asarray(column.temperature),
                            _to(cp, column.gravity), _to(cp, column.cp),
                            latitude=_to(cp, column.latitude))
        bd = scheme.LowerBoundary(boundary.kind, _to(cp, boundary.temperature),
                                  boundary.emissivity, _to(cp, boundary.albedo))
        out = original(self, col, bd, toa_flux=_to(cp, toa_flux), mu0=_to(cp, mu0))
        for k in ("lw_up", "lw_down", "sw_up", "sw_down", "heating", "sw_down_direct"):
            v = getattr(out, k)
            if v is not None and not isinstance(v, np.ndarray):
                setattr(out, k, cp.asnumpy(v))
        STATS["cuda"] += 1
        PER_TEST[node]["cuda"] += 1
        return out

    scheme.Radiation.fluxes = fluxes


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    _CURRENT["node"] = item.nodeid
    yield
    _CURRENT["node"] = None


def pytest_terminal_summary(terminalreporter):
    tr = terminalreporter
    tr.write_sep("=", "radiation on CUDA")
    tr.write_line(f"Radiation.fluxes calls: {dict(STATS)}")
    for node, c in sorted(PER_TEST.items()):
        tr.write_line(f"  {node}: {dict(c)}")
