# Column radiation

This package computes plane-parallel thermal and stellar fluxes and their
heating rates. The level axis comes first, interface 0 is at the top, and
net downward flux is downward minus upward flux.

| Module | Responsibility |
| --- | --- |
| [scheme.py](scheme.py) | `Column`, `LowerBoundary`, and `Radiation` define the column inputs and return interface fluxes and heating from flux divergence. |
| [native.py](native.py) | Runs the transfer with the native implementation (C++ in [physics/native](../native), on CUDA and on the CPU library): maps the providers to it, refuses providers it has no form of, and sums the spectral points in the canonical order (blocks of 16, pairwise). |
| [twostream.py](twostream.py) | Two-stream layer reflection, transmission, sources, and adding for thermal emission and stellar scattering, in Python: the migration reference with [_reference.py](_reference.py) (the former `Radiation` transfer) until both are removed in stage R3. |
| [gray.py](gray.py) | Prescribed optical-depth profiles and gray optics for the idealized presets. |
| [kdist.py](kdist.py) | Correlated-k tables, quadrature, and longwave and shortwave optics providers. The repository tests the method with a synthetic spectrum and ships no real gas opacity tables. |
| [tables.py](tables.py) | Finds the k-tables a radiative configuration names, checks their content hashes, and holds a premixed table to the gas it was mixed for. Real-gas tables are imported by `tools/radiation/opacity` ([OPACITY.md](../../../../docs/radiation/OPACITY.md)). |

The [single-column model](../column_model.py) and the
[primitive-equation coupling](../../temporal/column_coupling.py) share these
routines. See the [radiation status and evidence](../../../../docs/radiation/README.md)
and the [test record](../../../../docs/radiation/TEST_RESULTS.md) for the
conditions under which each path was exercised.
