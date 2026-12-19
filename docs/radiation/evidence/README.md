# Radiative validation evidence

The [radiation report](../README.md) gives the methods, interpretation, and
limits. The [test record](../TEST_RESULTS.md) covers automated regressions.
For the full archived inputs and outputs, see the [run catalogue](../../runs/README.md)
and the [preservation record](../../validation/run_archive_2026-11-12/README.md).

- [adiabatic_energy.json](adiabatic_energy.json), [energy_attribution.json](energy_attribution.json),
  and [regimes.json](regimes.json) hold the budget and regime measurements.
- [Earth without frictional heating](earth-gray-dry-T21L25-300d/README.md)
  and [Jupiter without frictional heating](jupiter-sl09-T21L30-200d/README.md)
  are the completed baseline integrations. The
  [partial Earth run](earth-gray-dry-T21L25-partial/README.md) records an earlier stop.
- [Heated Earth on MX110](earth-gray-dry-heated-T21L25-300d/README.md),
  [heated Earth on Colab](earth-gray-dry-heated-T21L25-300d-colab/README.md),
  and [heated Jupiter on Colab](jupiter-sl09-heated-T21L30-200d-colab/README.md)
  preserve summaries for the frictional-heating runs.
- [time_stepping_residual.json](time_stepping_residual.json) splits the adiabatic
  time-stepping residual.
- [R1, heated preset on an L4](earth-gray-dry-heated-T21L25-300d-d376c67-l4/README.md)
  and [R2, unheated on the same L4](earth-gray-dry-T21L25-300d-d376c67-l4/README.md)
  are the controlled pair of 2026-11-13, judged by criteria fixed before they ran.

The `dev-mars-gray-flat*` experiments are discontinued: their presets,
definitions and sigma grid are no longer in the package, and a run is repeated
from its recorded commit. Their records, listed next, are kept as they were written. Their
`config.json` and `means.npz`, and `state_diagnostics.json` where present,
contain sigma levels copied from Isca (GPL-3.0), which the project's license
does not cover ([THIRD_PARTY_NOTICES.md](../../../THIRD_PARTY_NOTICES.md)).

- [Flat-Mars pilot H](dev-mars-gray-flat-heated-T21L25-30d-b3aaef8-l4/README.md) and
  [pilot U](dev-mars-gray-flat-T21L25-30d-b3aaef8-l4/README.md): the 30-day gray
  development experiment toward Isca M-I, judged by M1-M6 (not an M-I reproduction).
- [Sponge rerun Hs](dev-mars-gray-flat-sponge-heated-T21L25-30d-e38890e-l4/README.md) and
  [Us](dev-mars-gray-flat-sponge-T21L25-30d-e38890e-l4/README.md): the same pilot with
  M-I's top sponge, judged by M1-M6 against predictions fixed before the code.
- [Implicit-exchange run Hi](dev-mars-gray-flat-sponge-implicit-heated-T21L25-60d-63d05a2-t4/README.md)
  and [Ui](dev-mars-gray-flat-sponge-implicit-T21L25-60d-63d05a2-t4/README.md): the sponge
  rerun with a backward-Euler surface exchange, 60 days on a T4. N1 and M2-M4 met; M1, M5
  and M6 not met (M1 and M6 against the prediction).
- [Boundary-layer run Hb](dev-mars-gray-flat-bl-heated-T21L25-60d-06f5356-l4/README.md) and
  [Ub](dev-mars-gray-flat-bl-T21L25-60d-06f5356-l4/README.md): the §2e boundary layer in
  place of both substitutes, FHZ06-simplified, 60 days on an L4. N1 and M2-M4 met; M1, M5,
  M6 and M7 not met.
- [Monin-Obukhov run Hm](dev-mars-gray-flat-bl-most-heated-T21L25-60d-8e98d7b-t4/README.md) and
  [Um](dev-mars-gray-flat-bl-most-T21L25-60d-8e98d7b-t4/README.md): Hb/Ub with the surface
  exchange and diffusivity switched to the full Monin-Obukhov forms, 60 days on a T4. A
  measurement, not a judged experiment: no criterion was registered before it. The scheme
  leaves the climate, the energy budget and the mass drift where FHZ06 left them
  ([MONIN_OBUKHOV.md](../MONIN_OBUKHOV.md) §10).
- [THAI dry development columns](thai-dev-columns/) and the coupled runs
  [dev-thai-ben2](dev-thai-ben2-lwck-heated-T21L40-9f8c776/summary.json) and
  [dev-thai-ben1](dev-thai-ben1-lwck-heated-T21L40-9f8c776/summary.json): real-gas longwave
  k-tables for the two dry THAI compositions, 5 days from the isothermal start on the MX110.
  Development runs, not THAI reproductions; the Ben 2 summary holds the stop-and-resume
  comparison with an uninterrupted control ([OPACITY.md](../OPACITY.md)).
- The same two with real-gas stellar absorption:
  [dev-thai-ben2-ck](dev-thai-ben2-ck-heated-T21L40-809ffdd/summary.json) and
  [dev-thai-ben1-ck](dev-thai-ben1-ck-heated-T21L40-809ffdd/summary.json). They complete and
  close their budgets, but the unsponged top layers reach 293 and 51 m/s
  (`state_diagnostics.json`); not usable aloft.
- Issue #47, vertical structure (`vertical_coherence.json` in each of the four runs above):
  the Ben 2 stellar run with `thermal_source="layer-linear"`
  ([9b2060c layer-linear replay](dev-thai-ben2-ck-heated-T21L40-9b2060c-layer-linear/summary.json);
  run as `dev-thai-ben2-ck` with the source overridden, `3f2de9d8…`, and the same
  configuration as the later preset `dev-thai-ben2-ck-layer-linear` apart from its id)
  and its control at the same commit with the historical source
  ([9b2060c linear control](dev-thai-ben2-ck-heated-T21L40-9b2060c-linear/summary.json),
  `fdbcf1cf…`, bit-identical to the `809ffdd` run). In this 5-day matched replay the new source reduces the alternating
  temperature component about tenfold; the loss of upper-level wind coherence remains and comes with stellar absorption
  ([OPACITY.md](../OPACITY.md) §6).
