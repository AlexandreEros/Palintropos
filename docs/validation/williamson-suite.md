# The Williamson (1992) shallow-water suite

Audit of `main` at `1ecfa3a`, before any change.

| Case | Initial state | Physics it needs | Reference | On `main` |
|---|---|---|---|---|
| 1. Cosine bell | missing | wind held fixed; tilted axis | analytic | cannot run: no advection-only mode, and a bell on a dry background fails the positive-thickness check |
| 2. Zonal geostrophic flow | `williamson2` | tilted axis for alpha > 0 | analytic, steady | alpha = 0 only, wind speed fixed, Earth's flattened radius unless the scenario is `williamson5` |
| 3. Compact jet | missing | tilted axis for alpha > 0 | analytic, steady | cannot run |
| 4. Forced translating low | missing | a forcing that depends on time | analytic | cannot run: the RK4 step gives the tendency no time |
| 5. Isolated mountain | `williamson5` | cone | another model (MRI-JMA) | works, compared at T42 and T63; its constants are inside the scenario name |
| 6. Rossby-Haurwitz wave | missing (the BVE has `rh4`) | none | high-resolution model | cannot run |
| 7. Analysed 500 hPa state | missing | an external initial state; damping | high-resolution model | `--initial-state` can run it once the data are converted; the CLI does not expose damping |

Inputs no public flag could state: an exactly spherical planet of a given
radius, the angle of the rotation axis, a scenario's parameters, the damping
coefficient and the CFL number.

A property that decides how every case must be set up: products are truncated
at degree `floor(2 l_max / 3)`. A coefficient above that cut has no advective
tendency at all, so an initial state must not put anything there.
