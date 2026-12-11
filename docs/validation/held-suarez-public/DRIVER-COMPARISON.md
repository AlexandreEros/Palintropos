# The general semi-implicit PE driver against the Held–Suarez driver

**A diagnostic, not an acceptance gate.** It checks that the processes
added to the general driver (`run/radiative`) state everything the
Held–Suarez driver (`run/held_suarez`) did. It was recorded at the commit
where both drivers still exist, before the Held–Suarez orchestration was
removed.

**Configuration.** T21L10 (`l_max` 22, retained 21, 32 × 64), 720 s,
centred damping, two days (240 steps), on the MX110 GPU. Neither configuration
named a transform evaluator and `TROPOI_SH_BACKEND` was unset, so both
drivers used the default, `separable`. The physics,
perturbation and hyperdiffusion rule are run 002's. The general driver was
given the same composition as independent processes:

- Newtonian relaxation `hs94`, with its own σ_b;
- σ-ramp Rayleigh drag, with its own σ_b;
- ∇⁸ hyperdiffusion with an explicit reference degree;
- an isothermal initial state with a per-level vorticity perturbation;
- block statistics;
- column physics `none`.

| Quantity | Result |
| --- | --- |
| Final state, all 31 rows | bitwise equal (max \|Δ\| = 0) |
| RK4 start-up substeps | 1 and 1 |
| `statistics.npz`, every field | equal |

**Radiative runs are unchanged by the edits.** A one-day gray-Earth run
(`earth_gray_dry`) gives the same configuration hash (`e6387fee…`) and a
bitwise-equal final state before (`ca19ae5`) and after.

Raw output: [evidence/driver-comparison-T21L10.json](evidence/driver-comparison-T21L10.json).
Script: [evidence/compare_drivers.py](evidence/compare_drivers.py).
It imports the Held–Suarez driver, so it runs only at this commit or
earlier.
