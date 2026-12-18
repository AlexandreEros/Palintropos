# Radiative–dynamical experiments

`tropoi run EXPERIMENT` runs the radiative definitions
(`tropoi list experiments --model radiative`: `jupiter-schneider-liu`,
`earth-gray-dry` and the Mars and THAI development experiments), resuming
from the checkpoints in `runs/<id>/` when rerun; `tropoi inspect` shows the
resolved configuration and its hash. The dry PE core runs with column
physics as a lagged stepper term. `python -m tropoi.run.radiative column`
(the single-column equilibrium) and `run --adiabatic` have no `tropoi`
command yet. `config.py` holds the hashed configuration and the factories
the definitions are checked against; `model.py` builds grid, physics, stepper and initial
state; `experiment.py` runs with checkpoints, exact resume and a daily
energy record (`series.json`: `energy_rate`, `column_energy_tendency`,
`energy_residual`).

The lower boundary is a slab (`[surface]` with a heat capacity) or, with
`kind = "conductive"`, a ground resolved in depth: `[[surface.strata]]` and
`surface.mesh` as for the airless model, stepped by the same backward-Euler
substrate (`tropoi.temporal.substrate`). The radiation scheme owns the
surface's albedo, emissivity and emission; the ground receives the net
radiative flux plus the sensible flux linearized about its old skin
temperature, and the air then receives the flux the ground actually took
(`tropoi.temporal.column_coupling`). With a conductive ground the series
adds `substrate_energy`, `substrate_geothermal` (the mean flux entering
its base), `substrate_energy_residual` (its enthalpy change minus the flux
it took from the air and the geothermal flux), `system_energy_residual`
(atmosphere plus ground minus what crossed the top and the geothermal
flux), the Newton statistics and the ground's
temperature extremes, and `states/substrate-d<day>.npy` holds its cell
temperatures. `dev-thai-ben2-ck-layer-linear-sand` is THAI Ben 2 over the
THAI sand (`tests/test_conductive_surface.py` checks it against the exact
solution of the heat equation). It is a five-day development experiment, not
shown to be suitable for longer integrations at its defaults. In the 30-day
step study its 1200 s step failed at day 6.81, with the issue-#47 signature,
while 900 s and 600 s completed 30 days. #47 remains open.

Both presets use gray radiation and state in their docstrings what is and is
not matched to the paper they follow. Neither has been run to equilibrium;
see the [status page](../../../../docs/radiation/README.md).
