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

Both presets use gray radiation and state in their docstrings what is and is
not matched to the paper they follow. Neither has been run to equilibrium;
see the [status page](../../../../docs/radiation/README.md).
