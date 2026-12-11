# Held–Suarez acceptance evaluation

This package runs nothing. The Held–Suarez (1994) experiment is an ordinary
composition of the dry primitive equations: Newtonian relaxation, σ-ramp
Rayleigh drag and ∇⁸ hyperdiffusion on the semi-implicit PE driver
([`run/radiative`](../radiative/)). It is composed and run through the public
command line, `tropoi run --equations primitive-dry ...`. Run 002's
composition, labelled as reconstructed, is in
[docs/validation/held-suarez-public](../../../../docs/validation/held-suarez-public/).

`report.py` applies the frozen tier A/B/C criteria on CPU to a run
directory:

```
python -m tropoi.run.held_suarez report --run-dir DIR --out DIR --reference series.npz
python -m tropoi.run.held_suarez verify --run-dir DIR
```

It reads both a run of the general driver (through `composed_config`, which
maps that schema onto the fields the criteria use) and a historical
directory written by the retired Held–Suarez driver (run 001, run 002). The
criteria and thresholds are the same for both schemas.

The [experiment record](../../../../docs/held_suarez/README.md) holds the
protocol, the reference configuration, the criteria and the completed
results. [Semi-implicit algebra](../../temporal/SEMI_IMPLICIT.md) and
[retained truncation](../../temporal/tendencies/RETAINED_TRUNCATION.md)
document the scheme. [Climate figures](../../representation/visual/HELD_SUAREZ_CLIMATE.md)
read saved states without rerunning the experiment.

This dry relaxation benchmark does not establish moist, radiative or
general planetary-climate capability.
