# Held–Suarez evidence tools

- [dino_reference.py](dino_reference.py) and [dino_b2.py](dino_b2.py) prepare
  the external Dinosaur reference and B2 data.
- [compare_runs.py](compare_runs.py) compares archived runs.
- [tier_a_evidence.py](tier_a_evidence.py) computes Tier A evidence.

`mass_budget.py` (the mass diagnosis) and `climate_fixture.py` (the compact
test fixture) rebuilt the retired Held–Suarez driver; they are run from
commit `07f94c2`, the last that has both.

See the [Held–Suarez protocol and acceptance record](../../docs/held_suarez/README.md)
for experiment settings and criteria. Each script documents its inputs and
outputs in its module docstring.
