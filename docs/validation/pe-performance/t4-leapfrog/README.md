# The native leapfrog step (T4, 30 December 2026)

The semi-implicit leapfrog step of the Held–Suarez and radiative runs in native
code, in FP64. The form it evaluates is derived in
[SEMI_IMPLICIT.md §10](../../../../src/tropoi/temporal/SEMI_IMPLICIT.md#10-the-native-step).

**Outcome.** A step of THAI Ben 2 (T21L40, all physics on) takes 59.0 ms instead
of 65.4 (median; 10% less). A step of Held–Suarez T42L20 takes 2.1 ms instead of
7.1 (least block times; 3.4×). Results agree with the previous step to rounding, not bit for bit.
Ben 2 gains less because its step is mostly radiation and boundary layer, which
this change does not touch.

## Step time

`tools/colab/leapfrog_ab.py` alternates both forms in one process: 16 rounds of
30 steps each, synchronized at the ends of the blocks. ms per step:

| Case | Previous form: median (quartiles; least) | Native: median (quartiles; least) | Saved: median |
| --- | --- | --- | --- |
| THAI Ben 2 (run C), T21L40 | 65.4 (64.7–70.5; 63.9) | 59.0 (58.5–60.1; 58.2) | 5.7 |
| Held–Suarez T42L20 | 8.12 (7.28–9.97; 7.10) | 2.20 (2.11–2.25; 2.09) | 5.9 |

In rounds 3–10 of Held–Suarez the previous form took 8.6–10.5 ms, and 7.1–7.7 in the
others, while the native step stayed at 2.1–2.3. The cause was not determined, so the
median overstates the gain there. Some blocks of Ben 2 were slow in either form. All
blocks are in the files. Comparing the least times gives
63.9 → 58.2 ms (9% less) for Ben 2 and 7.1 → 2.1 ms (3.4×) for Held–Suarez.

Whole runs through the public command line, days 915–920 of Ben 2 (600 steps with
sampling and checkpoints, time per step as the run reports it): `main` 89.0 ms,
then 71.4; the branch 70.7 ms, then 65.2, in the order main, branch, main, branch.
The first run of each compiled its kernels, so the second pair is the comparison.

The command-line runs are the end-to-end evidence. `leapfrog_ab.py` is a diagnostic
that drives the same run classes from Python.

## Numerical agreement

**Ben 2 through the command line.** `main` (`0f90889`) and the branch (`eb8e139`)
forked run C from its checkpoint of day 915 (step 109800; SHA-256 `01d0db00…`) and
ran to day 920 with correlated-k radiation, boundary layer, frictional heating,
sponge and conductive ground. Largest differences between their checkpoints at step
110400 (`raw/forks-branch-main.json`, all arrays):

| Quantity | Largest difference | Largest value |
| --- | --- | --- |
| T coefficients | 1.2e-12 K | 9.4e2 K |
| ln p_s coefficients | 8.9e-16 | 4.1e1 |
| vorticity coefficients | 1.9e-18 s⁻¹ | 4.9e-5 s⁻¹ |
| divergence coefficients | 1.4e-18 s⁻¹ | 2.6e-5 s⁻¹ |
| surface temperature | 1.8e-11 K | 3.4e2 K |
| ground temperature anomaly | 2.0e-11 K | 1.2e2 K |
| longwave flux, upward | 4.9e-11 W m⁻² | 7.3e2 W m⁻² |

The runs' own daily diagnostics (40 series; the last six samples are in
`raw/series-days-915-920.json`) have the same fields. Three
substrate residuals are rounding noise in both runs (at most 1e-10 in magnitude); every
other series agrees to 1e-10 relative or better, energy budgets included.

Each fork repeated in a second process is bitwise its first run. The parent
checkpoint was only read; each fork records it in its `fork.json`.

**Growth with time.** From the same start, RMS distance of T (mass-weighted over the
levels) from the previous form, next to the distance caused by changing each starting
coefficient by at most one unit of rounding, once:

| Steps | Ben 2, native | Ben 2, rounding | Held–Suarez, native | Held–Suarez, rounding |
| --- | --- | --- | --- | --- |
| 1 | 1.6e-15 K | 4.4e-14 K | 3.4e-15 K | 2.8e-14 K |
| 10 | 2.4e-14 K | 4.5e-14 K | 2.3e-14 K | 3.0e-14 K |
| 60 | 1.1e-13 K | 5.3e-14 K | 7.8e-14 K | 2.9e-14 K |
| 120 | 1.7e-13 K | 6.5e-14 K | 1.4e-13 K | 3.0e-14 K |
| 300 | 3.1e-13 K | 8.3e-14 K | 4.2e-13 K | 3.2e-14 K |
| 600 | 5.5e-13 K | 1.0e-13 K | 9.9e-13 K | 3.3e-14 K |
| 1200 | – | – | 2.4e-12 K | 5.6e-14 K |
| 3600 | – | – | 3.5e-10 K | 3.3e-12 K |

The native step rounds differently at every step, and the comparison run only at the
start, so its distance is larger. The Held–Suarez state is chaotic, and both
distances grow with it. No threshold is set here; the tests bound a single step
(`tests/test_leapfrog_native.py`).

**Mass and energy** over those steps (600 for Ben 2, 3600 for Held–Suarez): the
relative changes of mean surface pressure and total energy are the same in both
forms to 4e-15 (`relative_change` in the files).

**Not evaluated:** the climate of a long run. Agreement here is over 5 days of Ben 2
and 30 days of Held–Suarez.

## Tests

On the T4 at `eb8e139`: 191 passed and 2 skipped (`tests-*.log`). `b9d0910` adds the
rule that only models on the "fine" product grid use the native step (later narrowed
to the Gauss grid, which these runs use). There the 12
tests of the native step pass, and a third Ben 2 fork is bitwise the branch's first
(`raw/forks-head-branch.json`).

## Reproducing it

[`vm_run.py`](vm_run.py) is the whole session: inputs, commands and order. Every fork
log starts with the complete command; [`compare_forks.py`](compare_forks.py) compares
the checkpoints. The checkpoints themselves are not stored here.
