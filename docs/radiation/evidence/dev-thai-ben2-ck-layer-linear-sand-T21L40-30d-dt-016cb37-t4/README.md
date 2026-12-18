# THAI Ben 2 over the THAI sand: matched 30-day runs at 600, 900 and 1200 s (T4, commit 016cb37)

**Question.** Which time step suits a longer Ben 2 integration over the
THAI sand? In particular, does 900 s avoid the instability seen at 1200 s
(issue #47), and does it stay consistent with 600 s? Nothing here tunes
the physics or changes the coupling. Every number below comes from
`scripts/analyse.py` run on this directory.

**What ran.** `dev-thai-ben2-ck-layer-linear-sand` at commit `016cb37`
(branch `claude/thai-ben2-sand-substrate`; `src/` identical to `3f37a2e`
of the five-day run).
- 30 days at each of three steps, one after another on one Colab T4:
  - driver 580.82.07, CuPy 14.0.1, CUDA runtime 13.0, Python 3.13.18,
    NumPy 2.4.6;
  - k-tables rebuilt on the runtime from the pinned SOCRATES files, same
    hashes as the five-day run.
- The resolved configurations differ only in the step and the radiation
  interval, which keeps radiation hourly:

| Run | Step | `radiation_interval_steps` | `config_sha256` |
| --- | --- | --- | --- |
| `dt600` | 600 s | 6 | `602e47df…` |
| `dt900` | 900 s | 4 | `e678c17e…` |
| `dt1200` | 1200 s | 3 | `780162d7…` |

Everything else is identical, compared key by key:
- the initial state (isothermal 300 K, seed 20261110);
- no sponge;
- T21L40;
- the hyperdiffusion e-folding time (0.1 d);
- the RAW filter (α 0.53, ν 0.1 per step);
- the sand.

The GPU suite passed at the same commit on the same runtime: 68 passed,
2 skipped (the Ben 1 k-tables are absent; `job/gpu-tests-poll.json`).

## Commands

Each run directory holds both commands. Each resolves to that run's
`config_sha256` (checked at `016cb37`).
- `command.txt`, convenient. For example, 900 s:

      tropoi run dev-thai-ben2-ck-layer-linear-sand \
        --set 'integration.step="900 s"' \
        --set physics.radiation_interval_steps=4 \
        --set 'time.duration="30 d"'

- `command-verbose.txt`, verbose: every value of the resolved document.

### Explicit equivalents

This follows the owner's temporary accommodation for historical capsules (18 Dec 2026). It is not an amendment to [REPRODUCIBILITY.md](../../../REPRODUCIBILITY.md) and does not endorse the current configuration architecture.

`command.txt` and `command-verbose.txt` are the recorded commands, and both name the definition and the `thai_ben2` mixture. They are kept unchanged. Each run directory now also has an `invocation/` folder holding an explicit equivalent:
- `radiative.toml` is two lines, the schema and `model = "radiative"`, because `tropoi run` cannot select a model without a document (#111).
- The mixture is replaced by its gas constant and c_p.
- The id and every value left to a code default are stated, so no resolved value comes from a code default.

| Step | Explicit command | Overrides | `config_sha256` (recorded) | Run directory | Configuration, hash and fingerprint |
|---|---|---:|---|---|---|
| 600 s | [`dt600/invocation/command-explicit.txt`](dt600/invocation/command-explicit.txt) | 72 | `602e47df…` | `dev-thai-ben2-ck-layer-linear-sand-965ac589` | identical |
| 900 s | [`dt900/invocation/command-explicit.txt`](dt900/invocation/command-explicit.txt) | 72 | `e678c17e…` | `dev-thai-ben2-ck-layer-linear-sand-00822e03` | identical |
| 1200 s | [`dt1200/invocation/command-explicit.txt`](dt1200/invocation/command-explicit.txt) | 72 | `780162d7…` | `dev-thai-ben2-ck-layer-linear-sand-e7a95d8d` | identical |

The equivalences were checked at `016cb37`, on CPU, with no integration, by [`tools/evidence/explicit_invocation.py`](../../../../tools/evidence/explicit_invocation.py). The 1200 s command also gives its recorded `config_sha256` through the real command-line parser (`--show-config`). The full results are in each `invocation/equivalence.json`.

## Outcome

| Run | Result | Wall time |
| --- | --- | --- |
| 600 s | 30 days completed (4320 steps) | 431.5 s |
| 900 s | 30 days completed (2880 steps) | 321.3 s |
| 1200 s | **Failed at step 490 (day 6.81).** An atmospheric temperature of 40.09 K fell outside the k-table's 100–400 K, and the radiation refused it (`bounds = "error"`). | 70 s |

The 1200 s failure has the same signature as the slab runs of issue #47
(layer-linear: step 511, day 7.08).
- A replay from its day-6 checkpoint (`scripts/fail_replay.py`,
  `compare/replay-dt1200.json`) reproduced the identical error at the same
  step.
- In the replay, comp_mode stays near 0.30 until day 6.5. It then grows
  about 4.7% per step, max|u| goes from 297 to 570 m/s, and the
  grid-point minimum temperature reaches −125 K on the last step before
  the radiation refused it.

| Step | Day | comp_mode | max\|u\| (m/s) | t_min (K) |
| --- | --- | ---: | ---: | ---: |
| 433 | 6.014 | 0.307 | 271.0 | 140.1 |
| 465 | 6.458 | 0.306 | 297.2 | 129.6 |
| 473 | 6.569 | 0.367 | 322.9 | 135.2 |
| 481 | 6.681 | 0.493 | 373.8 | 137.2 |
| 485 | 6.736 | 0.638 | 449.0 | 114.7 |
| 488 | 6.778 | 0.787 | 568.5 | 42.9 |
| 489 | 6.792 | 0.792 | 570.0 | −125.0 |

Health stops were set before the runs: the job would stop a run whose daily
max|u| exceeded 500 m/s or whose comp_mode exceeded 0.5. Neither fired. The
1200 s run's last daily sample (day 6) was 281 m/s and 0.31, and it
failed before day 7.

The k-table `ValueError` is not one of the exceptions the runner records
as `aborted`. The run therefore ended with a traceback (`dt1200/run-dt1200.log`)
and no `aborted` event. That is existing behaviour, unchanged here.

## Stability: comp_mode, winds, temperatures

`comp_mode` is ‖X^n − X^{n−1}_f‖ / ‖X^n‖ over the vorticity and
divergence coefficients. For a smooth solution it is about dt × (the
flow's rate of change), so **it must be scaled by 1200 s / dt to compare
runs** (bracketed below). The scaled values agree within 6% on days 1–3,
which confirms the scaling.

| Day | 600 s | 900 s | 1200 s |
| --- | --- | --- | --- |
| 1 | 0.0312 (0.062) | 0.0482 (0.064) | 0.0643 (0.064) |
| 3 | 0.0354 (0.071) | 0.0540 (0.072) | 0.0735 (0.074) |
| 5 | 0.0545 (0.109) | 0.0834 (0.111) | 0.1351 (**0.135**) |
| 6 | 0.0534 (0.107) | 0.0982 (0.131) | 0.3105 (**0.311**) |
| 10 | 0.0474 (0.095) | 0.0735 (0.098) | — |
| 20 | 0.0484 (0.097) | 0.0634 (0.085) | — |
| 30 | 0.0513 (0.103) | 0.0706 (0.094) | — |

**Over days 7–30, scaled:**
- 600 s: mean 0.0934, range 0.074–0.122, trend −0.0003 per day;
- 900 s: mean 0.0934, range 0.071–0.119, trend −0.0003 per day.

No growth over 30 days at 900 s or 600 s.

**Winds and temperatures, days 7–30:**
- max|u|: 189–280 m/s at 600 s, 204–242 m/s at 900 s;
- minimum atmospheric temperature: 123.7 K at 600 s, 129.5 K at 900 s (table floor 100 K);
- maximum atmospheric temperature: 343.5 and 343.6 K.

**Small-scale kinetic energy.** In the runner's mass-weighted spectrum, the
energy in l ≥ 17 is the same at 900 s and 600 s:
- the days 16–30 ratio, 900 s to 600 s, is 1.013;
- daily ratios are 0.88–1.25;
- both rise from 0.027 on day 6 to about 0.15 on day 30.

At 1200 s it was 0.0347 on day 6, 28% above the others.

## Energy

**The ground closes to round-off in every run:**
- `substrate_energy_residual` at most 1.5e-13 W m⁻² a day;
- Newton converged in one iteration every step;
- largest residual ratio 0.003.

**The atmosphere's residual is proportional to the step** (W m⁻²):
- day 1: +0.203 at 600 s, +0.303 at 900 s, +0.411 at 1200 s;
- days 16–30 mean: −0.0157 at 600 s, −0.0232 at 900 s, a ratio of 1.48.

With the ground included, the system residual equals the atmosphere's in
every run.

**Global budgets, days 16–30 means** (W m⁻² unless stated):

| Quantity | 600 s | 900 s | 900 − 600 | Daily std (600 s) |
| --- | ---: | ---: | ---: | ---: |
| TOA net down | −87.064 | −87.094 | −0.030 | 9.27 |
| OLR | 269.939 | 269.969 | +0.030 | 9.34 |
| Absorbed stellar | 182.875 | 182.875 | +0.000 | 0.07 |
| Surface net (into the sand) | −23.241 | −23.247 | −0.007 | 0.32 |
| Sensible (to the air) | 20.486 | 20.342 | −0.144 | 1.61 |
| Mean skin temperature (K) | 282.534 | 282.541 | +0.007 | 1.99 |
| Skin maximum (K) | 349.83 | 350.23 | +0.40 | 1.02 |

The daily standard deviations are mostly the cooling trend, which both
runs share.

**The planet is far from equilibrium at day 30.** At 600 s:
- TOA net is −73.5 W m⁻²;
- the mean skin is 279.4 K and falling about 0.46 K a day.

A fit of log|TOA net| over days 10–30 gives an e-folding time of about
37 days. That is an extrapolation, not a measurement of the approach to
equilibrium.

## Circulation: 900 s against 600 s

**Daily states.** Area- and mass-weighted RMS differences between the
runs' daily states (`compare/compare.json`). They are compared with the
600 s run's own change over one day:

| Day | T (K) | Wind (m/s) | p_s (Pa) | Skin (K) | 600 s day-to-day T / wind |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 0.007 | 0.005 | 0.85 | 0.003 | — |
| 5 | 0.096 | 0.477 | 4.08 | 0.014 | 2.06 / 1.25 |
| 10 | 0.151 | 0.892 | 8.30 | 0.060 | 1.39 / 1.72 |
| 20 | 0.243 | 1.268 | 13.13 | 0.180 | 0.88 / 1.68 |
| 30 | 0.365 | 1.834 | 14.99 | 0.210 | 0.72 / 2.39 |

The two trajectories separate gradually. By day 30 the wind difference is
three quarters of one day's change of the flow, and the temperature
difference half of one. Without an ensemble, the chaotic part of this
separation cannot be told apart from a systematic dependence on the step.

**Means over days 16–30.** The time means of the zonal means can separate
the two. For u and T, they are compared using the paired daily differences
and a lag-1-corrected standard error:
- u: mass-weighted RMS difference 0.186 m/s, against a standard error of
  0.175 m/s (the field's RMS is 6.8 m/s);
- T: 0.040 K, against 0.031 K.

Most levels are within noise. Above 100 Pa (σ < 1e-3) the differences are
1.6–4 m/s against standard errors of 1.8–8 m/s. Where they exceed two
standard errors, they are small:
- u at σ 0.49: 0.29 ± 0.10 m/s;
- T at σ 0.75: 0.045 ± 0.018 K;
- T at σ 0.97: 0.028 ± 0.011 K.

A difference of this size may be a genuine dependence on the step, but it
is small next to everything else that has not equilibrated.

## Skin temperature every step: the suspected radiation-lag oscillation

The ground's emission is computed at each radiation call and held for an
hour. The worry was that a thin top cell could make the skin oscillate
against that lag. `scripts/probe.py` replayed day 29 → 30 of the 600 s and
900 s runs from their checkpoints, recording the skin and top-cell
temperatures after every step. The final atmosphere, skin and substrate
were bitwise equal to the runs' own day-30 files (`*/probe/probe.json`).

| | 600 s (6 steps per call) | 900 s (4 steps per call) |
| --- | ---: | ---: |
| Lag-1 autocorrelation of hourly skin increments (area mean) | +0.947 | +0.942 |
| Columns with negative autocorrelation | 0 | 0 |
| Power at the radiation period / median of neighbouring frequencies | 0.90 | 0.97 |
| RMS step change in each phase of the radiation cycle (K) | 0.0034–0.0038 | 0.0053–0.0057 |
| Emission error from the held value, σ(T⁴ − T_held⁴): area RMS / max / area mean (W m⁻²) | 0.053 / 0.36 / −0.038 | 0.049 / 0.37 / −0.033 |
| Skin range over the day per column, mean / max (K) | 0.48 / 1.57 | 0.47 / 1.47 |

**No oscillation is present on this day.**
- Successive hourly increments have the same sign.
- There is no peak at the radiation period.
- The step-to-step change is nearly the same in every phase of the cycle.

The held emission is off by about 0.05 W m⁻².

**This tests a slowly cooling, tidally locked surface.** It has no diurnal
cycle, and the skin changes by about 0.5 K a day. Faster forcing (a
rotating planet, or the first hours of a run) has not been probed.

## Throughput (one T4, measured; n = 1 per step)

| Step | s/step (runner, whole run) | Wall time per model day | 30 days |
| --- | ---: | ---: | ---: |
| 600 s | 0.0999 | 14.4 s | 431.5 s |
| 900 s | 0.1116 | 10.7 s | 321.3 s |
| 1200 s | 0.136 (days 1–6, first run on the runtime, includes warm-up) | about 9 s (days 2–6, from 1 s event times) | — |

**Cost per step.** Radiation is hourly in all three runs, so a model day
costs N·a + 24·b. Here N is the number of steps per day, a the cost of a
step without radiation, and b the extra cost of a radiation call. The
600 s and 900 s runs give a = 0.077 s and b = 0.140 s. These two values are
fitted exactly to two runs. They predict 8.9 s per model day at 1200 s,
against the about 9 s observed.

**Projection (estimate, not run):** wall time for the model alone, at the
1.32 CU/h that `colab usage` reported for this T4.

| Duration | 900 s | 600 s |
| --- | --- | --- |
| 100 days | 0.30 h, 0.39 CU | 0.40 h, 0.53 CU |
| 300 days | 0.89 h, 1.18 CU | 1.20 h, 1.58 CU |
| 1000 days | 3.0 h, 3.9 CU | 4.0 h, 5.3 CU |

Setup on the runtime (clone, native build, k-tables) took about 30 s.
Bringing files back costs about 1 min per 1.8 MB (`colab/drive-tests.md`).
From a cloud session, no single job has run longer than this study's
15 minutes, and no runtime has lived longer than 31 minutes.

**This study's runtime** lived 0.519 h, an estimated 0.68 CU. That covers
the GPU suite, three runs, probes, comparison, the Drive tests and 9 min of
transfer.

## What this says about the step

Measured:
- **1200 s fails** at day 6.8 with the issue-#47 signature.
- **900 s ran 30 days without growth:**
  - its scaled comp_mode, energy residual (in proportion to dt), budgets,
    extrema and small-scale energy match 600 s;
  - its 15-day-mean zonal means agree with 600 s within their sampling
    noise at most levels.

Not established:
- **Safety of 900 s over hundreds of days.** Issue #47's tangent-linear
  analysis put the critical step at about 1022–1051 s on slab backgrounds
  with top-layer jets of 240–400 m/s. It noted that stronger jets lower it
  and that it is not a universal bound. Here the largest wind at 900 s was
  204–242 m/s on days 7–30. The atmosphere is still cooling (TOA net
  −73.5 W m⁻² at day 30), so the jets may change as it equilibrates.
- **The upper-level momentum-coherence problem of issue #47.** It is not
  examined here.

## Files

- **`dt600/`, `dt900/`, `dt1200/`:**
  - the runner's records: `config.json`, `events.jsonl`,
    `invocations.jsonl`, `experiment.json`, `series.json`, `means.npz`;
  - `files-sha256.json`: every file the run directory held, including the
    daily states and checkpoints;
  - the run log and both commands;
  - `probe/probe.json`.
- **`compare/`:**
  - `compare.json`: pairwise and day-to-day RMS differences;
  - `zonal-u-T-ke.npz`: daily zonal-mean u and T and KE spectra, reduced
    from `compare.npz`;
  - `skin-probe-summary.json` and `skin-probe-dt*.npz`: the area-mean skin
    every step, 16 columns in full, and each column's range;
  - `replay-dt1200.json`.
- **`job/`:** the job's status and logs, and the GPU-suite poll.
- **`colab/`:** `runtime.json` (the runtime's record) and
  `drive-tests.md`.
- **`scripts/`:** what ran.
  - On the runtime: `chain_job.py` (the three runs with the health stop,
    then the probes and the comparison), `probe.py`, `compare.py`,
    `fail_replay.py`, `collect.py`.
  - Locally: `drv.py`, `drive_xfer.py`, `drive_mount_test.py`, and
    `analyse.py` (every number above).
- **`uncommitted-sha256.json`:** the files brought back with a SHA-256
  check but left out for size (15.8 MB): the final states, the full
  comparison arrays and the full per-step skin probes. Rerunning at
  `016cb37` on a T4 should regenerate them. Regenerating them bitwise on a
  new runtime has not been tested; the probes replayed their runs bitwise
  from checkpoints on the same runtime.
