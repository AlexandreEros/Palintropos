# The native leapfrog step in FP32 (T4, 30 December 2026)

**The evidence for FP32 Held–Suarez.** `integration.precision` = `"mixed"` or `"single"` runs the native
leapfrog step in FP32, holding T and ln pₛ as anomalies around FP64 references, and holds the atmosphere's
mass. The equations are in
[SEMI_IMPLICIT.md §11](../../../src/tropoi/temporal/SEMI_IMPLICIT.md#11-the-native-step-in-fp32).
`"double"` was the step of `main` (`f12f15c`) when this was measured, bit for bit: 40 steps in each of seven test
configurations on an MX110 ([`default_bitwise.py`](default_bitwise.py), `raw/default-bitwise-*.txt`).

**Two versions of the code.** The mass fixer is measured under
[Conservation](#conservation), on an MX110. Everything from the T4 (step times, accuracy, climates, longer forks) was
made without it, at `c457266`, and was not repeated. The fixer changes one coefficient per step, by about 1e-12 in
ln pₛ in Ben 2.

## Result

1. **Held–Suarez T42L20 gains 2.5× (`mixed`) and 3.6× (`single`) per step** over the compact FP64
   step; whole 1200-day runs gain 1.8× and 2.2×. That is without the mass fixer. With it, an estimate, not a T4
   measurement, is 2.0× and 2.7× per step, 1.6× and 1.9× per run.
2. **THAI Ben 2 gains nothing measurable.** The step this changes is 2.0 of its 61.5 ms. Radiation,
   boundary layer and ground stay in FP64 and take the rest.
3. **Both modes hold the atmosphere's mass**: mean surface pressure stays within 2e-10 Pa (`mixed`) and
   2e-8 Pa (`single`) of 1e5 Pa over two days of Ben 2. Without the fixer both gained mass relative to FP64, by
   3.8e-6 and 1.3e-5 Pa per day; that error of FP32 is corrected, not explained. Unforced Held–Suarez changes
   energy and angular momentum as in FP64, apart from the mass that FP64 itself loses.
4. **Both restart bit for bit**, with all of Ben 2's physics on.
5. **Neither changes the Held–Suarez climate detectably.** Ben 2's mean energy budget and surface temperature
   stay well within their day-to-day variation over the days compared.
6. The two modes are not interchangeable: `single` has 8–10 times the temperature error of `mixed`
   in one step.

No criterion for accepting a precision was set when this was measured, so nothing here is a PASS. On 31 December 2026
the owner made FP32 the automatic choice for Held–Suarez on this evidence; the bound, T42L20, is the resolution compared.

## Step time

Medians in ms per step, with the least block. `tools/colab/precision_ab.py` alternates the modes in one
process: 15 rounds of 30 steps (native step alone: of 100), synchronized at the ends of the blocks.

| | `double` | `mixed` | `single` |
| --- | --- | --- | --- |
| Held–Suarez, whole step | 2.17 (2.10) | 0.88 (0.87) | 0.61 (0.60) |
| Held–Suarez, each mode alone for 16 s | 2.11 | 0.93 | 0.68 |
| Ben 2, native step alone | 2.00 (1.96) | 1.29 (1.29) | 0.60 (0.59) |
| Ben 2, whole model step | 61.5 (60.5) | 60.7 (60.0) | 61.5 (59.9) |

About a third of the Ben 2 blocks took 65–77 ms, in every mode; the cause was not determined.
Comparing the modes within each round, the median saving is 1.2 ms (2%) for either FP32 mode, of the
order of the difference between the native steps. The step before #183 took 7.1 ms at best on
Held–Suarez, measured in [another session](../pe-performance/t4-leapfrog/README.md), against 0.60 ms at
best for `single`: about 12×.

Whole runs through the public command line, alone on the GPU:

| Wall time in s | `double` | `mixed` | `single` |
| --- | --- | --- | --- |
| Held–Suarez, 1200 days, daily statistics and files | 417 | 231 | 187 |
| Ben 2, days 915–920 | 43.3 | 43.5 | 43.1 |

In `raw/kernels-*.csv`, both modes run only FP32 transforms and column terms, and in `mixed` only the two
kernels that read the FP64 state use FP64. The FP64 copies and subtractions listed for `single` belong to
the measurement: the trace and the "native step alone" timing gave it the checkpoint's FP64 levels at every step,
which a run rounds once. That row is therefore slightly too high for `single`. The tool has since been
corrected; the timing was not repeated.

## Accuracy

**One step**, RMS difference from `double` given the same levels and physics tendencies. `control` is
the anomaly form of `mixed` evaluated in FP64: its difference is the formulation's.

| | T (K) | mean T (K) | ln pₛ | mean ln pₛ | ζ (s⁻¹) | δ (s⁻¹) |
| --- | --- | --- | --- | --- | --- | --- |
| **Held–Suarez**: change over the step | 4.9e-2 | 8.7e-4 | 1.1e-4 | 4.9e-8 | 6.1e-7 | 1.3e-7 |
| `control` | 1.5e-15 | 1.1e-15 | 4.2e-19 | 0 | 1.7e-21 | 1.9e-21 |
| `mixed` | 5.6e-8 | 1.0e-9 | 2.4e-10 | 5.6e-13 | 1.1e-12 | 2.2e-12 |
| `single` | 4.4e-7 | 1.9e-7 | 5.0e-10 | 5.9e-13 | 1.5e-12 | 2.4e-12 |
| **Ben 2**: change over the step | 3.2e-2 | 1.6e-3 | 3.3e-5 | 1.4e-7 | 1.4e-7 | 1.5e-7 |
| `control` | 1.5e-15 | 1.1e-15 | 2.1e-19 | 0 | 3.9e-22 | 7.0e-22 |
| `mixed` | 5.4e-8 | 6.5e-9 | 2.5e-10 | 2.0e-12 | 2.5e-13 | 1.3e-12 |
| `single` | 5.3e-7 | 1.0e-8 | 1.1e-9 | 3.3e-12 | 5.4e-13 | 2.0e-12 |

The Held–Suarez errors are those that #182 measured with its own solver (5.5e-8 and 4.4e-7 K).

**Growth with time**, RMS distance of T from `double`. `start` is `double` from the state rounded once to
FP32 anomalies.

| Steps | HS `mixed` | HS `single` | HS `start` | Ben 2 `mixed` | Ben 2 `single` | Ben 2 `start` |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 5.7e-8 K | 4.6e-7 K | 2.0e-7 K | 5.4e-8 K | 5.7e-7 K | 3.0e-7 K |
| 120 | 8.4e-7 K | 2.8e-6 K | 1.6e-7 K | 1.1e-6 K | 3.6e-6 K | 1.8e-7 K |
| 600 | 5.0e-6 K | 8.1e-6 K | 1.5e-7 K | 3.4e-6 K | 1.5e-5 K | 2.8e-7 K |
| 1200 | 1.4e-5 K | 1.8e-5 K | 2.2e-7 K | 1.7e-4 K | 6.4e-4 K | 3.6e-6 K |
| 3600 | 8.8e-4 K | 1.0e-3 K | 1.2e-5 K | – | – | – |

The mass fixer adds one FP64 synthesis of ln pₛ and one sum to each step. On an MX110 a Held–Suarez step takes
8.8 instead of 8.6 ms in `mixed` and 7.2 instead of 7.0 in `single` (`raw/mass-fixer/hs-step-time-*.json`). It
was not timed on the T4. If it costs the same 0.2 ms there, the Held–Suarez figures above become:

| Estimate with the fixer | `mixed` | `single` |
| --- | --- | --- |
| Step, ms | 1.08 (2.0×) | 0.81 (2.7×) |
| 1200-day run, s | 260 (1.6×) | 216 (1.9×) |

and `single` about 9× the step before #183.

## Conservation

**The mass fixer** ([equations](../../../src/tropoi/temporal/SEMI_IMPLICIT.md#11-the-native-step-in-fp32))
scales pₛ after each step to the mass recorded when the mode starts. Ben 2 with all its physics, forked from
day 915 through the public command line; change of mean surface pressure in Pa of 1e5:

| | Day 916 | Day 917 |
| --- | --- | --- |
| Run C (FP64, no fixer) | −1.6e-5 | −1.4e-5 |
| `mixed` without the fixer | −1.2e-5 | −7.2e-6 |
| `single` without the fixer | 7.0e-7 | 2.9e-5 |
| `mixed` | −1.5e-11 | 1.7e-10 |
| `single` | 6.5e-9 | 2.1e-8 |

What is left is the rounding of the coefficient, which the tests bound for every step. The energy residual differs from run
C's by at most 6.4e-6 W m⁻² (`raw/mass-fixer/ben2-mass.json`). `--continue-from` replayed day 917 of both forks bit for
bit (`raw/mass-fixer/ben2-*-continued.verification.json`).

Held–Suarez continued for 10 days (1200 steps) without forcing or damping, relative change:

| | Mass | Total energy | Axial angular momentum |
| --- | --- | --- | --- |
| `double` | −7.97e-8 | −2.878e-6 | 8.311e-6 |
| `mixed` | −3e-15 | −2.799e-6 | 8.390e-6 |
| `single` | −6e-12 | −2.799e-6 | 8.394e-6 |

Energy and angular momentum end 8e-8 above `double`'s: that is the mass `double` loses, which carries both.

**Without the fixer**, the measurements that led to it follow. The same states continued for 10 days (1200 steps) without forcing, damping or physics; relative change:

| | Mass | Total energy | Axial angular momentum |
| --- | --- | --- | --- |
| Held–Suarez `double`, `control` | −7.973e-8 | −2.878e-6 | 8.311e-6 |
| Held–Suarez `mixed` | −7.969e-8 | −2.878e-6 | 8.310e-6 |
| Held–Suarez `single` | −7.971e-8 | −2.879e-6 | 8.309e-6 |
| Ben 2 `double` | −6.01e-7 | −3.58e-6 | −1.05e-5 |
| Ben 2 `control` | −5.54e-7 | −3.47e-6 | −1.06e-5 |
| Ben 2 `mixed` | −6.21e-7 | −3.53e-6 | −0.98e-5 |
| Ben 2 `single` | −6.11e-7 | −3.58e-6 | −1.16e-5 |

Ben 2 without its damping is so sensitive that two FP64 forms differ by 8% in mass, more than FP32 does.
That test therefore cannot show a small error of FP32 there. The runs with physics can.

Mass in Ben 2 with all its physics, without the fixer: mean surface pressure of each fork less that of run C (FP64) on the same day,
in Pa of 1e5:

| Day | 920 | 930 | 945 | 960 | 975 | Trend per day |
| --- | --- | --- | --- | --- | --- | --- |
| `double` | 0 (4e-11) | | | | | 3e-12 |
| `mixed` | 1.9e-5 | 5.7e-5 | 1.1e-4 | | | 3.8e-6 |
| `single` | 7.2e-5 | 1.8e-4 | 4.1e-4 | 6.0e-4 | 8.2e-4 | 1.3e-5 |

Per step that is 3e-13 (`mixed`) and 1.1e-12 (`single`) in ln pₛ, less than the error of its mean in one step under
[Accuracy](#accuracy). The difference grows steadily, unlike the trajectories, which separate irregularly. Rounding the start once does
not cause it (`start` stays within 1e-12 of `double` in ln pₛ over 1200 steps). It is a small error of FP32 in each
step. For scale, run C itself loses 1.7e-6 Pa per day over these days and 4.5e-6 on average since day 0, so
`single` turns the FP64 scheme's slow loss into a gain about 8 times as large. At this rate it would reach 0.013 Pa
(1.3e-7 of the mass) in 1000 days; no run tested that. The Held–Suarez runs lose 1.7e-4 to 2.0e-4 Pa per day in every
mode, which would hide a trend of this size.

## Held–Suarez climate

One 1200-day run per mode, with the configuration and seed of `hs-T42L20-prod-002`. They test this code over
144,000 steps through the public command line. #182 had already made such runs of the same equations, and
they supply the spread between runs, so no further seeds were run.

- Mean surface pressure changed by −2.3e-6 (`double`), −2.0e-6 (`mixed`) and −2.1e-6 (`single`); the FP64
  runs of #182 and `prod-002` by −2.0e-6 to −2.1e-6.
- Zonal-mean wind of days 200–1200: the new FP32 runs differ from the four FP64 runs by 0.5–1.3 m/s RMSE.
  The FP64 runs differ from each other by 0.5–1.5.
- The mean of the five FP32 anomaly runs (two here, three of #182) and the mean of the four FP64 runs are
  0.18 m/s and 0.06 K apart. Of the 126 ways to split these nine runs into five and four, 121 are at least as
  far apart in wind and 119 in temperature. An effect much smaller than the spread between runs would not show.

`raw/climates.json` comes from `tools/fp32_held_suarez/climates.py` of #182 (`d5dfcc9`), whose archived runs it
also reads. The new runs are named `64-64-this-double`, `64-32-this-mixed` and `32-32-this-single` there.

## THAI Ben 2 with all its physics

Forks of run C at day 915 (step 109800, SHA-256 `01d0db00…`) through the public command line:
correlated-k radiation, boundary layer, frictional heating, run C's sponge and conductive ground. A changed
configuration restarts the held fluxes and the budgets, so every fork, `double` too, sets the ground's Newton limit
to 51 instead of 50 (the solve takes 1 iteration). All restarted the same things.

**Days 915–920, three matched forks.** Largest difference from the `double` fork at step 110400:

| | `mixed` | `single` | Largest value |
| --- | --- | --- | --- |
| T coefficients (K) | 7.9e-6 | 2.4e-5 | 9.4e2 |
| ln pₛ coefficients | 6.0e-9 | 1.1e-8 | 4.1e1 |
| Surface temperature (K) | 2.6e-5 | 5.8e-5 | 3.4e2 |
| Longwave flux, upward (W m⁻²) | 6.8e-5 | 3.3e-4 | 7.3e2 |

**Longer forks**, against run C itself, which covers the same days in FP64. The `double` fork agrees with run C's
series for days 915–920 to about 1e-10 relative, apart from solver residuals that are rounding noise. Daily means over
each fork:

| | `mixed`, 30 days | run C | `single`, 60 days | run C |
| --- | --- | --- | --- | --- |
| Energy budget residual (W m⁻²) | −0.08074 | −0.08073 | −0.08011 | −0.08014 |
| Net flux at the top (W m⁻²) | 0.13462 | 0.13462 | 0.1002 | 0.0999 |
| Surface temperature (K) | 238.9879 | 238.9879 | 238.9932 | 238.9940 |
| Largest wind (m s⁻¹) | 85.812 | 85.813 | 85.768 | 85.766 |

The trajectories separate slowly: on some day within the 60, the largest wind of `single` is 0.76 m/s from run C's
(its day-to-day standard deviation is 1.9). No opacity-table bound (`bounds="error"`) was exceeded.

**Restart.** `--continue-from` replayed days 940–945 (`mixed`) and 970–975 (`single`). Every array of the last
checkpoint, every state, flux and ground sample on the way, the series and the means are the original's bits
(`raw/*-continued.verification.json`, `raw/checkpoints-*-continued.json`).

## Limitations

- **The Ben 2 evidence is not a climate comparison.** It is one starting state, 60 days for `single` and 30
  for `mixed`.
- Why FP32 gains mass in Ben 2 is not known. The fixer corrects the global mean only: if the error has a
  pattern, the pattern remains. With the fixer, nothing longer than two days of Ben 2 was run.
- The `mixed` 60-day fork was stopped by hand after day 945 and a `double` one at its start: neither
  could change the outcome, and run C is the FP64 reference. `raw/outcomes.json` shows both (−15), and six
  cancelled Held–Suarez seeds (75).
- Not evaluated: terrain in a long run, lagged damping in a long run, spin-up from rest in Ben 2, resolutions
  other than T42L20 and T21L40, GPUs other than a T4 for timing.
- The new modes need the exact Gauss product grid and the separable evaluator. Anything else is refused.

## What this suggests

`mixed` is the safer of the two: its state is FP64, its checkpoint is complete as it stands, and its error is
smaller. `single` buys a further 1.4× on Held–Suarez only. For Ben 2 neither is worth using for speed; a faster
Ben 2 needs faster radiation and boundary layer.

## Tests and reproduction

On the T4: 238 passed, 2 skipped (`raw/tests-*.log`), of which 44 cover the new modes
(`tests/test_leapfrog_precision.py`, `tests/test_precision_option.py`), at `c457266`. With the mass fixer, at `47c334c`
on an MX110: 258 pass (`raw/mass-fixer/tests-*.log`), 55 of them in `tests/test_leapfrog_precision.py`. Six of the 258 need
the compiled CPU library or the THAI tables and ran in another checkout of the same source (`tests-rest.log`).

[`vm_run.py`](vm_run.py) states the plan as it was reduced during the session. What ran is its version at `c457266`,
with the command-line wrapper it writes (`cli.py`) changed twice on the VM: to skip the runs listed as cancelled, and
to continue the `mixed` fork from step 112800 until day 945. `raw/outcomes.json` therefore still names step 116400
for `ben2-mixed-continued`; the first line of its log is the command that ran. Every
`raw/hs-*.log`, `raw/ben2-*.log` and `raw/mass-fixer/ben2-*.log` starts with the complete command. [`forks.py`](forks.py) wrote
`raw/forks-*.json`; `../pe-performance/t4-leapfrog/compare_forks.py` wrote `raw/checkpoints-*.json`.
`precision_ab.py` is a diagnostic that drives the same run classes from Python; the command-line runs are the
end-to-end evidence. Checkpoints and capsules are in the owner's `runs/leapfrog-precision-2026-12-30/`.
