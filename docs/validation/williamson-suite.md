# The Williamson (1992) shallow-water suite

All seven cases of Williamson, Drake, Hack, Jakob and Swarztrauber, *A standard
test set for numerical approximations to the shallow water equations in
spherical geometry* (J. Comput. Phys. **102**, 211–224; ORNL/TM-11595), run
through the ordinary `tropoi run swe`.

- [commands.sh](williamson-suite/commands.sh): the complete command of every run
  measured here, with every input stated.
- [results.json](williamson-suite/results.json): every measurement, by run name.
- Runs at commits `a7c6175` (cases 1–4 and 6) and `3c1726a` (cases 5 and 7; W6
  at L127), which differ only in how terrain is specified. NVIDIA GeForce MX110, FP64,
  Gauss grid, 30 December 2026.

The paper defines error norms, not tolerances, so **nothing here is a pass or a
fail**. Where the mathematics predicts a value (cases 1 and 3), the measurement
is set beside the prediction. Everything else is a measured error or, where the
reference is another model, a measured difference.

## Results in brief

| Case | Compared with | Result at T63 grid (retained degree 42) |
|---|---|---|
| 1. Advected cosine bell | exact solution | Every harmonic turns at −*m* u₀/*a*, whatever its degree; the largest frequency error, 2.6×10⁻⁶, is the one RK4 predicts. The height error (ℓ₂ 6.1×10⁻³) is that of the truncated bell and does not grow in 12 days |
| 2. Steady zonal flow | exact solution | Steady to rounding: height ℓ₂ ≤ 1.5×10⁻¹⁴, wind ℓ₂ ≤ 1.0×10⁻¹³ after 5 days, at all four published angles |
| 3. Steady compact jet | exact solution | Height ℓ₂ 5.2×10⁻¹⁰, wind ℓ₂ 7.6×10⁻⁸ after 5 days. What little it varies is the free response of the flow to its own truncation, to 1 part in 10⁶ |
| 4. Forced low | exact solution | Height ℓ₂ 2.2×10⁻⁴ (20 m/s) and 2.4×10⁻⁴ (40 m/s) after 5 days, falling to about 10⁻⁸ at L95 |
| 5. Isolated mountain | MRI-JMA T959 | 4.67 m rms at day 15, the value published in July 2026. L95 gives the same, and MRI's own T319 and T959 differ by 4.73 m |
| 6. Rossby–Haurwitz wave | MRI-JMA T959 | Within the reference's own uncertainty to day 6. **Not converged** after day 7: up to 62 m from the reference. L127 stays within that uncertainty to day 10 and is 28 m away at day 14 |
| 7. Analysed 500 hPa state | NCAR T42 forecast | 1.39 m rms at day 1. Days 2–5 have only a comparison between our own resolutions |

Mass is conserved to rounding (≤ 3×10⁻¹⁵ relative) in every run of cases 2–7.

## What decides how a case must be set up

Products are truncated at degree `floor(2 l_max / 3)`. A coefficient above that
cut has no advective tendency at all: it would sit still for ever. The initial
states are therefore cut there, and "resolution" below means the retained
degree: 20, 28, 31, 42, 63 and 84 for `--l-max` 31, 42, 47, 63, 95 and 127. The first
saved state of every run already carries this truncation error.

The planet is the paper's exact sphere, *a* = 6.37122×10⁶ m,
Ω = 7.292×10⁻⁵ s⁻¹, *g* = 9.80616 m/s². No run except case 7 has any damping.

## Case 1: advection of a cosine bell

`--scenario cosine_bell --wind prescribed`; 12 days, one full turn, hourly
states; α = 0, 0.05, π/2 − 0.05 and π/2.

The wind is a solid rotation about the flow's axis, so in harmonics about that
axis the exact solution is a pure phase rotation: coefficient (*l*, *m*) turns at
−*m* u₀/*a*. The rate is proportional to the order and does not depend on the
degree. RK4 turns it slightly too slowly by a factor that follows from its
amplification polynomial and the recorded time steps; that gives a prediction
without any free parameter.

Fitted over 289 states, α = 0:

| Order *m* | Harmonics | Exact (cycles/day) | Relative error | RK4's own | Spread over degree |
|---:|---:|---:|---:|---:|---:|
| 1 | 21 | −0.08333 | −9×10⁻¹³ | −8×10⁻¹³ | 2.8×10⁻¹² |
| 4 | 20 | −0.33333 | −2.1×10⁻¹⁰ | −2.1×10⁻¹⁰ | 2.0×10⁻¹² |
| 8 | 18 | −0.66667 | −3.4×10⁻⁹ | −3.4×10⁻⁹ | 1.1×10⁻¹² |
| 16 | 14 | −1.33333 | −5.5×10⁻⁸ | −5.5×10⁻⁸ | 1.9×10⁻¹³ |
| 32 | 6 | −2.66667 | −8.7×10⁻⁷ | −8.7×10⁻⁷ | 1.6×10⁻¹⁴ |
| 42 | 1 | −3.50000 | −2.6×10⁻⁶ | −2.6×10⁻⁶ | – |

At the other angles the coefficients are first turned to the flow's axis:

| α | Harmonics | Largest phase error (rad) | … after subtracting RK4's | Spread over degree |
|---|---:|---:|---:|---:|
| 0 | 462 | 6.8×10⁻⁴ | 7.8×10⁻¹¹ | 2.8×10⁻¹² |
| 0.05 | 863 | 6.8×10⁻⁴ | 1.8×10⁻⁹ | 3.7×10⁻¹⁰ |
| π/2 − 0.05 | 855 | 6.8×10⁻⁴ | 7.0×10⁻⁸ | 1.8×10⁻⁹ |
| π/2 | 462 | 6.8×10⁻⁴ | 1.9×10⁻⁹ | 7.2×10⁻¹¹ |

The time step is what sets the phase error, and it follows the prediction at
any step: at L63 the largest relative frequency error is 2.6×10⁻⁶ with
`--cfl 0.1`, 1.05×10⁻⁴ with 0.25 and 1.5×10⁻³ with 0.5, in each case RK4's own to
three digits.

Height error in space (α = 0), identical at day 0 and day 12 to the digits shown:

| Retained degree | ℓ₁ | ℓ₂ | ℓ∞ |
|---:|---:|---:|---:|
| 20 | 1.1×10⁻¹ | 3.8×10⁻² | 3.1×10⁻² |
| 42 | 2.4×10⁻² | 6.1×10⁻³ | 3.4×10⁻³ |
| 63 | 7.7×10⁻³ | 2.0×10⁻³ | 1.4×10⁻³ |

The bell has a discontinuous second derivative, so convergence is algebraic. It
is a perturbation on zero depth here: `--wind prescribed` advects it and lets it
be negative, as the Gibbs ripples around a truncated bell are.

## Case 2: steady zonal geostrophic flow

`--scenario solid_body`, u₀ = 2π*a*/12 days, *g*h₀ = 29 400 m²/s²; 5 days, states
every 15 minutes; α as in case 1.

| α | Height ℓ₂ | Wind ℓ₂ | Variability: height | vorticity | divergence |
|---|---:|---:|---:|---:|---:|
| 0 | 1.5×10⁻¹⁴ | 1.0×10⁻¹³ | 3.3×10⁻¹⁴ | 1.4×10⁻¹² | 3.1×10⁻¹² |
| 0.05 | 1.5×10⁻¹⁴ | 9.9×10⁻¹⁴ | 3.3×10⁻¹⁴ | 1.4×10⁻¹² | 3.1×10⁻¹² |
| π/2 − 0.05 | 9.6×10⁻¹⁵ | 5.9×10⁻¹⁴ | 2.0×10⁻¹⁴ | 1.1×10⁻¹² | 1.8×10⁻¹² |
| π/2 | 9.6×10⁻¹⁵ | 6.0×10⁻¹⁴ | 2.0×10⁻¹⁴ | 1.1×10⁻¹² | 1.8×10⁻¹² |

Errors are at day 5. "Variability" is the largest departure from the first saved
state, over the size of the state (over the vorticity, for divergence).

The flow lies in degrees 0–2, which every resolution holds exactly, so only
rounding is left to move. At α = π/2 − 0.05 the height ℓ₂ at day 5 is 1.1×10⁻¹⁴,
9.6×10⁻¹⁵ and 6.3×10⁻¹⁴ at retained degrees 20, 42 and 63. What moves:

- **Height and divergence** hold gravity waves. About two thirds of the height's
  departure is a constant offset and a slow drift; of the rest, at least 98% has
  periods under 12 h, with peaks between 1.3 and 4 h. At α = 0 and 0.05 it is
  spread over degrees 26–42; near π/2 it gathers at the truncation limit.
- **Vorticity** at α = 0 does the same. At the tilted angles it also has a slow
  part, with periods of 40 h or more at the highest retained degrees; where it comes from
  was not examined.
- At α = 0 all of it is deterministic: the linear response described under
  case 3, started by the rounding error in the first tendency, reproduces the
  saved height to 1.3%, vorticity to 0.5% and divergence to 0.4%. (That response is
  computed for order 0; other orders hold less than 2×10⁻⁷ of the departure's power, and
  less than 10⁻¹³ in case 3.)

## Case 3: steady jet with compact support

`--scenario compact_jet`, the paper's profile between 30°S and 90°N about the
axis; 5 days, states every 15 minutes; α = 0 and π/3.

| Retained degree (α = π/3) | Height ℓ₂, day 5 | Wind ℓ₂, day 5 | Wind ℓ₂, day 0 | Height variability |
|---:|---:|---:|---:|---:|
| 20 | 2.3×10⁻⁶ | 1.6×10⁻⁴ | 1.6×10⁻⁴ | 9.0×10⁻⁷ |
| 31 | 4.6×10⁻⁸ | 3.8×10⁻⁶ | 3.8×10⁻⁶ | 4.6×10⁻⁸ |
| 42 | 5.2×10⁻¹⁰ | 7.6×10⁻⁸ | 7.6×10⁻⁸ | 4.9×10⁻¹⁰ |
| 63 | 1.4×10⁻¹² | 3.5×10⁻¹⁰ | 3.5×10⁻¹⁰ | 7.7×10⁻¹³ |

Convergence is spectral. At α = 0 every number agrees with α = π/3 to two digits
or better (ℓ∞ excepted, where the grid points differ).

This case is **not** steady to rounding, and the reason is instructive. The jet
is smooth but not band-limited; cutting it leaves a state that is slightly out of
balance, and the flow answers. If **r** is the tendency of the
truncated state and **J** the derivative of the model's tendency there, a small
departure obeys d′ = **J**d + **r**. With **J** measured from the model
(`linear_response.py`, α = 0), that equation has no free parameter:

| Share of the departure not explained | Vorticity | Divergence | Height |
|---|---:|---:|---:|
| Solved exactly in time | 8.3% | 14.9% | 8.2% |
| Solved as RK4 does, over the recorded steps | 6×10⁻⁷ | 9×10⁻⁸ | 6×10⁻⁷ |

So the whole variability is gravity waves released by cutting the jet at degree 42,
and RK4's damping and slowing of the fastest of them, whose period is about 12
steps. The free modes have periods of 1.55 to 27 h and none grows (fastest rate
10⁻¹⁴ per day). The waves peak at 1.5–1.7 h in degrees 38–42, all of it under 12 h, and
the divergence, which should be zero, stays at 3×10⁻⁸ of the vorticity.

![Case 3, divergence: power by degree and frequency](williamson-suite/case3-divergence-frequency-degree.png)

*The dispersion curve of those waves: `tropoi viewer CAPSULE --quantity delta --x frequency --y degree --sum order`.*

## Case 4: forced nonlinear flow with a translating low

`--scenario translating_low --forcing translating_low`; 5 days, hourly states;
u₀ = 20 and 40 m/s. The forcing is evaluated from the analytic flow at every RK4
stage's time, in momentum form. As in the paper, norms are taken over the
departure of the exact solution from the undisturbed jet.

| u₀ (m/s) | Retained degree | Height ℓ₂, day 0 | Height ℓ₂, day 5 | Wind ℓ₂, day 5 |
|---:|---:|---:|---:|---:|
| 20 | 20 | 7.2×10⁻² | 4.1×10⁻¹ | 4.9×10⁻¹ |
| 20 | 42 | 9.0×10⁻⁶ | 2.2×10⁻⁴ | 2.7×10⁻⁴ |
| 20 | 63 | 6.1×10⁻¹² | 2.8×10⁻⁹ | 4.2×10⁻¹⁰ |
| 40 | 20 | 7.8×10⁻² | 6.9×10⁻¹ | 8.0×10⁻¹ |
| 40 | 42 | 9.4×10⁻⁶ | 2.4×10⁻⁴ | 3.1×10⁻⁴ |
| 40 | 63 | 1.2×10⁻¹¹ | 1.0×10⁻⁸ | 2.7×10⁻⁹ |

Degree 20 does not hold the jet (sin¹⁴ 2φ) or the low, and the run at that
resolution has lost the solution by day 5.

## Case 5: zonal flow over an isolated mountain

Composed from public inputs, `--scenario solid_body` with u₀ = 20 m/s over
`--topography cone`; 15 days, hourly states. The named scenario
(`--scenario williamson5`) is unchanged: before and after the suite's changes it
writes byte-identical states. The composed run and the T63 capsule in
`examples/W5.trop`, made by the named one, agree to 2×10⁻¹¹ m and 6×10⁻¹³ m/s
rms at day 15.

Free-surface difference (rms, m) from MRI-JMA's T959 run, which is the reference
of the [2026-07-30 comparison](williamson5_mri_2026-07-30.md):

| Retained degree | Day 1 | Day 5 | Day 10 | Day 15 |
|---:|---:|---:|---:|---:|
| 28 | 0.81 | 3.69 | 3.97 | 5.57 |
| 42 | 0.85 | 3.67 | 3.72 | 4.67 |
| 63 | 0.85 | 3.68 | 3.72 | 4.66 |
| *MRI T319 against T959* | 1.16 | 4.12 | 4.68 | 4.73 |
| *Ours, 42 against 63* | 0.13 | 0.17 | 0.25 | 0.67 |

From degree 42 on, the difference no longer depends on our resolution: our own runs
agree within 0.7 m, and the remaining 4.7 m is the size of the difference between MRI's
two runs (1200 s and 600 s steps). This reference cannot test the run more closely.

At L63 energy changes by −7.9×10⁻⁷ over 15 days and mass by 9×10⁻¹⁶. The
energy change and the 4.67 m are the values of the earlier report.

## Case 6: Rossby–Haurwitz wave

`--scenario rossby_haurwitz`, *R* = 4, ω = K = 7.848×10⁻⁶ s⁻¹, h₀ = 8000 m;
14 days, hourly states. There is no analytic solution; the reference is
MRI-JMA's T959 run (daily, semi-implicit semi-Lagrangian, 600 s step).

Rms height difference in metres:

| Day | 1 | 3 | 5 | 6 | 7 | 8 | 10 | 12 | 14 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Retained degree 20 | 1.85 | 4.91 | 12.6 | 25 | 53 | 79 | 101 | 62 | 26 |
| 42 | 1.84 | 4.26 | 6.26 | 8.90 | 12.4 | 24 | 52 | 59 | 29 |
| 63 | 1.84 | 4.23 | 5.84 | 7.65 | 8.27 | 11.5 | 20 | 35 | 44 |
| 84 | 1.84 | 4.24 | 5.77 | 7.72 | 7.95 | 8.85 | 10.6 | 17.9 | 28 |
| *MRI T319 against T959* | 3.53 | 7.82 | 10.9 | 8.30 | 5.10 | 8.21 | 10.1 | 8.09 | 8.94 |
| *Ours, 42 against 63* | 0.004 | 0.30 | 1.53 | 4.35 | 8.74 | 15.7 | 36 | 27 | 22 |
| *Ours, 63 against 84* | 0.001 | 0.07 | 0.50 | 1.16 | 2.80 | 5.20 | 12.3 | 19.1 | 18.7 |

The first four rows are our runs against T959.

- **Days 0–6.** The difference from the reference barely depends on our
  resolution, and MRI's T319 (1200 s step) and T959 runs differ from each other about as much.
  Our own runs at L63 and L95 agree 2 to 800 times more closely than that. The
  reference, not the run, limits the comparison.
- **From day 7.** L63 and L95 part from each other by more than the two
  references do. To day 10 each refinement comes closer to the reference: 52, 20 and 10.6 m at
  day 10 for degrees 42, 63 and 84, the last being the references' own spread. Convergence is
  slow, and beyond day 10 even degree 84 has not reached it: 28 m at day 14.
  The value at degree 42 there (29 m) is no better a run; its error had passed 60 m
  at day 11 and was on its way down.
- Halving the time step (`--cfl 0.25`) moves the L63 solution by at most 6 mm in
  14 days: the error is one of spatial resolution.

The pattern moves east at 11.27° per day (L63, mean over 14 days); the
nondivergent formula of the paper gives 12.20°. Orders that are not
multiples of 4 stay at 5×10⁻¹⁵ of the vorticity: rounding does not break the
wave's symmetry within 14 days. Energy changes by 3×10⁻⁸ and potential enstrophy by
−1.3×10⁻⁵ at L63.

## Case 7: analysed 500 hPa state

The paper gives three analysed states. Only one could be obtained: 21 December
1978, 0000 UTC, as `REF0007.cdf` in NCAR's STSWM distribution, already
initialized by nonlinear normal modes at T42. `tools/williamson/import_case7.py`
converts it to a state for `--initial-state`. The converted fields reproduce the
height range, maximum wind and point values that NCAR's log prints for the same
state (for example 9161.06–10275.21 m against 9161.04–10275.20 m).

5 days, hourly states, `--hyperdiffusion 5e15` (m⁴/s, NCAR's value at T42).

Day 1, relative to NCAR's own T42 forecast, which is in the same file:

| Run | Height ℓ₂ | Wind ℓ₂ | Height rms |
|---|---:|---:|---:|
| L63 | 1.4×10⁻⁴ | 8.8×10⁻³ | 1.39 m |
| L95 | 4.0×10⁻⁴ | 8.4×10⁻² | 3.98 m |
| L63 without damping | 3.0×10⁻⁴ | 6.2×10⁻² | 2.95 m |
| The initial state, unchanged | 6.8×10⁻³ | 6.8×10⁻¹ | 68.2 m |

For scale, NCAR's log gives its T42 forecast errors of 6.4×10⁻⁴ (height) and 1.1×10⁻¹ (wind)
against its T213 reference. At the same resolution the two models are therefore much closer
to each other than NCAR's was to its reference, and refining ours moves it away from
NCAR's T42 forecast by a similar amount.

Beyond day 1 there is no external reference: NCAR's T213 solution is no longer
served. Between our own resolutions:

| Day | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Height rms, L63 against L95 (m) | 3.7 | 6.9 | 9.0 | 11.7 | 13.2 |
| Wind ℓ₂ | 0.08 | 0.11 | 0.12 | 0.13 | 0.14 |

Both start from the same T42 analysis and use the same damping.

## Is each run composable by an ordinary user?

[The policy](../REPRODUCIBILITY.md) asks that the canonical command work without
the project's named definitions, and that a changed input change the result.
For one low-resolution run of each of cases 1–6 the command was run for one day in a checkout with
every experiment definition deleted, then again with a single input changed
(`u0`, the axis angle, `xe`, the rotation rate, the mountain's height, `K`).
Without the definitions the state at day 1 matched the original run's in every field to
1.5×10⁻¹⁴ relative; every changed input was recorded and changed the result. Case 7
has no definition to delete, but it depends on an external file.

## What was not evaluated

- Case 3 at the paper's other angles, and case 1 with flux-limited or monotone
  transport (there is none).
- Case 5, 6 and 7 against NCAR's T213 solutions, and the other two states of case 7: the
  files are no longer served.
- The geodesic backend. Every run here uses the Gauss grid.

## Repeating it

```
python -m tools.williamson.validate CAPSULE.trop [--reference data.nc] [--json OUT]
python -m tools.williamson.linear_response CAPSULE.trop        # case 3, needs CUDA
```

The validator has its own NumPy transform, not the solver's, but it evaluates the exact
flows with the functions that also build the initial states. Two checks in
`tests/test_williamson_flows.py` cover those functions: finite differences show that they solve the
equations, and NCAR's own code (STSWM, 1992) prints the same largest wind and the
same smallest, largest and mean height and variance for cases 1–4 on its 64 × 128 grid, to 2×10⁻⁵
or better, in single precision. (It starts case 4's low at longitude 0, the paper at −105°; the case is
symmetric in longitude.) NCAR's T42 height error for the bell is 6.1×10⁻³ after its first step, as here. The convenience documents `tropoi run williamson1`, `2-tilted`, `3`, `4`,
`5` and `6` start one representative of each case; case 7 has none, because its
initial state is an external file.

Case 7's file is `test7/REF0007.cdf` in the archive below (SHA-256
`23ed1c37090e8d489a1876ff2be1996d98934cc7f76059d0bdb14f00c0c44beb`).

External data, not redistributed here:

| Data | Source | Used for |
|---|---|---|
| Cases 5 and 6, `N319` and `N959` | [MRI-JMA archive](https://climate.mri-jma.go.jp/pub/archives/Yoshimura_DFS_SW_Testcase) of Yoshimura (2022), [doi:10.5194/gmd-15-2561-2022](https://doi.org/10.5194/gmd-15-2561-2022) | comparison |
| Case 7, `REF0007.cdf` | [`Test7.tar.gz`](https://csdms.colorado.edu/csdms_wiki/images/Test7.tar.gz) of NCAR's STSWM (Hack and Jakob 1992, NCAR/TN-343+STR), at [CSDMS](https://csdms.colorado.edu/wiki/Model:STSWM) | initial state and day-1 forecast |

## In the viewer

The L63 runs named without a suffix are saved at cadences that resolve their
dynamics: hourly for cases 1 and 4–7, every 15 minutes for the nominally steady
cases 2 and 3, whose fastest waves (1.3–1.5 h) are then sampled at least five times a
period. All open in `tropoi viewer`. Some places to start (`CAPSULE` is the run's
`.trop` file):

| Case | `tropoi viewer CAPSULE …` | What it shows |
|---|---|---|
| 1 | `--quantity phi --x frequency --y order --sum degree` | One frequency for each order, proportional to it |
| 3 | `--quantity delta --x frequency --y degree --sum order` | The dispersion curve of the gravity waves above |
| 4 | `--quantity delta --slice time=48h` | The exact flow has no divergence; all of this is error, radiating from the low and focusing at its antipode |
| 5 | `--x order --y time --sum degree` | The mountain filling the orders from zero |
| 6 | `--x order --y degree --slice time=336h` | Only orders that are multiples of 4, after 14 days |

![Case 1: power of the thickness by order and frequency](williamson-suite/case1-frequency-order.png)

![Case 4: divergence at day 2](williamson-suite/case4-divergence-day2.png)
