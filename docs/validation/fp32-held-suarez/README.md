# An FP32 Held–Suarez T42L20 step (T4, 29 December 2026)

Exploratory. It asks what single precision gains on the whole step, and what it
costs in accuracy, conservation and climate. It changes nothing in `src` and
sets no acceptance criterion. The solver and the measurements are in
[`tools/fp32_held_suarez/`](../../../tools/fp32_held_suarez/README.md).

## Result

1. **Changing only the type gains nothing at T42.** Production's own step run in
   FP32 takes 7.6 ms, like FP64. Its 236 kernels are launched from Python, and the
   GPU waits: it is busy for 4.6 of the 7.6 ms in FP64.
2. **A compact step of 5 kernels and 2 FFTs is 4.3 times faster in FP64**, with
   production's result to rounding. It launches 9 GPU kernels instead of 236, and it is
   also written with fewer transforms, so its GPU work is 2.9 times smaller. **FP32
   then gains a further 2.8 times**: 0.63 ms per step, 12 times faster than production.
3. **FP32 holding the full fields does not conserve mass.** The global mean of
   ln pₛ is about 11.51, where FP32 numbers are 1.1 × 10⁻⁶ apart; the real change
   per step is 2 × 10⁻⁸.
4. **FP32 anomalies around FP64 references conserve mass and energy as FP64 does**,
   at no cost in speed.
5. **All seven 1200-day runs completed**, five of them with FP32 grid
   work, four of those with an FP32 state too. As a group, the
   FP32 climates are not distinguishable from the FP64 ones.

![Mass change over 1200 days, and distance from an FP64 trajectory](fp32-held-suarez.png)

## The versions

The configuration is that of `hs-T42L20-prod-002` (stored degree 43, evolved 42,
product grid 65 × 130, Δt 720 s, centred damping). Names are
`state/grid/reference`: the bits of the spectral state and its update, the bits
of the transforms and column physics, and the reference the state is held around.

| Name | What it is |
| --- | --- |
| `production` | the FP64 step of this branch (with the native curl/divergence of #179) |
| `cast32` | the same Python and native code, tables cast and kernels compiled in FP32 |
| `64/64/…` | the compact step in FP64: the control for precision |
| `32/32/none` | the compact step in FP32, holding full T and ln pₛ |
| `32/32/constant` | T′ = T − 300 K, q′ = ln pₛ − ln 10⁵ |
| `32/32/profile` | T′ = T − T̄(σ), the area mean of the equilibrium temperature; the same q′ |
| `64/32/…` | FP64 spectral state and implicit solve, FP32 transforms and column physics |

The references are FP64 constants. They enter only as differences formed in FP64
(`solver.py` states the equations). The compact step also writes the explicit
terms directly, where production evaluates the full tendency and subtracts the
semi-implicit operator, and takes the vorticity flux in weak form. For K levels that
is 7K + 3 syntheses and 4K + 1 analyses per step, against 12K + 4 and 6K + 1. How the
4.3 times divides between fewer launches and fewer transforms was not measured.

**The compact step is the production scheme.** From a spun-up state, one step of
`64/64` differs from production by 1.8 × 10⁻¹⁴ K RMS, and after 30 days (3,600
steps) by 3.4 × 10⁻¹⁰ K.

## Whole-step time

ms per step on a Tesla T4. *Alternated*: medians of 15 rounds (T42) or 5, all
versions in one process. *Sustained*: each version alone for 16 s; the compact
steps keep the GPU fully busy and its clock falls from 1590 to about 1300 MHz.
*Production loop*: 20 days through `HeldSuarezRun`, with daily validation and
statistics, two runs each.

| | Alternated | Sustained | Production loop | Kernels | GPU busy (separate warm trace) |
| --- | --- | --- | --- | --- | --- |
| `production` | 7.86 | 7.58 | 9.26, 9.40 | 236 | 4.57 |
| `cast32` | 7.69 | 7.59 | 9.50, 9.21 | 236 | 2.89, at reduced clocks |
| `64/64/profile` | 1.62 | 1.78 | 2.46, 2.32 | 9 | 1.57 |
| `64/32/profile` | 0.74 | 0.78 | 1.39, 1.31 | 9 | 0.64 |
| `32/32/profile` | 0.55 | 0.63 | 1.17, 1.17 | 9 | 0.52 |

At these loop times a 1200-day experiment would take 2.8 minutes, against 22 for
production. The runs below were made two at a time and took 5.1 minutes
(`32/32/profile`) and 36 (`cast32`). About half of that is now outside the step: daily statistics, validation and files.

At higher resolution the arithmetic outweighs the launches, so the cast helps
too (alternated; timing only, no run was made at these resolutions):

| | T42L20 | T85L20 | T127L20 |
| --- | --- | --- | --- |
| `production` | 7.86 | 32.2 | 97.5 |
| `cast32` | 7.69 | 10.7 | 37.0 |
| `64/64/profile` | 1.62 | 12.2 | 42.5 |
| `64/32/profile` | 0.74 | 4.7 | 18.2 |
| `32/32/profile` | 0.55 | 4.4 | 17.6 |

No FP32 trace of `cast32` or `32/32` contains a double-precision kernel.

## Where the bits go

On day 1200 of the FP64 run (`t4/budget.json`). A horizontally uniform reference
changes one spectral coefficient per level, the global mean:

| Reference | max \|T′\| (K) | FP32 spacing of the mean T (K) | max \|q′\| | FP32 spacing of the mean ln pₛ |
| --- | --- | --- | --- | --- |
| none | 310 | 1.7 × 10⁻⁵ | 11.53 | 1.1 × 10⁻⁶ |
| constant | 113 | 4.3 × 10⁻⁶ | 0.050 | 4 × 10⁻¹² |
| profile | 32 | 2.7 × 10⁻⁷ | 0.050 | 4 × 10⁻¹² |
| T_eq(latitude, σ), not implemented | 30 | | | |

A reference that also varies with latitude would hardly reduce T′ further, and
its gradients would have to be balanced exactly, so it was not built.

**Error of one step** (RMS against FP64 over 40 starting states; it includes
rounding the start to FP32 where the state is FP32):

| | T (K) | mean T (K) | ln pₛ | mean ln pₛ | ζ (s⁻¹) | δ (s⁻¹) |
| --- | --- | --- | --- | --- | --- | --- |
| change over the step | 4.9e-2 | | 1.1e-4 | | 6.1e-7 | 1.3e-7 |
| `cast32` | 7.2e-6 | 7.1e-6 | 3.1e-7 | 3.1e-7 | 1.2e-12 | 2.0e-12 |
| `32/32/none` | 7.2e-6 | 7.2e-6 | 3.1e-7 | 3.1e-7 | 1.5e-12 | 2.5e-12 |
| `32/32/constant` | 2.4e-6 | 2.3e-6 | 5.1e-10 | 2.2e-12 | 1.5e-12 | 2.4e-12 |
| `32/32/profile` | 4.4e-7 | 1.9e-7 | 5.2e-10 | 2.2e-12 | 1.5e-12 | 2.4e-12 |
| `64/32/none` | 4.7e-7 | 6.6e-8 | 2.7e-10 | 7.1e-13 | 1.2e-12 | 2.2e-12 |
| `64/32/profile` | 5.5e-8 | 1.0e-9 | 2.4e-10 | 7.1e-13 | 1.1e-12 | 2.2e-12 |

The gain is all in T and ln pₛ. Vorticity and divergence have no large baseline;
their error comes from the FP32 transforms and column physics and no reference
changes it.

**Trajectories.** After 30 days the RMS temperature distance from FP64 is
4.2 × 10⁻³ K (`cast32`), 1.1 × 10⁻³ K (`32/32/profile`) and 0.85 × 10⁻³ K
(`64/32/profile`). An FP64 run started from the FP32-rounded state reaches
1.4 × 10⁻⁵ K: rounding during the run matters more than rounding the start.

## Conservation

**Without forcing, drag or hyperdiffusion**, 10 days from the same state,
relative change:

| | Mass | Total energy | Axial angular momentum |
| --- | --- | --- | --- |
| `production`, `64/64/profile` | −7.97e-8 | −2.88e-6 | 8.31e-6 |
| `cast32`, `32/32/none` | **+1.07e-4** | **+1.04e-4** | **+1.15e-4** |
| `32/32/constant` | −7.97e-8 | −2.82e-6 | 8.32e-6 |
| `32/32/profile` | −7.96e-8 | −2.88e-6 | 8.31e-6 |
| `64/32/none`, `64/32/profile` | −7.97e-8 | −2.88e-6 | 8.31e-6 |

The errors that remain are the FP64 scheme's own. An FP64 state conserves mass even
with full fields: what matters is where the mean is accumulated.

**Over 1200 forced days**, the largest relative change of mean surface pressure
is 2.0 × 10⁻⁶ (`64/64/profile`), 2.0 to 2.2 × 10⁻⁶ (the three anomaly runs),
7.7 × 10⁻⁵ (`cast32`) and 9.5 × 10⁻⁵ (`32/32/none`). With forcing the full-field
error grows during spin-up and then wanders without a trend.

## Climate

Days 200–1200, zonal means, seven new runs and the archived FP64 `hs-T42L20-prod-002`.
None stopped early, and the tail of the kinetic-energy spectrum shows no rounding
floor (degree 42: 3.10e-3 in FP64, 3.12e-3 `cast32`, 3.11e-3 `32/32/profile`).

Two runs differ by chance: the three FP64 pairs differ by 0.5 to 1.5 m/s RMSE in
zonal wind. The largest difference of all is between two FP32 runs, `32/32/profile` and
`64/32/profile`: 2.0 m/s. So the comparison is between groups (a diagnostic devised for
this study, not a criterion): the RMSE between the mean of the three FP64 runs
and the mean of the FP32 runs, ranked among all ways of splitting the same runs
into groups of those sizes.

| | Wind (m/s) | Splits at least as far apart | T (K) | Splits at least as far apart |
| --- | --- | --- | --- | --- |
| All five FP32 runs | 0.27 | 50 of 56 | 0.083 | 45 of 56 |
| The three anomaly runs | 0.45 | 14 of 20 | 0.121 | 14 of 20 |

Eddy variance and heat flux give the same reading (`t4/climates.json`). This finds
no effect of precision; with this few runs it could not find one much smaller
than the differences between runs.

## What works and what breaks

- **Works:** FP32 anomalies around constants or a profile; FP32 grid work under an
  FP64 state; FP32 stability at this time step, over 144,000 steps.
- **Breaks:** conservation of mass, energy and angular momentum when FP32 holds the full ln pₛ.
  Climate statistics do not reveal it.
- **Does not help:** a cast without fusing the step, at T42; a
  latitude-dependent temperature reference.
- **Not evaluated:** terrain, boundary layer, radiation, ground, lagged damping,
  runs above T42, other GPUs' climates. The first step is production's FP64 one.

## Suggested next step

Give production the compact step first, in FP64: fused kernels and the formulation
with fewer transforms. Here that was 4.3 times faster with no loss of accuracy, and
FP32 does not pay at T42 without it. Then make the grid type a choice,
keeping the spectral state in FP64 with anomalies (`64/32/profile`). Against full
FP32 it costs 0.14 ms at T42 (sustained) and 4% at T127, its temperature error per step is 8
times smaller, and a checkpoint loses nothing.

## Reproducing it

`vm_run.py` is the whole T4 session; `t4/outcomes.json` lists every command and its
return code (all 0). Commit `a2fa08d` made the main measurements, `fcc9fe0` the
sustained timings and warm traces; the solver is the same in both. The first traces
ran at idle GPU clocks and are not used. The raw files left out of `t4/` are in the
owner's `runs/fp32-held-suarez-2026-12-29/`. The runs' states and checkpoints were
not kept. `climates.json` also reads the two archived
production runs, one of which (`prod-001`, with a 900 s time step and lagged damping) is outside the groups.
