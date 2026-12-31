# Radiative–dynamical foundation ("Doing RT", issue #26)

Status on 2026-11-10, branch `feat/radiative-dynamical-foundation`. This page
is the handoff: what exists, what was measured, what failed or was cut short,
and what is not validated. Nothing here is a claim about a real planet.

## 1. What exists

**Archive update (2026-11-12):** the six original run capsules behind this page
(the partial Earth run, the Earth/Jupiter baselines, heated Earth on MX110, and
heated Earth/Jupiter on Colab) now have [published cores and full-cloud receipts](../runs/README.md#additional-preserved-evidence-2026-11-12).
The [preservation record](../validation/run_archive_2026-11-12/README.md) verifies
their association with the evidence below, including config line-ending differences.

| Piece | Where | State |
| --- | --- | --- |
| Gas thermodynamics (R, c_p(T) from molecular constants, H2 ortho/para) | `src/tropoi/physics/thermodynamics.py` | implemented, tested |
| Planet presets with per-planet stretched sigma grids | `physics/planets.py`, `SigmaGrid.stretched` | implemented, grids measured (§5); presets are bulk parameters only |
| Two-stream solver, absorbing + scattering, thermal + stellar, adding method | `physics/radiation/twostream.py` | implemented, tested against independent ODE solutions |
| Column contract and spectral loop | `physics/radiation/scheme.py` | implemented, tested |
| **Gray** optics (FHZ06, SL09, vertical-path Beer–Lambert) | `physics/radiation/gray.py` | implemented, tested against analytic solutions |
| **Correlated-k** optics machinery (tables, builder, Planck band weights) | `physics/radiation/kdist.py` | implemented, tested against line-by-line on a **synthetic** spectrum only. **No real-gas opacity data exist in the repository.** |
| Insolation (diurnal mean, diurnal cycle, tidally locked, prescribed) | `physics/insolation.py` | implemented, tested |
| Dry convective adjustment (closed form, enthalpy conserving) | `physics/convection.py` | implemented, tested |
| Slab surface, bulk sensible flux (FHZ06 eqs. 1, 10, 12–14) | `physics/surface.py` | implemented, tested |
| Boundary layer: surface stress and K-profile diffusion (FHZ06) | `physics/boundary_layer.py`, `temporal/tendencies/boundary_layer.py` | **experimental, opt-in**; tested, but its closure and constants were derived for Earth. Without it, Rayleigh drag and dry adjustment do its work |
| Column physics + single-column radiative-convective model | `physics/column_model.py` | implemented, tested |
| PE coupling as a lagged stepper term, energy accounting | `temporal/column_coupling.py`, `temporal/semi_implicit.py` (`lagged_terms`) | implemented, tested |
| Latitude-dependent Rayleigh drag (SL09) | `temporal/tendencies/drag.py` | implemented; exercised by the coupled test, no dedicated test |
| Experiment driver, checkpoints, resume, CLI | `src/tropoi/run/radiative/` | implemented, tested at T9 |

`tropoi.physics` imports nothing else from `tropoi` (enforced by
`tests/test_layout.py`), so the radiation serves any future dynamical core.
With no `lagged_terms` the stepper is bit-for-bit what it was (tested), so the
dry and Held–Suarez experiments are unchanged.

### Gray versus real-gas: the line that must not blur

- **Gray radiation is a working, tested, coupled capability.** Optical depth
  is a prescribed function of pressure; there is no spectroscopy.
- **Real-gas radiation is an untested-on-real-data code path.** The
  correlated-k provider runs the same solver over (band × g) points and
  reproduces a line-by-line calculation of random Lorentz lines (§4). It has
  never been given a real k-table, has not been compared with any reference
  model (RRTMGP, SOCRATES, petitRADTRANS, exo_k, HARP), has no Rayleigh
  scattering, no continuum or collision-induced absorption, and combines
  gases only by adding k at equal g. It has not been run on the GPU or
  coupled to the dynamics. No planet's radiation is represented.
- **Update 2026-11-16: real longwave k-tables, development status.** The
  paragraph above describes the state before [OPACITY.md](OPACITY.md).
  Since then the provider has been given documented CO2 tables with
  collision-induced absorption (imported from ROCKE-3D SOCRATES spectral
  files), through the ordinary radiative configuration, on the GPU and
  coupled to the dynamics, for the two dry THAI compositions. What is
  still true: no comparison with an external radiation code or a
  line-by-line calculation, no Rayleigh scattering, development runs
  only, and a model top that does not hold up once stellar absorption is
  switched on. OPACITY.md §7 lists the gaps.

## 2. Conventions (column contract)

Index 0 is the top. `K` layers, `K + 1` interfaces; `p_{k+1/2} = sigma_{k+1/2}
p_s`, top interface at zero pressure. Fluxes are W m^-2, positive in their own
direction; `net = down − up`; a layer gains `net[k] − net[k+1]`; heating is
`g (net[k] − net[k+1]) / (c_p Δp)`, so the column integral of heating equals
`net_top − net_bottom` to round-off. Lower boundary: a surface (temperature,
emissivity, albedo) or `closed` (no surface: every downwelling watt is
returned upward; interior heat is deposited in the lowest layer, as in SL09).
Optics outside a k-table's (p, T) range raise an error unless clamping is
requested.

## 3. Tests run on this branch (2026-11-10, Windows, MX110, Python 3.12.12, CuPy 13.4.0)

Results are recorded in §9 after the final runs. New test files:

- `tests/test_radiation_twostream.py` (CPU, 6 tests)
- `tests/test_physics_columns.py` (CPU, 17 tests)
- `tests/test_radiation_kdist.py` (CPU, 6 tests)
- `tests/test_radiative_dynamical.py` (2 CPU, 10 GPU tests)

## 4. Radiative-transfer accuracy: what was actually compared

| Check | Reference | Measured |
| --- | --- | --- |
| Layer reflectance/transmittance, direct beam (3 closures) | SciPy collocation solution of the same two-stream ODEs | < 1e-9 (cases where the closure itself goes negative are skipped; the code clips them) |
| 6 scattering layers, linear sources, reflecting surface | same | < 1e-5 W m^-2 on fluxes of O(300) |
| Gray radiative equilibrium | analytic `σT⁴ = OLR(1+τ)/2` | net-flux error 4× smaller per doubling of K (second order) |
| SL09 solar flux | their closed form; general solver with diffuse incidence | 1e-14; Bond albedo 0.3433 (paper: 0.343) |
| Two-stream angular approximation | exact `1 − 2E₃(τ)` | worst-case flux-emissivity error 0.032 (D = 1.66), 0.087 (D = 2). **This is the method's own error and is not removed by anything here.** |
| Correlated-k, thermal, inhomogeneous column, 16 g/band | line-by-line of 300 random Lorentz lines, same solver | outgoing flux +0.17 %, surface down −0.25 % of in-band surface emission; heating within 3.1 % of its peak (0.3 % below the top three levels) |
| SL09 radiative-convective column | paper's statements | OLR 14.0 W m^-2 (paper: uptake 14.0); neutral below ~0.35–0.45 bar (paper: stable above ~0.5); temperature minimum at 0.15 bar (paper: tropopause ~0.15); 169 K at 1 bar |

None of these is a comparison with an independent *radiation model* on a real
atmosphere. Requirement 1 of the brief (accuracy against independent
references across documented conditions) is met only for the solver and the
gray formulas.

## 5. Dynamical-core applicability (no radiation involved)

Evidence: `docs/radiation/evidence/regimes.json`
(`python tools/radiation/regimes.py`, CPU) and
`docs/radiation/evidence/adiabatic_energy.json`
(`python tools/radiation/adiabatic_energy.py`, GPU).

| Planet preset | R, c_p (J/kg/K) | depth / radius | g change over depth | c_p spread over stated T range | top full level |
| --- | --- | --- | --- | --- | --- |
| earth | 287.0, 1003 | 0.009 | 1.8 % | 0.3 % | 50 Pa |
| mars | 191.2, 737 | 0.028 | 5.4 % | 21 % | 0.06 Pa |
| venus | 191.4, 1015 | 0.026 | 5.0 % | **45 %** | 4.6 Pa |
| titan | 303.4, 1069 | **0.096** | **16.7 %** | 0.03 % | 0.7 Pa |
| jupiter (100 bar) | 3593, 10930 | 0.003 | 0.7 % | 20 % | 500 Pa |

What this shows about the existing hydrostatic, shallow, constant-g,
constant-c_p core: constant c_p is a ≥ 20 % approximation on Mars, Jupiter and
Venus (45 %); the shallow, constant-gravity approximation is strained on
Titan. **Neither a variable-c_p thermodynamic equation nor a deep-atmosphere
core was implemented.** Non-ideal-gas effects at 100 bar were not quantified.

Tested (GPU, T9, 12 stretched levels): isothermal rest has exactly zero
tendency on Mars, Venus, Titan and Jupiter constants and grids; one-day
integrations on all five presets stay finite; the semi-implicit operator has
real gravity-wave speeds on every preset grid.

**Vertical grids.** A 100-bar hydrogen column with `τ ∝ p²` in
radiative-convective equilibrium:

| grid | levels | T at 1 bar (K) | levels above 1 bar |
| --- | --- | --- | --- |
| uniform σ | 30 / 60 / 120 | 125.2 / 132.0 / 157.0 | 0 / 1 / 1 |
| stretched (log σ, σ_top 1e-4) | 24 / 48 / 96 | 169.9 / 169.2 / 169.1 | 12 / 24 / 48 |

Uniform σ is not converged at 120 levels; the stretched grid is at 24. Each
preset therefore carries a stretched grid. What was *not* done: a convergence
study of the coupled 3-D model in the vertical, or any check of the stretched
grids against a stratospheric reference.

## 6. Energy: coupling closure and the hyperdiffusion finding

**Coupling closure (requirement 3, partly met).** The daily change of the
model's total energy (`global_energy`: enthalpy + kinetic + surface
potential) is compared with the flux-implied tendency accumulated by the
coupling.

| Run | flux-implied tendency | residual |
| --- | --- | --- |
| Jupiter SL09 physics, T21 L30, days 1–3 | −0.023 W m^-2 (OLR 14.05, absorbed 8.32, interior 5.7) | −2e-4 … −4e-5 W m^-2 |
| Gray dry Earth, T21 L25, days 1–30 | −134 → −9 W m^-2 | +0.07 … −0.03 W m^-2 |

Checkpoint/resume is bit-identical (tested). These are short runs with weak
flow; they show the bookkeeping is consistent, not that long, eddying runs
conserve energy.

With a stronger seed the same budget does **not** close on Jupiter: T9 L12,
1 m/s seed, one day, residual −0.058 W m^-2 with ∇⁸ against a kinetic-energy
loss of −0.059 W m^-2; with ∇⁸ off the residual is −0.003 W m^-2
(`test_with_hyperdiffusion_the_budget_residual_is_the_kinetic_energy_it_deletes`).

Startup step (fixed on 2026-11-11): up to `43cb3aa` the single RK4 startup
step applied the physics heating to the atmosphere but neither advanced the
slab nor entered the accumulated means. The coupling now advances the slab
and accumulates on every model step, so the accumulated time is the whole
run and the slab's heat change equals the accumulated surface flux to 1e-9
over a full day (tested). The long runs recorded below predate the fix; they
are missing one 1200 s slab step at day 0.

**Hyperdiffusion removes kinetic energy and does not return it as heat.**
One day, no physics, 5 m/s seeded rotational flow, T9 L12, total-energy
change as a fraction of the initial kinetic energy:

| preset | without ∇⁸ | with ∇⁸ (0.1 day at the cut) | with ∇⁸, W m^-2 |
| --- | --- | --- | --- |
| earth | −1.1 % | −2.9 % | −0.043 |
| mars | −1.0 % | −2.4 % | −0.0006 |
| titan | −0.0 % | −1.3 % | −0.20 |
| venus | −0.0 % | −1.2 % | −1.85 |
| jupiter (100 bar) | −1.7 % | **−89 %** | **−52** |

What is established: (a) switching ∇⁸ off removes the large Jupiter loss, so
∇⁸ is the sink; (b) the loss is independent of time step (600 vs 300 s), of
the RAW filter, of the vertical grid and of amplitude (5 vs 0.05 m/s give the
same fractions); (c) with Jupiter's rotation reduced 100× the flow keeps
98 % of its kinetic energy and nothing reaches degrees above 6, whereas at
full rotation 10–50 % of the kinetic energy sits above degree 6 within hours.
A deep column makes any such loss large in W m^-2 because the reservoir is
large.

What is **not** established: the mechanism in (c) (unresolved equatorial
deformation scale) is a hypothesis consistent with those three measurements;
it was not tested by a resolution sweep. Without ∇⁸, 18–27 % of the kinetic
energy still disappears from the kinetic term in a day while total energy
changes by ≤ 1.7 %. That transfer and the residual are attributed below.

Consequence: without frictional heating, a coupled energy budget shows a
residual equal to what the momentum sinks remove.

### Attribution by operator (2026-11-11, `tools/radiation/energy_attribution.py`)

The same one-day experiment, with the change of total energy split by
operator: for an operator with tendency D(X), the centred difference of
`global_energy` along D is its instantaneous energy rate, and its integral
over the run is what that operator contributed. All numbers are fractions of
the initial kinetic energy; evidence in `evidence/energy_attribution.json`.

Without ∇⁸:

| preset | kinetic change | integrated conversion by the adiabatic operator | total change by the adiabatic operator | total change, dt = 600 / 300 / 150 s | dt = 600 s, RAW filter off |
| --- | --- | --- | --- | --- | --- |
| earth | −0.267 | −0.263 | 0.0000 | −0.0110 / −0.0038 / −0.0015 | −0.0055 |
| mars | −0.177 | −0.176 | 0.0000 | −0.0096 / −0.0036 / −0.0015 | −0.0039 |
| jupiter | −0.181 | −0.169 | +0.0005 | −0.0172 / −0.0078 / −0.0036 | −0.0029 |

Two things this establishes. (i) The kinetic energy that leaves the kinetic
term is the conversion term of the spatial operator, which changes total
energy by at most 5 × 10^-4: it is transferred to enthalpy by the
discretised equations, not lost. (ii) The −1 to −2 % residual is not in the
spatial operator: it shrinks faster than linearly with the time step and by
a half (Earth) to five sixths (Jupiter) when the Robert–Asselin–Williams
filter is switched off, so it belongs to the time integration. Its split
between the filter, the adjustment of the seed and the startup step is
measured in "The time-stepping residual, split" below.

With ∇⁸ (0.1 day at the cut), and with `frictional_heating`:

| preset | ∇⁸ on momentum | ∇⁸ on temperature | heating returned | total change without / with heating | left to time stepping |
| --- | --- | --- | --- | --- | --- |
| earth | −0.0148 | −0.0039 | +0.0187 | −0.0293 / −0.0106 | −0.0106 |
| mars | −0.0129 | −0.0022 | +0.0151 | −0.0244 / −0.0093 | −0.0093 |
| jupiter (100 bar) | −0.777 | −0.109 | +0.886 | −0.893 / −0.0067 | −0.0069 |

The ∇⁸ sink has two parts: kinetic energy removed from vorticity and
divergence, and enthalpy removed by the diffusion of temperature along
sigma surfaces, which is not weighted by surface pressure and so changes
the mass-weighted mean (a seventh of the total on Jupiter here).

### Frictional heating (opt-in, 2026-11-11)

`frictional_heating` (configuration field and
`--frictional-heating / --no-frictional-heating`; on in the presets since
2026-11-13, off as the field default, and left out of the canonical
configuration when off so existing hashes are unchanged) adds `MomentumSinkHeating`
(`temporal/tendencies/drag.py`) as an explicit term: `Q = −V·dV / c_p` for
the wind tendency dV of the drag and the hyperdiffusion, plus a horizontally
uniform correction per level that cancels the enthalpy change of the
temperature diffusion. Instantaneously it returns exactly what the sinks
remove (table above: 0.886 of 0.886); over a run the balance holds to the
time-stepping error.

Two acceptance criteria were written into the tests before their first run
and were not changed:

| test | criterion | measured |
| --- | --- | --- |
| adiabatic Jupiter T9, ∇⁸ on, heating on | total change within 5 % of the ∇⁸ loss of the change without ∇⁸ | −0.0067 against −0.0172 without ∇⁸ and −0.893 with |
| coupled Jupiter T9, ∇⁸ on, heating on | residual below the 5 × 10^-3 W m^-2 bound the coupling meets with ∇⁸ off | 5.7 × 10^-4 W m^-2 (0.058 without heating) |

The first version of the term failed both (coupled residual 0.016 W m^-2):
it was a lagged term evaluated at the old time level and did not return the
temperature-diffusion part. The attribution above located both defects; the
criteria were kept.

Limits: the local heating is not sign-definite for a scale-selective
diffusion; the time-stepping residual is not returned; the option has been
exercised on the two gray presets only.

### Long runs completed on 2026-11-11 (commit `b2b8ea2`, MX110)

Both presets were run to completion by the repository owner from a clean
tree. Records, a summary and a figure for each are in
`evidence/earth-gray-dry-T21L25-300d/` and `evidence/jupiter-sl09-T21L30-200d/`
(`summary.json` is produced by `tools/radiation/summarize_run.py`). These
are gray-radiation runs at T21; neither is a reproduction of a published
benchmark.

**Dry gray Earth, T21 L25, 300 days.** The flow spins up between days 30 and
100 (kinetic energy 0.05 → 1.6 MJ m^-2) and is statistically steady
afterwards. Means over days 201–300 (± standard deviation of daily values):

| quantity | value |
| --- | --- |
| absorbed stellar / OLR / TOA net down | 234.60 / 230.38 ± 0.60 / +4.22 W m^-2 |
| sensible heat flux, surface net | 126.6 ± 5.6, −0.1 ± 5.2 W m^-2 |
| mean surface temperature | 301.39 ± 0.19 K |
| kinetic energy, max \|u\| | 1.38 ± 0.06 MJ m^-2, 64 ± 5 m s^-1 |
| energy-budget residual | **−5.10 ± 0.42 W m^-2** (largest single day: −12.1 on day 62) |
| mean surface pressure drift over 300 days | −1.1 × 10^-6 |

Zonal means over days 151–300 (150 daily samples): westerly jets of 28.2 and
27.4 m s^-1 at 19°N and 25°S, σ = 0.34; lowest-level temperature 310 K at the
equator and 241–242 K at the poles; lowest-level eddy heat flux peaking at
38 K m s^-1 near 42–47° in both hemispheres. The two hemispheres differ by up
to 16 % of the peak wind in this 150-day mean, so it is not a converged
climatology. The model has no boundary-layer diffusion or surface stress, so
these numbers are not comparable with Frierson et al. (2006).

**Where the Earth residual goes (measured).** For each of the 11 saved states
of days 200–300 the tool evaluates the rate at which each momentum sink
changes `global_energy`, as a centred difference along that operator's own
tendency:

| sink | kinetic | enthalpy | total (W m^-2) |
| --- | --- | --- | --- |
| Rayleigh drag (σ > 0.7, 1 day^-1) | −2.42 | 0 | −2.42 |
| ∇⁸ hyperdiffusion (all prognostic rows) | −2.70 | +0.15 | −2.54 |
| both | | | **−4.96 ± 0.12** (standard error of 11 states) |

The residual over the same 100 days is −5.10 W m^-2, leaving −0.14 W m^-2
unaccounted, about one standard error of the sampled sinks. So in this run
the budget residual is the kinetic energy that drag and ∇⁸ remove and the
model does not return as heat, to within the sampling of that measurement.
Two things follow directly from the numbers: the steady state balances at the
top of the atmosphere with +4.2 W m^-2 net absorption (OLR is lower than the
absorbed flux by about the size of the sink), and the sink is 2 % of the
radiative throughput. Limits of this statement: the sinks are sampled every
10 days against a daily-mean residual; the hyperdiffusion rate is the
continuous `-r X` form rather than the stepper's centred factor; no
term-by-term kinetic-energy budget (conversion, advection) was computed, so
the −1 to −2 % adiabatic residual of the table above is still unexplained.

**Jupiter gray (Schneider–Liu parameters), T21 L30 uniform σ to 3 bar, 200
days.** The run is stable and its budget closes: residual −1.3 × 10^-6 W m^-2
against measured sinks of −1.1 × 10^-6 W m^-2, OLR 14.047 W m^-2 against
8.324 absorbed + 5.7 interior (a steady −0.023 W m^-2 imbalance present from
day 1), surface-pressure drift −1.9 × 10^-10. **It has not spun up a
circulation**: after 200 days max \|u\| is 1.0 m s^-1 and kinetic energy is
still growing (16 J m^-2 at day 20, 89 at day 100, 321 at day 200); the
100-day zonal mean shows 0.8 m s^-1 at 64° in the top level and no jets. This
is a long stability and bookkeeping check of the surface-less configuration,
nothing more. The uniform grid puts one level above the radiative-convective
tropopause, so the stratosphere is not resolved. Because the flow is far
weaker than in the T9 experiment above (1 against 5 m s^-1, in 3 against
100 bar), this run says nothing about the ∇⁸ loss at realistic Jovian wind
speeds.

Measured speed over the whole runs: 0.50 s/step (Earth, 21,600 steps) and
0.55 s/step (Jupiter, 14,400 steps).

### Controlled comparison: the same Earth run with frictional heating

Criterion written before the run was started (commit that adds
`frictional_heating`): the 300-day dry gray Earth preset is repeated with
`--frictional-heating` and nothing else changed in the configuration. It
passes if the mean energy-budget residual over days 201–300 is below
0.5 W m^-2 in magnitude (a tenth of the 5.10 W m^-2 of the run without it).
The top-of-atmosphere balance, surface temperature and jets are reported
next to the first run's, not judged. The code also differs from the first
run's by the startup-step fix (the slab is advanced one extra step at the
start), which is not expected to matter after spin-up.

**Result (run completed 2026-11-12, commit `d38d2a3`, MX110, configuration
`748cec4b…`; evidence in `evidence/earth-gray-dry-heated-T21L25-300d/`).**
The criterion is met: the mean residual over days 201–300 is
−0.002 W m^-2.

| days 201–300, mean ± standard deviation of daily values | without heating (`b2b8ea2`) | with heating (`d38d2a3`) |
| --- | --- | --- |
| energy-budget residual, W m^-2 | −5.10 ± 0.42 | −0.002 ± 0.025 |
| largest single-day residual in the whole run, W m^-2 | 12.1 | 0.37 |
| TOA net down, W m^-2 | +4.22 ± 0.60 | −0.59 ± 0.55 |
| OLR, W m^-2 (absorbed 234.60) | 230.38 | 235.19 |
| mean surface temperature, K | 301.39 ± 0.19 | 302.65 ± 0.11 |
| kinetic energy, MJ m^-2 | 1.378 ± 0.058 | 1.376 ± 0.059 |
| max \|u\|, m s^-1 | 64 ± 5 | 62 ± 5 |
| westerly jets, north / south (150-day zonal mean), m s^-1 | 28.2 at 19° / 27.4 at 25° | 26.0 at 25° / 28.0 at 25° |
| surface-pressure drift over 300 days | −1.1 × 10^-6 | −1.2 × 10^-6 |

With the heating the budget closes, the top-of-atmosphere imbalance of
+4.2 W m^-2 is replaced by −0.6 W m^-2 (about one standard deviation of the
daily values from zero), and the surface is 1.3 K warmer. Kinetic energy and
jet strength are the same within their day-to-day spread. Not done for this
run: the per-state measurement of the sinks and of the heating
(`summarize_run.py` was run with `--no-sinks`). The comparison is with one
realisation of each run, and it is not strictly single-variable because of
the startup-step fix noted above.

This run used the per-level (unbatched) heating term. The batched version
committed afterwards (`814bcf8`) is equivalent to round-off but has not been
used for a long run.

### The same heated runs on a Colab Tesla T4 (2026-11-11/12, commit `d38d2a3`)

Run by the repository owner from a clean clone of `d38d2a3` with the
checkpoints on Google Drive (CuPy 14.0.1, Python 3.13, Linux); evidence in
`evidence/earth-gray-dry-heated-T21L25-300d-colab/` and
`evidence/jupiter-sl09-heated-T21L30-200d-colab/`, each with the pilot's
timing record. See the [Colab notebook](../../notebooks/radiative_colab_pilot.ipynb)
and [pilot script](../../tools/colab/radiative_pilot.py) for the launch and
checkpoint workflow.
The [evidence index](evidence/README.md) maps the summaries to the preserved
run capsules.

| | Earth heated, T4 | Earth heated, MX110 | Jupiter heated, T4 |
| --- | --- | --- | --- |
| configuration | `748cec4b…` | `748cec4b…` | `0d029212…` |
| reached | day 300 | day 300 | day 200 |
| resumes from a checkpoint | 1 (day 10) | 0 | 2 (days 1 and 10) |
| first to last event | 1.46 h | 5.59 h | 1.08 h |
| median wall time per 10 days | 157 s | 672 s | 189 s |
| pilot, s/step all inclusive | 0.225 | – | 0.269 |
| pilot, `nvidia-smi` GPU utilisation (mean) | 36 % | – | 36 % |

Earth took 1 h 27 min on the T4 and 5 h 35 min on the MX110, a factor of
3.8 in elapsed time. The T4 figure includes 8 min 52 s from the pilot's
final checkpoint to resumption. The local run briefly shared its GPU with
short tests. The ratio of median times per 10 simulated days is 4.3. The
pilot timed days 1–10 for Earth and 2–10 for Jupiter. The event logs do not
show whether the resumes were made in a fresh runtime. Both T4 runs used
the unbatched heating term.

**Earth is a second realisation of the same configuration on different
hardware.** Daily global energy agrees with the local run to round-off for
about 30 days (relative differences of 1e-16 to 1e-15; 4e-11 by day 60),
after which the trajectories diverge. Scalar means are over days 201–300.
Jet peaks come from the 150-sample zonal means.

| | T4 | MX110 |
| --- | --- | --- |
| energy-budget residual, W m^-2 | −0.0019 ± 0.027 | −0.0016 ± 0.025 |
| TOA net down, W m^-2 | −0.91 ± 0.55 | −0.59 ± 0.55 |
| mean surface temperature, K | 302.61 ± 0.18 | 302.65 ± 0.11 |
| kinetic energy, MJ m^-2 | 1.391 ± 0.061 | 1.376 ± 0.059 |
| westerly jets, north / south, m s^-1 | 26.6 / 26.9 | 26.0 / 28.0 |

Both runs meet the 0.5 W m^-2 criterion. Their mean surface temperatures
differ by about 0.04 K, and both are about 1.2–1.3 K warmer than the single
unheated run. Mean TOA net flux differs by 0.32 W m^-2 between the two heated
runs. The jet values are descriptive comparisons from the available runs.

**Jupiter is the first long heated run without a surface.** Over days
101–200 the budget residual is −1.8 × 10^-7 W m^-2 against −1.3 × 10^-6 in
the unheated run, and the largest single-day residual falls from
2.3 × 10^-4 to 5.6 × 10^-5 W m^-2. The flow is the same as without heating
(kinetic energy about 16, 89 and 321 J m^-2 at days 20, 100 and 200).
Peak absolute zonal wind is about 1.04 m s^-1 over days 101–200, and no
jets develop. This checks energy bookkeeping in the surface-less,
weak-flow configuration.

### Acceptance criteria and supported regimes (proposed 2026-11-12)

These replace "regression envelope" as the statement of what a coupled run
must show. They were written after the runs above existed, so for those runs
they are a record and not a prediction; they are the bar for later runs.
`tests/test_radiation_evidence.py` applies them to the committed evidence.

With F the radiative throughput (absorbed stellar flux plus interior heat
flux), a run meets the energy criteria when:

| | criterion | why this size |
| --- | --- | --- |
| A1 | it reaches its configured last day | |
| A2 | \|mean budget residual over the last 100 days\| ≤ 10^-3 F | the unheated Earth run misses it by a factor of 22 and shifts its top-of-atmosphere balance by 4 W m^-2; the heated runs meet it with a margin of more than 100 |
| A3 | largest single-day \|residual\| ≤ 10^-2 F | bounds the spin-up transient (12.1 W m^-2 unheated, 0.37 heated, of 234.6) |
| A4 | \|relative drift of mean surface pressure\| ≤ 10^-5 | mass; the runs show 10^-6 and 10^-10 |

| run | A2: residual / F | A3: peak / F | A4 | meets |
| --- | --- | --- | --- | --- |
| Earth heated, MX110 | 7 × 10^-6 | 1.6 × 10^-3 | 1.2 × 10^-6 | yes |
| Earth heated, T4 | 8 × 10^-6 | 1.6 × 10^-3 | 1.3 × 10^-6 | yes |
| Jupiter heated, T4 | 1.3 × 10^-8 | 4 × 10^-6 | 1.9 × 10^-10 | yes |
| Earth unheated | 2.2 × 10^-2 | 5.2 × 10^-2 | 1.1 × 10^-6 | **no** (A2, A3) |
| Jupiter unheated | 9 × 10^-8 | 1.6 × 10^-5 | 1.9 × 10^-10 | yes, because its winds stay below 1 m s^-1 |

Supported by this evidence, and nothing wider:

- gray radiation only, with dry convective adjustment;
- T21, the two presets' vertical grids, dt = 1200 s, ∇⁸ with 0.1 day at the
  cut, RAW filter 0.1 / 0.53, centred damping;
- a slab surface with bulk sensible exchange and Held–Suarez drag (Earth), or
  a closed bottom with interior heat and latitude-dependent drag (Jupiter to
  3 bar);
- `frictional_heating` **on** for any run whose energy budget or
  top-of-atmosphere balance is to be interpreted (the presets' default since
  2026-11-13). With it off, an eddying run fails A2 and A3.

Not supported, because not shown: other resolutions and time steps; deep
(100 bar) columns in a coupled run; real-gas radiation; a run with strong
flow on a fast rotator (the 100-bar T9 measurement was adiabatic and one day
long); the time-stepping residual, which the heating does not return.

Default (changed 2026-11-13, below): the presets now turn
`frictional_heating` on, and the unheated evidence stays reachable by name
with `frictional_heating=False`, hash for hash.

**The controlled comparison of this slice** is the pair of 300-day dry gray
Earth runs, without and with frictional heating, judged by A2 as written
before the heated run started (0.5 W m^-2, which is 2 × 10^-3 F), with the
T4 run as a second heated realisation. Model differences between the pair:
frictional heating, and the startup-step fix (one 1200 s slab step at day
0). The second is not controlled for; removing it needs one more unheated
300-day run at the current code. No comparison with a published model is
part of this slice (§7).

### The time-stepping residual, split (2026-11-13)

`tools/radiation/time_stepping_residual.py` repeats the adiabatic Earth
experiment of the attribution table (T9 L12, 5 m/s seed, ∇⁸ off) for three
days with the total energy recorded at every step. Total-energy change as a
fraction of the initial kinetic energy (evidence in
`evidence/time_stepping_residual.json`):

| variant | day 1 | day 2 | day 3 |
| --- | --- | --- | --- |
| dt 600 s, RAW ν 0.1, α 0.53 (as above) | −0.0110 | −0.0044 | −0.0044 |
| RAW filter off | −0.0055 | +0.0005 | +0.0002 |
| RAW α = 0.5 | −0.0064 | +0.0004 | −0.0000 |
| dt 300 s | −0.0038 | −0.0023 | −0.0022 |
| lagged damping placement | identical to the first row | | |

The RK4 startup step changes the total energy by 7 × 10^-9 of the kinetic
energy, so it is not part of the residual. What remains has two parts:

1. **A steady loss from the filter's α.** It persists from day to day,
   halves with the step (first order), and disappears with the filter off
   or with α = 0.5. With α > 0.5 the RAW filter damps the physical mode
   slightly; that is the reason α = 0.53 is chosen (Williams 2009), so this
   is the designed behaviour of the scheme, not a defect.
2. **A one-time loss in the first hours.** With the filter off the energy
   drops by about 0.009 within four hours, then oscillates (±0.002 of the
   kinetic energy, gravity-wave time scales) about a level that no longer
   trends. Between
   600 s and 300 s the day-1 excess over the steady rate falls from
   0.0066 to 0.0016 (about dt²). This fits the semi-implicit scheme's
   O((ω dt)²) distortion of the gravity waves radiated while the unbalanced
   rotational seed adjusts (ω dt ≈ 0.3 for the fastest T9 mode at 600 s).
   That mechanism is consistent with the scaling but was not isolated
   further.

**Consequence for the long runs.** Neither part is visible at the precision
of the heated 300-day Earth run, whose residual over days 201–300 is
−0.002 ± 0.025 W m^-2 (all numerical sinks included). That bounds the
time-stepping residual of the T21, dt = 1200 s production configuration
at below about 10^-4 of the radiative throughput. It no longer needs to be
returned to interpret those runs. The bound is specific to that
configuration.

### Frictional heating becomes the preset default (2026-11-13)

**Defect.** The shipped presets and the reproduce commands of §9 produced
the unheated formulation. The repository's own criteria (A2, A3) reject it
for an eddying run, which shifted the Earth top-of-atmosphere balance by
4 W m^-2 and the surface by −1.3 K. Since this change the presets turn the
heating on.

**Identities preserved.** The configuration field default stays `False`, so
configuration files written before the option existed (no
`frictional_heating` key) still load as the unheated experiment with their
recorded hash. Checkpoints written by those runs are therefore not
reinterpreted. Each preset's default experiment id now follows the heating
(`…-heated-…` when on), which makes every recorded run reachable by name:

| call | config_sha256 | recorded run |
| --- | --- | --- |
| `earth_gray_dry()` / `--preset earth-gray-dry` | `748cec4b…` | `earth-gray-dry-heated-T21L25-300d` (MX110 and T4) |
| `earth_gray_dry(frictional_heating=False)` / `--no-frictional-heating` | `e31ae183…` | `earth-gray-dry-T21L25-300d` |
| `jupiter_schneider_liu()` | `0d029212…` | `jupiter-sl09-heated-T21L30-200d-colab` |
| `jupiter_schneider_liu(frictional_heating=False)` | `80f280d2…` | `jupiter-sl09-T21L30-200d` |

Tests pin all four hashes to the committed `config.json` files. One
behaviour does change: `--preset earth-gray-dry --frictional-heating`
without `--experiment-id` used to mean the heated configuration under the
unheated id (`7aa7c3fa…`). No recorded run used it, and it now resolves to
`748cec4b…`. A run directory created that way is refused (different hash)
rather than mixed. Resuming across commits was already refused.

**Runtime budget (measured before launching, MX110, simulated days 1–3,
driver sampling included).** The heated Earth preset takes 0.67 s/step and
the unheated one 0.65 s/step, about 4.0 and 3.9 h per 300 days. The batched
heating term (`814bcf8`) costs about 3 % of a step. The unbatched term of
the recorded heated run took about 0.43 s of its 0.93 s/step.

**Controlled comparison (criteria fixed before either run starts).** Two
300-day runs of the Earth preset from the same commit and machine, with
only the heating flag different:

- R1: `--preset earth-gray-dry` (heated, `748cec4b…`);
- R2: `--preset earth-gray-dry --no-frictional-heating` (`e31ae183…`).

| | criterion | what it tests |
| --- | --- | --- |
| C1 | R1 meets A1–A4 | the new default produces an interpretable run |
| C2 | R2 meets A1 and A4 and fails A2 and A3 | the defect is reproduced at the current code |
| C3 | the R2 mean residual over days 201–300 is within 0.5 W m^-2 of −5.10 | the startup-step fix does not matter after spin-up; this removes the confound of the earlier pair |
| C4 | the R1 mean residual is ≤ 0.5 W m^-2 in magnitude, and the R1 mean surface temperature is within 0.3 K of 302.65 K | the batched heating term behaves like the unbatched one over a long run |

The surface temperature, the top-of-atmosphere balance and the jets of R1
minus R2 are reported, not judged.

**Result (2026-11-13; both runs from `d376c67`, clean tree, on one Colab
NVIDIA L4, CuPy 14.0.1, no resumes, 37 and 30 min; evidence in
`evidence/earth-gray-dry-heated-T21L25-300d-d376c67-l4/` and
`evidence/earth-gray-dry-T21L25-300d-d376c67-l4/`).** All four criteria are
met, unchanged. `tests/test_radiation_evidence.py` checks them against the
committed summaries.

| | criterion | measured | verdict |
| --- | --- | --- | --- |
| C1 | R1 meets A1–A4 | residual −0.0016 W m^-2 (A2 bound 0.23), peak 0.37 on day 62 (A3 bound 2.35), p_s drift −1.2 × 10^-6 | met |
| C2 | R2 meets A1, A4; fails A2, A3 | residual −5.23, peak 11.94 on day 62, p_s drift −1.2 × 10^-6 | met |
| C3 | R2 within 0.5 of −5.10 | −5.23 (difference 0.13) | met |
| C4 | \|R1\| ≤ 0.5; R1 Ts within 0.3 K of 302.65 K | −0.0016; 302.652 K (difference 0.002 K) | met |

Days 201–300, mean ± standard deviation of daily values (jets from the
150-day zonal means):

| | R1 heated | R2 unheated | R1 − R2 |
| --- | --- | --- | --- |
| energy-budget residual, W m^-2 | −0.0016 ± 0.028 | −5.23 ± 0.43 | |
| measured sinks (drag + ∇⁸, 11 states), W m^-2 | −5.07 ± 0.10 | −5.15 ± 0.12 | |
| TOA net down, W m^-2 | −0.61 ± 0.58 | +4.30 ± 0.48 | −4.91 |
| OLR, W m^-2 (absorbed 234.60) | 235.21 | 230.30 | +4.91 |
| mean surface temperature, K | 302.65 ± 0.14 | 301.25 ± 0.17 | +1.40 |
| kinetic energy, MJ m^-2 | 1.389 ± 0.054 | 1.383 ± 0.073 | +0.006 |
| westerly jets north / south, m s^-1 | 27.2 / 28.0 at 25° | 27.9 / 27.4 at 25° | |

What this establishes, with one realisation of each:

- **The sinks are the whole unheated residual.** In R2 they are −5.15 ±
  0.12 W m^-2 against a −5.23 residual, which leaves −0.08 (under one
  standard error). In R1 sinks of the same size are present, and the
  heating returns all but 0.0016 W m^-2 of them.
- **The heating effect, isolated.** Between runs of the same code, machine
  and seed, the only change is the heating. It moves the TOA balance by
  −4.9 W m^-2 to within one standard deviation of zero and warms the
  surface by 1.4 K. Kinetic energy and jets are unchanged within their
  spread.
- **The startup-step fix is immaterial after spin-up.** R2 matches the
  2026-11-11 unheated run (−5.10, 301.39 K, MX110) within its day-to-day
  spread.
- **The batched heating term now has long-run evidence.** R1 reproduces
  the unbatched MX110 run (302.654 K, −0.002 W m^-2) to 0.002 K.

Not established: anything about other resolutions, time steps or
presets, and anything about a single heated run's climate beyond the
second decimal of these means. The L4 is a third device. The trajectories
of the three heated runs are different realisations, not bitwise
repetitions.

## 7. Published comparisons: verified, and where each stands

All four references were read (protocol numbers in the docstrings cite them).

| Reference | Establishes | Needs beyond what exists | Status |
| --- | --- | --- | --- |
| Schneider & Liu 2009 (Jupiter, gray, interior heat, T213) | coupled gray radiation + convection + drag without a surface | T213 and > 28,000 days; drag shoulder shape unspecified in the paper | column structure and energy balance reproduced (§4). A 200-day T21 run completed (§6) with a closed budget but winds below 1 m s^-1: **no jets, not a reproduction**. Their runs are T213 and tens of thousands of days; T21 cannot resolve their jets in any case. |
| Frierson, Held & Zurita-Gotor 2006 (dry limit) | gray radiation + slab + boundary layer with eddies | T85+ and a run with their boundary layer (implemented since, experimental) | radiation, slab, bulk flux and boundary layer implemented; no dry-limit comparison has been made. A 300-day T21 run completed (§6; `evidence/earth-gray-dry-T21L25-300d/`) and shows a steady eddying circulation, but it is a different model from theirs and is not a comparison. The earlier record `evidence/earth-gray-dry-T21L25-partial/` is the first 30 days of an earlier development run made before the first commit of this branch. |
| THAI Ben 1 / Ben 2 | N2 vs CO2 real-gas, tidally locked; inter-model spread 7 K / 6 K in surface temperature, fluxes within 5 % | real-gas RT with CO2 CIA and far wings, boundary layer, soil | proposed; blocked on opacity data |
| HARP Jupiter | real-gas column heating/cooling; their correlated-k vs line-by-line agree within 10 % | HITRAN lines, H2–H2/H2–He CIA, Moses profiles | proposed; blocked on opacity data |

## 8. External software and execution strategy

Investigated, not integrated: pyRTE-RRTMGP (conda for Linux/macOS only;
Earth-only gas optics), SOCRATES (Fortran, Unix build, BSD-3; has Mars
spectral files via ROCKE-3D), petitRADTRANS 3 (needs a Fortran toolchain on
Windows; opacities downloaded on demand), exo_k (pure Python; reads ExoMol and
other k-tables; the most direct source of real tables for `KTable`). None was
installed: no package or opacity file was downloaded in this session. The
architecture does not depend on that choice: a real table enters as a
`KTable` and an external model enters as an independent reference in tests.

Performance (MX110, 2 GB): T21 L30 Jupiter 0.52–0.56 s/step, of which one
dynamics tendency 0.37 s and one gray physics call 0.10 s; T21 L25 Earth
0.50 s/step. No real-gas timing exists, so **the value of neural
acceleration is unmeasured**; with gray radiation the physics is ~18 % of a
step and `radiation_interval` already reduces it.

## 9. Reproduce

These commands use presets and the model-specific radiative launcher. They
regenerate the runs below, but they are not canonical invocations in the
sense of the [reproducibility policy](../REPRODUCIBILITY.md)
([audit](../validation/REPRODUCIBILITY-AUDIT.md)).

The `column` command solves its column on the CPU, with the native CPU
radiation library. Build it once per checkout with GCC or Clang
(`pip install -e .`, or `python setup.py build_ext --inplace` for a checkout
used with `PYTHONPATH=src`); without it the command refuses (exit status 2)
with these instructions. A GPU `run` does not need it: the initial column of
the Jupiter preset is solved on the GPU.

```bash
python -m pytest tests/test_radiation_twostream.py tests/test_physics_columns.py tests/test_radiation_kdist.py tests/test_radiative_dynamical.py
python tools/radiation/regimes.py
python tools/radiation/adiabatic_energy.py
python tools/radiation/energy_attribution.py
python tools/radiation/time_stepping_residual.py
python -m tropoi.run.radiative column --preset jupiter-schneider-liu
# the presets (frictional heating on): 0d029212… and 748cec4b…
python -m tropoi.run.radiative run --preset jupiter-schneider-liu --days 200 --run-dir runs/radiative/jupiter-sl09-heated-T21L30
python -m tropoi.run.radiative run --preset earth-gray-dry --days 300 --run-dir runs/radiative/earth-gray-dry-heated-T21L25
# the unheated runs recorded on 2026-11-11: 80f280d2… and e31ae183…
python -m tropoi.run.radiative run --preset jupiter-schneider-liu --no-frictional-heating --days 200 --run-dir runs/radiative/jupiter-sl09-T21L30
python -m tropoi.run.radiative run --preset earth-gray-dry --no-frictional-heating --days 300 --run-dir runs/radiative/earth-gray-dry-T21L25
python tools/radiation/summarize_run.py runs/radiative/earth-gray-dry-T21L25 --name earth-gray-dry-T21L25-300d
python tools/radiation/summarize_run.py runs/radiative/jupiter-sl09-T21L30 --name jupiter-sl09-T21L30-200d
```

The committed evidence was produced from run directories suffixed `-b2b8ea2`
(config hashes `e31ae183…` Earth, `80f280d2…` Jupiter; full values in each
`config.json`). Saved states and checkpoints are not committed.

Dependencies are unchanged (`requirements.txt`; SciPy is used by the tests).
Run configurations are hashed (`config_sha256`) and stored with the commit in
each run's `config.json`.

Test results for this commit are in [TEST_RESULTS.md](TEST_RESULTS.md).

## 10. Next steps, in order

1. Obtain real k-tables (needs a decision on downloads: exo_k + ExoMol/HITRAN
   CIA) and compare `CorrelatedKLongwave` with an independent model for one
   Earth and one CO2 case; add Rayleigh, continua, CIA, gas overlap.
   (Partly done 2026-11-16, [OPACITY.md](OPACITY.md): longwave CO2 tables
   with CIA for the two dry THAI compositions, configured and coupled,
   and stellar absorption as an option. Still open: the independent
   model, Rayleigh, a sponge for the model top.)
2. A resolution sweep for the Jupiter ∇⁸ loss. (Done 2026-11-13: heating
   is the preset default, the time-stepping residual is split, and the
   controlled R1/R2 comparison met C1–C4.)
3. A Jupiter run long and fine enough to develop a circulation (the 200-day
   T21 run does not), on a stretched grid that resolves the stratosphere.
4. (Done: boundary-layer diffusion and surface stress, experimental and opt-in. The THAI presets use
   them; new planetary experiments need not.)
5. Variable c_p(T) (Venus, Mars, giant planets); assess a deep-atmosphere
   core for Titan.
