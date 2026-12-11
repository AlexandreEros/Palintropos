# Practical guide: running the existing Palintropos experiments through `tropoi`

Main at `2537a5a`. Set up with `source ~/palintropos-lab/env.sh`. Every `tropoi` command below
was at least **resolved** (`tropoi inspect` or `--show-config`). Commands marked ▶ were also
**executed** as smoke tests (results in [SMOKE-TESTS.md](SMOKE-TESTS.md)). Your own documents
live in `experiments/` and are found by name through `TROPOI_EXPERIMENT_PATH`.

## 0. How the interface is organised (read this first)

There is one declarative interface: an **experiment document** (TOML or JSON) with the
sections `planet`, `orbit`, `star`, `atmosphere`, `surface`, `terrain`, `initial`, `physics`,
`discretization`, `integration`, `time`, `termination`, `output` and `provenance`. A `model`
key chooses the equations: `bve`, `swe`, `pe`, `held_suarez`, `radiative` or `airless`.

- `tropoi run NAME|FILE`, `tropoi inspect NAME|FILE` and `tropoi list experiments` resolve
  through the same catalogue. A built-in name, one of your own names, or a path all work the
  same way.
- `--set section.key=VALUE` overrides one value. The value is read as TOML, so strings need
  inner quotes: `--set time.duration='"10 d"'`. `--duration X` is shorthand for
  `time.duration`.
- `extends = "other"` (a name, or a path relative to the document) merges this document's
  tables over another one, key by key. **A key cannot be deleted through `extends` or `--set`.**
  To remove a section (for example a `[terrain]`), write a separate document without it.
- A key the chosen model does not use is an error (`the radiative model does not use:
  terrain.kind`), so a typo or a misplaced quantity never passes silently.
- `tropoi inspect X` prints the fully resolved configuration, defaults included, and the
  run directory it would use. `--json` gives the same as data. Neither needs CUDA.

**Built-in definitions are documents, not code paths.** Each one is a TOML file in
`src/tropoi/run/experiment/definitions/`. It resolves through the same per-model resolver
(`src/tropoi/run/experiment/models.py`) as your documents, into the same solver. Some
caveats still apply:

- **Per-model adapters.** Each resolver still hands the document to an older configuration
  class (`HeldSuarezConfig`, `RadiativeConfig`, ...), labelled "temporary migration adapters".
- **No shared components on main.** Planets, stars, materials and opacity tables cannot be
  defined once and referenced by name. The numbers are copied into each document. The only
  reuse mechanisms are `extends` and `atmosphere.composition` (a named mixture of
  `tropoi.physics.composition`). Named components come with PR #119 (open, not on main).
- **Scenario names that own physics.** A few names fix several ingredients at once: the BVE/SWE/PE
  `initial.scenario`, and radiative `physics.*` process tables with a `kind`. The main case is
  SWE `williamson5`, which owns its mountain, fluid depth and planet constants (section 3).
- **Fixed 86 400 s days in time keys.** Held–Suarez and radiative count `time.duration`,
  `spinup`, checkpoint, state and statistics intervals, and `--until`, in whole days of
  86 400 s. Their `integration.step` must divide 86 400 s. Units are `s`, `min`, `h`, `d`;
  there is no `rot` or `orbit` unit on main. BVE/SWE/PE accept any duration.

---

## 1. Held–Suarez

### The passing run 002 versus the built-in `held-suarez`

Machine comparison of `tropoi inspect … --json` with the capsules' `config.json`
(`tools/compare_config.py`):

| Configuration | vs `hs-T42L20-prod-001` (failed B2) | vs `hs-T42L20-prod-002` (passed A/B/C) |
| --- | --- | --- |
| built-in `held-suarez` | **identical** (only `experiment_id` differs) | `dt` 900 vs 720 s; `damping_scheme` lagged vs centred |
| `held-suarez --set integration.step='"720 s"' --set integration.damping_scheme='"centred"'` | — | **identical** (only `experiment_id`) |
| `experiments/hs-T42L20-prod-002.toml` (every recorded value written out) | — | **identical** (only `experiment_id`) |

So **`tropoi run held-suarez` runs the configuration of the run that FAILED B2**. Its
description cites the protocol, not run 002. Run 002 is that protocol plus amendment 1:
step 720 s and `centred` damping. Selecting it explicitly is what
`experiments/hs-T42L20-prod-002.toml` is for. That document states every value the capsule
records, including those the built-in leaves to code defaults: seed 20260927, perturbation
amplitude 1e-6 on degrees 1–8, RAW (ν 0.1, α 0.53), t_ref 300 K, ∇⁸ hyperdiffusion with a
0.1 d e-folding, keep 3 checkpoints, batched transforms.

▶ `tropoi run hs-T42L20-prod-002 --until "1 d"`. Then run the same command with
`--until "2 d"` and `--until "10 d"`: each one resumes from the last checkpoint. Measured on
the MX110: 10 s for day 1 (including compilation), then 66 s for days 2–10 (about 8 s per
day). At that rate, 1200 days would take about 3 h of integration, plus output. I did not run
it. Colab is the documented place for production runs.

**What "Held–Suarez" is in Palintropos.** `model = "held_suarez"` is a benchmark-specific
model. Its forcing (Newtonian relaxation toward the HS94 equilibrium and Rayleigh friction
below `sigma_b`) and its initial-condition family (isothermal rest plus a random vorticity
perturbation) are fixed. Only their parameters can vary. `pe` has no forcing at all. The
`radiative` model instead offers Held–Suarez-style drag as one process among others
(`physics.drag = {kind = "held_suarez", ...}`), with its own radiation in place of the
relaxation. A term can be switched off through its parameters, which I resolved but did not
run:

- `--set physics.friction_time='"inf"'` gives k_f = 0 (no friction).
- `--set physics.radiative_time_free='"inf"' --set physics.radiative_time_surface='"inf"'`
  gives k_a = k_s = 0 (no relaxation).
- `--set physics.delta_t_y_k=0.0` gives a flat equator-to-pole contrast.

`physics.friction_time=false` is refused, because a duration is required. There is no
`physics.forcing` switch: `the held_suarez model does not use: physics.forcing`.

### Where each ingredient is selected (`held_suarez` model)

| Ingredient | Document keys | Notes |
| --- | --- | --- |
| Planet, rotation | `planet.radius_m`, `planet.angular_velocity_rad_s` **or** `planet.rotation_period` (`"inf"` = none), `planet.gravity_m_s2` | |
| Thermodynamics | `atmosphere.cp_j_kg_k`, `atmosphere.kappa` (R = κ c_p; the HS core has no separate gas constant), `atmosphere.reference_pressure_pa` (forcing p₀) | |
| Initial condition | `initial.temperature_k`, `surface_pressure_pa`, `perturbation_amplitude`, `perturbation_lmin`, `perturbation_lmax`, `seed` | isothermal rest plus a seeded spectral **vorticity** perturbation |
| Thermal relaxation | `physics.radiative_time_free` (k_a), `radiative_time_surface` (k_s), `delta_t_y_k`, `delta_theta_z_k`, `t_max_k`, `t_min_k`, `sigma_b` | time scales are durations |
| Rayleigh friction | `physics.friction_time` (k_f) | **shares `sigma_b`** with the relaxation (one parameter in `HeldSuarezParameters`) |
| Resolution | `discretization.l_max` (stored), `retained_truncation` (evolved), `nlat`, `nlon`, `levels`, `grid`, `product_quadrature`, `batched_transforms` | levels are **uniform σ** (`SigmaGrid.uniform`); the spacing cannot be chosen |
| Integration | `integration.step` (must divide 86 400 s), `damping_scheme` (`lagged`\|`centred`), `t_ref`, `raw_nu`, `raw_alpha`, `hyperdiffusion_order`, `hyperdiffusion_efold`, `hyperdiffusion_reference_degree`, `startup_substeps` | semi-implicit leapfrog |
| Duration, output | `time.duration`, `time.spinup`, `output.statistics_block`, `checkpoint_interval`, `state_interval`, `keep_checkpoints`, `directory` | whole days |

### Changing one thing

- **Half Earth's Ω**: `tropoi run hs-T42L20-prod-002 --set planet.angular_velocity_rad_s=3.646e-5`,
  or the document `experiments/hs-T42L20-prod-002-half-omega.toml` (`extends` plus one key).
  Inspect shows `omega 3.646e-05`, with `dt` 720 s and 144 000 steps unchanged.
- **Does a duration follow the rotation?** No. Durations, forcing time scales (`"1 d"`, `"40 d"`)
  and cadences are fixed physical time (86 400 s per `d`). `"1000 rot"` is rejected: `expected
  '<number> <unit>' with a unit in ['d', 'h', 'min', 's']`.
- **Timestep only**: `--set integration.step='"600 s"'` changes `dt` and the step count
  (172 800) and nothing else. `"1000 s"` and `"7 min"` are refused: `dt … must divide one day`.
- The run directory is `<id>-<8 hex of the execution fingerprint>`. The half-Ω variant reaches the
  same directory hash whether it is written with `--set` or as a document.

### The historical runs and what distinguishes them

| Record | Configuration difference | Verdict (docs/held_suarez/STATUS.md) | Select it with |
| --- | --- | --- | --- |
| `hs-T42L20-prod-001` (commit 206ef25) | `damping_scheme = "lagged"`, `step = "900 s"` | A PASS, **B FAIL (B2: mass drift)**, C PASS. The cause is measured as the lagged damping placement | `held-suarez` (no overrides) |
| `hs-T42L20-prod-002` (commit a52ea20) | `damping_scheme = "centred"`, `step = "720 s"` (protocol amendment 1) | A, B, C PASS | `hs-T42L20-prod-002` (lab) or the two overrides above |
| `held-suarez-legacy` (definition only, no capsule) | `l_max` 42 with the 2/3 product cut (evolves T28), no `retained_truncation`, 900 s, lagged | not a production run | `held-suarez-legacy` |
| `held-suarez-development`, `held-suarez-smoke` | 32×64, T14 or T21, L10, short | development tiers | the names |
| `hs-reference-dinosaur-T42L20-001` | **external Dinosaur model output**, not a Palintropos run | the comparison target | not runnable with `tropoi` |

The A/B/C acceptance report and the Dinosaur comparison are not `tropoi` commands. The report is
`python -m tropoi.run.held_suarez report|verify`. The climate figure comes from the Python call
`open_simulation(...).plot()` (docs/validation/held_suarez_climate_2026-11-04/README.md).
`tropoi plot` on a Held–Suarez run directory fails: see section 8.

---

## 2. Rossby–Haurwitz and the barotropic vorticity equation (`bve`)

| Ingredient | Keys |
| --- | --- |
| Initial condition | `initial.scenario = "rh4"` (analytic RH4, ν = K = 7.848e-6 s⁻¹; `tropoi list scenarios`) |
| Planet | `planet.radius_m` (equatorial; the core builds an oblate-volumetric-mean planet), `planet.rotation_period` or `angular_velocity_rad_s` |
| Truncation, backend | `discretization.l_max`, `grid` (`latlon` = Gauss lat-lon, or `geodesic`, deprecated), `nlat`/`nlon` (lat-lon), `resolution` (geodesic subdivision), `product_quadrature` (`fine` = product grid at resolution r+1 for geodesic; `coarse` = the historical state-grid path) |
| Viscosity | `physics.viscosity_m2_s` |
| Integration | `integration.step` must be `adaptive`: RK4 with the advective CFL controller. The CFL number is frozen at 0.5 in code (`temporal/integration.py`) and is not configurable |
| Output | `time.duration`, `output.snapshots` (a count) **or** `output.snapshot_interval`, `output.plots`, `output.group` |

**The built-in `rh4` runs the Gauss lat-lon 32×64 grid, not the geodesic grid.** It sets
`resolution = 4` but no `grid`, and the default grid is `latlon`. The `resolution` key is then
unused. Machine comparison:

| Document | 4a840226 lat-lon companion | 4a840226 geodesic | 9e5d0eb1 / bb87c06a geodesic |
| --- | --- | --- | --- |
| `rh4` (built-in) or `experiments/rh4-latlon.toml` | identical | grid differs | grid differs |
| `experiments/rh4-geodesic.toml` | — | identical | identical |

(Snapshot bookkeeping keys such as `snapshot_mode` and `plots` aside. The geodesic capsules also
record `nlat`/`nlon` = 128×256; the geodesic grid does not use them.)

▶ `tropoi run rh4 --duration "1 h"`, ▶ `tropoi run rh4-geodesic --duration "1 h"`. The physical
experiment is the same, and only `discretization.grid` (with `resolution` for geodesic)
changes.

**Historical versus current.** The VALIDATION.md table numbers have three sources:

- the 5-day comparison. Its geodesic row (dt = 2204.08 s, 196 steps, energy drift −4.4555e−4)
  is the geodesic run's **native** CFL step. Its lat-lon "matched" row forced the lat-lon
  backend to that step, which is the only part that needs a fixed step;
- the transform round trip;
- the 12.254° one-day phase.

They came from measurement scripts (`review_runs.py` etc., `docs/validation/latlon_backend_review.md`).
Through the CLI, with snapshots only at the start and the end (`--set output.snapshots=2`,
so output times do not shorten steps), ▶ `tropoi run rh4-geodesic --duration "5 d"` gave an
energy drift of **−4.4555e−4** and an absolute-enstrophy drift of **−8.4605e−5**. Both equal
the recorded geodesic values to the printed digits. It took 197 steps: 196 at about 2185 s
plus a final 821 s step that lands on t = 5 d, whereas the script's N = 196 used dt = T/N
exactly. ▶ `tropoi run rh4 --duration "5 d"` (lat-lon native) gave 140 steps and an energy
drift of −7.21e−10, against −7.20e−10 recorded for "(B) native". The drifts come from
`diagnostics/timeseries.csv` via `tools/drift.py`, which is plain CSV arithmetic.

Only the lat-lon run at the geodesic's step (−1.34e−10) cannot be expressed, because BVE
accepts only the adaptive step. Current
code defaults differ from the earliest capsules (`20260712T080551Z_…_0678ac18`): it recorded no
`grid` or `product_quadrature`, so those keys are absent from the record. Today's document has to
state them, and its own defaults are `latlon`/`fine`.

### Vortex experiments, rotating and non-rotating

| Capsule (4a840226, geodesic r4, fine) | Current selection | Match |
| --- | --- | --- |
| north pole, non-rotating, 1 d, 12 h snapshots | `experiments/bve-orientation-north-pole-norot.toml` (`scenario = "polar_vortices"`) | close approximation. Recorded centre 89.999999° (10⁻⁶ **degrees** off the pole); today's scenario uses π/2 − 10⁻⁶ **rad** (89.99994°). Everything else equal |
| north pole, 24 h rotation, 5 d, 24 h snapshots | `…-north-pole-rot24h.toml` | same as above |
| 0°N 90°E, non-rotating / rotating | `…-equator-90e-norot.toml` / `…-rot24h.toml` (`scenario = "equatorial_vortices"`) | same specified field: +5e-5 s⁻¹ at (0°, 90°E), −5e-5 at the antipode, σ = 10°. Recorded as a `custom_initial_condition`, so this is the same specification through a different code path; not byte-verified |
| 0°N 0°E, non-rotating / rotating | **no scenario** | **missing public access**: only a saved initial state written with the Python API `tropoi.run.custom` (then `tropoi run bve --initial-state DIR`) can place the pair at 0°E |
| README two-vortex example `20260926T051829Z_…` (lat-lon 128×256, 25 d, 6 states) | `experiments/bve-two-vortices-readme.toml` | **identical** |
| `20260712T*_two-vortices_*` pre-/post-R5 | `two_vortices` scenario, `rotation_period` `"24 h"` / `"inf"`, 10 d, 10 h snapshots | the **pre-R5** pair documents an absolute-vorticity construction defect since corrected, so it is **historically incompatible**. None of the four records a grid or product quadrature |

Rotation on/off is `planet.rotation_period = "inf"` versus `"24 h"`. Orientation is the
`initial.scenario`.

---

## 3. Williamson 2 and 5 (`swe`)

| Ingredient | Keys |
| --- | --- |
| Initial condition | `initial.scenario` = `williamson2`, `williamson5`, `gravity_wave`, `rest` |
| Planet, fluid | `planet.radius_m`, `rotation_period`/`angular_velocity_rad_s`, `gravity_m_s2`; `atmosphere.mean_depth_m` |
| Terrain | `terrain.kind = "flat"`, `"mountain"` (a **Gaussian**: `height_m`, `lat_deg`, `lon_deg`, `width_deg`) or `"prepared"` (`path`) |
| Numerics, output | as for BVE (adaptive step only) |

▶ `tropoi run williamson2 --duration "1 h"`. ▶ `tropoi run williamson5 --duration "1 h"`
(T42, 64×128). ▶ `tropoi run williamson5-T63 --duration "1 h"` (lab document: `extends`
plus `l_max` 63, 96×192).

**The Williamson-5 mountain** is selected by the scenario, not by a `[terrain]` table. Inspect
prints `topography: Williamson-5 cone (hs0=2000 m, R0=pi/9 at lat 30 deg, lon -90 deg)` and
`Williamson 5: canonical; u0=20 m/s, effective h0=5960 m, a=6.37122e+06 m`. The scenario
resolves the benchmark's own sphere and constants: day 23.9348 h, mean depth 5619.93 m, and
g = 9.80616. Source: `spatial/terrain/topography.py` (`williamson5_cone_elevation`: h_s =
hs0 (1 − r/R0)) and `spatial/williamson5.py` (cone mean height, Φ₀).

The cone enters as the surface geopotential φ_s = g h_s, band-limited at the model truncation.
The divergence equation carries −∇²φ_s. Mass, ∮Φ dA, counts fluid thickness only, so the
terrain never enters it (`temporal/tendencies/SHALLOW_WATER.md`). The initial thickness is the
case-2 field minus φ_s′, which compensates for the terrain.

Compared with the T63 capsule `20260730T011700Z_…_668e6c9a`, the T63 document differs only in
keys the old capsule wrote and the new configuration derives from the scenario (`w5_cone_*`,
`w5_u0_ms`, `w5_canonical`, `w5_projection`, `solver`). That is a **documented equivalent**,
not a byte-identical configuration. The T42 run of the comparison is mirrored on Drive, not in
`docs/runs`.

**One change at a time:**

- Resolution: `--set discretization.l_max=63 --set discretization.nlat=96 --set
  discretization.nlon=192` (or the T63 document). Supported.
- **Flat terrain: refused.** `tropoi inspect williamson5 --set terrain.kind='"flat"'` gives
  `scenario 'williamson5' owns its terrain (the canonical conical mountain); remove
  ['topography']`. Category: **restricted configurability**. The cone, u₀, h₀ and the
  terrain-compensated initial field are fixed inside the scenario (`run/swe/config.py`,
  `spatial/williamson5.py`), and the document cannot reach them. The hs0 = 0 null experiment
  the documentation mentions exists only as a test. The nearest public alternative is
  `williamson2` over `terrain.kind = "mountain"`, but that is a different initial-value problem
  with a Gaussian mountain.

**Conservation diagnostics.** Each SWE run writes `diagnostics/timeseries.csv` with the columns
`time_s, dt_s, step, …, total_mass, total_energy, …`. The VALIDATION numbers are relative
drifts, (X(t_end) − X(0)) / X(0), over 15 days. The published T63 capsule carries the same file:
`docs/runs/20260730T011700Z_…/diagnostics/timeseries.csv`. Its last row is step 3535 with
total_mass bit-identical to row 0, and its energy drift is −7.92e-7. Compare your rows with
those. `tropoi plot RUN` draws the conservation panels.

---

## 4. Mars: two separate lines of work

### 4a. Dry PE over MOLA terrain (`pe`), the published 1-rotation thermal-wave run

The capsule `20261027T175327Z_orographic-thermal-wave_…_71c5441a` was launched by
`examples/mola_mars_evolving.py` (commit 71c5441a, **dirty** worktree). The lab document
`experiments/mars-mola-thermal-wave.toml` states its recorded configuration:

- the `orographic_thermal_wave` scenario, T 210 K, p_s 610 Pa, thermal amplitude 1 K;
- R 191.8 and c_p 735;
- 34×68 grid, l_max 21, σ interfaces 0/.25/.5/.75/1;
- fixed 60 s RK4 steps for 88 642.44 s, 9 states.

It points `terrain.kind = "prepared"` at the capsule's own `terrain/` directory. Comparison:
equal apart from metadata the old capsule recorded and the new path derives
(`initial_perturbation`, the `w5`-style keys, `solver`, the `topography_parameters`
representation). The `terrain_digest` (`sha256:afb016d8…`) is equal. ▶ Executed for 600 s.

Terrain pipeline:

- **Source data**: MOLA MEGDR `megt_4ppd.nc` (0.25°, sha256 `aea91913…`, recorded in
  `terrain/terrain.json`). It is not in the repository (`docs/validation/mola_terrain_2026-10-22`).
- **Preparation**: area-weighted block mean, bilinear sampling, spectral projection with band
  limit `floor(2 l_max/3)` = 14 for PE. `tropoi terrain prepare` accepts only `--expression` or
  `--function FILE.py:NAME`, **not a raster file**. Raster import exists only in the Python API
  (`tropoi.spatial.terrain.raster`, used by `examples/mola_mars.py`). Category: **missing public
  access** for preparing MOLA. Using already-prepared terrain is public: `terrain.kind =
  "prepared"`, `path = DIR`, and the run copies the coefficients into its own `terrain/`.
- **Real versus flat terrain**: `experiments/mars-flat-thermal-wave.toml` is the same document
  without `[terrain]` and without `gravity_m_s2`. With zero surface geopotential the unforced
  σ-coordinate PE does not use g, and the CLI refuses g without terrain. That is the reason I infer from the error message; I did not trace it in the code (`terrain parameter(s)
  ['gravity'] require --topography mountain`). You need a separate document because `--set`
  cannot delete a table. ▶ Executed for 600 s.
- The validation's other members map to overrides: the halved-step twin is
  `--set integration.step='"30 s"'`; the resting control is `--set
  initial.scenario='"orographic_isothermal_rest"'`. These were resolved, not compared with a
  record.

### 4b. Gray-radiation Mars (`radiative`), development experiments, flat

`dev-mars-gray-flat`, `-sponge`, `-sponge-implicit`, `-bl`, `-bl-most`. Each states that it
is **not** a reproduction of Thomson & Vallis M-I. ▶ `tropoi run dev-mars-gray-flat --until "1 d"`.
Changeable through the document: everything in the section-6 table.

**MOLA plus radiation: not implemented.** The radiative model has no terrain input
(`the radiative model does not use: terrain.kind`). Category: **missing physical
functionality**. I did not add it.

---

## 5. Mercury (`airless`): VPW99 and the Hayne 2017 lunar-regolith analogue

▶ `tropoi run mercury-vpw99` with 3 point columns for 2 days (transient). ▶ The same for
`mercury-hayne2017-analogue`.

Run as built in, `mercury-vpw99` is periodic: it integrates the illumination cycle until the
`[termination] periodicity` criteria hold, on 90×180 columns. The repository has no airless
`config.json` to compare against. The definitions are checked only against the factories they
replaced. The Planet One evidence (`docs/validation/planet-one-evidence/`,
`PLANET-ONE-STATUS.md`) records its settings as summaries, and the runs themselves came from
`python -m tropoi.run.airless` and `tools/planet_one/*`.

**The built-in definition is not the Planet One production grid.** `tools/planet_one/convergence.py`
defines the production base as 4320 steps per cycle, `(top_thickness, max_stretch) = (1e-3,
1.0488)` and depth 1 m. The G-M L3 record says the same ("top cell 1 mm, stretch 1.0488, depth
1 m"). The built-in resolves `max_stretch = 1.1`, the old factory default: it pairs the top cell
of ladder level 1 with the stretch of level 0. The meshes differ. With 1-hour transients through
the public CLI, `tropoi inspect DIR --viewer-manifest` shows **51 cells for 1.1 and 86 cells for
1.0488**. Lab documents for the recorded settings:

- `mercury-vpw99-production.toml`: `extends` the built-in, plus `max_stretch = 1.0488`.
- `mercury-vpw99-l3-two.toml`: Model TWO, G = 0, the 0°N 0°E column (L3).
- `mercury-vpw99-l3-top.toml`, `mercury-vpw99-l3-bot.toml`: complete documents with one
  material on the production 1 m column. They are complete documents because `extends`
  cannot remove the second stratum.
- `mercury-vpw99-l3-bot-2m.toml`: the BOT depth check on a 2 m column (recorded 367.79 K at
  1 m).

Evaluating L3 (the cycle-mean temperature at 1 m from the FV reconstruction: 425.78 / 470.69 /
367.85 K against VPW99's 427 / 463 / 365 K) is done by `tools/planet_one`, not by `tropoi`.

Resolved configuration (`tropoi inspect mercury-vpw99`):

| Group | Keys and values |
| --- | --- |
| Orbit | `orbit.semimajor_axis_au` 0.38709927, `eccentricity` 0.20563593, `obliquity_deg` 0, `perihelion_longitude_deg` 0, `epoch = "perihelion"`. Period from `star.gm_m3_s2` (Kepler III) = 7 600 561.86 s; stellar constant from `star.luminosity_w` / 4πa² = 9083.8 W m⁻² |
| Rotation | `planet.spins_per_orbit = [3, 2]` (exact 3:2), `subsolar_longitude_at_epoch_deg = 0` |
| Surface radiative | `surface.albedo` 0.10, `emissivity` 0.95, `geothermal_flux_w_m2` 0.02 |
| Materials | two `[[surface.strata]]`: top to 0.02 m (ρ 1300, k_c 9.22e-4, χ 1.48) and bottom to 1.0 m (ρ 1800, k_c 9.3e-3, χ 0.073). k = k_c [1 + χ (T/350)³]. c_p piecewise (Ledlow polynomial below 350 K, saturating exponential above) × 4184 |
| Numerics | `discretization.columns`, `top_thickness_m` 0.001, `max_stretch` 1.1; `integration.steps_per_cycle` 4320 (dt 3518.78 s), `spinup_steps_per_cycle` 720; `time.cycle_orbits` 2 |

- **Eccentricity 0, same regolith**: `--set orbit.eccentricity=0.0`. Only `illumination.eccentricity`
  changes. `experiments/rocky-airless-circular.toml` shows the same idea as a document.
- **Spin–orbit resonance**: `--set planet.spins_per_orbit='[1, 1]' --set time.cycle_orbits=1.0`
  (synchronous). Or give `planet.mean_solar_day = "…"`, which replaces `spins_per_orbit`.
  `planet.rotation_period` is **not** an airless key (`does not use: planet.rotation_period`). The
  cycle must be an exact recurrence of the geometry, and you must choose it yourself:
  `cycle_orbits = 1.5` for 3:2 was accepted by `inspect` although Mercury's solar day is 2 orbits.
  I did not run it to see whether execution refuses it.
- **Material layers versus numerical cells**: the materials are the `[[surface.strata]]` entries.
  Their `bottom`s are the material interfaces, and **the last `bottom` is the column depth**. The
  numerical cells come from `discretization.top_thickness_m` and `max_stretch` (geometric
  stretching). The cell interfaces are snapped to the material boundaries: the viewer manifest
  shows a cell edge at exactly 0.02 m. So you can refine the numerics without touching a
  material, but **maximum depth is a material property here**: changing it means changing the
  last stratum's `bottom`. Accuracy controls: `integration.steps_per_cycle` (backward Euler),
  `spinup_steps_per_cycle`, and the `[termination] periodicity` tolerances. The Newton iteration
  limit inside the step is not a document key.
- **Hayne analogue**: `mercury-hayne2017-analogue` uses the same model and orbit, with one
  stratum to 2 m of the Hayne et al. (2017) **lunar** regolith (exponential ρ and k_c profiles
  with H = 0.06 m, χ 2.7, polynomial c_p valid 90–400 K, so it is extrapolated on Mercury's
  dayside), albedo 0.068, initial 300 K. It is marked "numerical testing only, never L3".
- **Inspecting the results**: airless directories hold `retained/` (the final cycle),
  `cycles/cycle-NNNN/` (`surface-b*.npy`, `profiles-b*.npy`, `integrals.npz`, `state.npz`),
  `series/`, `cycles.json` and `grid.npz`. **`tropoi inspect DIR` lists only the files, and `tropoi plot DIR`
  refuses them** (`cannot determine the solver`). `tropoi view DIR` (a browser explorer) can.
  `tropoi inspect DIR --viewer-manifest` lists what it offers: `temperature` (skin and every
  cell), `incident_shortwave`, `absorbed_forcing`, `emitted_longwave`, `conducted_flux`, on the
  surface and profile sample times. There is no static plotting command for airless runs.

---

## 6. Radiative experiments (`radiative`)

| Experiment | Command | Source of the configuration | Status |
| --- | --- | --- | --- |
| Dry Earth, gray (Frierson, Held & Zurita-Gotor 2006) | ▶ `tropoi run earth-gray-dry --until "1 d"` | `definitions/earth-gray-dry.toml` | matches 12 recorded runs |
| Jupiter (Schneider & Liu 2009) | ▶ `tropoi run jupiter-schneider-liu --until "1 d"` | `definitions/jupiter-schneider-liu.toml` | matches 4 recorded runs |
| Mars development | ▶ `tropoi run dev-mars-gray-flat --until "1 d"` (and the `-sponge`, `-sponge-implicit`, `-bl`, `-bl-most` variants, resolved only) | `definitions/dev-mars-*.toml` | 16 recorded runs; insolation model change, see below |
| THAI Ben 1 / Ben 2, development | ▶ `tropoi run dev-thai-ben1 --until "1 d"`; `dev-thai-ben2`, `-ck`, `-ck-layer-linear`, `dev-thai-ben1-ck` (▶ `dev-thai-ben2-ck`) | `definitions/dev-thai-*.toml` | 6 recorded runs; explicitly "not a THAI reproduction" |

Keys of the radiative model:

- **Planet**: `planet.radius_m`, `rotation_period`/`angular_velocity_rad_s`, `gravity_m_s2`.
- **Thermodynamics**: `atmosphere.gas_constant_j_kg_k` or `composition` (plus
  `cp_temperature_k`), `cp_j_kg_k` or `kappa`, `reference_pressure_pa`.
- **Illumination**: either `[orbit]` + `[star]` (+ `planet.spins_per_orbit` or `mean_solar_day`,
  `subsolar_longitude_at_epoch_deg`), or `physics.insolation = {kind = "frierson"|"uniform"|
  "diurnal_mean"|"orbital", …}`. Not both.
- **Processes**: `physics.longwave` (`frierson`, `power_law`, `correlated_k`), `shortwave`
  (`transparent`, `vertical_path`, `correlated_k`), `convection`, `sensible`, `boundary_layer`,
  `drag`, `sponge`. Each is a table, or `false` to switch it off: `--set physics.drag=false`
  resolved to `"drag": null`. Also `internal_heat_flux_w_m2`, `frictional_heating`,
  `radiation_interval_steps`, `thermal_source`.
- **Surface**: the slab, with `surface.heat_capacity_j_m2_k`, `albedo`, `emissivity`,
  `initial_temperature_k`.
- **Initial**: `initial.kind` (`isothermal` with `temperature_k`, or `radiative_convective`),
  `perturbation_wind_m_s`, `perturbation_lmax`, `seed`.
- **Numerics**: `discretization.l_max`, `retained_truncation`, `nlat`, `nlon`, `vertical`;
  `integration.step`, `t_ref`, `raw_nu`, `raw_alpha`, `damping_scheme`, `hyperdiffusion_order`,
  `hyperdiffusion_efold`.
- **Time and output**: `time.duration`; `output.checkpoint_interval`, `state_interval`,
  `statistics_window`, `keep_checkpoints`. All in whole days.

Nested values merge: `--set physics.longwave.tau_equator=4.0` changes one parameter of the
process.

**Rotation and illumination are separate inputs on main.** `--set planet.rotation_period='"44154 s"'`
on `dev-mars-gray-flat` doubles the Coriolis rate and leaves `insolation.spin.mean_solar_day =
88440 s` untouched. In `dev-thai-*`, `planet.rotation_period` and `orbit.period` are both
`"6.1 d"`, each stated separately. If you change the rotation, change the illumination spin (and
for THAI the orbit period) consistently yourself. PR #123, "the planet's sidereal rotation drives
its illumination", is open and not on main.

**Correlated-k tables.** A table is named in the process table as `tables = [{file = "….npz",
sha256 = "…"}]`, with `mass_fractions`, `bounds`, and for stellar tables `band_fractions`:

- **Lookup**: a bare file name is searched for in `TROPOI_OPACITY_PATH`, then in
  `./opacity_cache/tables`.
- **Identity**: `sha256` is `KTable.content_sha256()`, a hash of the numbers rather than the
  `.npz` bytes. A table whose numbers differ refuses to load. A premixed table's gas constant
  must match the model's.
- **Location**: the tables are not in the repository. They are built from pinned SOCRATES
  spectral files with `tools/radiation/opacity/…` (repository Python tools, not `tropoi`). See
  `docs/radiation/OPACITY.md` §4. Their provenance JSON is in `docs/radiation/opacity/`.
- **On this machine** they exist in the Windows clone
  (`/mnt/c/Users/User/Projects/PlanetarySandbox/opacity_cache/tables`), which is what the THAI
  smoke runs used through `TROPOI_OPACITY_PATH`.
- **Without them**: `tropoi inspect` still resolves, because the tables are only opened at run
  time. `tropoi run` then stops with a traceback ending in `KTableError: k-table '…' not found …
  point TROPOI_OPACITY_PATH at its directory`. Category: **external dependency**.
- **Table preparation** through the CLI: **missing public access**.

The THAI longwave-only k evidence (`*-lwck-*`) corresponds to `dev-thai-ben1`/`dev-thai-ben2`.
The single-column THAI evidence (`docs/radiation/evidence/thai-dev-columns`) comes from
`python -m tropoi.run.radiative column`. That command is not exposed by `tropoi`: the experiment
README says `column` and `--adiabatic` "remain on their own commands".

---

## 7. A planet of your own

Two complete documents, plus one-change variants. All of them resolved; ▶ marks the ones executed.

- `experiments/rocky-airless.toml` (**airless**). A 5000 km radius body with a uniform regolith
  (one stratum, constant c_p via a one-coefficient `polynomial` law, constant k with
  `radiative_coefficient = 0`). Star L = 3.0e26 W, GM_sun; a = 0.8 AU, e = 0.05, 20 sidereal
  spins per orbit, one-orbit cycle. ▶ Transient for 3 days, and ▶ **periodic to convergence**
  (status `PERIODIC`, 2 columns, about 7 min). Gravity and an atmosphere are not inputs of this
  model, and rotation enters only through the illumination.
- `experiments/rocky-airless-circular.toml`: `extends = "rocky-airless.toml"` plus
  `orbit.eccentricity = 0.0`.
- `experiments/rocky-gray.toml` (**radiative**). R = 5500 km, g = 8.5, 30 h sidereal rotation, a
  gray power-law atmosphere of 1 bar over a 10⁷ J m⁻² K⁻¹ slab, isothermal 260 K start. Star
  0.9 L_sun; a = 1.1 AU, e = 0.02, obliquity 15°. `mean_solar_day` is computed to agree with the
  30 h sidereal period (see the comment in the file). ▶ 1 day.
- `experiments/rocky-gray-dim-star.toml`: `extends` plus `star.luminosity_w` (0.72 L_sun). ▶ 1 day.
- Other single changes: `--set surface.albedo=0.2`, `--set orbit.eccentricity=0.1`, or
  `--set planet.rotation_period='"20 h"'` together with a recomputed `planet.mean_solar_day`.

**Storing documents outside the repository**: keep them in any directory and either
`export TROPOI_EXPERIMENT_PATH=DIR` (colon-separated) or pass `--definitions DIR`. Then use the
file stem as the name: `tropoi run rocky-gray`. A path (`./x.toml`) is never looked up by name.
A name defined twice is an error. Inside a document, prefer `extends = "base.toml"` (a path
relative to the document) over a bare name: the path also works when the document is given by
path with no search directory set. The bare-name form failed in exactly that case
(`unknown experiment 'rocky-gray'`).

---

## 8. The configuration workflow, step by step

1. **Discover**: `tropoi list experiments [--model radiative] [--long]`, `tropoi list models`,
   `tropoi list scenarios` (BVE, SWE and PE initial conditions).
2. **Inspect a definition with all defaults**: `tropoi inspect NAME`, or `--json` for the merged
   `document` (with its sources and SHA-256), the `plan` (steps, duration in seconds, run
   directory) and the complete `config`.
3. **Accepted keys per model**: there is no `tropoi` command that lists them. The table in
   `src/tropoi/run/experiment/README.md` (§Sections) is the reference, and the resolvers in
   `models.py` are the ground truth. In practice, a wrong key is refused, naming the key.
4. **Your own document**: copy a built-in (`src/tropoi/run/experiment/definitions/NAME.toml`) into
   your directory under a new name, or write `extends = "NAME"` plus the changed keys.
5. **One override for one run**: `--set section.key=VALUE`. It is recorded in `experiment.json`
   and changes the document fingerprint. It changes the run directory only if it changes the
   science.
6. **Change one component only**: override inside its own table
   (`physics.longwave.tau_equator`, `orbit.eccentricity`). Then compare `tropoi inspect --json`
   before and after: `python3 -I tools/compare_config.py a.json b.json` lists exactly what changed.
7. **Inspect before an expensive run**: `tropoi inspect X [--set …]` or
   `tropoi run X … --show-config`. Neither needs CUDA.
8. **Backends and methods**:
   - BVE and SWE: `discretization.grid` = `latlon` or `geodesic`, plus `product_quadrature`.
     The time scheme is RK4 with an adaptive step and cannot be chosen.
   - PE: fixed-step RK4.
   - Held–Suarez and radiative: semi-implicit leapfrog, with `damping_scheme`.
   - Airless: backward Euler.
   - CPU versus GPU: `TROPOI_EXECUTION=cpu-verification` (verification only; Held–Suarez does
     not honour it).
9. **Duration, step, snapshots and checkpoints independently**:
   - `time.duration`, `integration.step`, `output.snapshots`/`snapshot_interval` (BVE/SWE/PE).
   - `output.checkpoint_interval`/`state_interval`/`statistics_*` (HS and radiative, whole days).
   - `integration.steps_per_cycle` (airless).
   - Constraints: the HS and radiative step must divide 86 400 s; `--until` must be whole days
     (`"12 h"` gives a `ValueError` traceback).
10. **Reopen and visualise**:
    - `tropoi inspect RUN_DIR` summarises BVE, SWE and PE capsules (grid, scenario, terrain,
      snapshot times, versions). For HS, radiative and airless runs it lists only the files.
    - `tropoi inspect RUN_DIR --snapshot -1 [--field NAME]` describes a stored state.
    - `tropoi plot RUN_DIR` works for BVE, SWE and PE (`--list-quantities`, `--map`,
      `--vectors`, …). It **fails for HS runs** (`HeldSuarezPlotError: … only their default
      climate figure (Simulation.plot() …)`), for radiative runs (`Radiative snapshot plotting
      is unavailable`) and for airless runs (`cannot determine the solver`).
    - `tropoi view RUN_DIR …` is a local browser explorer. What I verified: its server answered
      (HTTP 200) for an airless run, and `tropoi inspect DIR --viewer-manifest` resolves for HS
      runs (fields `temperature`, `u`, `v`, `geopotential` … and the daily diagnostics) and for
      airless runs. I did not drive the page itself. It needs saved states, so the radiative definitions must set
      `output.state_interval`.
11. **Resume**: Held–Suarez and radiative only. Rerun the same command, usually with a later
    `--until`. The directory is located by the execution fingerprint, and the checkpoint, code
    and environment identities are checked. A periodic airless run stops at `--max-wall-hours`
    after a checkpoint. BVE, SWE and PE runs are single-shot.

**Reusable definitions, as they actually work on main.** Values are copied into each complete
document. The Mercury, Mars and THAI files repeat their numbers. The reuse you have is:

- `extends`, which inherits a whole experiment and changes keys;
- `atmosphere.composition`, a named gas mixture;
- correlated-k tables named by file and content hash;
- prepared terrain referenced by directory.

A planet, a star or a regolith cannot yet be defined once and referenced from several
experiments. That is PR #119, open and not merged.

---

## 10. Obstruction categories used in this lab

| Category | Instances found |
| --- | --- |
| Missing physical or numerical functionality | MOLA (or any) terrain in the radiative model; a fixed-timestep BVE (needed for the matched-dt RH4 comparison) |
| Missing public access | MOLA raster preparation (Python API only); BVE vortex pair at 0°N 0°E (`tropoi.run.custom` only); correlated-k table building (`tools/radiation/opacity`); radiative single-column runs (`python -m tropoi.run.radiative column`); HS A/B/C report (`python -m tropoi.run.held_suarez report`); HS climate figure (`open_simulation().plot()`); static plots of HS, radiative and airless runs; illumination `sidereal_period` (spec key not reachable from documents); the airless Newton iteration limit; the Planet One G-P convergence ladder and L3 evaluation (`tools/planet_one`) |
| Restricted configurability | `held_suarez` is a benchmark-specific model (fixed forcing and initial-condition families; only parameters vary); Williamson-5 terrain, u₀ and h₀ fixed by the scenario; one `sigma_b` for HS friction and relaxation; uniform σ levels in HS; frozen CFL number 0.5; maximum depth tied to the last stratum; time in whole 86 400 s days for HS and radiative |
| Historical incompatibility | pre-R5 two-vortex runs (defect since corrected); pre-#66 radiative illumination kinds (`instantaneous`, `tidally_locked`) re-expressed as `orbital`, with the Mars hour angle now including the equation of time (a model change, not an equivalence); the early BVE capsules record no grid or product quadrature |
| External dependency | THAI k-tables; the MOLA MEGDR file; the full capsules on Drive (`tropoi capsule fetch`); Colab-class GPU time for 1200-day and 300-day runs |
| Definition differs from the evidence it is associated with | built-in `held-suarez` is run 001's (failed) configuration, not run 002's; built-in `rh4` is the lat-lon companion, not the tracked geodesic run; built-in `mercury-vpw99` uses `max_stretch` 1.1, not the Planet One production 1.0488. The lab documents state the recorded values explicitly |
| Supported | everything marked "identical" or "documented equivalent" in REPRODUCTION-TABLE.md |
