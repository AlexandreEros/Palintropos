# THAI Ben 2 over the THAI sand: first five days (T4, 2026-12-13)

`dev-thai-ben2-ck-layer-linear-sand` at commit `3f37a2e`, on a Colab
Tesla T4 (driver 580.82.07, CuPy 14.0.1, CUDA runtime 13.0, Python 3.13.18,
NumPy 2.4.6). It is THAI Ben 2 (1 bar CO₂, correlated-k, T21L40,
dt = 1200 s, radiation every third step, FHZ06 boundary layer, frictional
heating) with a conductive ground in place of the 2e6 J m⁻² K⁻¹ slab:

- C = 2e6 J m⁻³ K⁻¹ and I = 2000 J m⁻² K⁻¹ s⁻½, so k = 2 W m⁻¹ K⁻¹;
- 3 m deep with an insulated base;
- albedo 0.3, emissivity 1;
- 19 cells: a 2 cm top cell, stretch 1.2.

This is a development experiment, not a THAI reproduction. It is the
first run of Ben 2 with the prescribed thermal model of the ground.

Configuration `9cc23e22433d73d6236f61ade01051be9225fcdbd047bf5c9ed878201da4c8bd`.
k-tables (content hashes, checked on load):

- `thai-ben2-sp-lw-17-dsa-mars.npz` `9d4c18a6…`
- `thai-ben2-sp-sw-42-dsa-mars-trappist1.npz` `c2e873d4…`

Both were rebuilt on the runtime from the pinned SOCRATES files
(`tools/radiation/opacity`).

## Commands

Convenient:

    tropoi run dev-thai-ben2-ck-layer-linear-sand

Verbose: every value of the resolved document restated, plus the Newton
iteration limit the document leaves at its default. It resolves to the
same configuration hash (checked at `3f37a2e`):

```
tropoi run dev-thai-ben2-ck-layer-linear-sand \
  --set 'atmosphere.composition="thai_ben2"' \
  --set atmosphere.cp_temperature_k=250.0 \
  --set atmosphere.reference_pressure_pa=100000.0 \
  --set discretization.l_max=22 \
  --set discretization.nlat=32 \
  --set discretization.nlon=64 \
  --set discretization.retained_truncation=21 \
  --set 'discretization.vertical.kind="stretched"' \
  --set discretization.vertical.linear_scale=0.15 \
  --set discretization.vertical.nlev=40 \
  --set discretization.vertical.sigma_top=4e-05 \
  --set 'id="dev-thai-ben2-ck-layer-linear-sand"' \
  --set 'initial.kind="isothermal"' \
  --set initial.temperature_k=300.0 \
  --set 'integration.step="1200 s"' \
  --set orbit.eccentricity=0.0 \
  --set 'orbit.period="6.1 d"' \
  --set orbit.stellar_constant_w_m2=900.0 \
  --set 'output.checkpoint_interval="1 d"' \
  --set 'output.state_interval="1 d"' \
  --set physics.boundary_layer.critical_richardson=1.0 \
  --set physics.boundary_layer.frac_inner=0.1 \
  --set physics.boundary_layer.gustiness=0.0 \
  --set physics.boundary_layer.rich_crit_pbl=1.0 \
  --set physics.boundary_layer.roughness_length=0.01 \
  --set physics.frictional_heating=true \
  --set 'physics.longwave.bounds="error"' \
  --set 'physics.longwave.kind="correlated_k"' \
  --set physics.longwave.mass_fractions.thai_ben2=1.0 \
  --set 'physics.longwave.tables=[{file = "thai-ben2-sp-lw-17-dsa-mars.npz", sha256 = "9d4c18a6822690aa12051598695ca4d6946324bb36f8752a35d57b9963087e18"}]' \
  --set physics.radiation_interval_steps=3 \
  --set physics.sensible.critical_richardson=1.0 \
  --set physics.sensible.gustiness=0.0 \
  --set physics.sensible.implicit=true \
  --set physics.sensible.roughness_length=0.01 \
  --set 'physics.shortwave.band_fractions=[0.007258484028, 0.006780315862, 0.002870869908, 0.009652540429, 0.0395083342, 0.02363320203, 0.01990910171, 0.02146444856, 0.02269817405, 0.01096201485, 0.01248332998, 0.02849879125, 0.02621123844, 0.06775044413, 0.0348666271, 0.03048862789, 0.03289022826, 0.09284954726, 0.01518227359, 0.01474203956, 0.01975398087, 0.04499964863, 0.04929574556, 0.03437250387, 0.03599036771, 0.0508297636, 0.05216377736, 0.04110577227, 0.09996624428, 0.003882973633, 0.02612883711, 0.004724752917, 0.01099017399, 0.002530298546, 0.00102034457, 0.0007771275866, 0.0005825989255, 0.0001044206189, 5.747656744e-05, 1.116784097e-05, 1.136564469e-05, 2.481091694e-08]' \
  --set 'physics.shortwave.bounds="error"' \
  --set 'physics.shortwave.kind="correlated_k"' \
  --set physics.shortwave.mass_fractions.thai_ben2=1.0 \
  --set 'physics.shortwave.tables=[{file = "thai-ben2-sp-sw-42-dsa-mars-trappist1.npz", sha256 = "c2e873d40e3da41dd52a9b3187fd47cf65631481b03a152363f6bfc6300e8386"}]' \
  --set 'physics.thermal_source="layer-linear"' \
  --set planet.gravity_m_s2=9.12 \
  --set planet.radius_m=5798000.0 \
  --set 'planet.rotation_period="6.1 d"' \
  --set planet.spins_per_orbit=1 \
  --set planet.subsolar_longitude_at_epoch_deg=0.0 \
  --set surface.albedo=0.3 \
  --set surface.emissivity=1.0 \
  --set surface.geothermal_flux_w_m2=0.0 \
  --set surface.initial_temperature_k=300.0 \
  --set 'surface.kind="conductive"' \
  --set 'surface.mesh.kind="stratified"' \
  --set surface.mesh.max_stretch=1.2 \
  --set surface.mesh.top_thickness_m=0.02 \
  --set 'surface.strata=[{bottom = 3.0, name = "THAI sand", source = "THAI protocol surface (Fauchez et al. 2020, Table 2) as recorded by the owner on 2026-12-09: C = 2e6 J m^-3 K^-1, I = 2000 J m^-2 K^-1 s^-1/2; k = I^2 / C derived", thermal_inertia_si = 2000.0, volumetric_heat_capacity_j_m3_k = 2000000.0}]' \
  --set 'time.duration="5 d"' \
  --set surface.newton_max_iterations=50
```

The numerical defaults of the radiative model are in `config.json`; the
experiment document has no keys for them. Examples are the hyperdiffusion
e-folding time and the Robert–Asselin filter.

How it was run from a cloud session (`tools/colab/colab_run.py`):

    colab_run.py STATE create
    colab_run.py STATE launch --commit 3f37a2e… --build-native --module pytest gpu-tests3 -- …
    colab_run.py STATE launch --commit 3f37a2e… sand-full -- run dev-thai-ben2-ck-layer-linear-sand --out /content/runs/full
    colab_run.py STATE fetch /content/runs/full LOCAL
    colab_run.py STATE release

The k-tables were built by the earlier job `gpu-tests2`. That job's own
tests failed (see below), but the tables it built were reused.

## Invocation: as executed, and an explicit equivalent

This follows the owner's temporary accommodation for historical capsules (18 Dec 2026). It is not an amendment to [REPRODUCIBILITY.md](../../../REPRODUCIBILITY.md) and does not endorse the current configuration architecture.

- **As executed** (`invocations.jsonl`, and the commands above): `tropoi run dev-thai-ben2-ck-layer-linear-sand`. This names a definition, which REPRODUCIBILITY.md §3 does not allow in a canonical invocation. That record is kept unchanged.
- **Explicit equivalent:** [`invocation/command-explicit.txt`](invocation/command-explicit.txt). It is `tropoi run radiative.toml` with the 72 overrides of [`invocation/sets-explicit.json`](invocation/sets-explicit.json).
  - [`radiative.toml`](invocation/radiative.toml) is two lines, the schema and `model = "radiative"`. `tropoi run` cannot select a model without a document (#111).
  - The named mixture `atmosphere.composition="thai_ben2"` with `cp_temperature_k=250.0` is replaced by the values it resolves to: `atmosphere.gas_constant_j_kg_k` and `atmosphere.cp_j_kg_k`.
  - The experiment id and every value the executed run took from a code default are stated: `integration.t_ref=300.0`, `integration.raw_nu=0.1`, `integration.raw_alpha=0.53`, `integration.damping_scheme="centred"`, `integration.hyperdiffusion_order=4`, `integration.hyperdiffusion_efold="0.1 d"`, `physics.convection=false`, `physics.drag=false`, `physics.sponge=false`, `physics.internal_heat_flux_w_m2=0.0`, `initial.perturbation_wind_m_s=0.1`, `initial.perturbation_lmax=8`, `initial.seed=20261110`, `output.keep_checkpoints=2`, `output.statistics_window="0 d"`, `surface.newton_max_iterations=50`, and the integration, initial-state and output fields listed in `equivalence.json`.
- **Checked at `3f37a2e`**, the commit that ran, on CPU, with no integration: [`../../../../tools/evidence/explicit_invocation.py`](../../../../tools/evidence/explicit_invocation.py). Both invocations resolve to the same configuration, `config_sha256` `9cc23e22…` (the capsule's recorded value) and execution fingerprint, so both name the run directory `dev-thai-ben2-ck-layer-linear-sand-e87afc06`. No resolved value comes from a code default. The written command also gives that `config_sha256` through the real command-line parser (`--show-config`). The result is [`invocation/equivalence.json`](invocation/equivalence.json).

## What ran

| Job | What | Result |
| --- | --- | --- |
| `gpu-tests` | checkout, k-tables | failed at the importer: `-I` hid `tropoi` (driver fixed) |
| `gpu-tests2` | k-tables built (content hashes as pinned); GPU tests | 11 failed: 9 because the native CPU library was not built on the runtime, 2 from an indexing bug in the new GPU test (fixed) |
| `gpu-tests3` | `tests/test_conductive_surface.py`, `test_radiative_dynamical.py`, `test_substrate_gpu.py` on the T4 | **68 passed**, 2 skipped (Ben 1 tables not built) |
| `sand-full` | the 5-day run, uninterrupted | completed |
| `sand-split-a/b` | the same command stopped at day 2 (`--until "2 d"`), then rerun to resume | completed |
| `slab-full` | `dev-thai-ben2-ck-layer-linear` (the slab parent), 5 days, same commit | completed |

Job logs and exit records are in `colab/`. `colab/runtime.json` holds the
runtime's lifetime and the compute-unit estimate.

## Results

**Energy.** All values are daily means in W m⁻², for days 1 to 5.

| Quantity | Day 1 | Day 2 | Day 3 | Day 4 | Day 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sand: stored enthalpy change minus flux taken (`substrate_energy_residual`) | −3.6e-15 | 0 | −7.1e-15 | 0 | 7.1e-15 |
| Sand: Newton residual sum | −1.6e-15 | 2.4e-16 | 2.5e-16 | 3.3e-16 | 2.3e-16 |
| Atmosphere (`energy_residual`) | 0.411 | 0.150 | 0.098 | 0.075 | 0.059 |
| Atmosphere + sand (`system_energy_residual`) | 0.411 | 0.150 | 0.098 | 0.075 | 0.059 |
| Slab run, atmosphere (`energy_residual`) | 0.424 | 0.148 | 0.102 | 0.081 | 0.064 |

What these show:

- **The sand closes to round-off.** Every step's Newton solve took one
  iteration, which is expected: the ground's law is linear and it does not
  radiate itself. The largest residual was 2.1e-3 of the solver tolerance.
- **The sand adds no residual of its own.** The system residual equals the
  atmosphere's. That residual is the same size as the slab run's, and
  `docs/radiation/README.md` attributes it to the numerics (hyperdiffusion,
  time filter).
- **The stored energy is consistent.** Recomputed from the day-5 cell
  temperatures it is −7473626.15265050 J m⁻², against −7473626.15265052 in
  the series.

**Checkpoint recovery.** The run stopped at day 2 and resumed with the same
command. Every state file is bitwise identical to the uninterrupted run's:
atmosphere, skin and the 19 sand cells on days 1–5. So are both checkpoints
and the whole `series.json`.

**Stability over five days.** Both runs completed with no aborted step.
All values are for day 5.

| Quantity | Sand | Slab |
| --- | ---: | ---: |
| Atmospheric t_min (K) | 134.28 | 120.84 |
| Atmospheric t_max (K) | 331.85 | 326.95 |
| max \|u\| (m s⁻¹) | 249.9 | 241.5 |
| `comp_mode` (leapfrog computational-mode ratio; 0.064 at day 1 in both) | 0.135 | 0.121 |

The temperatures stayed inside the k-tables' 100–400 K range, where
`bounds = "error"` would have stopped the run.

The rise of `comp_mode` is the same in both runs. It belongs to the open
issue #47, not to the ground. Five days say nothing about stability over
hundreds.

> **Update, 13 December 2026 (the matched 30-day runs,
> [`../dev-thai-ben2-ck-layer-linear-sand-T21L40-30d-dt-016cb37-t4/`](../dev-thai-ben2-ck-layer-linear-sand-T21L40-30d-dt-016cb37-t4/README.md)).**
> `comp_mode` is the relative difference between successive leapfrog
> levels, so for a smooth solution it is proportional to the step.
> Multiplied by 1200 s / dt, the stable 600 s run rises from 0.062 on day 1
> to 0.11–0.14 on days 4–6 as well. Most of the five-day rise above is the
> circulation spinning up, not the instability. The 1200 s run departs from
> the 600 and 900 s runs on day 5 (0.135 against 0.109–0.111) and failed at
> step 490 (day 6.81), as in issue #47. The sentence above attributed the
> whole rise to issue #47; that was not right.

**Ground and air.**

| Quantity | Sand | Slab |
| --- | ---: | ---: |
| Mean skin temperature, day 5 (K) | 293.44 | 295.48 |
| Skin range, day 5 (K) | 276.7 to 345.7 | 281.0 to 341.2 |
| `surface_net` over days 1 to 5 (W m⁻²) | −16.7 to −18.2 | −19.9 to −22.4 |

- **The skin swings more.** Over five days only the top √(κt) ≈ 0.66 m of
  sand responds. That is a heat capacity of about 1.3e6 J m⁻² K⁻¹ against
  the slab's 2e6, so the skin follows the forcing more closely: warmer at
  the substellar point, colder at night.
- **The day-5 profile.** The horizontal range is 68 K at 1 cm, 31 K at
  0.57 m, 4 K at 1.56 m and 0.16 K at 2.75 m. The area-mean of the deepest
  cell is 299.99 K.
- **Neither run is near equilibrium.** On a synchronous rotator with no
  geothermal flux, the ground's equilibrium is the same as the slab's. The
  ground changes the approach and the variability.

**The slab path is unchanged.** The slab run reproduces the recorded
laptop run `dev-thai-ben2-ck-heated-T21L40-9b2060c-layer-linear` to
1.1e-10 relative in every series entry. That run was made on a GeForce
MX110 with CuPy 13.4 and CUDA 11.8.

## Performance

These figures are wall time on the T4 for a single run each (n = 1).
They come from the runner's cumulative s/step lines and the
one-second-resolution event times.

| Run | Day 1 (includes warm-up) | Days 2–5 | Whole run |
| --- | --- | --- | --- |
| sand, first run on the runtime | 0.183 s/step | 8–10 s per 72-step day | 48.5 s, **0.135 s/step** |
| sand, split (second and third runs) | 0.119 s/step | 0.118–0.122 s/step | 0.121–0.122 s/step |
| slab, same commit | 0.128 s/step | 8–9 s per 72-step day | 43.6 s, **0.121 s/step** |

What the timings show:

- **The ground costs nothing measurable.** Once warm, the sand runs at
  0.118–0.122 s/step and the slab at 0.121–0.122 s/step. Any cost of the
  ground is below this run-to-run spread, about 3%.
- **The difference in whole-run times is warm-up.** The first sand run's
  extra 5 s is in day 1.
- **The step is now faster than in November.** The November T4 baseline
  for `dev-thai-ben2-ck`, at commit 7622a74
  (`docs/validation/atmosphere-baseline`), was 0.556 s/step.

**Compute.** The runtime lived 0.526 h. At the 1.32 CU/h a standard T4 was
billed at on 2026-12-13, that is an estimated **0.69 CU**. This is an
estimate from the lifetime, not a reading of the account. Most of the
lifetime went to bringing files back: `execute_code` has a per-minute
quota (HTTP 429), and one kernel session stopped answering after about
20 MB of output.

**Projection, not measured beyond five days.** At 0.122 s/step and
dt = 1200 s:

| Duration | Wall time | Compute units |
| --- | --- | --- |
| 100 days | 0.24 h | 0.32 |
| 300 days | 0.73 h | 0.97 |
| 1000 days | 2.4 h | 3.2 |

Halving the step doubles both. Runs longer than an hour have not been
tested on Colab from a cloud session.

## Files

- `config.json`, `experiment.json`, `invocations.jsonl`, `events.jsonl`,
  `series.json`, `means.npz`: as written by the run.
- `states/*-d00005.npy`: the day-5 atmosphere state, the skin temperature
  and the sand cells (K, 19 × 2048).
- `files-sha256.json`: size and SHA-256 of every file the run wrote. That
  includes the states of days 1–4 and both checkpoints (6.5 MB each), which
  are not kept here. The run reproduces them bitwise in under a minute on a
  T4, and the resumed run showed that.
- `colab/`: job logs and exit records.

The slab comparison run is in
`../dev-thai-ben2-ck-layer-linear-T21L40-5d-3f37a2e-t4/`. Its records are
kept; its states and checkpoints are not, and their hashes are listed
there.
