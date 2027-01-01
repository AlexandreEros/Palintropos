# Changelog

What each version of Palintropos contains, what changed numerically, what has
been validated, and what users should expect. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/) in its 0.y form, where a minor
version may change defaults and identities. How entries are written and
reviewed, and how a release is cut, is in [RELEASING.md](docs/RELEASING.md).

Each entry under **Added** carries one maturity label. A label describes the
software, never a planetary result:

| Label | Meaning |
| --- | --- |
| **production** | A supported path, used by default or by a documented command, and verified against requirements derived from its mathematics and physics: analytical, manufactured or independent reference solutions, convergence, conservation. Agreement with a previous implementation is not on its own such verification. Production does not by itself validate any planet's climate. |
| **opt-in** | Implemented and tested, but off unless a configuration or option selects it. Defaults and recorded identities are unchanged by its presence. |
| **development** | Experiment configurations, presets and evidence toward a validation target. Results are measurements, not a reproduction or a validation. |
| **prototype** | Demonstrative; not validated physics. |
| **migration** | Part of a staged reimplementation. The stages still outstanding are named. |
| **tooling** | Developer, provenance or documentation tooling; no model capability. |

## [Unreleased]

### Added

- **opt-in** — **Experimental FP32 arithmetic for the native leapfrog step** of Held–Suarez and
  radiative runs: `integration.precision = "mixed"` (FP32 transforms and column terms) or `"single"`
  (FP32 state too), around FP64 references, with the atmosphere's mass held. The default, `"double"`, is bitwise unchanged
  ([measurements](docs/validation/leapfrog-precision/README.md)).
- **prototype** — **`tropoi compact RUN.trop` writes a long run as a few functions of time**: harmonics of the solar day and the
  orbit, a trend, modes of weather, and the first and last states exactly. `tropoi viewer` holds those in place of the saved
  states and sums them for what a plot shows. Two years of Mars take 52 MiB of GPU memory in place of 1312 and open in 0.6 s. The
  copy is lossy (95 % of the variance of the wind, 99 % of that of T), says so in the window, and leaves the run as it is
  ([measurements](docs/validation/compact-runs/README.md)).
- **opt-in** — **One capsule from a run and its continuation**: `tropoi finalize RUN_DIR FORK_DIR
  --out FILE.trop` joins them, storing the state they share once and keeping the records of both.
- **opt-in** — **A radiative run can stop itself in radiative balance**, judged on multi-orbit
  means and their trend, **or at the end of a given orbit** (`time.stop`), write 32-bit
  results (`output.precision`), save the fluxes of chosen states (`output.radiation_steps`), leave
  the ground to the checkpoints (`output.ground`), keep its last checkpoint beside the rolling ones
  (`output.keep_final_checkpoint`) and end as a directory (`--no-capsule`). Defaults, recorded
  configuration hashes and computed states are unchanged ([README](README.md#outputs-and-saved-runs)).
- **production** — **A radiative checkpoint is enough to restart from**: it carries its run's
  configuration, so `--fork-from` and `--continue-from` accept the file without its directory.
- **production** — **A completed run is one `.trop` file.** BVE, SWE, PE, Held–Suarez and
  radiative runs now end as `runs/<run>.trop`, a ZIP file with `atmosphere.npy`,
  `surface.npy` (which now holds ln pₛ), `substrate.npy` and `radiation.npy`, five axes
  each with their own times, and `trop.json`: units, grids, constants, the original
  command line and the resolved configuration. It replaces the run directory, which is deleted
  with its checkpoints once the capsule has been compared with it value by value.
  `--keep-intermediates` keeps it, and `--continue-from` needs it. An interrupted run is resumed as before.
  `tropoi finalize RUN_DIR` finishes a completed directory. `run_initial_state` returns
  the capsule. Every reader takes capsules as well as earlier directories. The computed
  states are unchanged. Airless runs still write a directory
  ([format](docs/ARCHITECTURE.md#output-capsules-and-provenance)).
- **development** — **Radiative fluxes are saved**: upward and downward longwave and shortwave
  and the direct beam, at every layer interface, every fourth saved state
  (`output.radiation_interval_steps`).
- **production** — **Every completed run holds its initial and its final state.** Radiative
  and Held–Suarez runs save day 0, with the surface and ground temperatures, and
  Held–Suarez runs their last day; a continuation saves the state it starts from. An
  interval that does not divide the duration no longer drops the end. `--n-snapshots` 0 and
  1 are refused. `tropoi finalize` refuses earlier directories that lack either state;
  they still open as directories. The integrated states are unchanged.
- **production** — **`tropoi run ... --fork-from CHECKPOINT`** starts a new radiative trajectory
  from another run's complete restart state, on any commit or environment. The duration
  and the physics may be changed; the grids, the ground's cells and the time step may not.
  `fork.json` and the capsule record the parent, its SHA-256, the changed fields and that the
  run is not a replay. `--continue-from` is unchanged.
- **opt-in** — **`tropoi import-gcm`** keeps the published NetCDF output of another climate model
  in one `.gcm` file, with every value and attribute, and `tropoi viewer` shows it on the
  model's own grid, beside Palintropos runs. It reads ExoCAM, LMD-G, ROCKE-3D and UM output as
  published by THAI. A `.gcm` file is not a run: no command starts, continues, forks or finalizes from it
  ([format](docs/ARCHITECTURE.md#output-of-other-climate-models)).
- **tooling** — **One command installs everything**: `uv sync --extra viewer`, from a lock
  file, with Python 3.13, pyglet and, on Linux, the CUDA 11.8 libraries (also alone, as the
  `cuda` extra). They are found without `LD_LIBRARY_PATH`. Python 3.14 is refused at
  installation, because CuPy 13.4.0 has no build for it. `tropoi viewer` checks all it needs before
  reading data and lists everything missing at once ([Install](README.md#install)).
- **opt-in** — `tropoi viewer` opens `.trop` files directly, and shows from them the surface
  and ground temperatures, the radiative fluxes and their net.
- **opt-in** — `tropoi viewer` shows the elevation of the surface and the geopotential: the
  hydrostatic Φ of a σ level, or the free surface of a shallow-water run. The stored logarithm of
  surface pressure and surface pressure itself are now two quantities.
- **opt-in** — `tropoi viewer` has a new window, with the plot at its centre: one searchable menu of quantities by symbol,
  name and unit, the colours and their limits beside the plot, a row for each slice, and the timeline below them. A panel, which
  folds away, shows a globe that says where on the planet the plot is, the orbit where the run records one, and eight
  coordinates: longitude, latitude, vertical and time, each with its spectral partner. Every coordinate has a menu for its role
  and range, and a slice keeps its value while its coordinate is away. The colours say what kind of quantity is shown: values
  about zero, temperature, magnitudes, mass and depth, and elevation each have a map of nearly even steps, and the argument of
  complex values is red at 0, green at 2π/3 and blue at 4π/3, all equally light. Numbers use a power of ten in the unit instead of e-notation, contour labels sit in a gap
  of their line, and H shows the keys. The smallest window is now 1360 × 760.
  Whole-run limits for the magnitude spectrum of a signed field no longer straddle zero, which had
  washed out its triangle.
- **opt-in** — `representation.diagnostics.energy_flux`: how the rotational wind moves kinetic energy
  between scales, per degree, from the vorticity a run has already saved. `tropoi viewer` shows it.
- **opt-in** — `tropoi viewer` shows primitive-equation runs on surfaces of constant pressure, or with
  pressure as an axis (`--slice pressure=250hPa`, or the picker of the vertical): linear in ln σ
  between levels, as in `pe_surfaces`, with separate colours below the ground and outside the levels.
  Geopotential height is a third choice (`--slice height=5km`), with isobars for pressure.
- **opt-in** — `tropoi viewer` draws spectra on logarithmic axes of degree and order, with the
  wavelength above. Kinetic energy by degree also shows its divergent part, earlier states or means of intervals (how many,
  how far apart, or none) and two slopes to compare with, and below it the energy flux between scales, now and through the run.
- **opt-in** — `tropoi viewer` shows the vertical motion of a primitive-equation run (σ̇, ω and w = Dz/Dt), its meridional mass
  streamfunction, and the streamfunction of the solenoidal flow in any plane of longitude, latitude and the vertical, with open or closed
  sides. Streamlines and contours with arrows can be drawn over sections, not only maps, and over any quantity (`--lines`, `--sides`). The axes of longitude,
  latitude and the vertical can show a part of their range.
- **opt-in** — `tropoi viewer` shows the waves round each parallel: order m beside latitude (`--x order --y latitude`, or ⇄ on
  longitude), as power or as magnitude and phase, also against σ, time and frequency. Unlike the spectrum by degree it exists for
  the winds u and v. An order now takes longitude's place alone; before, it brought degree along.
- **opt-in** — `tropoi viewer` gives each kind of coordinate one icon and one colour on every label,
  and a label can be dragged to an axis, the timeline, the rows of slices or another slice. The line above
  the plot says what letting go gives. Every drop is also a few clicks in the menus.
- **opt-in** — `tropoi viewer` writes times in the planet's sidereal days, or in solar days, orbits, hours, seconds or Earth days, and in
  seconds where the run records no rotation. A typed time needs a unit (`5T_sid`, `5T_sol`, `12h`, `2earthd`): a bare `d` is refused, with the
  reason. Other commands read times as before.
- **opt-in** — `tropoi viewer` can rebuild the whole run from its mean and its strongest frequencies in time (Y, a slider, or
  `--frequencies 2`), and says which they are, the share of the variance of wind, temperature and ln pₛ they hold, and the room they would take
  ([guide](src/tropoi/representation/visual/gpu_viewer/README.md#fewer-frequencies)).
- **opt-in** — `tropoi viewer` draws lines over its maps (O): oriented streamfunction contours for
  vorticity, streamlines of the conservative wind for divergence, geopotential height in km,
  isobars in hPa or bar for ln pₛ, and moving streamlines of the full wind for wind speed.
- **tooling** — Two completed runs to open right after cloning, `examples/W5.trop` and
  `examples/THAI-Ben2-3d.trop` ([what they are](examples/README.md)).
- **opt-in** — `tropoi viewer [RUN ...]`, a GPU viewer in a desktop window, on Windows and
  Linux. It holds every saved state of a BVE, SWE or PE run in GPU memory; time, σ, latitude
  and longitude each take an axis, a slice or a reduction (over all or part of
  the coordinate), and any slice can be played; it also shows coefficient bands and spectra. It can
  open directly on a selection (`--quantity`, `--x`, `--y`, `--slice`, `--mean`, `--min`, `--max`, `--sum`). Without a run it lists those
  under `runs/` to choose from. Needs a CUDA GPU and the new `viewer` extra (pyglet).
  `tropoi view` (Viewer 3.1) is unchanged and still covers quantities this one does not
  ([guide](src/tropoi/representation/visual/gpu_viewer/README.md)).
- **opt-in** — **Temporal frequency in the GPU viewer** (F, or `--slice frequency=2.4T_sid`): a coordinate like the
  others, for maps of the magnitude and phase of one period, spectra, spectrograms, waves by zonal
  wavenumber and sense, and coherence with a point, of any quantity saved at even intervals (states off the interval, such as a run's
  last, are left out of the transform alone, and listed), in runs and in
  `.gcm` files ([guide](src/tropoi/representation/visual/gpu_viewer/README.md#frequency)). From one model's file to the next the
  viewer stays at the same pressure, latitude and longitude.

- **opt-in** — `tropoi run EXPERIMENT --continue-from PARENT/checkpoints/checkpoint-s<step>.npz`
  (radiative models) continues another run exactly, in a new run directory, with different
  output settings: snapshot and checkpoint cadence, and the number of checkpoints kept. The
  parent's configuration and checkpoint are verified (array SHA-256s, `meta_sha256`, the
  parent's `config_sha256`), and every other configuration field must equal the parent's.
  Everything both runs write is compared bit for bit with the parent's, and the first
  difference stops the run. On another commit the continuation is a verified replay: the
  checkpoint's recorded environment must match, every parent checkpoint in the interval must
  be reproduced, and the run may not go past the parent's last checkpoint. `parent.json` and
  `verification.json` record the basis and the evidence (`tropoi.run.continuation`).

- **Snapshots every N steps for the radiative model** (opt-in).
  `output.state_interval_steps = N` also writes the full state, skin and
  substrate every N steps as `states/<name>-s<step>.npy`, for cadences that
  are not whole days (for example six per orbit). Unset, it changes nothing,
  and existing configuration hashes are unchanged.
- **A conductive ground under the radiative atmosphere** (opt-in).
  `[surface]` with `kind = "conductive"` (strata and mesh as for the airless
  model) replaces the slab with the backward-Euler substrate. The radiation
  scheme owns the surface's albedo, emissivity and emission; the sensible
  flux is linearized into the ground's solve and the air receives what the
  ground took. New series entries `substrate_energy`, `substrate_geothermal`,
  `substrate_energy_residual`, `system_energy_residual` (both residuals count
  the geothermal flux through the ground's base as an input) and the
  substrate's Newton statistics; `states/substrate-d<day>.npy`. Slab runs are
  unchanged.
- **`dev-thai-ben2-ck-layer-linear-sand`** (development): THAI Ben 2 over
  the THAI sand (C = 2e6 J m^-3 K^-1, I = 2000 SI, 3 m, insulating base).
  Five days on a T4 in
  `docs/radiation/evidence/dev-thai-ben2-ck-layer-linear-sand-T21L40-5d-3f37a2e-t4/`.
  Known limitation: at its default 1200 s step it failed at day 6.81 in a
  30-day study (issue #47, open). It is not shown to be suitable for longer
  integrations at its defaults.
- **Experiment documents and one catalogue behind `tropoi run`, `list` and
  `inspect`** (migration). An experiment is one TOML or JSON document in
  sections shared by every model (planet, orbit, star, atmosphere, surface,
  terrain, initial, physics, discretization, integration, time, output).
  `tropoi run EXPERIMENT` runs a built-in definition, a user definition
  (`--definitions DIR`, `TROPOI_EXPERIMENT_PATH`) or a document path, with
  `--set section.key=value` overrides and `extends` between documents.
  `tropoi list experiments` lists exactly what `run` resolves.
  `tropoi inspect EXPERIMENT` and `run --show-config` show the resolved
  configuration without CUDA. Held–Suarez and radiative experiments are
  reachable from `tropoi run` for the first time, and rerunning the same
  command resumes them from their checkpoints. Every former Held–Suarez,
  radiative and airless preset is a definition. Each recorded radiative and
  Held–Suarez run (`docs/radiation/evidence`, `docs/runs`) is checked to be
  its definition with the run's recorded duration, heating, step and
  damping, quantity by quantity and exactly. Historical
  configuration hashes are not reproduced and not required. Recorded runs
  keep their own documents and provenance
  ([src/tropoi/run/experiment/README.md](src/tropoi/run/experiment/README.md)).
  Each new run keeps the resolved document and how it was resolved
  (`experiment.json`, `invocations.jsonl`). Checkpointed and airless runs
  are written to `<out>/<name>-<8 hex of the execution fingerprint>`, and
  a directory is reused only when its record holds the same full
  fingerprint.
  Outstanding stages: shared planet, star, orbit and material data named
  from documents; reporting intervals in physical time (#99); opacity and
  terrain assets by identity; the remaining `python -m` commands.

### Removed

- **The flat-Mars experiments** `dev-mars-gray-flat`, `-sponge`, `-sponge-implicit`,
  `-bl` and `-bl-most`, with their presets, Isca's sigma grid, and
  `isca_mars_longwave` and `isca_mars_shortwave` (use `OpticalDepthProfile` with
  `GrayLongwave` or `GrayShortwave`). Reproducing Isca is no longer a goal. Every
  component they used remains and can be selected from a document. Their files,
  which contain that grid, are removed as well;
  [FLAT_MARS_RECORD.md](docs/radiation/FLAT_MARS_RECORD.md) keeps the outcomes and
  replaces the plan and the audit. `judge_mars_pilot.py`, which applied only
  their criteria, is removed.
- `transforms/cuda/legendre.cu`, whose only user was the legacy transform.
- `tropoi run bve --preset`, `tropoi list presets` and `tropoi.run.bve.presets`.
  The two bundles are the experiments `rh4` and `two-vortices-quick`
  (`tropoi run rh4`), which resolve to the same configurations.
  `initial_state_from_preset(preset=...)` names an experiment.

### Changed

- **The GPU viewer loads only the degrees a run retains.** The stored degrees above its retained
  truncation are zeros. A T21 run takes 8 % less GPU memory and a T42 run 4 %, every value is the
  same, and the axes of degree and order end at the truncation.
- **The GPU viewer opens longer runs on a small card.** It leaves 400 MiB free beside the states where it
  left 30 % of the free memory, and the transform behind a long run's frequencies is sent to the card in
  blocks. Two Martian years at T21L25 with six states a sol (8025 states) open and transform on 2 GB.
- **The top sponge and the boundary-layer depth no longer rest on Isca** (GPL-3.0). The
  sponge's source is Polvani & Kushner (2002), para. 24; its expression, the formula as
  printed there, is unchanged, and its rates and signature equal those recorded by THAI
  Ben 2 run C. The depth search is rewritten from Frierson et al. (2006), eq. 16, and
  is bit-identical on 720 000 random columns in NumPy and in CuPy.
- **The spherical-harmonic basis kernel is rewritten** (`sh_matrix.cu`, used by every
  GPU transform). It recurs on the normalized functions and forms no factorial. The
  previous kernel returned wrong values from degree 88, so any transform above
  `l_max = 87` was wrong; below that, results change at rounding level (at most 8e-14 in
  a basis value) and the error against SciPy falls by about a factor of two. A GPU run made
  before this change therefore cannot be continued bit for bit after it: `--continue-from`
  across it stops at the first difference. Use the run's recorded commit. The legacy
  `LatLonSphericalHarmonics` takes its tables from the same kernel.
- **The Monin–Obukhov modules are rewritten from NOAA-GFDL FMS** (Apache-2.0) instead of
  Isca (GPL-3.0). On 200 000 random columns and three option sets the host solve is
  bit-identical to the previous one. The constants `ISCA_*` are renamed `MAX_ITER`,
  `TOLERANCE`, `ZETA_MIN`, `SMALL` and `USTAR_MIN`.
- **A radiative–dynamical time step no longer has to divide 86 400 s**
  ([#99]). `RadiativeConfig` accepts any positive `dt` and any
  `radiation_interval`; a 110 s step is admissible. A "day" is
  now only the reporting unit: day d's sample, state files and checkpoint
  belong to the first step that reaches d × 86 400 s
  (`RadiativeConfig.step_at`), and `series.json` gains `seconds`, each
  sample's model time. Checkpoints carry the held radiative fluxes and the
  call count that schedules them, so a run resumed at any step, mid
  radiation interval included, continues the uninterrupted run exactly.
  *Compatibility*: configuration hashes are unchanged, and a `dt` that
  divides a day reports on exactly the steps it did. The energy rate is
  divided by the elapsed model time rather than by 86 400 s, the same
  number whenever `dt` divides a day. A checkpoint written before this
  change still resumes by restarting the radiation schedule, as it did.
  *Verification*: `tests/test_radiative_dynamical.py`, a split run
  bit-identical to the uninterrupted one at 1200 s with intervals 4 and 5
  and at 1100 s (needs a GPU), and the schedule on the host.

- **The boundary layer's implicit vertical diffusion runs in native code**
  (Stage H of the PE migration, [#104]).
  `tropoi.physics.boundary_layer.implicit_column_diffusion` keeps its
  signature; `pt/physics/column_diffusion.h` assembles each column's
  symmetric, strictly diagonally dominant matrix once and eliminates it
  with the canonical `pt::thomas`, on the GPU through NVRTC and on the CPU
  through a new library, `tropoi.physics._column_diffusion_native`. The
  wind's u and v share one assembly and one launch. The CuPy elimination
  it replaces is removed.
  *Numerical change*: results differ from 0.4.0 at round-off, in the last
  bits of the boundary-layer winds and, through them, of everything
  downstream; the D3 study measured the largest difference at about
  1.3e-16 of a column's scale, with equal accuracy against an
  extended-precision solution and equal conservation. The CPU and CUDA
  builds perform the same correctly rounded operations in the same order,
  so they agree bitwise. *Verification*: accuracy against an
  extended-precision solution within the conditioning bound
  `8 K eps cond(A) max|x|`, conservation within the backward-error bound,
  the maximum principle, and bitwise CPU/CUDA equality, which needs a GPU
  (`tests/test_column_diffusion_native.py`). *Performance*: the study
  measured 9.14 → 0.20 ms per solve and 18.2 → 0.29 ms for the u/v pair on
  a T4; the end-to-end effect on a run is to be measured.

### Performance

- **The semi-implicit leapfrog step runs in native code** ([#183]).
  Held–Suarez and radiative runs on the "fine" Gauss product grid take their steps
  in three CUDA launches around the batched transforms
  (`pt/temporal/leapfrog.h`, `tropoi.temporal.leapfrog_native`), with 7K + 3
  syntheses and 4K + 1 analyses instead of 12K + 4 and 6K + 1. The scheme, the
  configuration and the checkpoint format are unchanged.
  *Numerical change*: results differ by rounding. After 600 steps of THAI
  Ben 2 with all its physics the largest difference is 1.2e-12 K in a
  temperature coefficient and 1.8e-11 K in surface temperature. An exact
  continuation (`--continue-from`) of an earlier run therefore stops at the
  first difference; `--fork-from` starts from the same checkpoint.
  *Performance* (T4, median step, ms): THAI Ben 2 T21L40 65.4 → 59.0,
  Held–Suarez T42L20 7.1 → 2.1 (least block times). Method and raw outputs are in
  [t4-leapfrog](docs/validation/pe-performance/t4-leapfrog/README.md).
- **The spectral curl and divergence of all levels are one native launch**
  ([#179]). The coupling step of `SpectralOperators.vector_curl_div_spectral`
  and `_batch` is portable C++ (`pt/spatial/curl_div.h`, CPU library
  `tropoi.spatial._curl_div_native`) in place of a Python loop over levels.
  *Numerical change*: none measured at radii R with R · fl(1/R) = 1; the
  trajectories of the three T4 cases are bitwise unchanged. At other radii results differ by rounding, within the bound the
  header derives and `tests/test_spectral_curl_div.py` asserts, so an exact
  continuation of such a run (`--continue-from`) across this change can be refused.
  *Performance* (T4, bare step, ms): Held–Suarez T42L20 14.4 → 7.9, Earth
  T21L25 24.6 → 17.0, THAI T21L40 109.9 → 85.4. Batching the loop in Python
  recovers nearly all of this. Method and raw outputs are in
  [t4-curl-div](docs/validation/pe-performance/t4-curl-div/README.md).
- **The boundary layer synthesizes the winds of all levels in one batch**
  ([#106]). The 4K per-level scalar syntheses become one batched synthesis
  through the dynamics' `_inv_laplacian`, `_stack_derivs` and
  `_synthesize`. The per-level path is kept as
  `BoundaryLayerDiffusion._winds_reference`.
  *Numerical change*: none measured on the separable evaluator, the
  default. There the winds and the term's tendency were bitwise equal to
  the reference in every state tested. On the dense evaluator the GEMM's
  summation order changes the last bits, within the dot-product
  forward-error bound that `tests/test_boundary_layer_winds.py` derives
  and asserts (CUDA).
  *Performance* (T4, production loop, ms per step): Mars T21L25 with the
  boundary layer 100.6 → 59.9 (1.68×), Mars T42L25 102.4 → 61.6 (1.66×),
  THAI T21L40 185.0 → 130.4 (1.42×). Method and raw outputs are in
  [t4-c4-bl-winds](docs/validation/pe-performance/t4-c4-bl-winds/README.md).

### Validation

- **Reproducibility policy; no advertised benchmark validates the current
  general simulator yet** ([#125](https://github.com/AlexandreEros/Palintropos/pull/125)).
  The owner's [reproducibility policy](docs/REPRODUCIBILITY.md) counts a
  benchmark as validation only when an ordinary user can compose and run it
  through the documented public CLI and the ordinary simulation framework,
  and requires every capsule to archive its fully expanded CLI invocation.
  The [audit](docs/validation/REPRODUCIBILITY-AUDIT.md) finds that no capsule
  records such an invocation. Held–Suarez run 002 used the benchmark-specific
  driver, and the radiative and airless runs went through model-specific
  programs. Their recorded verdicts and numbers are unchanged and remain
  historical evidence about those implementations. The current framework has
  not been evaluated against them.

## [0.4.0] — not yet tagged

This entry covers the 54 pull requests merged after the v0.3.0 baseline,
up to and including [#100]; the version bump itself is [#101]. There is no
`v0.3.0` tag: the baseline is commit `0c6883f` (9 November 2026, "set version to 0.3.0 for
dry-dynamics milestone"), the dry hydrostatic primitive-equation core with
completed Held–Suarez validation. Two pull requests merged into a stacked
branch rather than `main` and arrived with their parent: [#42] (with [#38])
and [#45] (with [#44]).

**Read this first.** v0.4.0 adds a radiative–dynamical path, a new airless
(conductive-regolith) simulation branch, native C++ implementations, and a
new viewer. It also changes the **default spectral transform** on Gauss
grids, the **default grid** of the BVE, SWE and PE cores, the **run-id
format**, and several radiative preset **identities** (see
[Changed](#changed)). Most of the new atmospheric physics is opt-in or
development work: moisture, clouds and general planetary-climate validation
remain outstanding (see [Limitations](#limitations)).

### Added

#### Radiative–dynamical physics

- **opt-in** — Radiative heating for the dry hydrostatic PE core ([#29]):
  absorbing/scattering two-stream thermal and stellar transfer with gray
  optical depths, an enthalpy-conserving dry convective adjustment, a slab
  surface and bulk sensible exchange, coupled through lagged terms in the
  semi-implicit stepper (the zero-term path is bitwise the unforced
  trajectory). Runner and CLI `python -m tropoi.run.radiative`, hashed
  configurations, checkpoints with exact resume, and energy-budget series.
  Supported regime: gray radiation at T21 with the `earth-gray-dry` and
  `jupiter-schneider-liu` numerics, with frictional heating on for any run
  whose budget is interpreted ([radiation status](docs/radiation/README.md)).
- **opt-in** — Frictional heating, which returns as heat the kinetic energy
  removed by drag and hyperdiffusion ([#29]); on by default in the radiative
  presets since [#34] (see [Changed](#changed)).
- **production** — A shared physical description, `tropoi.physics` ([#30]):
  species and compositions (CIAAW 2021 molar masses, strict fractions),
  RRHO thermodynamics, sourced Rayleigh optics with validity ranges, stars,
  Kepler orbits and rotation. Packaged TOML datasets are identified by
  SHA-256 and recorded in new run configurations as `physics_datasets`
  ([shared physics](docs/radiation/SHARED_PHYSICS.md)).
- **production** — Illumination derived from one orbit/rotation geometry
  ([#66]): `OrbitalInsolation`, `StellarIllumination` and `LightSource`
  cover tidal locking, eccentricity, spin–orbit resonance, retrograde spin,
  obliquity and several sources with one calculation; inverse-square flux;
  equation of time. Acceptance register frozen before results:
  [PLANET-ONE-GATES.md](docs/validation/PLANET-ONE-GATES.md).
- **development** — Correlated-k opacity ([#29], [#53], [#56]): a
  `correlated_k` longwave configuration kind reading content-hashed k-table
  archives (`TROPOI_OPACITY_PATH` or `opacity_cache/tables`); a SOCRATES
  spectral-file importer (`tools/radiation/opacity`); correlated-k stellar
  absorption from pinned ROCKE-3D TRAPPIST-1 tables. The tables are
  imported locally and **not shipped** in the repository or the package
  ([opacity records](docs/radiation/OPACITY.md)).
- **development** — THAI dry development presets `dev-thai-ben1`,
  `dev-thai-ben2`, `dev-thai-ben1-ck`, `dev-thai-ben2-ck` and
  `dev-thai-ben2-ck-layer-linear` ([#53], [#56], [#57]), with column and
  vertical-coherence diagnostics (`tools/radiation/thai_*.py`). They are
  not a THAI validation.
- **opt-in** — A layer-linear longwave thermal source,
  `Radiation(source="layer-linear")` ([#54]). The default remains `linear`.
- **development** — (Presets since removed, see [Unreleased](#unreleased).)
  Flat-Mars development toward Isca M-I (Thomson & Vallis
  2019) ([#35], [#36], [#37], [#38]): presets `dev-mars-gray-flat`,
  `-sponge`, `-sponge-implicit`, `-bl` and `-bl-most`; a vertical-path
  shortwave (`VerticalPathShortwave`); an explicit-σ (`interfaces`) grid
  kind; tide and verdict tools in `tools/radiation/`. Outcomes:
  [FLAT_MARS_RECORD.md](docs/radiation/FLAT_MARS_RECORD.md)
  (see [Validation](#validation)).
- **opt-in** — Numerical and physical components developed for that work,
  each off unless configured:
  - an energy-conserving Rayleigh top sponge, `RadiativeConfig.sponge`
    ([#36]);
  - backward-Euler bulk sensible exchange, `"implicit": true` ([#37]);
  - boundary-layer diffusion (FHZ06 stress and implicit vertical
    diffusion, `BoundaryLayerDiffusion`) ([#38]);
  - a Monin–Obukhov surface layer and stability-dependent diffusivity
    from NOAA-GFDL FMS, with an optional fused CUDA
    Newton kernel (`"fused_kernel": true`) ([#42];
    [MONIN_OBUKHOV.md](docs/radiation/MONIN_OBUKHOV.md)).

#### Airless worlds (conductive regolith)

- **production** — A stratified, nonlinear conduction solver ([#61],
  [#67]): material strata independent of the mesh, k(T, z), ρ(z), general
  heat-capacity laws with analytic enthalpy differences, conservative
  backward-Euler with Newton iteration, a nonlinear radiative surface, a
  Kirchhoff-exact diagnosed skin and a geothermal bottom flux
  (`physics.materials`, `physics.substrate`). Since [#79] the step is the
  canonical portable C++ (see [migrations](#native-portable-c)).
- **production** — The airless experiment driver and CLI
  `python -m tropoi.run.airless` ([#67]), with global latitude–longitude or
  Gauss column sets and diagnostic point collections ([#75], [#76]).
- **production** — Configuration-defined runs ([#72]): `--config FILE`
  runs a saved configuration document exactly as saved (a stated
  `config_sha256` must match), and `--steps N` / `--duration SECONDS` run a
  finite transient ending in status `COMPLETED_TRANSIENT`, whose `claims`
  block states what the run does not establish. Stricter configuration
  validation followed in [#73].
- **development** — Mercury presets after Vasavada, Paige & Wood (1999)
  (`mercury-vpw99`, TWO/TOP/BOT, any geothermal flux) and a Hayne (2017)
  lunar-analogue preset kept for testing ([#67];
  [status](docs/validation/PLANET-ONE-STATUS.md)).
- **development** — An idealized Ceres equatorial-column fixture,
  `tests/fixtures/airless/ceres-equatorial-column.airless.json` ([#72]). It
  demonstrates the configuration launcher with a reproducible two-sol
  transient simulation from an idealized start; it does **not** establish
  an equilibrated or validated Ceres climate (see
  [Limitations](#limitations)).

#### Native portable C++

- **production** — A `tropoi.numerics` bottom layer ([#78]), and native
  build tooling with one optional CPU library per owning layer ([#95]):
  identities are the `#include` closure of each driver plus its flags,
  checked at load against a compiled-in digest and ABI version. Canonical
  numerical primitives: Thomas, safeguarded Newton, `pt::sqrt`/`pt::log`,
  table lookups, the blocked pairwise sum ([#95]), and two canonical
  level-axis operations ([#100]).
- **migration (complete)** — The airless substrate step: one C++
  implementation compiled by NVRTC for CUDA and built as a CPU library
  ([#79]); Newton residuals evaluated once ([#80]); validation, forcing,
  report and accumulation fused into one synchronization per step ([#81]);
  GPU-first execution ([#82]). It was bitwise against the former Python
  step on the T4 before that reference was removed in [#83].
- **migration (in progress)** — Radiative transfer ([#95], [#96]):
  `Radiation.fluxes` runs the native two-stream adding, correlated-k optics
  and spectral sum on CUDA and the CPU. Stage R3, removing the Python
  reference `tropoi.physics.radiation._reference`, is **not started**
  ([record](docs/validation/radiation-native/README.md)).
- **migration (in progress)** — PE dynamical core, following measured
  bottlenecks ([#97]): spectral derivatives batched over levels ([#98], in
  Python) and the sigma-coordinate column operators in C++ ([#100]). Stage
  H, the boundary-layer solve through `numerics`, is not in this release:
  its study found the canonical Thomas solve as accurate and conservative
  as the production one (largest difference about 1.3e-16 of column
  scale) and about 46× faster per solve on the T4, and its integration
  follows this release ([record](docs/validation/pe-performance/README.md),
  [study](docs/validation/atmosphere-baseline/README.md)).

#### Visualization

- **production** — `tropoi view CAPSULE …`, an offline browser viewer for
  saved BVE, SWE, PE and radiative archives ([#58]): globe and map, playback,
  streamlines, linked column profiles, meridional and zonal sections, zonal
  means and the meridional mass streamfunction, with provenance on every
  plot.
- **production** — Viewer 3, one four-coordinate selection model for
  atmospheric and airless archives ([#86], [#88]): longitude, latitude,
  vertical and time each take a role (axis, fixed, reduced or none);
  geopotential height above the surface; point histories; native-level
  airless profiles. Then Mean/Min/Max reductions and density ([#89]);
  flat-map wind streamlines as a layer ([#90]); ψ contours, full-wind
  streamlines and arrows with the kinetic-energy split ([#91]); contours of
  the mass streamfunction ([#92]); σ velocity and mass-continuity
  diagnostics ([#93]).
  Several reduction conventions are **provisional** and await owner review
  ([decision register](docs/validation/viewer3/workspace-consolidation/DECISION_REGISTER.md)).
- **prototype** — A standalone sky page, `docs/sky.html` ([#22], [#30]):
  Rayleigh single scattering of a blackbody star by an explicit gas mixture,
  labelled on the sky as a visual prototype ([SKY_VIEW.md](docs/SKY_VIEW.md)).

#### Provenance, architecture and verification

- **tooling** — `tropoi capsule fetch` and `tropoi capsule verify` ([#31]):
  25 evidence capsules and two analysis bundles preserved with SHA-256
  receipts covering every file, Drive file-ID indexes, and verified
  retrieval ([run index](docs/runs/README.md),
  [inventory](docs/validation/run_archive_2026-11-12/README.md)).
- **tooling** — Architecture documentation that covers every package,
  class and discovered entry path, enforced in CI ([#23]); an exhaustive
  class tree and offline class atlas ([#32]); an interactive architecture
  atlas with runtime traces, dispatch analysis, and a lifecycle migration
  proposal in which no production code moves ([#33];
  [architecture](docs/architecture/README.md)).
- **tooling** — Decision and evidence records for the substrate
  consolidation ([#74]), the atmospheric T4 baseline ([#84]), commit-level
  evidence maps after squash merges ([#83], [#85]), and profiling and gate
  tools under `tools/colab/` and `tools/radiation/`.

### Changed

Compatibility notes come first. Recorded runs and capsules keep their
bytes, names and configuration hashes; a run that must be reproduced byte
for byte is reproduced from the commit its manifest records
([evidence and identity](docs/RELEASING.md#evidence-identity-and-numerical-acceptance)).

#### Defaults and numerical results

- **The default spectral transform is the separable FFT + Legendre
  evaluator** on Gauss grids ([#43]). It agrees with the previous dense
  evaluator to 1e-16–1e-14 relative (full PE tendency 7.5e-15 at T21,
  1.8e-14 at T42), that is, to round-off; results differ from dense runs
  only in their last digits. The dense evaluator and the
  geodesic grid remain selectable, are deprecated, and warn
  (`DEPRECATED:`); `TROPOI_SH_BACKEND=dense|separable` selects the
  evaluator without code changes. Manifests record `transform_backend` and
  `transform_evaluator`, checkpoints record the evaluator, and a resume
  that would change it is refused.
- **The default grid is Gauss latitude–longitude** for BVE, SWE, PE and
  `Planet.generate`, sized from the truncation by
  `gauss_grid_for_truncation(l_max)` (the 3/2 rule, even `nlat`,
  `nlon = 2·nlat`; T21 → 32×64, T42 → 64×128) ([#44]). Explicit dimensions
  still win. The geodesic grid must now be requested explicitly. Because
  the right-sized grid enlarges the CFL length scale, lat–lon runs that
  previously inherited 128×256 take about 3.95× fewer steps.
  Held–Suarez and the radiative core set their own grids and are unaffected.
- **Preset identities moved with the grid** ([#44]): `rh4` (now lat–lon
  32×64), `two-vortices-quick` (lat–lon 14×28; its 12×24 dimensions were
  removed), `swe-default`, `swe-williamson5`, `pe-thermal-wave` and
  `pe-orographic-rest` have new configuration hashes. `tropoi run bve
  --preset rh4` no longer runs the geodesic configuration that
  [VALIDATION.md](docs/VALIDATION.md#rh4-benchmark) records.
- **Saved-run replays use the current evaluator** ([#44]): diagnostics
  re-derived from an older capsule move only in their last digits.
  Configurations without a `"grid"` key are still read as geodesic
  (`LEGACY_GRID_TYPE`), which the five grid-less BVE capsules require.
- **The radiative presets turn frictional heating on** ([#34]).
  `earth_gray_dry()` and `jupiter_schneider_liu()` default to
  `frictional_heating=True`, their default experiment ids follow the flag,
  and the CLI gains `--no-frictional-heating`. The `RadiativeConfig` field
  default remains `False`, so older configuration files still load as the
  unheated experiment.
- **Radiative preset hashes changed with the illumination geometry**
  ([#66]). The `jupiter-schneider-liu`, `dev-thai-*` and
  `dev-mars-gray-flat*` presets now state their forcing as an orbit
  (forcing equal to the archived formulas to ≤ 1e-12; the Mars hour angle
  gains the equation of time) and have new `config_sha256` values;
  `earth-gray-dry` keeps `748cec4b…`. The configuration kinds
  `instantaneous` and `tidally_locked`, and `InstantaneousInsolation` /
  `TidallyLockedInsolation`, are removed; the builder rejects them and
  points to tag `substrate-cpu-verified-v1`. The THAI Ben 2 requirement G8
  (bitwise rerun at a new commit) no longer holds, because the zenith
  cosine changes at round-off level; the requirement and its evidence are
  unaltered ([shared physics](docs/radiation/SHARED_PHYSICS.md)).
- Canonical CIAAW molar masses shift the presets' gas constants by
  ≤ 5e-5 relative ([#30]); configuration hashes were unchanged by that
  change.

#### Run identifiers, archives and configuration

- **Run ids name their grid** ([#45]): the grid token is
  `gl{nlat}x{nlon}` for Gauss lat–lon (for example `…_rh4_rot24h_gl32x64_l21_dt6h`)
  and `r{resolution}` for geodesic, as before. Ids stay eight
  underscore-separated tokens, and configuration hashes did not move.
  Four committed capsules carry an `r…` token for a lat–lon grid;
  `config.json` is authoritative ([reading a run id](docs/runs/README.md)).
- **Airless point collections publish per-point diagnostics** ([#75]):
  `points` runs store no area weights and write `per_point_<quantity>_W_m2`
  series and per-point cycle entries instead of `mean_*`/`global_*` keys.
  `column_kind` is recorded in `config.json`, `grid.npz` and each cycle
  entry. Global lat–lon runs are numerically unchanged.
- Airless `grid.npz` stores `lat_rad`, `lon_rad` and `layout`, and replays
  use them ([#76]); `state.npz` records each cycle's `dt`, `first_step` and
  cadence ([#72]).
- New provenance in `config.json`: `physics_datasets` ([#30]),
  `substrate_implementation` ([#79]), `radiation_implementation` ([#96]),
  and the execution environment from `execution_identity` ([#82]).
- The viewer's HTTP routes `structure` and `diagnostic` are replaced by one
  validated `select` route; `frame` remains for the globe's binary format
  ([#86], [#88]). The legacy flat map is replaced by the Explorer, and the
  globe follows the Explorer's selection ([#89]).

#### Execution and installation

- **Airless runs are GPU-first with no CPU fallback** ([#82]). The CUDA
  backend is the default; the CPU is used only on explicit request
  (`--device cpu`, `backend="numpy"`, or
  `TROPOI_EXECUTION=cpu-verification`), and an unusable CUDA fails before a
  run directory is created. The airless command's `--backend {numpy,cupy}`
  option (default NumPy) is replaced by the hidden `--device {cuda,cpu}`.
  CPU runs no longer import CuPy. Held–Suarez and the radiative runners are
  unchanged and remain GPU-only.
- `pip install -e .` builds the optional native CPU libraries when GCC or
  Clang is available ([#79], [#95]); without them the package installs and
  GPU execution works, and CPU execution fails with build instructions.
  MSVC is not supported. GPU kernels compile at run time through NVRTC and
  are cached on disk.
- Airless runs with one worker start no process pool, and several workers
  use `spawn` where `fork` is unavailable, fixing every airless run on
  Windows ([#72]).

#### Python API

- Removed: `tropoi.spatial.optics` (moved into `tropoi.physics`) and
  `GasMixture` ([#30]); the `transform_backend=` parameter of
  `build_planet`, `build_swe_model` and `build_pe_model` ([#44]); the
  `chunk` argument of `Radiation.fluxes` ([#96]); the layer-mean skin mode
  of `ConductiveSubstrate` ([#67]); `materials.conductivity_derivative` and
  the Python Thomas solver ([#83]).
- Moved: the substrate time step to
  `tropoi.temporal.substrate.BackwardEulerSubstrate`, with the Thomas solve
  in `tropoi.numerics` ([#78]).
- Now required: `ConductiveSubstrate` albedo, emissivity, geothermal flux
  and initial temperature; `ConductiveSubstrate.constant` heat capacity
  plus one of k or I; `Stratum.radiative_reference_temperature` when its
  radiative coefficient is non-zero; `SlabSurface` albedo and emissivity
  ([#77]); explicit `ConductiveSubstrate` interfaces, from
  `tropoi.spatial.vertical` ([#76]).
- Compositions without optical data are refused by the consumer that needs
  them, by name ([#30]); unsupported radiation providers are refused when a
  `Radiation` is built ([#96]).
- `tropoi gen`: `--grid-resolution` selects geodesic explicitly (and
  warns), `--nlat`/`--nlon` are added, and asking for both grid families is
  refused ([#44]).

#### Documentation and fixes

- The reference hierarchy was aligned with the v0.3.0 dry dynamics ([#27]):
  subsystem guides moved beside their code, superseded audits and completed
  plans were removed (recoverable from Git history), and status claims were
  corrected.
- Security: data-derived values in the architecture atlas are escaped, and
  runtime traces are type-checked when loaded (CodeQL
  `js/xss-through-dom`,
  [issue #62](https://github.com/AlexandreEros/Palintropos/issues/62))
  ([#63], [#64]).
- A browser test's fixed sleep was replaced by polling ([#28]).

### Performance

Measurements are on the hardware named, with the method in the linked
record. They are not guarantees for other hardware.

| Change | Measurement | Record |
| --- | --- | --- |
| Separable transform ([#43]) | Full PE step 10.76 → 0.67 s at T42 (16.1×), 0.864 → 0.372 s at T21 (2.32×); CuPy pool at T42 422 → 75 MB (GeForce MX110) | [#43] |
| Right-sized default grid ([#44]) | about 3.95× fewer steps for lat–lon runs that inherited 128×256 | [#44] |
| Fused Monin–Obukhov kernel, opt-in ([#42]) | 34.5 → 1.35 ms at 2,048 columns (25×) (MX110) | [MONIN_OBUKHOV.md](docs/radiation/MONIN_OBUKHOV.md) |
| Native substrate step ([#79], [#80], [#81], [#83]) | Complete airless runner at 90×180×51: about 106 ms/step (Python/CuPy reference) → 29.6 ([#79]) → 21.0 ([#80]) → 19.4 ([#81]) → 19.5 ms ([#83]); memory pool 375 → 93 MB; warm kernel load 0.037 s (Tesla T4) | [consolidation evidence](docs/validation/consolidation-evidence/) |
| Native radiative transfer ([#96]) | One THAI `Radiation.fluxes` call 0.962 → 0.152 s; Earth gray call 27.1 → 2.1 ms (T4) | [radiation-native](docs/validation/radiation-native/README.md) |
| Batched spectral derivatives ([#98]) | Held–Suarez T42 38.4 → 26.9 ms/step; Earth gray T21 68.2 → 40.3; THAI 288 → 242 (T4) | [pe-candidate1](docs/validation/pe-candidate1/) |
| Native σ-column operators ([#100]) | Held–Suarez T42L20 27.7 → 13.7 ms; Earth T21L25 48.5 → 24.6; THAI T21L40 249.7 → 219.0. Cumulative since the post-R2 baseline: −66 %, −66 %, −27 % (T4, medians) | [pe-candidate2](docs/validation/pe-candidate2/README.md) |

### Validation

What this release's evidence establishes, and how far it reaches. Three
distinctions run through it: a capability can exist without comprehensive
scientific validation; a numerical implementation can be verified without
validating a planetary climate; and a published comparison that no
comparable experiment has attempted is **not evaluated**, not failed. A
historical verdict is reported as what it was, alongside what the evidence
behind it establishes. The v0.3.0 Held–Suarez acceptance results are
unchanged and were not re-run.

- **Gray radiative–dynamical energy accounting** ([#29], [#34]). The energy
  criteria A1–A4 are applied by tests to the committed evidence. The
  pre-registered controlled comparison C1–C4 (300-day dry gray Earth,
  heated and unheated, T21L25, NVIDIA L4) met all four criteria; the heated
  residual was −0.0016 W m⁻². Established for the tested configurations
  only; no published 3-D radiative benchmark was reproduced
  ([radiation status](docs/radiation/README.md),
  [test results](docs/radiation/TEST_RESULTS.md)).
- **Flat-Mars development runs** ([#35]–[#38]). Engineering experiments
  toward Isca M-I (Thomson & Vallis 2019), **not an M-I reproduction**. The
  paper's quantitative M-I result is a seasonal zonal-mean wind (its
  Fig. 4b, L_s 225°–315°), compared *qualitatively* with MACDA; the runs
  are T21, flat, at most 60 sols, and cover L_s 0°–29°. The published
  comparison is therefore **not evaluated** by any Palintropos experiment.
  - *What the evidence establishes.* The integrations stay finite, within
    plausible temperatures, and close their atmospheric and whole-system
    energy budgets to about 10⁻⁴ of the forcing. The energy-conserving
    sponge removed the pilot's undamped top levels, as predicted. The
    boundary-layer stress lowered the lowest-level winds by about a
    quarter (63 → 47 m s⁻¹). A southern westerly jet (zonal mean about
    90–99 m s⁻¹) strengthens toward southern autumn, the expected
    seasonal response; M-I's own Fig. 4b jet exceeds 140 m s⁻¹. The
    surface-temperature peak at 17.0 h matches the linearised expectation
    for M-I's 2 m slab (about 18 h). The ln-p_s core's mean-p_s drift grows
    with the flow (−2.6 × 10⁻⁵ over 60 sols, about 1.4 × 10⁻⁶ of the
    forcing in energy): negligible for these budgets, relevant to
    year-long runs.
  - *What the historical verdicts do and do not establish.* Criteria
    M1–M7 and N1 were pre-registered, and M1 (winds), M5, M6 and M7 were
    recorded as not met. A later audit
    ([record](docs/radiation/FLAT_MARS_RECORD.md)) found that none of them comes from the paper. M2–M4 and M6 reuse
    thresholds calibrated after the fact on dry gray Earth; the others have
    no recorded basis. M2 and M6 judge quantities that Isca's M-I removes
    by construction with its mass and energy fixers. M5's 11–16 h window
    conflicts with M-I's slab, and M7 was judged on wind speed rather than
    the registered |u|. These "not met" verdicts are therefore failed
    project predictions and thresholds, not evidence of a model defect.
    The criteria and verdicts stay on record as they were.
  - The Monin–Obukhov kernels reproduce every per-element answer key of
    NOAA-GFDL FMS exactly, and agree with an independent solution of the same
    equations to the scheme's stopping tolerance ([#42]).
    In a 60-day comparison with FHZ06 (one run per configuration),
    Monin–Obukhov moved only the boundary-layer kinetic sink and depth
    beyond the day-to-day spread ([#38]).
- **THAI development evidence** ([#53], [#56], [#57]). Imported tables
  reproduce their pinned content hashes; 5-day runs close their energy
  budgets; the layer-linear source reduced the upper-level temperature
  alternation about tenfold in a matched replay. No comparison with the
  published THAI results has been made with a comparable experiment, so
  that comparison is not evaluated.
- **Airless solver** ([#61], [#67]): gates G1–G5 against analytical
  solutions; Planet One gates G-B (orders 1.99–2.00 in space, 0.95–1.00 in
  time), G-R, G-P (with the recorded amendments A1 and E1), G-GPU (CPU/GPU
  ≤ 1.9e-11 K) and G-G; G-I against the independent `heat1d` code on the
  owner-approved four-level evidence (R2; the strict three-level evaluation
  R1 failed and remains on record). VPW99 deep temperatures fall within the
  10 K investigation threshold. Level L4 is **not evaluated**
  ([gates](docs/validation/PLANET-ONE-GATES.md),
  [status](docs/validation/PLANET-ONE-STATUS.md)).
- **Ceres transient** ([#72]): a finite transient simulation through the
  public command, reproduced bitwise by an independent driver. It does not
  establish an equilibrated or observationally validated Ceres climate.
- **Native migrations** met the bitwise contracts approved for them,
  against the code they replace (these contracts are not a general
  requirement; see [RELEASING.md](docs/RELEASING.md#evidence-identity-and-numerical-acceptance)).
  Their independent verification is the analytical, manufactured,
  conservation and finite-difference tests that do not use the replaced
  code as their expectation ([#83]). The contracts covered the
  substrate on the T4 across production, terminator, Ceres and gate cases
  before removal of its reference ([#79], [#80], [#81], [#83]); radiative transfer on the
  GPU across THAI, Earth and 23 coverage cases, with the CPU library
  characterized (≤ 6.4e-14 relative) rather than gated ([#96]); the PE
  candidates as 6 + 72-step trajectories on Held–Suarez, Earth and THAI
  ([#98], [#100]).
- **Viewers**: Viewer 3 against Viewer 2 on four atmospheric archives,
  with byte-identical maps and exactly equal columns, sections and zonal
  means ([#86]); the four-coordinate engine against [#86]'s, 924
  comparisons with no failure ([#88]); zonal means against run accumulators
  to 2e-9 ([#58]); the W5 divergent share bitwise against the recorded
  figure ([#91]) ([viewer3](docs/validation/viewer3/README.md)). These are
  equivalence checks, not approval of the provisional reduction rules.
- **Evidence preservation** ([#31]): 768 files (887,956,683 bytes) re-downloaded
  and verified against their originals. These are transport checks, not
  scientific reruns.
- **Sky page** ([#22]): JavaScript/NumPy parity to 1e-9 relative, and the
  dry-air cross section against Bodhaine et al. (1999) to 0.094 %. This is
  agreement between two implementations, not validation of sky colour.

### Limitations

- **The sky page is a visual prototype**, not validated sky-colour physics:
  single scattering only; no aerosols, clouds, gas absorption, refraction
  or polarization; the star is placed by hand.
- **The published M-I comparison is not evaluated.** The flat-Mars runs
  are T21, flat, 60 sols at most, with no Mars year, topography, dust or
  CO₂ condensation, a 600 s step against Isca's 110 s, and a surface–
  diffusion coupling that is not jointly implicit as in Isca. A comparable
  experiment needs a seasonal integration through L_s 225°–315°. The
  core's mean-p_s drift, which grows with the flow, matters for runs of
  that length.
- **Correlated-k development does not establish a validated planetary
  radiation model.** The THAI presets are development presets; no THAI
  comparison passes; Ben 2's upper-level wind decoherence and its
  Δt = 1200 s instability are open (issue #47); the correlated-k shortwave
  signature records a default stellar temperature (issue #59); k-tables
  must be imported locally.
- **The Ceres fixture is an idealized transient, not a Ceres climate.**
  It simulates two mean solar days from a 160 K isothermal start, does not
  reach periodic equilibrium,
  uses a vertical grid not refined for the 1.57 mm diurnal skin depth, and
  includes assumed material inputs.
- **Mercury**: level L4 is not evaluated, and at the production time step
  the surface temperature carries about 1 K of error in the first hours
  after sunrise.
- **Unfinished migration work**: Stage H is not integrated in this
  release (its integration follows); radiation stage R3 is not started;
  audit finding 7 is open; and the substrate runner's launch target P3
  (20 launches per step; 40 measured) is unmet. P3 is an engineering
  target for performance, not a correctness criterion
  ([deferred work](docs/validation/pe-performance/README.md#deferred-work-recorded)).
- **Atmospheric physics**: moisture, clouds and aerosols are absent;
  general planetary-climate validation is outstanding; heat capacity and
  gravity are constant and the equations shallow-atmosphere. The gray
  Jupiter runs developed no jets. ∇⁸ temperature diffusion along σ is an
  enthalpy sink that frictional heating compensates but does not fix.
- **Benchmarks not yet re-run**: the Held–Suarez, Williamson 5 and RH4
  results were measured with earlier implementations (at the commits their
  records name) and have not been re-run with the v0.4.0 defaults. They
  document those implementations. Not re-run does not mean failed: the
  current implementation has no fresh verdict either way, and needs one
  for each benchmark whose capability it changed.
- **Platform**: the native CPU libraries need GCC or Clang (no MSVC), so
  CPU execution and CPU verification are unavailable on native Windows.
- **Licensing**: original material is under 0BSD ([LICENSE](LICENSE)), the
  Monin–Obukhov modules under Apache-2.0 and the CIE data under CC BY-SA 4.0.
  The figures that draw the MRI-JMA Williamson 5 fields are no longer
  distributed, because the terms of those data are not stated; the results and
  the notebooks stay. Earlier revisions are described in
  [docs/LICENSING-HISTORY.md](docs/LICENSING-HISTORY.md). The THAI archive data are used under CC BY 4.0
  ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

The full register of present limitations is
[docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md).

## [0.2.0] — 2026-07-16

Tagged as `v0.2.0`; no changelog was kept before v0.4.0. Versions before
0.4.0 are described by their tags, Git history, and the records in
[docs/](docs/README.md).

[Unreleased]: https://github.com/AlexandreEros/Palintropos/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/AlexandreEros/Palintropos/compare/0c6883f...v0.4.0
[0.2.0]: https://github.com/AlexandreEros/Palintropos/releases/tag/v0.2.0
[#22]: https://github.com/AlexandreEros/Palintropos/pull/22
[#23]: https://github.com/AlexandreEros/Palintropos/pull/23
[#27]: https://github.com/AlexandreEros/Palintropos/pull/27
[#28]: https://github.com/AlexandreEros/Palintropos/pull/28
[#29]: https://github.com/AlexandreEros/Palintropos/pull/29
[#30]: https://github.com/AlexandreEros/Palintropos/pull/30
[#31]: https://github.com/AlexandreEros/Palintropos/pull/31
[#32]: https://github.com/AlexandreEros/Palintropos/pull/32
[#33]: https://github.com/AlexandreEros/Palintropos/pull/33
[#34]: https://github.com/AlexandreEros/Palintropos/pull/34
[#35]: https://github.com/AlexandreEros/Palintropos/pull/35
[#36]: https://github.com/AlexandreEros/Palintropos/pull/36
[#37]: https://github.com/AlexandreEros/Palintropos/pull/37
[#38]: https://github.com/AlexandreEros/Palintropos/pull/38
[#42]: https://github.com/AlexandreEros/Palintropos/pull/42
[#43]: https://github.com/AlexandreEros/Palintropos/pull/43
[#44]: https://github.com/AlexandreEros/Palintropos/pull/44
[#45]: https://github.com/AlexandreEros/Palintropos/pull/45
[#53]: https://github.com/AlexandreEros/Palintropos/pull/53
[#54]: https://github.com/AlexandreEros/Palintropos/pull/54
[#56]: https://github.com/AlexandreEros/Palintropos/pull/56
[#57]: https://github.com/AlexandreEros/Palintropos/pull/57
[#58]: https://github.com/AlexandreEros/Palintropos/pull/58
[#61]: https://github.com/AlexandreEros/Palintropos/pull/61
[#63]: https://github.com/AlexandreEros/Palintropos/pull/63
[#64]: https://github.com/AlexandreEros/Palintropos/pull/64
[#66]: https://github.com/AlexandreEros/Palintropos/pull/66
[#67]: https://github.com/AlexandreEros/Palintropos/pull/67
[#72]: https://github.com/AlexandreEros/Palintropos/pull/72
[#73]: https://github.com/AlexandreEros/Palintropos/pull/73
[#74]: https://github.com/AlexandreEros/Palintropos/pull/74
[#75]: https://github.com/AlexandreEros/Palintropos/pull/75
[#76]: https://github.com/AlexandreEros/Palintropos/pull/76
[#77]: https://github.com/AlexandreEros/Palintropos/pull/77
[#78]: https://github.com/AlexandreEros/Palintropos/pull/78
[#79]: https://github.com/AlexandreEros/Palintropos/pull/79
[#80]: https://github.com/AlexandreEros/Palintropos/pull/80
[#81]: https://github.com/AlexandreEros/Palintropos/pull/81
[#82]: https://github.com/AlexandreEros/Palintropos/pull/82
[#83]: https://github.com/AlexandreEros/Palintropos/pull/83
[#84]: https://github.com/AlexandreEros/Palintropos/pull/84
[#85]: https://github.com/AlexandreEros/Palintropos/pull/85
[#86]: https://github.com/AlexandreEros/Palintropos/pull/86
[#88]: https://github.com/AlexandreEros/Palintropos/pull/88
[#89]: https://github.com/AlexandreEros/Palintropos/pull/89
[#90]: https://github.com/AlexandreEros/Palintropos/pull/90
[#91]: https://github.com/AlexandreEros/Palintropos/pull/91
[#92]: https://github.com/AlexandreEros/Palintropos/pull/92
[#93]: https://github.com/AlexandreEros/Palintropos/pull/93
[#95]: https://github.com/AlexandreEros/Palintropos/pull/95
[#96]: https://github.com/AlexandreEros/Palintropos/pull/96
[#97]: https://github.com/AlexandreEros/Palintropos/pull/97
[#98]: https://github.com/AlexandreEros/Palintropos/pull/98
[#99]: https://github.com/AlexandreEros/Palintropos/issues/99
[#100]: https://github.com/AlexandreEros/Palintropos/pull/100
[#101]: https://github.com/AlexandreEros/Palintropos/pull/101
[#104]: https://github.com/AlexandreEros/Palintropos/pull/104
[#106]: https://github.com/AlexandreEros/Palintropos/pull/106
[#179]: https://github.com/AlexandreEros/Palintropos/pull/179
[#183]: https://github.com/AlexandreEros/Palintropos/pull/183
