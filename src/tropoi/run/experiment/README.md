# Experiment documents

An experiment is described by one document: what world, what physics, what
numerics, for how long, and what to keep. `tropoi run EXPERIMENT` runs it;
`tropoi inspect EXPERIMENT` shows the resolved configuration without
initializing CUDA; `tropoi list experiments` lists every experiment the
same resolver can find.

```bash
tropoi list experiments --model radiative
tropoi inspect earth-gray-dry --set planet.rotation_period="24 h"
tropoi run earth-gray-dry --duration "10 d" --out runs
tropoi run my_planet.toml
```

## Where definitions come from

- Built-in definitions: [definitions/](definitions/), one file per experiment;
  the file stem is the name.
- Your own: any directory given with `--definitions DIR` or listed in
  `TROPOI_EXPERIMENT_PATH` (separated by `:` on Linux and macOS, `;` on Windows).
  The same loader reads both kinds, so a user document can do anything a
  built-in one does. A name found in two places is an error.
- A path (`./my_planet.toml`, anything ending in `.toml` or `.json`) is read
  as given and never looked up by name.

A document may start from another: `extends = "earth-gray-dry"` (a name, or a
path relative to the document). Its tables are merged key by key over the
base. `--set section.key=value` overrides are applied last; the value is
read as TOML (`3.4e6`, `true`, `"10 d"`, `{implicit = true}`). Restating a
quantity in another spelling replaces the base's, for example
`planet.rotation_period` replaces `planet.angular_velocity_rad_s`. Stating
two spellings in one document is an error.

## Sections

The sections mean the same thing for every model. Keys left out take the
model's ordinary default. A key the chosen model does not use is an error,
not silently ignored.

| Section | Holds | Keys (by model) |
| --- | --- | --- |
| top level | identity | `model` (`tropoi list models`), `description`, `id` (the experiment id, which prefixes the run directory; default: the name), `extends` |
| `[planet]` | geometry, gravity, rotation | `radius_m`, `gravity_m_s2`, `rotation_period` (a duration; `inf` = not rotating) or `angular_velocity_rad_s`, `geometry` (BVE/SWE/PE: `oblate_volumetric_mean`, from an equatorial radius); for illumination: `spins_per_orbit` or `mean_solar_day`, `subsolar_longitude_at_epoch_deg` |
| `[orbit]`, `[star]` | orbital geometry, stellar irradiance | `semimajor_axis_au`, `eccentricity`, `obliquity_deg`, `perihelion_longitude_deg`, `epoch` (`perihelion` or `northern_spring_equinox`: where t = 0 is); `star.luminosity_w` (or `orbit.stellar_constant_w_m2`), `star.gm_m3_s2` (or `orbit.period`) |
| `[atmosphere]` | composition, thermodynamics | `composition` (a mixture of `tropoi.physics.composition`) with `cp_temperature_k`, or `gas_constant_j_kg_k`; `cp_j_kg_k` or `kappa`; `reference_pressure_pa`; SWE: `mean_depth_m` |
| `[surface]`, `[terrain]` | materials, structure, topography | radiative: the slab (`heat_capacity_j_m2_k`, `albedo`, `emissivity`, `initial_temperature_k`), or `kind = "conductive"` with `geothermal_flux_w_m2`, `mesh` and `[[surface.strata]]`; airless: `albedo`, `emissivity`, `geothermal_flux_w_m2`, `[[surface.strata]]`; SWE/PE: `terrain.kind` = `flat`, `mountain` (`height_m`, `lat_deg`, `lon_deg`, `width_deg`) or `prepared` (`path`); radiative: `flat` or `prepared`, whose relative `path` is looked up from the current directory, then beside the document. The start over terrain is isothermal, in hydrostatic balance with it |
| `[initial]` | the initial condition | `scenario` (BVE/SWE/PE, `tropoi list scenarios`), `temperature_k`, `surface_pressure_pa`, ...; radiative: `kind` (`isothermal` with `temperature_k`, or `radiative_convective`), `perturbation_wind_m_s`, `perturbation_lmax`, `seed` |
| `[physics]` | enabled processes and their parameters | BVE: `viscosity_m2_s`; Held–Suarez: `friction_time`, `radiative_time_free`, `radiative_time_surface`, `sigma_b`, `delta_t_y_k`, ...; radiative: `longwave`, `shortwave`, `insolation` (when there is no `[orbit]`), `convection`, `sensible`, `boundary_layer`, `drag`, `sponge`, `internal_heat_flux_w_m2`, `frictional_heating`, `radiation_interval_steps`, `thermal_source` |
| `[discretization]` | spatial resolution | `l_max`, `nlat`, `nlon`, `grid`, `retained_truncation`, `levels` or `sigma_interfaces` or `vertical`; airless: `columns`, `top_thickness_m`, `max_stretch` |
| `[integration]` | time step, dissipation | `step` (BVE/SWE: `adaptive` only, the CFL controller; others: a duration), semi-implicit `t_ref`, `raw_nu`, `raw_alpha`, `damping_scheme`, `hyperdiffusion_order`, `hyperdiffusion_efold`; Held–Suarez and radiative: `precision` (`"double"`; experimental `"mixed"`, `"single"`, [SEMI_IMPLICIT.md §11](../../temporal/SEMI_IMPLICIT.md#11-the-native-step-in-fp32-experimental)); airless: `steps_per_cycle`, `spinup_steps_per_cycle` |
| `[time]` | duration | `duration`, Held–Suarez `spinup`; airless `cycle_orbits` (the illumination cycle) and, for a transient run, `duration` |
| `[termination]` | stopping other than duration | airless: `periodicity` |
| `[output]` | what is kept and where | `directory` (base, default `runs`), BVE/SWE/PE `snapshots` or `snapshot_interval`, `plots`, `group`; checkpointed models `state_interval`, `checkpoint_interval`, `keep_checkpoints`, radiative `state_interval_steps`, `radiation_interval_steps`, `statistics_block`/`statistics_window` |
| `[provenance]` | sources of the numbers | free text, recorded with the configuration (airless) |

The temporal keys (`[integration] step`, `[time]`, and the `[output]`
cadences) are provisional. They state what each runner accepts today, and
will follow the consolidated temporal design of issue #99. Process tables in
`[physics]` (radiative `longwave`, `drag`, `sponge`, ...) keep the names and
units of the process that consumes them, `drag.k_f_per_day` for example. The
shared sections use unit-suffixed names (`temperature_k`, `radius_m`).
`physics.<process> = false` switches a process off.

`physics.boundary_layer` (the K-profile scheme of Frierson, Held & Zurita-Gotor 2006, FHZ06) is
experimental and opt-in. Its closure and constants were derived for Earth, and a new planetary
experiment does not need it: `physics.drag = {kind = "held_suarez", k_f_per_day = ..., sigma_b = ...}`
with `physics.convection` costs far less. `dev-mars-gray-mola-drag` is an example. `physics.sensible` is
separate from it: the exchange of heat with the ground works without a boundary layer, though its
coefficient also comes from FHZ06.

Durations are a number of seconds or `"<number> <unit>"` with `s`, `min`,
`h` or `d` (86 400 s, a unit and not a planet's day). The Held–Suarez and
radiative models still count durations and reporting intervals in whole
days, so they refuse any other value (issue #99).

## What resolution guarantees

**Evidence is preserved; machinery is not.** Recorded runs keep their own
`config.json`, identities and provenance, and nothing here rewrites them.
The document schema, its derivations and the solvers' configuration layout
are free to change. Historical configuration hashes are not a constraint.

**Migrated definitions state the same science.** `tests/test_experiments.py`
compares definitions with the recorded runs, quantity by quantity and
exactly, applying each run's recorded duration, heating, step and damping
as overrides. It covers the recorded radiative runs
(`docs/radiation/evidence`, `docs/runs`) whose definitions still exist and the two Held–Suarez
production runs. Recorded insolation kinds that #66 replaced are read
through the correspondence `docs/radiation/SHARED_PHYSICS.md` records.

The airless definitions have no recorded run configuration in the
repository. The BVE, SWE and PE records in `docs/runs` predate today's
flags and defaults (`docs/VALIDATION.md`). These definitions are compared
only with the presets, factories and flag defaults they replace, until
those are retired.

**Adapters are temporary.** Each model's resolver ([models.py](models.py))
still hands the document to the configuration class its solver consumes:
`BVERunConfig`, `SWERunConfig`, `PERunConfig`, `HeldSuarezConfig`,
`RadiativeConfig` or `AirlessConfig`. These are migration adapters, not a
façade to keep. Each is retired when its solver reads the resolved
experiment directly.

**Identity and provenance of a run.** Four things are kept apart
([record.py](record.py)). None of them is the canonical CLI invocation that
the [reproducibility policy](../../../../docs/REPRODUCIBILITY.md) makes a run's
experiment identity. Archiving that invocation is issue #124.

| | What it is | Where it appears |
| --- | --- | --- |
| name | the document's `id`, or the definition's name; a label | run-directory prefix, `experiment_id` |
| document fingerprint | SHA-256 of the merged document as written, overrides included; follows the spelling | `experiment.json`, each invocation |
| execution fingerprint | SHA-256 of the model, the resolved configuration without its name and location, and the execution specification held outside it (an airless run's mode and step count) | `experiment.json`; its first 8 hex digits end the directory name |
| run provenance | the standalone document, its sources and overrides, and per invocation the time, code and run controls | `experiment.json` (written once), `invocations.jsonl` (one line per invocation) |

Checkpointed and airless runs are written to
`<output.directory>/<name>-<8 hex digits>`. The same execution resumes the
same directory however it is spelled (`"20 min"` or `"1200 s"`). A
different execution never shares a directory, and that includes a periodic
or transient airless run, or a transient of another step count.
Stopping controls (`--until`, `--max-wall-hours`) and `--workers` are not
part of the execution: they are recorded per invocation. An existing
directory is reused only if its `experiment.json` records the same full
fingerprint, and a non-empty directory without one is refused. BVE, SWE and
PE capsules keep their timestamped run ids, and the record is written
beside their `config.json`, outside it. Existing run capsules are never
modified.

The models keep the differences their mathematics calls for. BVE and SWE
take an adaptive CFL step. PE takes a fixed RK4 step. Held–Suarez and
radiative are semi-implicit leapfrog runs with checkpoints, resumed by
rerunning the same command. Airless integrates an illumination cycle until
periodic, or for `time.duration`.

## Not yet in documents

- Planets, stars, materials and opacity tables are stated inside each
  definition, not yet named from shared data. The Mercury and THAI
  definitions repeat their numbers. The k-table files are external assets
  identified by SHA-256 (`docs/radiation/OPACITY.md`).
- Saved initial states (`tropoi run bve|swe --initial-state`) and Held–Suarez
  `benchmark`/`report`/`verify`, radiative `column`/`--adiabatic` remain on
  their own commands.
