# Published evidence → current public CLI (main 2537a5a)

**Legend.**

- *Resolves*: `tropoi inspect` resolves the configuration without CUDA.
- *Compared*: machine diff of `tropoi inspect --json` (`.config`) against the capsule's
  `config.json` (`tools/compare_config.py`). Every comparison is reproduced by `compare-records.sh`; its output is `compare-log.txt`, rerun with no native library installed.
- *Smoke*: a short `tropoi run` of that configuration completed on the MX110 after the
  native-library provenance fix (see SMOKE-TESTS.md).
- Verdicts:
  - **identical**: no difference except the experiment id/label and output bookkeeping
    (`out`, `run_id`, `plots`, `snapshot_mode`, recorded `snapshot_times`);
  - **documented equivalent**: the differences are re-spellings that the repository documents
    as the same science;
  - **approximation**: a known small difference remains;
  - **model change**: the current code computes something documented as different;
  - **not expressible**.

Every smoke test establishes only that the command executes the intended configuration. None
reproduces a published scientific number.

## Held–Suarez

| Evidence | Code at record | Current command | Resolves | Compared | Smoke | Verdict / obstruction |
| --- | --- | --- | --- | --- | --- | --- |
| `docs/runs/hs-T42L20-prod-002`: 1200 d T42L20, **passed** A/B/C (STATUS.md, climate record 2026-11-04) | a52ea205, clean | `tropoi run hs-T42L20-prod-002` (lab document, every value explicit), or `tropoi run held-suarez --set integration.step='"720 s"' --set integration.damping_scheme='"centred"'` | yes | **identical** | yes, days 1, 2 and 10 with resume (`--until`) | Full reproduction needs about 4–5 h on the MX110 or a Colab run, then the A/B/C evaluation. That evaluation is `python -m tropoi.run.held_suarez report`, not `tropoi` (missing public access), and the climate figure is the Python `open_simulation().plot()` |
| `docs/runs/hs-T42L20-prod-001`: 1200 d, **failed B2** (lagged damping mass leak) | 206ef25f, clean | `tropoi run held-suarez` (built-in, unchanged) | yes | **identical** | yes, day 1 | A failed run; not validation evidence. Note that the built-in *protocol* definition is this configuration |
| `hs-reference-dinosaur-T42L20-001` | — | none | — | — | — | **External Dinosaur output**, not a Palintropos experiment |

## Barotropic vorticity (RH4 and vortices)

| Evidence | Code at record | Current command | Resolves | Compared | Smoke | Verdict / obstruction |
| --- | --- | --- | --- | --- | --- | --- |
| RH4 one-day geodesic, source of the backend figure: `20260713T022542Z_…_4a840226` | 4a840226, dirty | `tropoi run rh4-geodesic` (lab: `extends = "rh4"` + `grid = "geodesic"`) | yes | **identical** | yes (1 h) | Historical numbers were measured on older code; geodesic is deprecated |
| RH4 one-day lat-lon companion `20260713T022748Z_…_4a840226` | 4a840226, dirty | `tropoi run rh4` (built-in) or `rh4-latlon` | yes | **identical** | yes (1 h) | — |
| RH4 geodesic `20260717T004524Z/004614Z_…_bb87c06a`, `20260923T225840Z_…_9e5d0eb1` | bb87c06a (from id); 9e5d0eb1, dirty | `tropoi run rh4-geodesic` | yes | **identical** | yes | "Additional historical" capsules, not tied to the 5-day claims |
| RH4 `20260712T080551Z_…_0678ac18` (post-R3 smoke) | 0678ac18, dirty | `tropoi run rh4-geodesic` | yes | grid and product quadrature **not recorded** | yes | **historical incompatibility**: unrecorded keys, today's values are stated explicitly instead |
| VALIDATION.md 5-day RH4 drifts, **geodesic native** (196 steps, E −4.4555e−4, absZ −8.46e−5) and **lat-lon native** (140 steps, E −7.20e−10) | measurement scripts (`latlon_backend_review.md`) | `tropoi run rh4-geodesic --duration "5 d" --set output.snapshots=2`; `tropoi run rh4 --duration "5 d" --set output.snapshots=2` | yes | numbers compared | **yes, executed**: geodesic E −4.4555e−4, absZ −8.4605e−5 (197 steps, the last 821 s); lat-lon 140 steps, E −7.21e−10 | **Documented equivalent**. The geodesic run equals the record to the printed digits. The CLI adds one short final step to land exactly on 5 d |
| VALIDATION.md 5-day lat-lon **matched** row (lat-lon at dt = 2204.08 s, E −1.34e−10); transform round trip; 12.254° phase measurement | scripts | — | — | — | — | Lat-lon at a fixed step is **not expressible**: BVE takes only the adaptive CFL step (restricted configurability). The round trip is a transform measurement. The phase comes from the tracked one-day geodesic run, which `rh4-geodesic` expresses, but measuring it is a script (missing public access) |
| Orientation, north pole, non-rotating / 24 h: `20260713T024849Z`, `044006Z` (4a840226) | 4a840226, dirty | `tropoi run bve-orientation-north-pole-norot` / `-rot24h` | yes | scenario differs | yes (norot) | **Approximation**: `polar_vortices` puts the centre at π/2 − 10⁻⁶ rad; the record has 89.999999° |
| Orientation, 0°N 90°E, non-rotating / 24 h: `024914Z`, `044053Z` | 4a840226, dirty | `tropoi run bve-orientation-equator-90e-norot` / `-rot24h` | yes | scenario differs | yes (rot24h) | **Documented equivalent** in specification: same centres, amplitude and width. Recorded through a `custom_initial_condition` path; not byte-verified |
| Orientation, 0°N 0°E: `024900Z`, `044027Z` | 4a840226, dirty | none | — | — | — | **Missing public access**: no scenario. Only `tropoi.run.custom` (Python) plus `tropoi run bve --initial-state` |
| README two-vortex example `20260926T051829Z_…_50ae9e93` | 50ae9e93, dirty | `tropoi run bve-two-vortices-readme` | yes | **identical** | yes (1 h) | — |
| Two-vortex post-R5 `20260712T033635Z/033832Z_…_89985aaa` | 89985aaa, dirty | `two_vortices`, `rotation_period` `"24 h"`/`"inf"`, `duration "10 d"`, `snapshot_interval "10 h"`, `nlat 128`, `nlon 256`, `grid = "geodesic"`, `resolution 4` | yes (by construction) | grid and product quadrature not recorded | no | **Historical incompatibility**: unrecorded keys |
| Two-vortex pre-R5 `20260712T023305Z_…_501bce43`, `032424Z_…_0b6c1351` | 501bce43 / 0b6c1351, dirty | same as above | — | — | — | **Historical incompatibility**: they document a since-corrected absolute-vorticity defect, and current code cannot reproduce them |

## Shallow water

| Evidence | Code at record | Current command | Resolves | Compared | Smoke | Verdict / obstruction |
| --- | --- | --- | --- | --- | --- | --- |
| Williamson 5 vs MRI-JMA, T63: `20260730T011700Z_…_668e6c9a` | 668e6c9a, clean | `tropoi run williamson5-T63` (lab: `extends = "williamson5"` + l_max 63, 96×192) | yes | **documented equivalent**: cone, u₀ and canonical flags are derived from the scenario instead of stored | yes (1 h) | The MRI-JMA comparison itself is an analysis notebook with an external reference, not a CLI step. The reference data are external |
| Williamson 5, T42 member of the same comparison | 668e6c9a | `tropoi run williamson5` (built-in, T42 64×128) | yes | capsule mirrored on Drive only | yes (1 h) | — |
| Williamson 2 | — | `tropoi run williamson2` | yes | no capsule | yes (1 h) | — |
| W5 with flat terrain | — | refused | — | — | — | **Restricted configurability**: the scenario owns its terrain |

## Primitive equations / Mars over MOLA

| Evidence | Code at record | Current command | Resolves | Compared | Smoke | Verdict / obstruction |
| --- | --- | --- | --- | --- | --- | --- |
| `20261027T175327Z_orographic-thermal-wave_…_71c5441a` (mars_evolving_2026-10-27) | 71c5441a, **dirty**; launched by `examples/mola_mars_evolving.py` | `tropoi run mars-mola-thermal-wave` (lab; `terrain.kind = "prepared"` → the capsule's `terrain/`) | yes | **documented equivalent**: the terrain digest is equal; the other differences are derived metadata | yes (600 s) | Preparing the terrain from `megt_4ppd.nc` is **missing public access** (Python raster API), and the source file is an **external dependency**. Using the prepared terrain is supported |
| Flat control | — | `tropoi run mars-flat-thermal-wave` | yes | no record | yes (600 s) | — |
| Halved-step twin, resting control (same validation) | — | `--set integration.step='"30 s"'`; `--set initial.scenario='"orographic_isothermal_rest"'` | yes | not committed as capsules | no | — |

## Radiative (38 recorded configurations found: 24 in `docs/radiation/evidence`, 14 in `docs/runs`)

Each row was compared with `tropoi inspect NAME --set time.duration='"N d"' --set
physics.frictional_heating=BOOL`, using the run's recorded duration and heating. For every
one of the 38, everything outside `insolation` is **identical** (`compare-records.sh`, log in `compare-log.txt`). The experiment README says the definitions cover "the 40 recorded radiative runs". I found 38 `config.json` files with an insolation under `docs/radiation/evidence/` and `docs/runs/`, and I did not establish where the other two are.

| Group (count) | Recorded commits | Current command | Insolation | Smoke | Verdict |
| --- | --- | --- | --- | --- | --- |
| Earth gray dry, heated and unheated, 300 d (12, incl. `-partial`) | b2b8ea29, d38d2a36, d376c67a (clean); 86372f97 (dirty: `earth-gray-dry-T21L25`, `-partial`) | `tropoi run earth-gray-dry --set physics.frictional_heating=false\|true` | identical | yes (1 d) | **identical**. The 300 d integration is a Colab/L4-class job |
| Jupiter Schneider–Liu, 200 d (4) | b2b8ea29, d38d2a36 | `tropoi run jupiter-schneider-liu --set physics.frictional_heating=…` | resolved adds a `diurnal_mean` `period`, which has no effect at zero obliquity (SHARED_PHYSICS.md) | yes (1 d) | **documented equivalent** |
| Mars development, flat / sponge / sponge-implicit / bl / bl-most, 30–60 d (16) | b3aaef83, e38890e4, 63d05a22, 06f53567, 8e98d7b3 | `tropoi run dev-mars-gray-flat[-sponge\|-sponge-implicit\|-bl\|-bl-most] --set …` | recorded `instantaneous` + `solar_day`, now `orbital` + `mean_solar_day` | yes (`dev-mars-gray-flat`, 1 d) | **model change**: the hour angle now includes the equation of time (#66). Not claimed equivalent. These are development runs, explicitly not M-I reproductions |
| THAI Ben 1 / Ben 2 development, 5 d (6): `-ck`, `-lwck`, `-ck-…-linear`, `-ck-…-layer-linear` | 809ffdd5, 9f8c776d, 9b2060c6 | `dev-thai-ben1-ck`, `dev-thai-ben1`, `dev-thai-ben2-ck`, `dev-thai-ben2`, `dev-thai-ben2-ck-layer-linear` | recorded `tidally_locked`, now `orbital` with `spins_per_orbit = 1`, e = 0, period = 2π/Ω (the correspondence in SHARED_PHYSICS.md) | yes (`dev-thai-ben1`, `dev-thai-ben2-ck`, 1 d, with `TROPOI_OPACITY_PATH`) | **documented equivalent**. k-tables are an **external dependency**; development experiments, explicitly not THAI reproductions |
| THAI single-column evidence (`evidence/thai-dev-columns`) | — | `python -m tropoi.run.radiative column` | — | no | **Missing public access** (not a `tropoi` command) |

## Airless (Mercury)

| Evidence | Current command | Resolves | Compared | Smoke | Verdict |
| --- | --- | --- | --- | --- | --- |
| Planet One production settings (`tools/planet_one/convergence.py` BASE; G-P evidence `gp-vpw99-two-G0.02-amended.json`: 4320 steps, top 1 mm, max_stretch 1.0488, depth 1 m, G 0.02) | `tropoi run mercury-vpw99-production` (lab: `extends` + `max_stretch = 1.0488`) | yes | against the recorded summary values (no `config.json` exists) | no | The built-in `mercury-vpw99` (max_stretch **1.1**) is **not** this grid: 51 vs 86 cells (measured via `--viewer-manifest`). The G-P convergence ladder is `tools/planet_one/convergence.py`, **missing public access** |
| Planet One G-M L3 vs VPW99 (`l3-vpw99.json`): Models TWO / TOP / BOT, G = 0, 0°N 0°E, production settings | `tropoi run mercury-vpw99-l3-two` / `-l3-top` / `-l3-bot` (1 m), and `-l3-bot-2m` for the depth check (lab documents) | yes | against the recorded summary | TWO: **executed** to `PERIODIC` (cycle 30, 5 min). TOP/BOT/BOT-2m resolved only | The configuration is expressible. The L3 number (cycle-mean T at 1 m, FV reconstruction) is computed by `tools/planet_one`, so the comparison is **missing public access**. The original runs were launched with `python -m tropoi.run.airless` |
| Built-in `mercury-vpw99` as shipped | `tropoi run mercury-vpw99` | yes | — | yes (transient, 3 columns, 2 d) | A definition, not a recorded run |
| Hayne 2017 lunar-regolith analogue | `tropoi run mercury-hayne2017-analogue` | yes | none | yes (same) | Numerical-testing analogue by its own description |

## Not Palintropos experiments, or not runnable

- `hs-reference-dinosaur-T42L20-001`: external model output.
- The MRI-JMA Williamson-5 reference (Yoshimura 2022): an external model.
- Radiation column tests and energy-attribution JSONs under `docs/radiation/evidence/*.json`:
  analysis products of `tools/radiation/*.py`.
