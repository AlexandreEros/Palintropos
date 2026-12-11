# Smoke tests actually executed

- **Suite**: [`smoke-tests.sh`](smoke-tests.sh). Only public `tropoi` commands, and only
  documents under `experiments/` or built-in names.
- **Full output**: [`smoke-log.txt`](smoke-log.txt).
- **Run date**: 2026-12-11, on an NVIDIA GeForce MX110 (2 GB), CUDA backend.
- **Provenance, printed at the top of the log**: `tropoi` from `~/.venvs/palintropos-main`
  (editable); checkout `~/Projects/Palintropos-main-2537a5a` at
  `2537a5a35a87245ab83a30a31b0fd4d08770eae0`; tracked changes under `src/`: 0; **compiled
  native CPU libraries present: 0**. Runs where binaries of unestablished provenance were
  present were all discarded and rerun (README.md).
- **Additionally needed**: `TROPOI_OPACITY_PATH` set to the THAI k-table directory (external
  data) for the two THAI tests.

A smoke test shows only that the command resolves and integrates the intended configuration.
No published number is reproduced.

| # | Experiment (how selected) | Command | Result |
| --- | --- | --- | --- |
| 1 | HS run 002, explicit lab document | `tropoi run hs-T42L20-prod-002 --out runs --until "1 d"` | reached day 1, 120 steps, 10 s |
| 2 | same, **resumed** | `… --until "2 d"` | reached day 2 (step 240) from the day-1 checkpoint |
| 3 | same, resumed | `… --until "10 d"` | reached day 10 (step 1200); first saved state |
| 4 | HS built-in `held-suarez` (= run 001 configuration) | `tropoi run held-suarez --until "1 d"` | day 1, 96 steps |
| 5 | HS `held-suarez-legacy` | `--until "1 d"` | day 1 |
| 6 | HS `held-suarez-smoke` | complete | `completed`, day 2, 144 steps |
| 7 | HS half Ω (lab, `extends`) | `tropoi run hs-T42L20-prod-002-half-omega --until "1 d"` | day 1, 120 steps |
| 8 | RH4, Gauss lat-lon (built-in `rh4`) | `--duration "1 h"` | run directory `…_rh4_rot24h_gl32x64_…` |
| 9 | RH4, geodesic (lab `rh4-geodesic`) | `--duration "1 h"` | `…_rh4_rot24h_r4_…` |
| 10 | README two-vortex example (lab) | `--duration "1 h"` | `…_two-vortices_rot24h_gl128x256_…` |
| 11 | orientation, north pole, Ω = 0 (lab) | `--duration "1 h"` | `…_polar-vortices_norot_r4_…` |
| 12 | orientation, 0°N 90°E, 24 h (lab) | `--duration "1 h"` | `…_equatorial-vortices_rot24h_r4_…` |
| 13 | `two-vortices-quick` | complete | ok |
| 14 | `williamson2` | `--duration "1 h"` | ok |
| 15 | `williamson5` (T42) | `--duration "1 h" --set output.snapshots=2` | ok; cone resolved by the scenario |
| 16 | Williamson 5 T63 (lab) | same | `…_gl96x192_l63_…` |
| 17 | `pe-thermal-wave` | complete (30 min) | ok |
| 18 | Mars PE over the capsule's prepared MOLA terrain (lab) | `--duration "600 s"` | ok |
| 19 | Mars PE flat control (lab) | `--duration "600 s"` | ok |
| 20 | `earth-gray-dry` | `--until "1 d"` | day 1, 72 steps |
| 21 | `jupiter-schneider-liu` | `--until "1 d"` | day 1 |
| 22 | `dev-mars-gray-flat` | `--until "1 d"` | day 1, 144 steps |
| 23 | `dev-thai-ben1` (correlated-k longwave) | `--until "1 d"` | day 1 (tables from `TROPOI_OPACITY_PATH`, hashes checked at load) |
| 24 | `dev-thai-ben2-ck` (correlated-k longwave and stellar) | `--until "1 d"` | day 1 |
| 25 | `rocky-gray` (your planet, radiative, own orbit and star) | `--until "1 d"` | day 1 |
| 26 | `rocky-gray-dim-star` (one change) | `--until "1 d"` | day 1 |
| 27 | `mercury-vpw99`, 3 point columns | `--set time.duration='"2 d"'` | `COMPLETED_TRANSIENT`, 50 steps |
| 28 | `mercury-hayne2017-analogue`, same | same | `COMPLETED_TRANSIENT` |
| 29 | `rocky-airless`, 2 columns | `--set time.duration='"3 d"'` | `COMPLETED_TRANSIENT`, 100 steps |
| 30 | `rocky-airless`, 2 columns, **periodic** | `--max-wall-hours 0.25` | **`PERIODIC (G-P2 met in 2 consecutive production cycles)`**, 385 s |
| 31 | `tropoi inspect` on the HS run directory | | lists the files only |
| 32 | `tropoi inspect` on a W5 run directory | | full summary |
| 33 | `tropoi plot` on a W5 run | | wrote `assets/overview.png` |
| 34 | `tropoi plot` on the HS run | | **fails** with `HeldSuarezPlotError` (expected; missing public access) |
| 35 | `tropoi plot` on an airless run | | **fails** with `cannot determine the solver` (expected) |
| 36 | `tropoi inspect --viewer-manifest` on an airless run | | ok: temperature (skin and cells), incident shortwave and surface fluxes |

Additional executed checks, outside the script:

- **Substrate grid comparison** (public CLI): `mercury-vpw99` with `max_stretch` 1.1 versus
  1.0488, a 1-hour transient on one column each, then `tropoi inspect DIR --viewer-manifest`.
  Result: 51 versus 86 cells.
- **Planet One L3 Model TWO**: `tropoi run mercury-vpw99-l3-two --out runs --max-wall-hours
  0.75` reached **`PERIODIC (G-P2 met in 2 consecutive production cycles)`** at cycle 30, in
  5 min 9 s (`runs/mercury-vpw99-l3-two-4e389db1/`, log `runs/l3-two.log`). It finished before
  the wall-clock limit, so airless **resume remains untested**. The L3 quantity (the
  cycle-mean temperature at 1 m from the FV reconstruction, recorded as 425.78 K) is computed
  by `tools/planet_one`, so I did not evaluate it.
- **RH4 5-day drifts** (`--duration "5 d" --set output.snapshots=2`), with drifts computed by
  `tools/drift.py`:
  - `rh4-geodesic`: 197 steps, energy −4.4555e−4, absolute enstrophy −8.4605e−5. The record
    has −4.4555e−4 and −8.46e−5.
  - `rh4`, lat-lon: 140 steps, energy −7.21e−10. The record has −7.20e−10.
- **Configuration comparisons**: `compare-records.sh` → `compare-log.txt`. These are resolution
  only, with no native library installed.
- **Resolution-only checks** (inspect, never executed): `dev-mars-gray-flat-sponge`,
  `-sponge-implicit`, `-bl`, `-bl-most`, `dev-thai-ben1-ck`, `dev-thai-ben2`,
  `dev-thai-ben2-ck-layer-linear`, `held-suarez-development`, `mercury-vpw99-production`,
  `-l3-top`, `-l3-bot`, `-l3-bot-2m`, `rocky-airless-circular`; and Held–Suarez with the
  friction or relaxation switched off (`friction_time = "inf"`, `radiative_time_* = "inf"`,
  `delta_t_y_k = 0`).

**Count.** The script ran 36 commands. 34 succeeded, and 2 failed as expected (`tropoi plot`
on a Held–Suarez run and on an airless run). Outside the script, 5 runs were executed: L3 TWO,
two RH4 5-day runs, and two 1-hour stretch-comparison transients. All succeeded.
