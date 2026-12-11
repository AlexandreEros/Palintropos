# Quick reference (main 2537a5a)

```sh
source ~/palintropos-lab/env.sh          # tropoi on PATH, CUDA libs, TROPOI_EXPERIMENT_PATH
```

## Discover
```sh
tropoi list experiments                  # built-in + yours (yours show their path)
tropoi list experiments --model airless --long
tropoi list models                       # bve swe pe held_suarez radiative airless
tropoi list scenarios                    # BVE/SWE/PE initial conditions
```

## Inspect (no CUDA)
```sh
tropoi inspect NAME                      # resolved configuration, defaults included, + plan + run directory
tropoi inspect NAME --json > a.json      # document (merged), sources + sha256, overrides, plan, config
tropoi inspect NAME --set planet.rotation_period='"48 h"' --json > b.json
python3 -I tools/compare_config.py b.json a.json          # exactly what changed
tropoi run NAME ... --show-config        # same, from the run command
```
Accepted keys: the "Sections" table in `src/tropoi/run/experiment/README.md`. A key that the
model does not use is refused, naming the key.

## Override for one run
```sh
--set section.key=VALUE                  # value is TOML: numbers, true/false, "strings", [arrays], {tables}
--set time.duration='"10 d"'             # == --duration "10 d"
--set physics.longwave.tau_equator=4.0   # one parameter inside a process table
--set physics.drag=false                 # switch a radiative process off
--set discretization.columns='{kind="points", lat_deg=[0.0], lon_deg=[0.0]}'
```
Units: `s`, `min`, `h`, `d` (d = 86 400 s, not a planet's day). Held–Suarez and radiative use
whole days, and their step must divide 86 400 s.

## Your own experiments
```toml
# ~/palintropos-lab/experiments/my-variant.toml
extends = "earth-gray-dry"               # or "other.toml" (path relative to this file)
description = "earth-gray-dry with half rotation"
[planet]
angular_velocity_rad_s = 3.646e-5
```
```sh
export TROPOI_EXPERIMENT_PATH=~/palintropos-lab/experiments   # or: --definitions DIR
tropoi inspect my-variant && tropoi run my-variant
tropoi run ./some/path/doc.toml          # a path is never looked up by name
```
A key cannot be deleted through `extends` or `--set`: write a document without it.

## Run
```sh
tropoi run NAME --out runs               # checkpointed models: runs/<id>-<8 hex>/
tropoi run NAME --until "10 d"           # HS/radiative: stop early; rerun the same command to resume
tropoi run NAME --max-wall-hours 2       # HS/radiative/periodic airless: stop after a checkpoint
TROPOI_EXECUTION=cpu-verification tropoi run ...   # CPU verification (not Held–Suarez); needs the native CPU libraries
```

## Results
```sh
tropoi inspect RUN_DIR                   # BVE/SWE/PE: full summary; HS/radiative/airless: file list only
tropoi inspect RUN_DIR --snapshot -1 [--field zeta]
tropoi plot RUN_DIR [--list-quantities] [--map Q] [--vectors ...]   # BVE/SWE/PE only on main
tropoi view RUN_DIR [RUN_DIR ...]        # browser explorer (manifest verified for Held–Suarez and airless)
tropoi inspect RUN_DIR --viewer-manifest # what the explorer can show
cat RUN_DIR/diagnostics/timeseries.csv   # BVE/SWE/PE per-step diagnostics (total_mass, total_energy, ...)
cat RUN_DIR/series.json                  # HS/radiative daily series
```
Every run directory also holds `experiment.json` (the standalone document, the fingerprints and
the code identity) and `invocations.jsonl` (one line per invocation).

## Published capsules (run from the repository root)
```sh
tropoi capsule verify hs-T42L20-prod-002 --core   # offline, the Git subset
tropoi capsule fetch hs-T42L20-prod-002           # full capsule from Drive into runs/<id>/
```

## Outside `tropoi` (Python modules or repository tools)
`python -m tropoi.run.held_suarez report|verify|benchmark`,
`python -m tropoi.run.radiative column`, `python -m tropoi.run.airless`,
`tropoi.run.custom` (saved BVE/SWE initial states), `tropoi.spatial.terrain.raster` (MOLA import),
`tools/radiation/opacity` (k-tables), `tools/planet_one/*` (Planet One gates).
