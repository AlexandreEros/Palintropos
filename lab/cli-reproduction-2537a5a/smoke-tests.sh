#!/usr/bin/env bash
# Smoke tests: public `tropoi` commands only (no Python launchers, no private APIs).
# Each test runs a few steps of the intended configuration; none reproduces a scientific result.
#   bash smoke-tests.sh 2>&1 | tee smoke-log.txt
# Needs: source env.sh first (editable install of a clean origin/main 2537a5a checkout, CUDA libs),
# and TROPOI_OPACITY_PATH pointing at the THAI k-tables for the two THAI tests.
set -u
cd "$(dirname "$0")"
OUT=runs/smoke
t() {  # t LABEL tropoi-args...
  local label=$1; shift
  echo; echo "### $label"; echo "\$ tropoi $*"
  local start=$SECONDS
  tropoi "$@" > /tmp/tropoi-smoke-$$.log 2>&1; local rc=$?
  grep -E 'Run directory|"status"|"label"|REFUSED|ABORTED|[Ee]rror|Traceback' /tmp/tropoi-smoke-$$.log | grep -v '^\s*"' | head -4
  grep -E '^\{"day"|"status": "|"label": ' /tmp/tropoi-smoke-$$.log | head -2
  echo "exit $rc, $((SECONDS-start)) s"
}

echo "=== provenance"
SRC=/home/user/Projects/Palintropos-main-2537a5a
echo "tropoi: $(command -v tropoi)"
echo "checkout: $SRC at $(git -C "$SRC" rev-parse HEAD)"
echo "tracked changes under src/: $(git -C "$SRC" status --porcelain -- src | wc -l)"
echo "compiled native CPU libraries present: $(find "$SRC/src" -name '*.so' | wc -l)"
nvidia-smi -L

echo; echo "=== Held-Suarez (CUDA only)"
t "HS prod-002 explicit document, first day (checkpointed; resumable)" run hs-T42L20-prod-002 --out runs --until "1 d"
t "HS prod-002 resumed to day 2 (same command, later --until)" run hs-T42L20-prod-002 --out runs --until "2 d"
t "HS prod-002 resumed to day 10 (first saved state)" run hs-T42L20-prod-002 --out runs --until "10 d"
t "HS built-in held-suarez (= run 001 configuration), 1 day" run held-suarez --out $OUT --until "1 d"
t "HS built-in held-suarez-legacy, 1 day" run held-suarez-legacy --out $OUT --until "1 d"
t "HS built-in held-suarez-smoke, complete (2 d)" run held-suarez-smoke --out $OUT
t "HS half Omega document, 1 day" run hs-T42L20-prod-002-half-omega --out $OUT --until "1 d"

echo; echo "=== BVE"
t "rh4 built-in (Gauss lat-lon 32x64), 1 h" run rh4 --out $OUT --duration "1 h"
t "rh4 geodesic document, 1 h" run rh4-geodesic --out $OUT --duration "1 h"
t "README two-vortex document (lat-lon 128x256), 1 h" run bve-two-vortices-readme --out $OUT --duration "1 h"
t "orientation north pole, non-rotating, 1 h" run bve-orientation-north-pole-norot --out $OUT --duration "1 h"
t "orientation 0N 90E, rotating, 1 h" run bve-orientation-equator-90e-rot24h --out $OUT --duration "1 h"
t "two-vortices-quick built-in (complete)" run two-vortices-quick --out $OUT

echo; echo "=== SWE"
t "williamson2 built-in, 1 h" run williamson2 --out $OUT --duration "1 h"
t "williamson5 built-in (T42), 1 h" run williamson5 --out $OUT --duration "1 h" --set output.snapshots=2
t "williamson5 T63 document, 1 h" run williamson5-T63 --out $OUT --duration "1 h" --set output.snapshots=2

echo; echo "=== PE"
t "pe-thermal-wave built-in (complete, 30 min)" run pe-thermal-wave --out $OUT
t "Mars PE over the capsule's prepared MOLA terrain, 600 s" run mars-mola-thermal-wave --out $OUT --duration "600 s" --set output.snapshots=2
t "Mars PE flat control, 600 s" run mars-flat-thermal-wave --out $OUT --duration "600 s" --set output.snapshots=2

echo; echo "=== radiative (checkpointed), 1 day each"
t "earth-gray-dry" run earth-gray-dry --out $OUT --until "1 d"
t "jupiter-schneider-liu" run jupiter-schneider-liu --out $OUT --until "1 d"
t "dev-mars-gray-flat" run dev-mars-gray-flat --out $OUT --until "1 d"
t "dev-thai-ben1 (correlated-k longwave)" run dev-thai-ben1 --out $OUT --until "1 d"
t "dev-thai-ben2-ck (correlated-k longwave + stellar)" run dev-thai-ben2-ck --out $OUT --until "1 d"
t "rocky-gray (user planet with an orbit)" run rocky-gray --out $OUT --until "1 d"
t "rocky-gray-dim-star (one change: luminosity)" run rocky-gray-dim-star --out $OUT --until "1 d"

echo; echo "=== airless"
PTS='{kind="points", lat_deg=[0.0, 0.0, 60.0], lon_deg=[0.0, 90.0, 0.0]}'
t "mercury-vpw99 transient, 3 columns, 2 d" run mercury-vpw99 --out $OUT --set discretization.columns="$PTS" --set time.duration='"2 d"'
t "mercury-hayne2017-analogue transient, 3 columns, 2 d" run mercury-hayne2017-analogue --out $OUT --set discretization.columns="$PTS" --set time.duration='"2 d"'
t "rocky-airless transient, 2 columns, 3 d" run rocky-airless --out $OUT --set discretization.columns='{kind="points", lat_deg=[0.0, 45.0], lon_deg=[0.0, 0.0]}' --set time.duration='"3 d"'
t "rocky-airless PERIODIC to convergence, 2 columns (several minutes)" run rocky-airless --out $OUT --set discretization.columns='{kind="points", lat_deg=[0.0, 45.0], lon_deg=[0.0, 0.0]}' --max-wall-hours 0.25

echo; echo "=== reading results"
HS=$(ls -d runs/hs-T42L20-prod-002-repro-*)
W5=$(ls -d $OUT/*williamson5_*gl64x128* | head -1)
MER=$(ls -d $OUT/mercury-vpw99-*)
t "inspect a Held-Suarez run directory" inspect "$HS"
t "inspect a Williamson-5 run directory" inspect "$W5"
t "plot a Williamson-5 run (default overview)" plot "$W5" --no-open
t "plot a Held-Suarez run (expected to fail on main)" plot "$HS" --no-open
t "plot an airless run (expected to fail on main)" plot "$MER" --no-open
t "viewer manifest of an airless run" inspect "$MER" --viewer-manifest
echo; echo "=== done"
