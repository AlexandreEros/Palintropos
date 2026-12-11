#!/usr/bin/env bash
# Configuration comparison of current public CLI resolutions with the recorded capsules.
# Uses only `tropoi inspect --json` (no CUDA, nothing executed) and tools/compare_config.py
# (pure JSON diff). Run from this directory after `source env.sh`:
#   bash compare-records.sh 2>&1 | tee compare-log.txt
set -u
cd "$(dirname "$0")"
D=/home/user/Projects/Palintropos-main-2537a5a/docs
TMP=$(mktemp -d)
BOOK="--ignore run_id --ignore out --ignore overwrite --ignore plots --ignore snapshot_times --ignore experiment"
echo "checkout: $(git -C $D/.. rev-parse HEAD); compiled native libraries: $(find $D/../src -name '*.so' | wc -l)"

cmp1() {  # cmp1 LABEL RECORD_CONFIG IGNORE... -- tropoi-inspect-args...
  local label=$1 rec=$2; shift 2
  local ign=(); while [ "$1" != "--" ]; do ign+=("$1"); shift; done; shift
  echo; echo "### $label"; echo "\$ tropoi inspect $* --json   vs   ${rec#$D/}"
  if ! tropoi inspect "$@" --json > $TMP/r.json 2> $TMP/err; then echo "RESOLVE ERROR: $(tail -1 $TMP/err)"; return; fi
  python3 -I tools/compare_config.py $TMP/r.json "$rec" "${ign[@]}"
}

echo; echo "===== Held-Suarez"
cmp1 "built-in held-suarez vs prod-001 (failed B2)" $D/runs/hs-T42L20-prod-001/config.json -- held-suarez
cmp1 "built-in held-suarez vs prod-002 (passed)" $D/runs/hs-T42L20-prod-002/config.json -- held-suarez
cmp1 "held-suarez + 720 s + centred vs prod-002" $D/runs/hs-T42L20-prod-002/config.json -- held-suarez --set 'integration.step="720 s"' --set 'integration.damping_scheme="centred"'
cmp1 "lab hs-T42L20-prod-002 vs prod-002" $D/runs/hs-T42L20-prod-002/config.json -- hs-T42L20-prod-002

echo; echo "===== BVE"
R=$D/runs
cmp1 "built-in rh4 vs 4a840226 lat-lon" $R/20260713T022748Z_rh4_rot24h_r4_l21_dt6h_4a840226/config.json $BOOK -- rh4
cmp1 "built-in rh4 vs 4a840226 geodesic" $R/20260713T022542Z_rh4_rot24h_r4_l21_dt6h_4a840226/config.json $BOOK -- rh4
cmp1 "lab rh4-geodesic vs 4a840226 geodesic" $R/20260713T022542Z_rh4_rot24h_r4_l21_dt6h_4a840226/config.json $BOOK -- rh4-geodesic
cmp1 "lab rh4-geodesic vs 9e5d0eb1" $R/20260923T225840Z_rh4_rot24h_r4_l21_dt6h_9e5d0eb1/config.json $BOOK -- rh4-geodesic
cmp1 "lab rh4-geodesic vs bb87c06a (004524Z)" $R/20260717T004524Z_rh4_rot24h_r4_l21_dt6h_bb87c06a/config.json $BOOK -- rh4-geodesic
cmp1 "lab rh4-geodesic vs bb87c06a (004614Z)" $R/20260717T004614Z_rh4_rot24h_r4_l21_dt6h_bb87c06a/config.json $BOOK -- rh4-geodesic
cmp1 "lab rh4-geodesic vs 0678ac18 (no grid recorded)" $R/20260712T080551Z_rh4_rot24h_r4_l21_dt6h_0678ac18/config.json $BOOK -- rh4-geodesic
cmp1 "lab bve-two-vortices-readme vs 50ae9e93" $R/20260926T051829Z_two-vortices_rot24h_r4_l21_dt120h_e5dfc047_50ae9e93/config.json $BOOK -- bve-two-vortices-readme
for pair in "north-pole-norot:20260713T024849Z_two-vortices-north-pole_norot_r4_l21_dt12h_4a840226" \
            "north-pole-rot24h:20260713T044006Z_two-vortices-north-pole_rot24h_r4_l21_dt24h_4a840226" \
            "equator-90e-norot:20260713T024914Z_two-vortices-equator-90e_norot_r4_l21_dt12h_4a840226" \
            "equator-90e-rot24h:20260713T044053Z_two-vortices-equator-90e_rot24h_r4_l21_dt24h_4a840226"; do
  cmp1 "lab bve-orientation-${pair%%:*}" $R/${pair#*:}/config.json $BOOK --ignore nlat --ignore nlon -- bve-orientation-${pair%%:*}
done
echo; echo "### 0N 0E orientation capsules (20260713T024900Z, 20260713T044027Z): no current scenario places the pair there"

echo; echo "===== SWE"
cmp1 "lab williamson5-T63 vs 668e6c9a" $R/20260730T011700Z_williamson5_rot23p93h_r4_l63_dt120h_45406d82_668e6c9a/config.json $BOOK --ignore mountain_height_m --ignore mountain_lat_deg --ignore mountain_lon_deg --ignore mountain_width_deg -- williamson5-T63
echo; echo "### williamson5 with flat terrain"; tropoi inspect williamson5 --set 'terrain.kind="flat"' 2>&1 | tail -1

echo; echo "===== PE (MOLA)"
cmp1 "lab mars-mola-thermal-wave vs 71c5441a" $R/20261027T175327Z_orographic-thermal-wave_rot24p62h_r3_l21_dt11080p3s_3a46f966_71c5441a/config.json $BOOK --ignore topography_parameters --ignore mountain_height_m --ignore mountain_lat_deg --ignore mountain_lon_deg --ignore mountain_width_deg -- mars-mola-thermal-wave

echo; echo "===== radiative: every recorded config.json with an insolation"
n=0
for p in $D/radiation/evidence/*/config.json $D/runs/*/config.json; do
  grep -q '"insolation"' "$p" || continue
  n=$((n+1))
  read name dur fh <<< "$(python3 -I -c "
import json;c=json.load(open('$p'))['config'];rid=c['experiment_id'];n=rid.replace('-heated','').rsplit('-T21L',1)[0].replace('-lwck','')
n={'jupiter-sl09':'jupiter-schneider-liu'}.get(n,n);ts=c.get('thermal_source','linear');n=n+('-'+ts if ts!='linear' else '')
print(n,c['days'],str(bool(c.get('frictional_heating',False))).lower())")"
  cmp1 "${p#$D/}" "$p" --ignore experiment_id --ignore insolation -- $name --set "time.duration=\"$dur d\"" --set "physics.frictional_heating=$fh"
  echo "  insolation differences:"; python3 -I tools/compare_config.py $TMP/r.json "$p" --ignore experiment_id | grep '^insolation' | sed 's/^/    /'
done
echo; echo "radiative records compared: $n"
rm -rf $TMP
