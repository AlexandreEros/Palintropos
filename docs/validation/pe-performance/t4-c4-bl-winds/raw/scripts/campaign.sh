
export TROPOI_OPACITY_PATH=/content/branch/opacity_cache/tables
export PYTHONPATH=src:.
unset TROPOI_SH_BACKEND
run() { rev=$1; mode=$2; case=$3; tag=$4
  echo "=== $(date +%T) $rev $mode $case $tag"
  cd /content/$rev && python /content/pe_case.py /content/out/$rev$tag $mode $case > /content/out/log-$rev-$mode-$case$tag.txt 2>&1; echo "rc=$?"
}
mkdir -p /content/out
for c in mars-bl-t21 earth-t21 mars-bl-t42 thai-ck-t21; do
  run main   throughput $c ""
  run branch throughput $c ""
  run branch throughput $c "-r2"
  run main   throughput $c "-r2"
  run main   sync $c ""
  run branch sync $c ""
done
echo CAMPAIGN_DONE
