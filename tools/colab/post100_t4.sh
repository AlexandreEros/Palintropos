#!/usr/bin/env bash
# Post-#100 baseline on a Colab T4: bare steps, experiment throughput,
# component attribution, Nsight Systems, the CUDA-graph probe, and a re-run of
# the D3 boundary-layer study on the current code. Measurement only.
#
# From the repository root, after `pip install -e .`:
#   QUICK=1 OUT=/content/post100-quick bash tools/colab/post100_t4.sh   # minutes
#   OUT=/content/post100 bash tools/colab/post100_t4.sh                 # the campaign
# Optional: TABLES=<k-table directory> adds the THAI correlated-k case and the
# D3 study; CASES="hs-t42l20 earth-t21" restricts the cases; MODES="bare graph"
# restricts the modes.
#
# Every job is recorded in $OUT/SUMMARY.tsv as OK or FAILED with its exit code
# and log. The run ends with $OUT/DONE (every job succeeded) or $OUT/PARTIAL
# (some failed; the file lists them), and the script exits non-zero if any job
# failed. Errors are in $OUT/logs/<mode>-<case>.err.
set -u
export PYTHONPATH=src:.
OUT=${OUT:?set OUT}
mkdir -p "$OUT/logs"
rm -f "$OUT/DONE" "$OUT/PARTIAL"
T=tools/colab/post100_baseline.py

if [ -n "${QUICK:-}" ]; then
  DEFAULT="hs-t42l20 earth-t21"
  DEFAULT_MODES="bare graph"
  export PE_PROFILE_STEPS=${PE_PROFILE_STEPS:-12}
  NSYS_CASES=""
else
  DEFAULT="hs-t21l20 hs-t42l20 hs-t85l20 earth-t21 earth-t42 earth-t85 mars-bl-t21 mars-bl-t42"
  DEFAULT_MODES="bare experiment sync graph"
  NSYS_CASES="hs-t42l20 hs-t85l20 earth-t21 mars-bl-t21 thai-ck-t21"
fi
if [ -n "${TABLES:-}" ]; then
  export TROPOI_OPACITY_PATH=$TABLES
  DEFAULT="$DEFAULT thai-ck-t21"
fi
CASES=${CASES:-$DEFAULT}
MODES=${MODES:-$DEFAULT_MODES}
GRAPH_CASES="hs-t21l20 hs-t42l20 hs-t85l20 earth-t21 mars-bl-t21 thai-ck-t21"

nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader > "$OUT/device.txt"
git rev-parse HEAD > "$OUT/commit.txt"
git status --porcelain -- src tools > "$OUT/dirty.txt"

printf 'status\texit\tmode\tcase\tseconds\tlog\n' > "$OUT/SUMMARY.tsv"
FAILED=0

record() {  # status code mode case seconds log
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$@" >> "$OUT/SUMMARY.tsv"
  echo "$1 $3 $2 $4 (${5}s)"
  [ "$1" = OK ] || FAILED=$((FAILED + 1))
}

if python - > "$OUT/environment.json" 2> "$OUT/logs/environment.err" <<'PY'
import json, platform, cupy, numpy
print(json.dumps({"python": platform.python_version(), "cupy": cupy.__version__,
                  "numpy": numpy.__version__, "cuda_runtime": cupy.cuda.runtime.runtimeGetVersion(),
                  "nvrtc": list(cupy.cuda.nvrtc.getVersion())}, indent=1))
PY
then record OK 0 environment - 0 "$OUT/logs/environment.err"
else record FAILED 1 environment - 0 "$OUT/logs/environment.err"
fi

job() {  # mode case [env...]
  local mode=$1 case=$2; shift 2
  local err="$OUT/logs/$mode-$case.err" t0=$SECONDS code
  env "$@" python $T "$OUT/$mode" "$mode" "$case" > "$OUT/logs/$mode-$case.out" 2> "$err"
  code=$?
  if [ $code -eq 0 ] && [ -s "$OUT/$mode/$case-$mode.json" ]; then
    record OK 0 "$mode" "$case" $((SECONDS - t0)) "$err"
  else
    record FAILED $code "$mode" "$case" $((SECONDS - t0)) "$err"
    tail -n 3 "$err" | sed 's/^/    /'
  fi
}

for c in $CASES; do
  for m in $MODES; do
    case $m in
      sync) job sync "$c" PE_PROFILE_FINE=1 ;;
      graph) case " $GRAPH_CASES " in *" $c "*) job graph "$c" ;; esac ;;
      *) job "$m" "$c" ;;
    esac
  done
done

if [ -n "$NSYS_CASES" ]; then
  if command -v nsys > /dev/null; then
    mkdir -p "$OUT/nsys"
    for c in $CASES; do
      case " $NSYS_CASES " in *" $c "*) ;; *) continue ;; esac
      t0=$SECONDS
      if nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi -o "$OUT/nsys/$c" -f true \
          python $T "$OUT/nvtx" nvtx "$c" > "$OUT/logs/nsys-$c.out" 2> "$OUT/logs/nsys-$c.err" \
          && [ -s "$OUT/nsys/$c.nsys-rep" ]; then
        code=0
        for r in cuda_gpu_kern_sum cuda_api_sum cuda_gpu_mem_time_sum nvtx_sum; do
          nsys stats -q --report $r --format csv -o "$OUT/nsys/$c" "$OUT/nsys/$c.nsys-rep" \
              >> "$OUT/logs/nsys-$c.out" 2>> "$OUT/logs/nsys-$c.err" || code=1
        done
        rm -f "$OUT/nsys/$c.sqlite"
        if [ $code -eq 0 ]; then st=OK; else st=FAILED; fi
        record $st $code nsys "$c" $((SECONDS - t0)) "$OUT/logs/nsys-$c.err"
      else
        record FAILED 1 nsys "$c" $((SECONDS - t0)) "$OUT/logs/nsys-$c.err"
      fi
    done
  else
    record FAILED 127 nsys all 0 "nsys not installed"
  fi
fi

# D3 on the current code
if [ -n "${TABLES:-}" ] && [ -z "${QUICK:-}" ]; then
  t0=$SECONDS
  if python tools/colab/bl_thomas_equivalence.py --out "$OUT/d3-main.json" \
      > "$OUT/logs/d3.out" 2> "$OUT/logs/d3.err"; then
    record OK 0 d3 thai $((SECONDS - t0)) "$OUT/logs/d3.err"
  else
    record FAILED $? d3 thai $((SECONDS - t0)) "$OUT/logs/d3.err"
  fi
fi

rm -rf "$OUT"/*/scratch
if [ $FAILED -eq 0 ]; then
  echo "all jobs succeeded" > "$OUT/DONE"
  echo "DONE: all jobs succeeded ($OUT/SUMMARY.tsv)"
else
  grep -P '^FAILED\t' "$OUT/SUMMARY.tsv" > "$OUT/PARTIAL"
  echo "PARTIAL: $FAILED job(s) failed; see $OUT/PARTIAL and $OUT/logs/"
  exit 1
fi
