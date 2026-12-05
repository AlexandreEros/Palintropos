#!/usr/bin/env bash
# Post-#100 baseline on a Colab T4: bare steps, experiment throughput,
# component attribution, Nsight Systems, the CUDA-graph probe, and a re-run of
# the D3 boundary-layer study on the current code. Measurement only.
#
# From the repository root, after `pip install -e .`:
#   OUT=/content/post100 bash tools/colab/post100_t4.sh
# Optional: TABLES=<k-table directory> adds the THAI correlated-k case and the
# D3 study; CASES="hs-t42l20 earth-t21" restricts the cases.
set -u
export PYTHONPATH=src:.
OUT=${OUT:?set OUT}
mkdir -p "$OUT"
T=tools/colab/post100_baseline.py
DEFAULT="hs-t21l20 hs-t42l20 hs-t85l20 earth-t21 earth-t42 earth-t85 mars-bl-t21 mars-bl-t42"
if [ -n "${TABLES:-}" ]; then
  export TROPOI_OPACITY_PATH=$TABLES
  DEFAULT="$DEFAULT thai-ck-t21"
fi
CASES=${CASES:-$DEFAULT}
GRAPH_CASES="hs-t21l20 hs-t42l20 hs-t85l20 earth-t21 mars-bl-t21 thai-ck-t21"
NSYS_CASES="hs-t42l20 hs-t85l20 earth-t21 mars-bl-t21 thai-ck-t21"

nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader > "$OUT/device.txt"
git rev-parse HEAD > "$OUT/commit.txt"
git status --porcelain -- src tools > "$OUT/dirty.txt"
python - > "$OUT/environment.json" <<'PY'
import json, platform, cupy, numpy
print(json.dumps({"python": platform.python_version(), "cupy": cupy.__version__,
                  "numpy": numpy.__version__, "cuda_runtime": cupy.cuda.runtime.runtimeGetVersion(),
                  "nvrtc": list(cupy.cuda.nvrtc.getVersion())}, indent=1))
PY

run() {  # mode case [env...]
  local mode=$1 case=$2; shift 2
  echo "== $mode $case" >> "$OUT/progress.log"
  env "$@" python $T "$OUT/$mode" "$mode" "$case" >> "$OUT/$mode.log" 2>> "$OUT/errors.log" \
    || echo "FAILED $mode $case" >> "$OUT/progress.log"
}

for c in $CASES; do
  run bare "$c"
  run experiment "$c"
  run sync "$c" PE_PROFILE_FINE=1
  case " $GRAPH_CASES " in *" $c "*) run graph "$c" ;; esac
done

if command -v nsys > /dev/null; then
  for c in $CASES; do
    case " $NSYS_CASES " in *" $c "*) ;; *) continue ;; esac
    mkdir -p "$OUT/nsys"
    nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi -o "$OUT/nsys/$c" -f true \
        python $T "$OUT/nvtx" nvtx "$c" > /dev/null 2>> "$OUT/errors.log"
    for r in cuda_gpu_kern_sum cuda_api_sum cuda_gpu_mem_time_sum nvtx_sum; do
      nsys stats -q --report $r --format csv -o "$OUT/nsys/$c" "$OUT/nsys/$c.nsys-rep" \
          > /dev/null 2>> "$OUT/errors.log"
    done
    rm -f "$OUT/nsys/$c.sqlite"          # keep the .nsys-rep outside git
  done
else
  echo "nsys not available" > "$OUT/nsys-unavailable.txt"
fi

# D3 on the current code: is the study's evidence still that of main?
if [ -n "${TABLES:-}" ]; then
  python tools/colab/bl_thomas_equivalence.py --out "$OUT/d3-main.json" \
      > "$OUT/d3-main.log" 2>> "$OUT/errors.log" || echo "FAILED d3" >> "$OUT/progress.log"
fi
rm -rf "$OUT"/*/scratch
echo done > "$OUT/DONE"
