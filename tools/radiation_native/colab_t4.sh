#!/usr/bin/env bash
# The T4 evidence run of the native radiation study. Run from the repository
# root on a Colab T4 VM, with the k-tables in $TABLES and the captures in
# $CAPTURES; writes everything under $OUT.
#   TABLES=... CAPTURES=... OUT=... bash tools/radiation_native/colab_t4.sh
set -u
export PYTHONPATH=src:tools/radiation_native TROPOI_OPACITY_PATH=$TABLES
mkdir -p $OUT
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > $OUT/device.txt
git rev-parse HEAD > $OUT/commit.txt
python - > $OUT/environment.json <<'PY'
import json, platform, cupy, numpy
print(json.dumps({"python": platform.python_version(), "cupy": cupy.__version__,
                  "numpy": numpy.__version__, "nvrtc": list(cupy.cuda.nvrtc.getVersion()),
                  "cuda_runtime": cupy.cuda.runtime.runtimeGetVersion(),
                  "accelerators": [int(x) for x in cupy._core.get_reduction_accelerators()]}))
PY
# Earth gray capture (72 steps from the preset's start, frictional heating as in the baseline)
python tools/radiation_native/capture_inputs.py --preset earth-gray-dry \
    --set '{"frictional_heating": true}' --steps 72 $CAPTURES/earth-gray-t21l25-s72.npz > $OUT/capture-earth.log 2>&1
for cap in thai-ben2-uniform-d760 thai-ben2-stretched-d30; do
  for s in linear layer-linear isothermal; do
    for m in per_point fused; do
      python tools/radiation_native/gate.py $CAPTURES/$cap.npz --source $s --mode $m \
          --json $OUT/gate-t4-$cap-$s-$m.json > /dev/null 2>> $OUT/errors.log
    done
  done
done
for m in per_point fused; do
  python tools/radiation_native/gate.py $CAPTURES/earth-gray-t21l25-s72.npz --mode $m \
      --json $OUT/gate-t4-earth-gray-$m.json > /dev/null 2>> $OUT/errors.log
  python tools/radiation_native/coverage.py --capture $CAPTURES/thai-ben2-uniform-d760.npz \
      --mode $m --json $OUT/coverage-t4-$m.json > /dev/null 2>> $OUT/errors.log
done
for cap in thai-ben2-uniform-d760 thai-ben2-stretched-d30; do
  python tools/radiation_native/summation.py $CAPTURES/$cap.npz --json $OUT/summation-t4-$cap.json \
      > /dev/null 2>> $OUT/errors.log
done
python tools/radiation_native/bench.py compile --json $OUT/bench-t4-compile.json > /dev/null 2>> $OUT/errors.log
for cap in thai-ben2-uniform-d760 earth-gray-t21l25-s72; do
  python tools/radiation_native/bench.py fluxes $CAPTURES/$cap.npz --repeats 9 \
      --json $OUT/bench-t4-fluxes-$cap.json > /dev/null 2>> $OUT/errors.log
done
for blk in 64 256; do
  python tools/radiation_native/bench.py fluxes $CAPTURES/thai-ben2-uniform-d760.npz --repeats 9 \
      --impls native_fused_mode --block $blk \
      --json $OUT/bench-t4-fluxes-thai-ben2-uniform-d760-block$blk.json > /dev/null 2>> $OUT/errors.log
done
for b in cuda host; do
  CXX=g++ python -m pytest -q -p native_pytest_plugin --native-backend $b \
      tests/test_radiation_kdist.py tests/test_radiation_twostream.py > $OUT/pytest-native-$b.txt 2>&1
done
CXX=g++ python tools/radiation_native/native_host.py $CAPTURES/thai-ben2-uniform-d760.npz \
    --json $OUT/host-t4vm-thai-uniform-layer-linear.json > /dev/null 2>> $OUT/errors.log
python tools/radiation_native/bench.py step dev-thai-ben2-ck --steps 72 --warm 6 \
    --json $OUT/bench-t4-step-thai-ben2-ck.json > /dev/null 2>> $OUT/errors.log
python tools/radiation_native/bench.py step earth-gray-dry --set '{"frictional_heating": true}' \
    --steps 72 --warm 6 --json $OUT/bench-t4-step-earth-gray.json > /dev/null 2>> $OUT/errors.log
# Nsight Systems: launches and synchronizations per call by differencing two call counts
if command -v nsys > /dev/null; then
  for impl in reference fused; do
    for n in 2 6; do
      nsys profile -t cuda,nvtx -o $OUT/nsys-$impl-$n -f true python tools/radiation_native/bench.py \
          nvtx $CAPTURES/thai-ben2-uniform-d760.npz $impl $n > /dev/null 2>> $OUT/errors.log
      nsys stats -q --report cuda_api_sum --format csv -o $OUT/nsys-$impl-$n $OUT/nsys-$impl-$n.nsys-rep \
          > /dev/null 2>> $OUT/errors.log
    done
  done
else
  echo "nsys not available" > $OUT/nsys-unavailable.txt
fi
echo done > $OUT/DONE
