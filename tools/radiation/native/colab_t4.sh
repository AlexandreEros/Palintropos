#!/usr/bin/env bash
# T4 evidence run of the native radiative transfer (production migration,
# stages R1 and R2). Run from the repository root on a Colab T4 VM after
# `pip install -e .` (g++ builds the CPU libraries), with the k-tables in
# $TABLES and the captures in $CAPTURES; writes everything under $OUT.
#   TABLES=... CAPTURES=... OUT=... bash tools/radiation/native/colab_t4.sh
set -u
export PYTHONPATH=src:tools/radiation/native TROPOI_OPACITY_PATH=$TABLES
T=tools/radiation/native
mkdir -p $OUT
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > $OUT/device.txt
git rev-parse HEAD > $OUT/commit.txt
git status --porcelain -- src tools > $OUT/dirty.txt
python - > $OUT/environment.json <<'PY'
import json, platform, subprocess, cupy, numpy
from tropoi.physics.radiation import native
from tropoi.numerics.native import library as nl
from tropoi.temporal import substrate_native as sn
gxx = subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
print(json.dumps({"python": platform.python_version(), "cupy": cupy.__version__,
                  "numpy": numpy.__version__, "nvrtc": list(cupy.cuda.nvrtc.getVersion()),
                  "cuda_runtime": cupy.cuda.runtime.runtimeGetVersion(), "gxx": gxx,
                  "cpu": platform.processor(),
                  "radiation": native.describe("numpy") | {"device_digest": native.describe("cupy")["source_digest_device"]},
                  "numerics_library": {"digest": nl.host_library().digest, "flags": nl.host_library().flags},
                  "substrate_library": {"digest": sn.host_library().digest, "flags": sn.host_library().flags}},
                 indent=1))
PY
# R1: the substrate step's whole-runner regression against the audit hash
python tools/colab/substrate_gate.py --out $OUT/substrate-gate.json > $OUT/substrate-gate.log 2>&1
# Earth gray capture (72 steps from the preset's start, frictional heating as in the baseline)
python $T/capture_inputs.py --preset earth-gray-dry --set '{"frictional_heating": true}' \
    --steps 72 $CAPTURES/earth-gray-t21l25-s72.npz > $OUT/capture-earth.log 2>&1
# R2 gates (GPU, bitwise per point and in every output)
for cap in thai-ben2-uniform-d760 thai-ben2-stretched-d30; do
  for s in linear layer-linear isothermal; do
    python $T/gate.py $CAPTURES/$cap.npz --source $s --json $OUT/gate-t4-$cap-$s.json \
        >> $OUT/gates.log 2>> $OUT/errors.log
  done
done
python $T/gate.py $CAPTURES/earth-gray-t21l25-s72.npz --json $OUT/gate-t4-earth-gray.json \
    >> $OUT/gates.log 2>> $OUT/errors.log
python $T/coverage.py --capture $CAPTURES/thai-ben2-uniform-d760.npz \
    --json $OUT/coverage-t4-cuda.json > /dev/null 2>> $OUT/errors.log
# CPU characterization (decision A): the host build against the NumPy reference and CUDA
python $T/coverage.py --backend numpy --capture $CAPTURES/thai-ben2-uniform-d760.npz --columns 512 \
    --json $OUT/coverage-t4vm-host.json > /dev/null 2>> $OUT/errors.log
# the independent tests: on the CPU (native host build) and routed through CUDA
python -m pytest -q -p no:cacheprovider tests/test_radiation_kdist.py tests/test_radiation_twostream.py \
    tests/test_physics_columns.py tests/test_radiation_ktable_config.py tests/test_radiation_native.py \
    tests/test_numerics_native.py tests/test_substrate_native.py > $OUT/pytest-cpu-and-gpu.txt 2>&1
python -m pytest -q -p no:cacheprovider -p cuda_pytest_plugin tests/test_radiation_kdist.py \
    tests/test_radiation_twostream.py tests/test_physics_columns.py tests/test_radiation_ktable_config.py \
    > $OUT/pytest-routed-cuda.txt 2>&1
# performance
python $T/bench.py compile --json $OUT/bench-t4-compile.json > /dev/null 2>> $OUT/errors.log
for cap in thai-ben2-uniform-d760 earth-gray-t21l25-s72; do
  python $T/bench.py fluxes $CAPTURES/$cap.npz --repeats 9 \
      --json $OUT/bench-t4-fluxes-$cap.json > /dev/null 2>> $OUT/errors.log
done
python $T/bench.py step dev-thai-ben2-ck --steps 72 --warm 6 \
    --json $OUT/bench-t4-step-thai-ben2-ck.json > /dev/null 2>> $OUT/errors.log
python $T/bench.py step earth-gray-dry --set '{"frictional_heating": true}' \
    --steps 72 --warm 6 --json $OUT/bench-t4-step-earth-gray.json > /dev/null 2>> $OUT/errors.log
# Nsight Systems: launches and synchronizations per call by differencing two call counts
if command -v nsys > /dev/null; then
  for impl in reference native; do
    for n in 2 6; do
      nsys profile -t cuda,nvtx -o $OUT/nsys-$impl-$n -f true python $T/bench.py \
          nvtx $CAPTURES/thai-ben2-uniform-d760.npz $impl $n > /dev/null 2>> $OUT/errors.log
      nsys stats -q --report cuda_api_sum --format csv -o $OUT/nsys-$impl-$n $OUT/nsys-$impl-$n.nsys-rep \
          > /dev/null 2>> $OUT/errors.log
      rm -f $OUT/nsys-$impl-$n.nsys-rep $OUT/nsys-$impl-$n.sqlite
    done
  done
else
  echo "nsys not available" > $OUT/nsys-unavailable.txt
fi
echo done > $OUT/DONE
