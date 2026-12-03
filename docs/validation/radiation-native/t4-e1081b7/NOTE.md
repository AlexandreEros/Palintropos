# T4 run at e1081b7 (3 December 2026)

`tools/radiation/native/colab_t4.sh` on a Colab Tesla T4 (driver and
versions in `device.txt` and `environment.json`), after `pip install
--no-deps -e .`, which built the three CPU libraries with g++ 13.3.

- **`dirty: true`** in every record has one cause, listed in `dirty.txt`.
  The launcher commented out the Earth recapture line of `colab_t4.sh`, so
  that the gates used the uploaded capture, the same file as the MX110 runs
  (SHA-256 in `../CAPTURES-SHA256.txt`). No file under `src/` differed from
  e1081b7.
- `substrate-gate.json`: stage R1's whole-runner regression. The state is
  identical to the audit's `ef413855…`.
- `gate-t4-*.json`: full 2,048-column captures, per spectral point and in
  every output.
- `coverage-t4-cuda.json`: 23 cases, on the full THAI capture.
- `coverage-t4vm-host.json`: the CPU build on the VM (512-column subset of
  THAI, synthetic cases complete) against the NumPy reference and the CUDA
  build.
- `pytest-*.txt`: the radiation and native tests on the VM (CPU and GPU), and
  the independent radiation tests routed through CUDA.
- `bench-*.json`, `nsys-*_cuda_api_sum.csv`: performance. The launch,
  synchronization and copy counts per call come from the difference between
  6 and 2 calls under Nsight Systems. The `.nsys-rep` files were not kept.
- `errors.log` is empty.
