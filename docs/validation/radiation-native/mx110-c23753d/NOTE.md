# MX110 (WSL) and WSL host records at c23753d

Recorded at a clean tree (`dirty: false`). The device is an NVIDIA MX110
under WSL 2, and the CPU build is Clang 22.1.8 via Zig with NumPy 2.2.6.

- `gate-mx110-*.json`: the THAI captures use every 8th column (256 of
  2,048) because of the display driver's launch watchdog; Earth gray uses
  all 2,048 columns.
- `coverage-mx110-cuda.json`: 23 / 23 bitwise. The THAI-based cases use the
  256-column subset.
- `coverage-wsl-host.json`: the CPU build against the NumPy reference and
  the CUDA build (decision A characterization).
- `bench-mx110-step-earth-gray.json`: Earth gray, 2 + 24 steps; end states
  bitwise. Its timings are not comparable with the T4's.
- `wsl-cpu-suites.txt`: the full CPU suites of R1 and R2.
