# Candidate 2: native sigma-coordinate column operators (T4 evidence)

**Outcome.** Every T4 equivalence gate passed:
- the actual-run shadow comparison is bitwise on HS T42, Earth T21 and THAI
  T21;
- the 6 + 72-step trajectories are bitwise identical to `main` with
  candidate 1 in all three cases;
- the `not slow` suites have identical failing node IDs.

Measured against `main` with candidate 1, the bare step falls by about 50% on
HS T42 and Earth T21 and by about 12% on THAI T21. The K = 40 grid kernel
uses 254 registers and spills to local memory. Measured, this costs about
0.11 ms per THAI step, about 0.05% of that step.

Approved specification and decisions: `../pe-performance/README.md`
("Owner decisions (3 December 2026)"). The arithmetic contracts, the Python
operators and their tests are unchanged; the native path is an
implementation of them.

## Run

- **Hardware and software.** Tesla T4 (40 SMs) on Colab, driver 580.82.07,
  CuPy 14.0.1, NumPy 2.4.6, Python 3.13.16, g++ 13.3.0, Nsight Compute
  2025.3.1. One session, 3 December 2026.
- **Trees.** Three trees in `/content/w` were each verified on the VM by git
  tree hash against the local commits:

  | Tree | Commit | Content |
  | --- | --- | --- |
  | `base` | `a143ebd` | the post-R2 baseline |
  | `main` | `89f9242` | `main` after #98, with candidate 1 |
  | `cand` | `27d6254` | candidate 2 on that `main` |

  `27d6254` has the same `src`, `tests`, `tools`, `setup.py` and
  `pyproject.toml` as this branch's head (empty diff).
- **CPU libraries.** These were built on the VM in `main` and `cand`.
- **Drivers.** `t4/vm_setup.py`, `t4/vm_phase.py` and `t4/ncu_kernels.py`.
  - The phase driver uses the corrected executor of
    `../pe-candidate1/t4/vm_phase.py`: every return code is recorded in
    `t4/phase-<phase>-outcomes.json`, and the phase fails on any failed
    required command or comparison.
  - All five phases (`gate`, `suite`, `perf`, `fine`, `ncu`) returned 0.
  - Accepted non-zero codes, each verified against its artifact:
    - pytest 1 (tests failed), with its summary line;
    - `nsys profile` 143 (stop-shutdown), with its report.

## Equivalence gates

| Gate | Result | Files |
| --- | --- | --- |
| Targeted tests on the T4 (`test_sigma_column_native`, `test_numerics_native`, `test_batched_spectral_derivatives`, `test_pe_tendency`, `test_sigma_coordinate`, `test_substrate_native`): GPU against the Python operators bitwise, CPU library = CUDA bitwise, CPU against NumPy (characterised), structural identities, the whole batched tendency | 217 passed, 0 skipped | `t4/gate/gate-tests.log` |
| Shadow gate, 78 steps (`tools/colab/sigma_shadow.py`): every call compared byte for byte with the Python operators, all eight outputs | HS T42 (20, 8450): 81 grid + 81 hydrostatic calls, 0 mismatches. Earth T21 (25, 2278): 81 + 81, 0 mismatches. THAI T21 (40, 2278): 81 + 81, 0 mismatches | `t4/gate/shadow-*.json` |
| Trajectory, 6 warm + 72 steps; state and coupling state hashed (`tools/colab/pe_trajectory.py`) | identical to `main`: HS `ba7cd2b0a6996340…`, Earth `1bc31b4543e10bee…`, THAI `2985a135e3c4ca71…`; the same hashes as candidate 1's run | `t4/gate/traj-*.json` |
| GPU path without the CPU library: `cand` copy with every `_*native*.so` removed, Earth T21 shadow, 12 steps | bitwise, 0 mismatches; `tropoi.spatial._sigma_native` not loaded | `t4/gate/shadow-earth-t21-without-cpu-library.json` |
| `pytest -m 'not slow'`, `main` and `cand` | both 14 failed (main: 2,479 passed; cand: 2,534 passed, which includes the new tests); identical failing node IDs | `t4/suite/` |

**The 14 failures.**
- They come from the examples, the notebook, Monin–Obukhov, saved-run plots,
  terrain CLI and viewer tests, and all 14 are among the 122 of candidate 1's
  T4 run.
- That run did not build the CPU libraries on the VM; this one did. That
  setup difference is consistent with the other 108 no longer failing, but the
  cause was not checked failure by failure.

## Throughput

`tools/colab/pe_profile.py throughput` (the same profiler for all three
trees), interleaved base, main, cand, cand, main, base. Each run has three
bare repeats (ms per step), so each tree has six:

| Case | `base` (runs 0, 5) | `main` (runs 1, 4) | `cand` (runs 2, 3) |
| --- | --- | --- | --- |
| HS T42L20 | 41.1 41.1 40.2 · 55.7 40.5 40.3 | 27.4 27.4 27.3 · 28.0 31.0 38.7 | 13.7 13.7 13.3 · 20.6 18.6 13.7 |
| Earth T21L25 | 86.4 83.6 70.2 · 71.6 72.0 70.5 | 47.0 60.1 43.2 · 50.1 57.0 41.7 | 24.2 24.5 24.6 · 35.2 29.9 24.0 |
| THAI ck T21L40 | 297.3 300.4 297.4 · 308.2 307.5 295.4 | 249.8 252.2 228.0 · 249.5 227.9 258.6 | 226.2 207.9 223.5 · 215.1 222.9 214.3 |

**Transient slow repeats.** As in candidate 1's run, transient slow repeats
occur in every tree (for example HS `base` 55.7, `main` 38.7, `cand` 20.6).
Their cause is not determined. The medians of the six repeats:

| Case | `base` | `main` | `cand` | Incremental (cand vs main) | Cumulative (cand vs base, this session) | Cumulative vs the stored post-R2 baseline |
| --- | --- | --- | --- | --- | --- | --- |
| HS T42L20 | 40.8 | 27.7 | 13.7 | −50% | −66% (2.97×) | 38.4 → 13.7: −64% |
| Earth T21L25 | 71.8 | 48.5 | 24.6 | −49% | −66% (2.92×) | 83.0 (70.5–83.9) → 24.6: −70% |
| THAI ck T21L40 | 298.9 | 249.7 | 219.0 | −12% | −27% (1.36×) | 285.9 → 219.0: −23% |

The production loop, one figure per run (ms per step):

| Case | `base` | `main` | `cand` |
| --- | --- | --- | --- |
| HS T42L20 | 42.1, 46.5 | 35.8, 28.8 | 15.2, 14.8 |
| Earth T21L25 | 72.7, 79.3 | 44.0, 43.5 | 26.0, 26.1 |
| THAI ck T21L40 | 312.2, 302.8 | 258.5, 253.6 | 220.4, 231.1 |

Files: `t4/throughput/perf-<tree>-<run>-<case>-throughput.json`.

## Where the time went

These are single instrumented runs, so they are not corroboration of the bare
figures. Under per-label synchronisation (`PE_PROFILE_FINE=1`,
`t4/attribution/`), the step times differ from the bare ones: HS `main` 52.1
ms against `base` 52.3 ms in this mode. The tendency's inclusive time per
step:

| Case | `base` | `main` | `cand` | `cand`: the two native sigma calls |
| --- | --- | --- | --- | --- |
| HS T42 | 46.9 | 45.0 | 14.6 | 0.26 + 0.12 |
| Earth T21 | 53.0 | 36.1 | 14.3 | 0.24 + 0.14 |
| THAI T21 | 94.8 | 60.8 | 22.6 | 0.28 + 0.17 |

In `cand`, the THAI step (265 ms synchronised) is dominated by the boundary
layer (178 ms inclusive) and radiation (50 ms).

Nsight Systems, from `nsys stats` over the profiled steps (`t4/nsys/`):

| Case | Kernels per step | GPU kernel time per step | NVTX `:step` average |
| --- | --- | --- | --- |
| HS T42 | 1,090 → 477 | 13.0 → 8.0 ms | 39.1 → 18.1 ms |
| Earth T21 | 1,632 → 864 | 14.7 → 8.7 ms | 59.0 → 32.6 ms |
| THAI T21 | 7,043 → 5,810 | 66.0 → 64.3 ms | 348.4 → 297.4 ms |

The steps are launch- and host-bound: the wall-time reduction is larger than
the GPU kernel time removed. On THAI, GPU kernel time barely changes while
1,233 kernels per step disappear.

**Memory pool.**
- **Pool allocations per step**, summed over labels: HS 1,020 → 415; Earth
  1,531 → 771; THAI 6,416 → 5,191. No `cudaMalloc` during the steps.
- **Pool totals.** Earth (63 MiB) and THAI (143 MiB) are unchanged. HS grows
  from 125 to 141 MiB.
- **The HS growth, investigated on the MX110:**
  - live (used) bytes after the warm steps are identical (36.9 MiB);
  - one step from an emptied pool reserves 117.6 MiB on `main` and
    122.3 MiB on `cand`;
  - around the native calls themselves, live memory matches the Python path
    (83.4 against 83.3 MiB after the grid operators; 105.1 MiB after the
    hydrostatic recursion in both), and neither call grows the reservation.
- **Cause.** The +4.7 MiB peak arises elsewhere in the step; the rest of the
  16 MiB is reservation history from the warm-up. The cause was not
  determined. No implementation change was made for it.

## Nsight Compute: registers, occupancy, local memory (K = 40)

One launch of each kernel at its production shape, random inputs
(`t4/ncu_kernels.py`; metrics `t4/ncu/ncu-metrics.csv`, full set
`t4/ncu/ncu-details.csv`).
- **Measurement mode.** Nsight Compute serialises the launches and flushes
  caches, so its durations exceed the in-run ones. The last row gives the
  Nsight Systems averages.
- **Kernel names.** The shared grid-point kernel is `pt_sigma_grid_<K>`. The
  Earth and THAI grids share N = 2278.

| | `grid_20` (HS) | `grid_25` (Earth) | `grid_40` (THAI) | `hydrostatic_20/25/40` |
| --- | --- | --- | --- | --- |
| Shape | (20, 8450) | (25, 2278) | (40, 2278) | (20, 44, 44), (25, 23, 23), (40, 23, 23) |
| Registers per thread | 134 | 166 | **254** | 46, 42, 46 |
| Blocks of 128 (grid size) | 67 | 18 | 18 | 16, 5, 5 |
| Blocks per SM, register limit | 3 | 3 | **2** | 10 |
| Theoretical occupancy | 37.5% | 37.5% | **25%** | 100% |
| Achieved warps active | 21.9% | 12.5% | 12.5% | 11–12% |
| Local memory: load, store (bytes) | 5.68 M, 3.58 M | 1.95 M, 1.22 M | 3.34 M, 2.06 M | 0 |
| Local load per column-level | 33.6 B (4.2 doubles) | 34.3 B (4.3) | 36.6 B (4.6) | — |
| Local loads missing L1 (L2 bytes) | 152 K | 25 K | 205 K | — |
| Instructions | 589 K | 203 K | 321 K | 52 K, 18 K, 28 K |
| Duration, Nsight Compute | 220 µs | 154 µs | 244 µs | 41, 50, 78 µs |
| Duration in the run, Nsight Systems average | 152 µs | 108 µs | 109 µs | 28, 36, 30 µs |

**Reading the table:**
- **Occupancy does not bind at the production shapes.** The T4 has 40 SMs.
  Every launch is no larger than what the register limit lets the GPU hold at
  once (18 blocks ≤ 80 at K = 40; 67 ≤ 120 at K = 20), so all blocks are
  resident together. At T21, the 18 blocks of the grid kernel occupy fewer
  than half the SMs: the limit is the number of columns, not registers.
- **The local-memory traffic is not specific to K = 40.** It is 4.2–4.6
  doubles per column-level at all three depths, mostly served by L1, including
  K = 20 at 134 registers. Nsight Compute does not identify its source (for
  example, the per-column scratch array or register spills), and none is
  asserted here.
- **K = 40 against K = 25 at the same N.** Instructions and Nsight Compute
  duration both scale by 1.58 for 1.6 times the levels. In the run they take
  the same time (109 against 108 µs).
- **Cost in the step.** The grid kernel takes about 0.11 ms and the
  hydrostatic kernel 0.03 ms of a 219 ms (bare) THAI step, about 0.06%
  together. Removing the spill entirely could not change the THAI step
  measurably.

**Register figures.** The MX110 (sm_50, CuPy 13.4.1) reported 128, 127 and
254 registers for K = 20, 25 and 40. The T4 figures above are the ones that
apply here.

**Conclusion.** The K = 40 register use and local-memory traffic do not
materially compromise performance on the measured cases. No alternative is
proposed for implementation. Should a future case with more columns make the
kernel visible, these options keep the approved arithmetic contracts (the
same operations and orders, bitwise):
- smaller blocks (64) to spread T21 columns over more SMs;
- a launch bound or `maxrregcount` per K;
- splitting the grid kernel after the scan (sigma-dot to global memory, then
  the advections).

Each would need its own measurement.

## Files

| Path | Content |
| --- | --- |
| `t4/phase-<phase>-outcomes.json` | every command's return code and result; the phase comparisons |
| `t4/gate/` | targeted-test log, shadow results (three cases and the run without the CPU library), trajectory hashes of `main` and `cand` |
| `t4/suite/` | suite logs of `main` and `cand`; failing node IDs |
| `t4/throughput/` | `perf-<tree>-<run>-<case>-throughput.json` (bare repeats, production loop, memory pool) |
| `t4/attribution/` | `<tree>-<case>-sync.{txt,json}`: synchronised labels, allocations |
| `t4/nsys/` | `stats-<tree>-<case>_*.csv`: kernels, API calls, NVTX ranges (`main`, `cand`) |
| `t4/ncu/` | Nsight Compute metrics and full details of the six kernels |
| `t4/vm_setup.py`, `t4/vm_phase.py`, `t4/ncu_kernels.py` | the Colab drivers |

The raw archive, with the `.nsys-rep` and `.ncu-rep` reports (about 40 MB),
is kept outside the repository with the owner's run data
(`runs/pe-candidate2-2026-12-03/`).
