# Candidate 1: spectral derivatives batched over levels (evidence, 2026-12-03)

**Change.** `PrimitiveEquationsModel._stack_derivs` used to call
`d_lambda_coeffs` and `sin_theta_d_theta_coeffs` once per level and stack
the results. Both operators now broadcast over leading axes, and
`_stack_derivs` calls each once on the whole (K, l, m) stack.
`sin_theta_d_theta_coeffs` only changes its indexing to `...`: the zeros
array, the two products and the two in-place additions keep their order.
The 2-D calls (ln p_s, shallow water, host synthesis) are unchanged. There is
no change to equations, operators, truncation or any Python public API's
results.

Approved by the owner on 3 December 2026 as candidate 1 of the post-R2
performance record (PR #97, `docs/validation/pe-performance/README.md` on
that branch). This change is independent of candidate 2.

## Environment

Tesla T4, driver 580.82.07, CuPy 14.0.1, NumPy 2.4.6, Python 3.13.16 (the
baseline's environment). All measurements below come from one Colab session.
`main` = `a143ebd`, candidate = `6d8f3c1`. Each tree was committed into a
local VM repository (`ff456f9` = `a143ebd`'s tree, `0c7ff95` = `6d8f3c1`'s
patch on it); `t4/vm_setup.py` and `t4/vm_phase.py` are the drivers. The
profiler is `tools/colab/pe_profile.py` from PR #97 at `72a8ceb`, copied in at
run time.

## Equivalence (bitwise)

| Check | Result |
| --- | --- |
| `tests/test_batched_spectral_derivatives.py`: bytes of the batched stack against the per-level statement, T21 and T42, depths 20, 25, 40 and the 2K drag stacks (40, 50, 80), signed zeros included; 2-D calls | 16 passed (MX110 and T4) |
| Whole-step trajectory, 6 + 72 steps, SHA-256 of both time levels and of the column coupling state (`tools/colab/pe_trajectory.py`) | identical to `main` in all three cases (table below) |
| T4 `pytest -m "not slow"` | `main`: 114 failed, 2346 passed, 174 skipped, 8 errors; candidate: 114 failed, 2362 passed (the 16 new tests), 174 skipped, 8 errors. The 122 failing or erroring node IDs are identical (`t4/suite/`) |

| Case | after 6 steps | after 6 + 72 steps | config |
| --- | --- | --- | --- |
| HS T42L20 (run 002, centred damping) | `d8b943862a93e021…` | `ba7cd2b0a6996340…` | `d1fa645db120…` |
| Earth gray T21L25 (heated, frictional heating; uses the `drag.py` caller) | `2555552e77eb1df0…` | `1bc31b4543e10bee…` | `748cec4b170c…` |
| THAI `dev-thai-ben2-ck` T21L40 | `a0d31bb8d8cb5d70…` | `2985a135e3c4ca71…` | `a963e4a71d59…` |

Same hashes on `main` and the candidate (`t4/trajectories/`).

## Performance (measured; ms per step)

Interleaved runs in the order main, candidate, candidate, main, one process
each (`pe_profile.py throughput`): three bare repeats per process (median
reported), then each step synchronized separately, then the production loop
(`run.run`, whole days).

| Case | Bare step, main | Bare step, candidate | Synced median, main → candidate | Production loop, main | Production loop, candidate |
| --- | --- | --- | --- | --- | --- |
| HS T42L20 | 39.4, 38.4 | 33.5*, 26.9 | 38.1, 37.5 → 26.0, 26.0 | 40.1, 39.6 | 27.8, 35.9 |
| Earth T21L25 | 68.2, 68.5 | 49.4*, 40.3 | 67.0, 68.1 → 38.6, 38.6 | 70.6, 83.2 | 41.1, 52.9 |
| THAI T21L40 | 286.3, 289.6 | 245.4, 237.7 | (radiation steps dominate the spread) | 294.5, 281.1 | 238.9, 241.1 |

\* Both trees show transient slow repeats. In the candidate's first process
the first two repeats were slow (HS 39.6, 33.5, 26.8; Earth 55.2, 49.4,
39.4), and its second process was steady (HS 26.9, 27.0, 26.6; Earth 40.4,
40.3, 39.9). In `main`, Earth had 87.7 and 95.2 against 68.2. The cause was
not determined. A kernel compilation is unlikely: the candidate tree had
already run 78 steps of every case in the trajectory phase, and the slow
repeats span 40-80 steps after a 6-step warm-up. Production-loop figures
vary more than the bare ones in both trees (Earth `main` 70.6 and 83.2; HS
candidate 27.8 and 35.9). Earth repeats varied by up to 30% in the baseline
as well.

**Summary, bare step:** the medians of `main`'s two processes against the
candidate's steady second process.
- HS T42: 39.4 and 38.4 → 26.9 ms (about −30%).
- Earth T21: 68.2 and 68.5 → 40.3 ms (about −41%).
- THAI: 286.3 and 289.6 → 245.4 and 237.7 ms (both candidate processes;
  about −16%).

The production loop (whole days through the runner) is noisier: HS 40.1
and 39.6 → 27.8 and 35.9; Earth 70.6 and 83.2 → 41.1 and 52.9; THAI 294.5
and 281.1 → 238.9 and 241.1. The record's estimates were about 10 ms (HS)
and about 25 ms (Earth), and they were hypotheses. The measured figures
above replace them for candidate 1.

**Synchronized attribution** (`PE_PROFILE_FINE=1`, `t4/attribution/`;
serialized, so attribution only):

| | HS T42 | Earth T21 | THAI |
| --- | --- | --- | --- |
| `_stack_derivs`, main | 14.70 ms (4 calls) | 44.94 ms (6 calls) | 58.06 ms (6 calls) |
| `_stack_derivs`, candidate | 0.68 ms | 1.08 ms | 1.14 ms |
| Synchronized step, main → candidate | 53.0 → 36.3 | 110.4 → 51.6 | 341.1 → 276.9 |

## GPU kernels, memory and synchronization

Nsight Systems over 40 (HS) and 36 (Earth) steps (`t4/nsys/`):

| | HS main | HS candidate | Earth main | Earth candidate |
| --- | --- | --- | --- | --- |
| Kernels per step | 1,478 | 1,090 | 2,614 | 1,632 |
| GPU kernel time per step | 16.25 ms | 12.15 ms | 18.18 ms | 14.69 ms |
| `cudaMemsetAsync` per step | 207 | 55 | 475 | 87 |
| `cudaMemcpyAsync` per step | 222 | 214 | 310 | 298 |
| `cudaMalloc` (measured steps) | 0 | 0 | 0 | 0 |
| Stream/device synchronizations per step | 0 | 0 | 7 | 7 |

Memory, from the sync attribution and the throughput runs:
- CuPy pool allocations per step: HS 1,340 → 1,020; Earth 2,331 → 1,531;
  THAI 7,696 → 6,416. In `_stack_derivs` alone: 336 → 16 (HS), 824 → 24
  (Earth), 1,304 → 24 (THAI).
- `_stack_derivs` pool bytes per step: 14.9 → 9.8 MB (HS), 10.2 → 6.6 MB
  (Earth), 16.2 → 10.6 MB (THAI). The intermediate per-level arrays and the
  `cp.stack` copy are gone.
- Memory pool total after the runs is unchanged: 125 MiB (HS), 63 MiB
  (Earth), 143 MiB (THAI).
- No steady-state `cudaMalloc` in either tree.

GPU kernel time per step, compared kernel by kernel (by name, from the
`cuda_gpu_kern_sum` files):
- **Earth:** 3.43 ms of the 3.49 ms difference is in the kernels this change
  touches. Complex multiplies went from 759 to 177 instances per step
  (−2.14 ms), complex adds from 547 to 159 (−1.29 ms). Every other kernel is
  within 0.07 ms.
- **HS:** the same kernels account for 1.39 ms of the 4.10 ms (multiplies
  363 → 135, adds 276 → 124). The rest is in kernels this change does not
  touch, with unchanged instance counts: the scan 0.57 ms, an FFT 0.37 ms,
  the Legendre synthesis 0.31 ms, the GEMM 0.21 ms. That rest is
  run-to-run variation between the two profiles, not an effect of this
  change.
- The memsets (207 → 55 on HS) are `cudaMemsetAsync` calls, not kernels.
  They come from the per-level `zeros_like`.

**Registers:** this change writes no kernel. It runs the same CuPy
elementwise operations on 3-D instead of 2-D arrays. Register use was not
measured (no Nsight Compute run). Nothing above suggests unexpected register
or memory behaviour: there are no new allocations, no change in pool size
and no new synchronizations.

## Files

| Path | Content |
| --- | --- |
| `t4/trajectories/` | `traj-{main,cand}-<case>.json`: hashes after 6 and 6 + 72 steps |
| `t4/throughput/` | `{main-0,cand-1,cand-2,main-3}-<case>.json`: bare repeats, synced steps, production loop, pool |
| `t4/attribution/` | `{main,cand}-<case>-sync.{txt,json}`: fine labels, pool allocations per label |
| `t4/nsys/` | Nsight Systems kernel, CUDA API and NVTX summaries (HS T42, Earth T21) |
| `t4/suite/` | failing node IDs and summary lines, `main` and candidate |
| `t4/vm_setup.py`, `t4/vm_phase.py` | the Colab drivers (`vm_phase.py` corrected after the run; see below) |

The Nsight reports and the raw output archive are kept outside git under
`runs/pe-candidate1-2026-12-03/` in the main checkout.

## Provenance of the T4 evidence: the phase driver

The evidence above was collected with the earlier `t4/vm_phase.py`, the
version committed in `1e76426`. That driver recorded every command's return
code in its log but exited successfully whatever they were. A review finding
on PR #98 pointed this out, and the owner ruled it must be corrected. The
return codes of that run were inspected by hand at the time:

| Phase | Commands | Return codes |
| --- | --- | --- |
| `traj` | 6 trajectory runs | all 0 |
| `perf` | 12 throughput runs | all 0 |
| `fine` | 6 sync runs | all 0 |
| `fine` | 4 `nsys profile` | all 143, nsys ending the application at the end of the capture range (`stop-shutdown`); each `.nsys-rep` was written |
| `fine` | `nsys stats` | not run by the chained command (`&&` after 143); run separately on the four reports, all 0 |
| `suite` | `pytest`, `main` and `cand` | both 1 (tests failed), with complete summary lines; the 122 failing node IDs are identical (`t4/suite/`) |

The evidence files are unchanged. The corrected driver behaves as follows,
and `tests/test_colab_phase_driver.py` tests it:
- it records every return code in `out/phase-<phase>-outcomes.json`;
- after a failure it keeps running the remaining commands, and writes the
  archive before exiting;
- it exits non-zero when a required command fails;
- it accepts a non-zero code only where the command itself declares it, and
  only when that command's artifact exists: nsys's 143 with its report, and
  pytest's 1 with its summary line;
- the suite phase additionally requires identical failing node IDs on both
  trees;
- it runs `nsys stats` as a command of its own.

These figures were not re-run with the corrected driver.

