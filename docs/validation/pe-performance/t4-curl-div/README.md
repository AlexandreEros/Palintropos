# Candidate 3: the spectral curl and divergence in one native launch (T4, 29 December 2026)

This is the record for Candidate 3 in [`../README.md`](../README.md).

**Outcome.** One model step takes about 6.8 ms less on Held–Suarez T42L20,
7.5 ms less on Earth T21L25 and 24.7 ms less on THAI T21L40. Trajectories are
bitwise those of `main`. **Nearly all of the gain comes from removing the Python
loop over levels, not from C++:** the same operations batched in Python recover
all but about 0.3 to 1.3 ms of it. The native kernel's case is one CPU-tested
statement of the operator with a derived error bound; its extra speed is
measurable but small.

## The change

`SpectralOperators.vector_curl_div_spectral_batch` analyzes the two wind
components with batched transforms and then combines the analyses,

    div_lm  = i (m/R) a_lm + (1/R) (S^T b)_lm
    curl_lm = i (m/R) b_lm - (1/R) (S^T a)_lm

It did the second part level by level, with about 12 small CuPy kernels each.
The dynamics calls it every step, and so do the boundary layer and the Rayleigh
drag. The step is now `pt/spatial/curl_div.h`: one launch, one thread per
coefficient and level. The single-level function uses the same kernel. The
transforms, equations and truncation are unchanged.

Three versions were measured:

| Name | Commit | Coupling step |
| --- | --- | --- |
| `main` | `e6ec5aa` | Python loop over levels |
| `control` | `e6c8a0d` | the same CuPy operations, broadcast over levels |
| `native` (`cand` in the file names) | `9454800` | one native launch |

## Numerical evidence

- **Rounding bound.** Each real part of an output is within γ₄ = 4u/(1 − 4u)
  times the sum of the magnitudes of its three terms of the exact value for the
  same coefficients. The header derives the bound. The test checks it on the CPU
  library in exact rational arithmetic, so the reference has no error.
- **CPU and CUDA builds** are bitwise equal at the shapes of all three cases and at T85.
- **Against the CuPy operations.** CuPy divides a complex array by a real R as a
  complex division. Where R · fl(1/R) = 1 this is exactly a multiplication by
  fl(1/R), which is what the kernel does, and every value is equal; only signs
  of zeros differ. About 13% of whole-metre radii between 1,000 and 100,000 km do
  not satisfy the condition. There the two divisions differ by at most 1 ulp in
  the samples tried, and results of the two versions differ by rounding.
- **Whole steps.** 6 + 72 steps give the same state and coupling hashes on
  `main`, `control` and `native` for all three cases (`gate/traj-*.json`).
- **THAI beyond 78 steps.** The profiling preset `dev-thai-ben2-ck` has no
  sponge, and it stops by itself at step 466: its radiation refuses a layer at
  29.7 K, below the k-table's 100 K. `main` and `native`, each stepped alone,
  stop at the same step with the same message and the same ten state hashes on
  the way (`limit/`), so this behaviour is not new. It cut short the first
  alternated THAI timing (`ab/first-attempt-thai-ck-t21.log`), which was then
  repeated with fewer steps.
- **GPU test suite** (`pytest -m "not slow"`), `main` against `native`: the same 13 tests fail
  on both and no others (`suite/phase-suite-outcomes.json` lists them); 2,840
  pass.

The first run of the gate's tests failed 7 comparisons at their own precondition
(`gate/gate-tests.log`). The test planet's radius came from an oblateness formula
that uses `pow`, whose last bit differs between math libraries, and on the T4 it
did not satisfy the condition above. The test now sets an exact radius
(`cc8db75`, tests only) and passes: 127 passed, 3 skipped for missing run
archives (`tests/gate-tests.log`).

## Whole steps

`tools/colab/curl_div_ab.py` runs the three versions in one process on one
running model. Each round times one block of real steps per version, in an order
that rotates and reverses, so slow drift of the machine cancels within a round.
Medians in ms per step, with quartiles of the differences:

| Case | `main` | `control` | `native` | `main` − `native` | `control` − `native` |
| --- | --- | --- | --- | --- | --- |
| HS T42L20 | 14.43 | 8.21 | 7.89 | 6.77 (6.08 to 7.39) | 0.29 (0.22 to 0.61), positive in 11 of 12 rounds |
| Earth T21L25 | 24.58 | 17.56 | 17.00 | 7.54 (7.28 to 7.97) | 0.56 (0.14 to 1.09), positive in 10 of 12 |
| THAI T21L40 | 109.86 | 86.99 | 85.41 | 24.73 (22.81 to 29.41) | 1.26 (−1.22 to 4.57), positive in 11 of 16 |

Every round of every case has `native` faster than `main`. Between `native` and
`control`, the THAI difference is inside the scatter of its rounds.

Separate processes, one tree each, in the order main, control, cand, cand,
control, main (`tools/colab/pe_profile.py throughput`). Bare steps are the
median of six repeats; the production loop, which adds the runner's samples and
checkpoints, has two values:

| Case | Bare: `main` | `control` | `native` | Production: `main` | `control` | `native` |
| --- | --- | --- | --- | --- | --- | --- |
| HS T42L20 | 14.3 | 8.4 | 8.1 | 20.7, 18.6 | 9.7, 9.6 | 12.5, 9.4 |
| Earth T21L25 | 27.3 | 17.5 | 17.6 | 26.8, 27.1 | 19.8, 19.9 | 19.7, 23.7 |
| THAI T21L40 | 109.9 | 89.6 | 85.3 | 120.5, 112.9 | 89.5, 89.9 | 97.6, 92.1 |

These runs show the gain over `main` in every case but do not separate `native`
from `control`: in the production loop `native` was the slower in four of the six
pairs. That loop was therefore repeated for the two alone, six runs each,
alternated (`prod/`; medians, with the minimum in brackets):

| Case | `control` | `native` |
| --- | --- | --- |
| HS T42L20 | 9.27 (9.17) | 9.01 (8.88) |
| Earth T21L25 | 21.63 (19.93) | 21.05 (19.32) |
| THAI T21L40 | 94.86 (89.82) | 92.57 (88.37) |

`native` is not slower. Its advantage has the size the alternated measurement
gives and is smaller than the scatter of separate runs (for example 8.9 to 12.4
ms on Held–Suarez).

## The operator alone

| Case | `main` | `control` | `native` | Kernels per step: `main` | `control` | `native` |
| --- | --- | --- | --- | --- | --- | --- |
| HS T42L20 | 6.35 ms | 0.57 ms | 0.33 ms | 477 | 247 | 236 |
| Earth T21L25 | 7.91 ms | 0.58 ms | 0.28 ms | 864 | 574 | 563 |
| THAI T21L40 (two calls per step) | 12.44 ms | 0.59 ms | 0.46 ms | 2,034 | 1,094 | 1,072 |

The times are per call, transforms included. The kernel counts are Nsight
Systems', over 12 steps. `native` launches 11 kernels fewer per call than
`control`. The native kernel itself runs for 32, 20 and 11 µs. GPU time per step
hardly changes between the versions (8.1, 8.5 and 9.2 ms on Held–Suarez), so the
gain is host and launch time.

On the owner's MX110, which is bound by the kernels rather than by launches, the
same benchmark gives 2.7 ms (Held–Suarez, of 67 ms) and 2.6 ms (Earth, of 54 ms)
over `main`, and about 0.15 ms over the control. Those runs were a check of the
tool, with 6 rounds of 12 steps; their raw output is not kept here.

## Reproducing it

Tesla T4 on Colab, driver 580.82.07, CuPy 14.0.1, NumPy 2.4.6, Python 3.13.18,
2 vCPU. `vm_setup.py` clones the three commits and builds their CPU libraries;
`vm_phase.py` runs the phases and records every return code.

| Path | Content |
| --- | --- |
| `gate/`, `tests/` | trajectory hashes; the operator's tests, first run and rerun |
| `limit/` | THAI stepped to its stop, on `main` and `native` (`thai_limit.py`) |
| `ab/` | alternated timings, every block |
| `perf/`, `prod/` | throughput runs of each tree; the repeated production loop |
| `fine/` | synchronized attribution (`*-sync.json`) and Nsight Systems statistics over 12 steps (`stats-*.csv`) |
| `suite/` | outcomes of the two test suites |

The Nsight Systems reports are kept outside the repository with the owner's run
data (`runs/pe-curl-div-2026-12-29/`).

## Not done here

The callers still copy the result level by level: the boundary layer and the
drag truncate and store each level with several small kernels. That is the same
kind of launch overhead, outside this operator.
