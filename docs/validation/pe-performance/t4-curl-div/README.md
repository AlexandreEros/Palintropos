# Candidate 3: the spectral curl and divergence in one native launch (T4, 29 December 2026)

This is the record for Candidate 3 in [`../README.md`](../README.md).

**Outcome.** One model step takes about 6.8 ms less on Held–Suarez T42L20,
7.5 ms less on Earth T21L25 and 24.7 ms less on THAI T21L40. Trajectories are
bitwise those of `main`. **Nearly all of the gain comes from removing the Python
loop over levels, not from C++.** Against the same operations batched in Python,
the native kernel saves a further 0.3 ms per step on Held–Suarez and 0.6 ms on
Earth, and is not distinguishable on THAI. Its case is one CPU-tested statement
of the operator with a derived error bound.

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

From the `tests` phase on, `cand` was at `cc8db75`, which changes one test;
`src` and `tools` are those of `9454800` (empty diff in
`tests/tests-checkout.log`).

## Numerical evidence

- **Rounding bound.** Each real part of an output is within γ₄ = 4u/(1 − 4u)
  times the sum of the magnitudes of its three terms of the exact value for the
  same coefficients. The header derives the bound. The test checks it on the CPU
  library in exact rational arithmetic, so the reference has no error.
- **CPU and CUDA builds** are bitwise equal at the shapes of all three cases and at T85.
- **Against the CuPy operations.** CuPy divides a complex array by a real R as a
  complex division. At all 13 radii tried with R · fl(1/R) = 1 the quotients
  equalled the multiplication by fl(1/R) that the kernel does, and there every
  value of the operator is equal; only signs of zeros differ. This is an
  observation on CuPy 13.4.1 and 14.0.1, which the tests repeat, not a property
  CuPy promises. About 13% of whole-metre radii between 1,000 and 100,000 km do
  not satisfy the condition. At one of them (5,000,015 m, T21L25, MX110) 21% of the
  outputs differ, by at most 2.5 u times the sum of the magnitudes of their
  terms; the kernel's own bound is 4 u.
- **Whole steps.** 6 + 72 steps give the same state and coupling hashes on
  `main`, `control` and `native` for all three cases (`gate/traj-*.json`).
- **THAI beyond 78 steps.** The profiling preset `dev-thai-ben2-ck`, which has no
  sponge, stops at step 466: its radiation refuses a layer at 29.7 K, below the
  k-table's 100 K. The cause was not investigated here. `main` and `native`, each stepped alone,
  stop at the same step with the same message and the same ten state hashes on
  the way (`limit/`), so this behaviour is not new. It cut short the first
  alternated THAI timing (`ab/first-attempt-thai-ck-t21.log`), which was then
  repeated with fewer steps.
- **GPU test suite** (`pytest -m "not slow"`), `main` against `native`: the same 13 tests fail
  on both and no others (`suite/phase-suite-outcomes.json` lists them); 2,840
  pass.
- **Slow convergence tests** with `native`, on an MX110 rather than the T4: the
  second-order tests of the centred damping, the Held–Suarez scheme (two) and the
  semi-implicit step at T21L10 all pass (`slow-mx110/`).

The first run of the gate's tests failed 7 comparisons at their own precondition
(`gate/gate-tests.log`): on the T4 the test planet's radius did not satisfy the
condition above, and locally it did. That radius comes from an oblateness formula
that uses `pow`. A difference in the last bit between math libraries would explain
it (the value one bit lower fails the condition), but the T4's value was not
recorded. The test now sets an exact radius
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
