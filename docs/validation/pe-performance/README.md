# Primitive-equation performance after R2: baseline, candidates, proposal (2026-12-03)

**Status: the active record for performance and portable C++ work.** It
replaces the priority lists in `docs/validation/atmosphere-baseline/README.md`
and the stage sequence in `docs/validation/CONSOLIDATION-AUDIT.md` §15-17 as
the guide to what comes next. Those documents keep their evidence and
rulings, each with a dated note pointing here.

## Update (5 December 2026): Stage H is implemented

The owner lifted the deferral below and accepted the D3 evidence as
sufficient: largest difference about 1.3e-16 of column scale, equal
accuracy against an extended-precision solution, equal conservation, and
one solve falling from 9.14 to 0.20 ms on the T4 (the u/v pair from 18.2
to 0.29 ms). Bitwise equality with the replaced elimination is not
required. The boundary layer's implicit solve now runs through
`pt/physics/column_diffusion.h` and the canonical `pt::thomas`
(`tropoi.physics.column_diffusion`), with u and v sharing one assembly and
one launch. Its own tests derive their tolerances from the system's
conditioning. End-to-end THAI timing on the T4 is still to be measured.
The 3 December text below is kept as the record of that date.

### Work held back only by arithmetic equivalence (5 December 2026)

Items in this record and the radiation and consolidation records whose
only recorded obstacle was that they would not reproduce the existing
arithmetic bit for bit. Under the acceptance policy in `docs/RELEASING.md`
each is judged on the evidence its own mathematics calls for.

| Item | Recorded obstacle | What acceptance should rest on | Expected benefit |
| --- | --- | --- | --- |
| Candidate 4: batch the boundary layer's 162 scalar syntheses and 42 analyses into stacked transforms; fuse its elementwise work | "a different GEMM: probably not bitwise, so a tolerance decision" | The transforms are linear: the stacked synthesis must equal the per-level one to the GEMM's rounding (a few eps times the coefficient norm per output, by the dot-product error bound). Then a short THAI run whose energy budget and column conservation hold as before | Most of the roughly 140 ms of non-solve boundary-layer time per THAI step. *First part, the wind synthesis, measured 7 December 2026*: bitwise unchanged on the separable evaluator, within the dot-product bound on the dense one; THAI production loop 185.0 → 130.4 ms per step on the T4 ([`t4-c4-bl-winds/`](t4-c4-bl-winds/README.md)) |
| Candidate 5: Legendre and FFT work at T85 (batched FFT plans; a native FFT) | "cuFFT no (a native FFT is a tolerance decision)" | Transform round trips and spectral error by wavenumber against the current path, within the FFT's O(eps log N) error. Batched cuFFT plans perform the same transforms | 24% of the step at T85 |
| R3: the closed-bottom normalization sum of the re-emitted stellar flux | "the canonical order would change closed-bottom correlated-k results by rounding" | A sum of positive terms: the canonical blocked pairwise sum is at least as accurate (error O(eps log n)). No preset combines a closed bottom with correlated-k | Removes the last Python reduction from the native radiation path, so the reference can be retired |
| R3: the Python reference (`_reference.py`, `twostream.py`, provider `_layer_k`, `optical_properties`, `planck`) | Kept "to reproduce the bitwise gates" | The analytic tests (`test_radiation_twostream`, `test_radiation_kdist`: BVP solutions, closed forms, line-by-line) move to host exports of the canonical native layer functions, so they verify production code. Then the reference is removed | One radiation implementation; tests that exercise what runs |
| The level sums of #100 (`pt/numerics/level_sums.h`) reproduce CuPy's internal reduction orders | Chosen so candidate 2 could be gated bitwise | Either order is a correctly rounded sum of the same terms; the canonical blocked pairwise sum has the smaller error bound. Consolidation, not speed | One summation order in `numerics` instead of two copies of CuPy's |
| The transforms' frozen-arithmetic rule (dense `PointSetSphericalHarmonics`) | A comment freezing the dense evaluator's arithmetic for historical checksums | Transform accuracy against analytic harmonics and quadrature identities | Lets the dense path be reduced to the roles that need arbitrary points |

Not held back by arithmetic, and so not on this list: the substrate's launch
target P3 (an engineering target), and audit finding 7 (architecture).
Precision studies (FP32 intermediates) are a separate track: they change
accuracy on purpose and need the studies the precision plan describes.

## Owner priorities (3 December 2026)

- **Stage H is deferred indefinitely.** It is not a prerequisite for any
  portable C++ work. Its specification, evidence (PR #84,
  `docs/validation/atmosphere-baseline/`) and unresolved acceptance criteria
  (P6, and the two decisions listed there) are preserved. It is neither
  completed nor waived, and it is not the next milestone.
- **The portable C++ migration serves the performance and portability of
  the solver as a whole.** It is not a predetermined sequence of named
  stages. The radiation migration (R1 #95, R2 #96) is the precedent to apply
  to other expensive parts, with priority on the dynamical core and shared
  numerical operations.
- **Way of working:** measured bottlenecks, concrete candidates and
  incremental improvements. No elaborate sequences of mandatory milestones.
- **Not part of this work:** Jupiter equilibration, the M-I reproduction,
  Stage H investigations and extended gray-radiation validation campaigns.
- **Scientific validation requirements remain in force.** Deferred
  validation work is recorded accurately (below) and is not an automatic
  blocker for independent development.

## Deferred work, recorded

| Item | State | Where |
| --- | --- | --- |
| Stage H (boundary-layer solve through `numerics`, P6 ≤ 1.0 ms) | implemented 5 December 2026 on the D3 evidence (see the update above); end-to-end T4 timing pending | `atmosphere-baseline/README.md`, audit §16 |
| P3 launches (substrate runner 40 > 20) | outstanding, as ruled on 27 November | audit §16 |
| R3 (removing the Python radiative transfer `_reference`) | not started, unscheduled | `radiation-native/README.md` |
| Audit finding 7 (run helpers in `held_suarez/experiment.py`) | open | audit §16 |
| Jupiter equilibration, the M-I reproduction, extended gray-radiation validation | excluded from this work by the owner; their status was not re-examined here | their own records |

## Method

`tools/colab/pe_profile.py`, on a Colab **Tesla T4** (driver 580.82.07,
CUDA 13.0, CuPy 14.0.1, NumPy 2.4.6, Python 3.13.16, 2 vCPU). The tool is
on this branch, and `main` (`a143ebd`, R2 merged) is its parent; the
package is unchanged. One process per mode:

- **throughput:** uninstrumented; 3 repeats of 36-40 bare steps after 6
  warm ones, then the same steps synchronized one by one, then the
  production loop (`run.run`) over whole days on a fresh run whose first
  day is the warm-up;
- **sync:** component attribution, each labelled call bracketed by device
  synchronizations, with CuPy pool allocations per label. It serializes
  the stream, so its step is longer than the throughput step; use it for
  attribution only;
- **nvtx under Nsight Systems**, captured only around the measured steps
  (`--capture-range=cudaProfilerApi`): kernels, API calls, copies, and GPU
  time per innermost range;
- **Nsight Compute**: DRAM bytes and duration of every kernel of one HS
  T42 step;
- **cprofile** (host time per function) and **reductions** (every CuPy
  reduction call site per step).

| Case | Configuration | Grid | Notes |
| --- | --- | --- | --- |
| `hs-t42l20` | Held–Suarez run 002 (`production_config`, centred damping, dt 720 s) | T42, 64 × 128, L20 | dynamical core and Newtonian forcing only |
| `hs-t21l20`, `hs-t85l20` | the same, at T21 (32 × 64) and T85 (128 × 256) | L20 | resolution sweep of the dynamical core |
| `earth-t21`, `earth-t42` | `earth-gray-dry`, heated | T21 and T42, L25 | gray radiation every step, convection, frictional heating |
| `thai-ck-t21` | `dev-thai-ben2-ck` | T21, L40 | correlated-k every third step, boundary layer |

Evidence: `t4-dc77c5c-throughput/` (throughput), `t4-9db7c72/` (sync,
cprofile, reductions, Nsight Systems statistics, Nsight Compute),
`t4-d268f2e-fine/` (labels inside the tendency, kernels per range). The
three commits differ only in `tools/colab/pe_profile.py`. The Nsight
reports themselves (3-16 MB each) are not committed; they are kept outside
git with the raw output archives.

## Baseline

**Throughput** (median of 3 bare repeats; ms per step):

| Case | Bare step | Production loop | Memory pool |
| --- | --- | --- | --- |
| HS T21L20 | 38.6 | 39.5 | 32 MB |
| HS T42L20 | 38.4 | 39.3 | 125 MB |
| HS T85L20 | 44.5 | 46.5 | 669 MB |
| Earth T21L25 | 83.0 (repeats 70.5-83.9) | 72.3 | 63 MB |
| Earth T42L25 | 73.1 (72.5-97.2) | 79.6 | 313 MB |
| THAI ck T21L40 | 285.9 | 289.3 | 143 MB |

- The HS T42 production run 001 took 253 ms per step in September 2026, so
  the dynamical core is now 6.5 times faster. The causes of that change
  are not attributed here.
- The runner's own work (daily samples, checkpoints) adds 2-5% to bare
  stepping in Held–Suarez. For Earth, the difference between the production
  loop and bare stepping is within the run-to-run noise.
- THAI radiation steps take 378 ms and the others 238 ms (synchronized per
  step; radiation every third step, so about 47 ms per step on average).
- Colab's repeats vary by up to 30% in single runs (Earth). Each case is
  one VM session.

**The dynamical core is bound by launches and host overhead, not by
arithmetic or memory bandwidth.**
- HS takes the same time at T21 and T42, and 16 times the columns (T85)
  add only about 15%.
- An HS step launches 1,478 kernels at every resolution. On the T4 the GPU
  is busy for 16.7 ms of the 38 ms T42 step (44%); at T85, 37.7 of about
  45 ms (85%). Earth T21 launches 2,614 kernels (GPU busy 18 ms of
  70-83 ms) and THAI 8,625 (67 ms of 286 ms).
- 983 of the 1,478 kernels of an HS T42 step run for under 5 µs (Nsight
  Compute). DRAM traffic is 677 MB per step, 36 GB/s on average against
  the T4's roughly 320 GB/s.
- Synchronizations are rare: none per HS step, 7-9 per Earth or THAI step.
- Copies: about 208 device-to-device copies per HS step (`concatenate`,
  `stack`) and 14 small host-to-device copies.
- Allocations: no `cudaMalloc` in a steady step. The pool serves about
  1,340 allocations per HS step (1,234 in the tendency), 2,331 per Earth
  step and 7,696 per THAI step.
- Python orchestration outside the CuPy calls is small: the tendency's and
  the step's own code take 2.5 and 1.5 ms per synchronized step. The host
  cost is the per-call overhead of the CuPy operations themselves, about
  25 µs per launch.
- **CUB segmented reductions are gone.** #84 found them to be the largest
  kernel by GPU time (34% of Earth, 20% of THAI); they came from the
  Python radiative transfer. After R2 they are at most 0.3% of GPU time.

**Where the step goes** (T4, synchronized, ms per step; the shares are of
the synchronized step):

| Component | HS T42 (50.8) | HS T85 (84.0) | Earth T21 (98.7) | THAI T21 (335) | Kernels per step (HS T42; Earth T21) |
| --- | --- | --- | --- | --- | --- |
| Spectral derivatives (`_stack_derivs`: per-level `d_lambda_coeffs` and `sin_theta_d_theta_coeffs`) | **14.1 (28%)** | 18.9 | **40.1 (41%)** | **58.0 (17%)** | 408; 1,012 |
| Sigma-coordinate column operators (`vertical_advection` ×3, `omega_over_p`, `interface_sigma_dot`, `column_mass_tendency`, `hydrostatic_geopotential`) | **17.1 (34%)** | 23.0 | **24.6 (25%)** | **36.5 (11%)** | 615; 770 |
| Weak-form vector curl and divergence | 7.2 | 9.5 | 10.2 | 29.8 (twice) | 252; 310 |
| Synthesis and analysis transforms (cuFFT + Legendre kernels; the boundary layer's scalar transforms are listed below) | 4.4 | 20.0 | 3.9 | ≈3.6 | 20 |
| Implicit solve | 2.1 | 2.6 | 2.4 | 2.3 | 47 |
| Radiative transfer (native) | — | — | 2.9 | 46.0 (14%; one call of about 140 ms every third step) | 37 |
| Boundary layer: 162 scalar syntheses, 42 scalar analyses | — | — | — | 41.7 + 6.2 | |
| Boundary layer: implicit column solves (Stage H's subject) | — | — | — | 39.5 | |
| Boundary layer: its own elementwise work, `_inv_laplacian` (86 calls) | — | — | — | 43.0, 7.2 | |

- The derivatives are called in the dynamics tendency (4 times per step)
  and in the frictional heating (2 times), so they are a shared operation.
  Each call loops over levels in Python.
- The sigma operators loop over levels in Python and launch about 30 small
  kernels per level. Their two vertical scans (`cumsum(axis=0)`, 20 levels)
  take 2.8 ms of GPU time per HS T42 step at 1.7 GB/s, the slowest kernel
  per byte in the trace.
- The transforms grow with resolution: at T85 the Legendre synthesis is
  the largest kernel (8.8 ms GPU per step). At T21-T42 they are small.

## Candidates, ranked

Measured impact is on HS T42 and Earth T21. The gains are estimates, at
about 25 µs of host time per removed launch, and are to be measured.

| # | Candidate | Measured share | Est. gain | Complexity | Architecture | Reproduce current arithmetic? | Verification cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | **Batch the spectral derivatives over levels** (Python broadcasting; no C++ needed) | 28% HS, 41% Earth | ~10 ms HS, ~25 ms Earth | very low: two functions | none (`spatial.operators`) | **yes, bitwise**: the same elementwise operations per element | low: bitwise tests; one trajectory |
| 2 | **Sigma-coordinate column operators in portable C++** (one thread per column, loop over levels) | 34% HS, 25% Earth, 11% THAI | ~15 ms HS, ~20 ms Earth | moderate | new `spatial` native code; ordered sums in `numerics` | **yes, bitwise**: CuPy's level-axis orders measured exactly (below) | moderate: radiation-style gate and T4 run |
| 3 | Weak-form vector curl/divergence: fuse its elementwise pre- and post-processing around the GEMM | 14% HS, 10% Earth, 9% THAI | ~5 ms | moderate | `spatial.operators` | partly: the elementwise parts yes; the GEMM stays cuBLAS | moderate |
| 4 | Boundary layer: batch the 162 scalar syntheses, fuse its elementwise work | THAI only, about 30% | large on THAI | moderate | `temporal.tendencies.boundary_layer` | batched synthesis is a different GEMM: probably not bitwise, so a tolerance decision | moderate to high |
| 5 | Spectral transforms: tune the Legendre kernels; batch FFT plans | small at T21-T42, 24% at T85 | resolution-dependent | moderate to high | `spatial.transforms` | Legendre kernels yes; cuFFT no (a native FFT is a tolerance decision) | high |
| 6 | Grid-point elementwise stage of the tendency (`u`, `v`, advection products) | 2.5 ms own plus about 80 launches | ~2-3 ms | low, folded into 2 later | `temporal` | yes | low |

Not candidates now: the radiative transfer (migrated; 2.9 ms per Earth
step, and 14% of the THAI step, where R2 measured the call kernel-bound), the implicit solve (2 ms), the substrate (migrated), the runner's
orchestration (1-6%), and Stage H (deferred).

**Order-of-operations findings that decide verification cost.** The
column operators' sums along the level axis are CuPy reductions with fixed,
reproducible orders. They were measured bitwise on CuPy 13.4.1 (MX110) and
14.0.1 (T4), three random draws each, at every production shape: 20 levels ×
2,278, 8,450 and 33,670 columns (HS T21, T42, T85), 25 × 2,278 and 8,450
(Earth), 40 × 2,278 (THAI). The tool is `tools/colab/level_sum_orders.py`;
the output is in `level-sum-orders.txt`.
- `x.sum(axis=0)`: 16 lanes, lane `t` summing levels `t, t+16, ...` from
  zero, then a halving tree over the 16 lanes;
- `x.cumsum(axis=0)`: a Brent–Kung inclusive scan over the levels padded
  to the next power of two.

The scan order also holds at every small shape tried (1-40 levels, 1-33
columns). The sum order does not at 40 levels with 31 or fewer columns, where
CuPy uses another lane count; no production grid has so few columns. The
canonical order is therefore defined in `numerics` on its own terms, as the
radiation's summation was. It equals CuPy at the production shapes, and the
guard test checks those shapes only. So candidate 2 can be gated bitwise, as
the radiation was, with no new tolerance.

## Proposal for approval

**Candidate 2: the sigma-coordinate column operators of the dynamical
tendency, as portable C++.** It is the largest item that needs native code,
it is in the dynamical core, its ordered level sums are shared numerical
operations, and it can be gated bitwise.

**Separately and first, candidate 1** as a small Python change. It is the
single largest item and needs no C++. It is bitwise by construction and
independent of candidate 2: either can land without the other.

### Scope of candidate 2 (one pull request)

- **`numerics`:** `pt/numerics/level_sums.h`, holding the two measured CuPy
  level-axis orders as named canonical functions (16-lane strided sum with
  halving; Brent–Kung inclusive scan). Tested against CuPy on the GPU and
  against a Python statement of each order on the CPU.
- **`spatial` (new native directory):** `pt/spatial/sigma_column.h`, the
  per-column operators exactly as `spatial/sigma_coordinate.py` defines
  them: thickness weighting, column mass tendency, interface sigma
  velocity (top row exact zero, bottom row `total - total`), omega/p,
  centered vertical advection of three fields, and the Simmons–Burridge
  geopotential recursion on spectral columns. A CUDA driver through NVRTC
  makes one launch for the grid-point operators and one for the
  geopotential.
- **`spatial/native/library.py`:** the same header built as an optional
  CPU library, following R1, for CI and portability.
- **Integration:** `_tendency_batched` calls one native function on CuPy
  arrays. The public Python functions in `sigma_coordinate.py` stay
  unchanged. They are the API for diagnostics, energy and SBP identities
  and CPU use, and the reference for the gate.
- **Constraints:**
  - A GPU run needs no CPU library.
  - No FMA contraction (`__dmul_rn`, as in the substrate and radiation).
  - No change to governing equations, operators or truncation.

### Equivalence requirements

- **GPU:** bitwise against the current CuPy path in every output
  (`dlnps_dt`, `sigma_dot`, `omega/p`, the three vertical advections,
  `phi_full`, `phi_below`):
  - on states captured from the HS T42L20, Earth T21L25 and THAI T21L40
    runs;
  - on random columns at 20, 25 and 40 levels, at T21, T42 and T85.
- **Trajectories:** bitwise whole-step end states against `main`:
  - HS T42L20 and Earth T21L25 over 72 steps;
  - THAI T21L40 over 6 + 72 steps.
- **Structural identities stay exact:** impermeability (top row zero,
  bottom row bitwise zero), constant-field advection zero, and the
  existing SBP and energy-exchange tests.
- **Ordered sums:**
  - unit tests of the two orders against CuPy;
  - a guard test, at the production shapes, that fails if CuPy's order
    changes, instead of silently diverging.
- **CPU library:** bitwise against the CUDA build (only `+ - * /`, so
  expected); against the NumPy Python functions, characterized, not gated.
  NumPy's level sums use another order.
- **Suites:**
  - the full CPU suite;
  - on the T4, `pytest -m "not slow"` with the same set of failing node IDs
    as `main`.
- **Performance:**
  - before and after measured with `tools/colab/pe_profile.py` on the T4;
  - reported, with no threshold proposed (none has been set).

**Estimate, to be measured.** The HS T42 step goes from about 38 ms to
about 23 ms with candidate 2 alone, and to about 13-15 ms with candidate 1
as well. Below that, GPU time (about 12 ms) dominates. For Earth T21, about
72 ms goes to about 30 ms.

**Decisions requested** (answered below, 3 December 2026):
1. Approve candidate 2 with the scope and equivalence requirements above.
2. Approve candidate 1 as an independent small change (bitwise).
3. Make the two measured level-axis orders the canonical `numerics`
   definitions, as decision C did for the radiation's blocked pairwise sum.
4. Include the optional CPU library in candidate 2, or defer it.
5. If it is included, gate it bitwise against the CUDA build and only
   characterize it against the NumPy Python functions.

## Owner decisions (3 December 2026)

**Approved:**
1. **Candidate 2** (portable C++ sigma-coordinate column operators), with
   the scope and the bitwise GPU equivalence requirements above.
2. **Candidate 1** (batched Python spectral derivatives), independently
   implementable and bitwise equivalent.
3. **Canonical level-axis arithmetic in `numerics`:** the 16-lane strided
   reduction with halving tree and the Brent–Kung inclusive scan, as two
   separate operations. Their distinct evaluation orders are preserved,
   and so is the documented small-column exception (CuPy's sum differs at
   40 levels with 31 or fewer columns; the canonical order is defined on its
   own terms and the guard test covers the production shapes).
4. **The optional CPU library is included** in candidate 2.
5. **CPU/CUDA agreement is required bitwise;** differences from NumPy are
   characterized, not gated.

**Binding implementation requirements:**
- Preserve the exact operation order and the structural boundary
  conditions of the existing Python operators.
- Preserve the special top-level omega/p treatment and the hydrostatic
  surface boundary.
- Support complex spectral coefficients in the hydrostatic kernel.
- Pass the existing `SigmaGrid` coefficients into native code; do not
  recompute them independently.
- Reuse the existing portable arithmetic infrastructure (`pt/portable.h`)
  and the no-FMA contract.
- Keep the Python implementations unchanged, as public APIs and as
  numerical references.
- No change to governing equations, truncation policy or other scientific
  behaviour.

**Order and independence:** candidates 1 and 2 stay independently
mergeable, each on its own branch and pull request. Preferred order:
candidate 1 first, then candidate 2; neither depends on the other.

**Measurement:** the gains above remain hypotheses. Each pull request
measures the actual end-to-end change on the T4 and investigates any
unexpected GPU register or memory behaviour.

**This pull request (#97) stays documentation and tools only.** No solver
implementation is added here. Its own merge was not decided.

Stage H remains deferred indefinitely and is not a prerequisite for this
work.

**Implementation status:**

| Item | State |
| --- | --- |
| Candidate 1: batch `_stack_derivs` over levels; bitwise tests; trajectories; T4 before/after | **merged** (#98, merge commit `89f9242`). Measured on the T4: trajectories bitwise against the previous `main`; bare step HS T42 39.4/38.4 → 26.9 ms, Earth T21 68.2/68.5 → 40.3 ms, THAI 286.3/289.6 → 245.4/237.7 ms; production loop noisier (`../pe-candidate1/README.md`) |
| Candidate 2: `pt/numerics/level_sums.h`, `pt/spatial/sigma_column.h`, NVRTC driver, CPU library, integration, every equivalence requirement above, T4 before/after | implemented on draft PR #100 (`feature/native-sigma-column`), on `main` with candidate 1; **awaiting owner review of the T4 evidence, not merged**. T4 gates passed: shadow bitwise on HS T42, Earth T21, THAI T21; trajectories bitwise against `main`; suites with identical failing IDs. Bare step against `main` with candidate 1: HS 27.7 → 13.7 ms, Earth 48.5 → 24.6 ms, THAI 249.7 → 219.0 ms (`../pe-candidate2/README.md`) |

## Files

| Directory | Content |
| --- | --- |
| `t4-dc77c5c-throughput/` | `<case>-throughput.json`: bare repeats, per-step times, production loop, memory pool |
| `t4-9db7c72/` | `<case>-sync.{txt,json}` (components, allocations), `<case>-cprofile-*.txt`, `<case>-reductions.json`, `stats-<case>_*.csv` (Nsight Systems: API calls, kernels, copies, NVTX projection), `ncu-hs-t42l20.csv` (Nsight Compute, one step), environment files |
| `level-sum-orders.txt` | CuPy's level-axis sum and scan orders at production and edge shapes, CuPy 13.4.1 (MX110) and 14.0.1 (T4) |
| `t4-d268f2e-fine/` | `<case>-sync.{txt,json}` with labels inside the tendency; `kernels-by-range.json` (kernels and GPU time per innermost range, HS T42 and Earth T21) |
