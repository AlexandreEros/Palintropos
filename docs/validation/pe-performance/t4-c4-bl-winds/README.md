# Candidate 4, first part: the boundary layer's winds synthesized in one batch (T4, 7 December 2026)

This is the record for the first part of Candidate 4 in
[`../README.md`](../README.md). It covers only the boundary layer's wind
synthesis. The scalar analyses (27 per step at L25, 42 at L40), the two surface syntheses, the
`vector_curl_div` analysis, the depth diagnosis, the elementwise work and
the host synchronisation are unchanged.

## The change

`BoundaryLayerDiffusion.__call__` needed the winds u and v of every level.
It used to get them with a per-level loop: for each of K levels,
`_wind_from` ran four scalar syntheses (ψ_λ, ψ_θ, χ_λ, χ_θ). That made 4K
synthesis calls per step: 100 at L25 and 160 at L40.

`_winds` now does the same work in one batch:

- it takes the inverse Laplacian of all K vorticity levels and all K
  divergence levels together (`_inv_laplacian`, elementwise);
- it takes their λ and θ derivatives with `_stack_derivs`, the operator
  `_tendency_batched` already uses;
- it synthesizes the 4K fields in one `_synthesize` call;
- it combines them with the same elementwise formula as `_wind_from`.

`_winds_reference` keeps the per-level evaluation as the numerical
reference. Nothing else in the term changes, and neither do the governing
equations.

## Numerical evidence

The inverse Laplacian and the derivatives act elementwise on the
coefficients, so both paths synthesize bitwise the same coefficients. Only
the order of evaluation inside the synthesis can differ:

- **Separable evaluator** (the production default): the Legendre kernel
  sums each output in its own fixed order whatever K is, and the
  per-level call is the batched call with K = 1. cuFFT may plan a batched
  inverse FFT differently from a single one.
- **Dense evaluator**: per level there are two matrix-vector products; in
  the batch there is one GEMM, whose summation order cuBLAS chooses.

Neither path guarantees bitwise identity, so the comparison is a forward
error bound and not identity. The bound is Higham's dot-product bound
(*Accuracy and Stability of Numerical Algorithms*, 2nd ed., eq. 3.5),
which holds for any summation order and with fused multiply-adds. Write
u = 2⁻⁵³, γ_n = nu/(1−nu), nb = (l_max+1)(l_max+2)/2, and
A_i = Σ_j w_j |Y_ij||a_j|, with w = 2 for m > 0 and 1 for m = 0. Then:

- each evaluation of a synthesized value is within 3γ_{2nb+2}·A_i of the
  exact value, so the two evaluations differ by at most
  E_i = 6γ_{2nb+2}·A_i;
- the elementwise wind combination adds 2γ_3(1+3γ_{2nb+2})(A_a/R + A_b)/cos φ;
- A_i is itself computed in floating point, which the bound absorbs with a
  factor (1+γ_{nb+1}).

The separable path's chain of roundings is much shorter than 2nb+2 (l_max+1
Legendre terms plus O(log nlon) FFT stages), so the same bound covers it.
The derivation is written out in `tests/test_boundary_layer_winds.py`, which
asserts it pointwise for both evaluators. There is no tolerance beyond the
bound.

Measured on a T4 at commit `bd368c0`, with three states per case:
vorticity and divergence drawn on a red spectrum with seeds 0 and 1, and
the state after one sol or day of the case's own run.

| Case | Evaluator | Levels × points | u, v bitwise equal | Largest Δ/bound (u, v) | Whole boundary-layer tendency |
| --- | --- | --- | --- | --- | --- |
| Mars T21L25 | separable | 25 × 2278 | yes, all three states | 0, 0 | bitwise equal |
| Mars T42L25 | separable | 25 × 8450 | yes, all three states | 0, 0 | bitwise equal |
| THAI T21L40 | separable | 40 × 2278 | yes, all three states | 0, 0 | bitwise equal |
| Mars T21L25 | dense | 25 × 2278 | no | seed 0: 0.0020, 0.0025; seed 1: 0.0026, 0.0025; spun up: 0.0057, 0.0058 | largest relative difference 6.8e-15, 5.9e-15, 5.4e-15 |

So on the production evaluator the batched winds, and the term's whole
tendency, reproduce the reference exactly in every state measured. A run
with this change is the same run as on `main`, and an energy-budget or
conservation re-check would compare identical numbers. On the dense
fallback the difference is round-off, at most 0.6 % of the bound.

### GPU tests

These ran on the T4 (CuPy 14.0.1, CUDA 13.0) at `bd368c0`, with
`-rs` and no skips:

- `tests/test_boundary_layer_winds.py`
- `test_boundary_layer.py`
- `test_monin_obukhov.py`
- `test_column_diffusion_native.py`
- `test_batched_transforms.py`
- `test_separable_transform.py`

Result: **100 passed, 4 failed** (`raw/tests/branch-gpu-tests.log`).

All four failures are in `test_monin_obukhov.py`. They are `float()` of
one-element arrays, which Colab's NumPy 2.4.6 rejects; the repository pins
2.2.6. The same four fail on `main` at `ab5726c` on the same runtime
(`raw/tests/main-monin-obukhov.log`). They are environmental and
independent of this change.

## Production performance

### Method

- One Tesla T4 runtime (CuPy 14.0.1). `main` at `ab5726c` and this branch
  at `bd368c0` were installed side by side and measured with the existing
  `tools/colab/pe_profile.py`.
- `raw/scripts/pe_case.py` is the same scratch shim as the Stage H
  campaign. It adds the `mars-bl-t21` and `mars-bl-t42` cases without
  changing the profiler.
- The throughput mode was run twice per side, in the order main, branch,
  branch, main (`raw/scripts/campaign.sh`). Each run was warmed up and
  measured over 36 steps, followed by the one-day production loop.
- The sync mode (component attribution) was run once per side.
- Each case had the same configuration hash on both sides.
- Nothing else ran on the GPU during the campaign.

### Results (ms per step)

| Case | Production loop, mean of 2 | Bare step, best repeat | Synchronised step |
| --- | --- | --- | --- |
| Mars T21L25 + BL | 100.6 → 59.9 (**1.68×**) | 88.60 → 51.76 (1.71×) | 116.2 → 80.9 |
| Mars T42L25 + BL | 102.4 → 61.6 (**1.66×**) | 94.03 → 52.25 (1.80×) | 128.4 → 74.4 |
| THAI T21L40 | 185.0 → 130.4 (**1.42×**) | 173.03 → 112.29 (1.54×) | 195.1 → 127.7 |
| Earth T21 (control, no BL) | 36.8 → 32.8 | 23.13 → 23.78 (0.97×) | 43.1 → 33.7 |

Earth has no boundary layer, so this change cannot affect it. Its spread
is noise:

- its bare step is unchanged within 3 %;
- its production-loop runs were main 47.3 and 26.35 ms and branch 37.81
  and 27.75 ms, one outlier per side, the same kind of variability the
  Stage H record describes.

The boundary-layer rows are well outside that spread.

### Where the time went (sync mode)

| Case | BL exclusive time | BL scalar syntheses | BL batched syntheses |
| --- | --- | --- | --- |
| Mars T21 | 32.75 → 14.54 ms | 102 calls, 26.86 ms → 2 calls, 0.63 ms | 1 call, 0.30 ms → 2 calls, 0.82 ms |
| Mars T42 | 34.31 → 12.30 ms | 102 calls, 28.71 ms → 2 calls, 0.58 ms | 1 call, 0.43 ms → 2 calls, 1.47 ms |
| THAI | 46.31 → 16.27 ms | 162 calls, 38.71 ms → 2 calls, 0.49 ms | 1 call, 0.24 ms → 2 calls, 0.58 ms |

The two scalar syntheses that remain are the surface fields. They are
outside this change.

THAI's inclusive boundary-layer time is now 48.67 ms (about 117 ms on
`main`).

The remaining THAI step (127.7 ms) is led by:

| Component | ms per step |
| --- | --- |
| Radiation fluxes (0.33 calls per step) | 46.9 |
| Boundary layer's `vector_curl_div` | 14.2 |
| Dynamics' `vector_curl_div` | 14.9 |
| Boundary-layer depth | 9.9 |
| The boundary layer's 42 scalar analyses | 5.8 |
| The implicit solves | 0.59 |

The full tables are in `raw/profile/*/thai-ck-t21-sync.txt` and the
corresponding Mars files.

## Raw outputs

`raw/` holds every file the campaign wrote, copied off the runtime before
it was released (archive sha256
`41d1a6f36466591c30e910320867a7c58779ecb6cf9d704c8647c91a03e6066e`):

| Folder | Contents |
| --- | --- |
| `raw/profile/{main,main-r2,branch,branch-r2}/` | Profiler JSON and text, each with its commit, device and configuration hash |
| `raw/profile/log-*.txt`, `campaign.log` | Run logs |
| `raw/numerical/` | The wind evidence above |
| `raw/tests/` | Test logs |
| `raw/scripts/` | The scratch scripts that produced all of it |
