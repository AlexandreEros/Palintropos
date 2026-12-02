# Native radiative transfer: study and evidence (December 2026)

This is step 1 of the agreed atmospheric order, the radiative-transfer column
solver. It follows the portable C++ substrate migration as its precedent.
**It is a study: nothing under `src/` changes.** The prototype is in
`tools/radiation_native/`. The migration proposal and the decisions it needs
are in [PROPOSAL.md](PROPOSAL.md).

Throughout, *measured* means a number recorded in the files listed at the
end. Anything else is labelled as an estimate or a hypothesis.

## Starting point

The atmospheric baseline (`docs/validation/atmosphere-baseline/`, PR #84):

| | Value |
| --- | --- |
| Radiative transfer's share of the THAI Ben 2 correlated-k step (T21L40, T4) | 57% |
| Cost of one call | about 950 ms |
| Kernel launches in one call | 41,497 |

**Correction to that README.** "17 LW + 42 SW k-terms" counts *bands*. The
tables hold **200 LW and 392 SW** active k-terms, that is (band, g) points:
17 × 36 and 42 × 84 with zero-weight padding dropped. That is why one call
launches so much.

The radiation code is unchanged since the baseline. Between `b595e01` and
this study's base `b7668e0`, the only atmospheric change is a refactor of a
sigma integral for the Explorer (#93).

## Method

1. **Representative inputs.** `capture_inputs.py` records the exact
   arguments of `Radiation.fluxes`. They come from archived THAI Ben 2
   states, synthesized by this code. The archived configurations use an
   insolation kind the current code refuses (`tidally_locked`, renamed
   `orbital`), so each is rebuilt from the current preset with the archive's
   grid, dt and interval passed through `--set`.

   | Capture | Source | Note |
   | --- | --- | --- |
   | `thai-ben2-uniform-d760` | 760-day uniform-σ L40 run (b3fae1f), day 760, `checkpoint-s000109440` (`f0939802…`) | |
   | `thai-ben2-stretched-d30` | 30-day stretched-σ run (f44c039), day 30 | the baseline's grid, model top 2 Pa |
   | `earth-gray-t21l25-s72` | `earth-gray-dry` with frictional heating, 72 steps from its initial state, captured on the T4 | the baseline's Earth case |

2. **Literal transcription.** Each formula of `twostream.py`, `kdist.py` and
   `scheme.py` is written in Python's operation order:
   - left-to-right products;
   - host-folded constants such as `0.5 * d` and `0.5 * 3 ** 0.5`;
   - `0.0 * tau` for absent single-scattering albedo;
   - `__dmul_rn` products and CuPy's default flags (`pt/portable.h`).

   CuPy's own semantics were measured on the device first:
   - `x ** n` is libdevice `pow(x, double(n))`. Even `x ** 2` and `x ** 1`
     differ from `x * x` and `x` in some values.
   - `clip` and `maximum` propagate NaN.
   - `searchsorted` is left-sided.
   - `astype(int64)` truncates.

3. **Gate** (`gate.py`). The reference is `Radiation.fluxes` itself, on the
   same device and in the same process. Every chunk's two-stream result is
   recorded and compared with the native per-point fluxes, and every output
   is compared, heating included.

4. **Branch coverage** (`coverage.py`): 20 synthetic cases for the branches
   the THAI states never reach.
   - Scattering: in the thermal stream, and in the stellar stream under every
     closure with and without delta scaling.
   - Incidence: diffuse incidence, night and grazing columns, and per-column
     albedo.
   - Thin layers: τ(g₁ + g₂) < 1e-4, which was hit 6,682 times.
   - The removable singularity k μ₀ = 1, hit 300 times.
   - The closed bottom and a surface of emissivity 0.85.
   - Correlated-k states outside the tables: under `clamp` the counts must
     match; under `error` both implementations must refuse.

5. **Independent verification.** `native_pytest_plugin.py` routes every
   `Radiation.fluxes` call of the repository's radiation tests through the
   native code. Those tests compare against references computed
   independently of the implementation: line-by-line spectra, numerical
   solutions of the two-stream equations, closed forms, and refinement
   studies. CPU/GPU parity is *not* independent verification (U9).

6. **Performance** (`bench.py`, `colab_t4.sh`), each measured separately:
   - one complete `Radiation.fluxes` call;
   - each native kernel, timed by CUDA events;
   - the complete primitive-equation step with the native call substituted,
     with its end state compared bit for bit;
   - kernel launches, synchronizations and copies per call (Nsight Systems,
     6 calls minus 2 calls);
   - peak memory-pool use per implementation, in a fresh process;
   - cold and warm compilation, timed after the imports.

## Correctness

**Bitwise, defined as byte-identical doubles.** The T4 runs and the first
MX110 runs compared with `==`, which treats +0.0 and -0.0 as equal and
ignores NaN payloads. Since `0aba630` the gate compares int64 views, and the
MX110 records in `mx110-0aba630/` use that comparison: 14 capture gates, 22
coverage cases in both modes, all byte-identical. The T4 records predate it. The step end states
are compared by SHA-256 of their bytes in every run. On the T4 (CuPy 14.0.1, NVRTC 13.0) and the MX110 (CuPy 13.4.1,
NVRTC 11.8), the native implementation is bitwise identical to
`Radiation.fluxes`:
- every per-point flux and every output, heating included;
- both THAI states under all three thermal sources (`linear`,
  `layer-linear`, `isothermal`), and Earth gray;
- both the per-point and the fused mode;
- all 20 coverage cases (22 since `d5ef5da`, MX110);
- before and after the hoisting pass.

The complete step's end state is bitwise identical too: 78 steps of
`dev-thai-ben2-ck` and of Earth gray, T4. The tables are in the run
summaries below.

**Analytic stellar providers.** The Jupiter preset (`semi_infinite_scattering`,
closed bottom) and the Mars presets (`vertical_path`) pair an analytic
stellar provider with a gray thermal provider. The analytic provider stays
the single Python definition and is called exactly as `Radiation._stellar`
calls it; the thermal stream runs natively. Two coverage cases gate this
pairing: a Jupiter-like case with a closed bottom and a Mars-like case with
a surface. They pass in both modes in the MX110 records (`mx110-0aba630/`, coverage at
`d5ef5da`; see its NOTE). They have not yet been run on the T4.

**Independent tests.** `test_radiation_kdist.py` and
`test_radiation_twostream.py` pass **23/23** with every `Radiation.fluxes`
call native: 17 calls, no fallback. This holds on CUDA (MX110) and on the
host build (Clang 22 on WSL). The T4 VM run repeats it with g++ 13; see
below.

This covers:
- the line-by-line thermal-flux, heating and direct-beam comparisons;
- the refusal of states outside the table, with the reference's message;
- the layer-linear refinement and accuracy studies.

The tests that call the `twostream` layer functions directly still test the
Python implementation only (PROPOSAL.md, R3).

## The spectral summation: why the fused path is bitwise

In the reference, the order of the k-term sum is set by how the points are
chunked and reduced:
- `Radiation` solves 16 points at a time and adds each chunk's
  `sum(axis=-1)` to a running total.
- On the device, CuPy's CUB reduction sums a chunk in an **adjacent pairwise
  tree**: `(x0 + x1) + (x2 + x3)`, and so on, with a trailing odd value
  carried up. A probe of random signed values at widths 16, 10, 8 and 5
  (`probes/reduction_order.py`) found this in 100% of values. That probe ran
  on CuPy 13.4 (MX110). On CuPy 14 (T4), the order is shown by the bitwise
  gates, which use widths 16 and 8 for THAI and 1 for gray.
- NumPy uses its own order, an eight-way unrolled pairwise sum, measured at
  100% by the same probe.

The fused kernel reproduces this as the canonical `numerics` algorithm
`blocked_pairwise_sum`. The 16 lanes of a warp segment each hold one k-term
of a block, and at each interface they reduce with shuffles in the same
tree. Lane 0 writes the block sum, and one launch per stream adds the blocks
in order. No per-point array is ever written.

| Order (THAI, both states) | Exact sums (`fsum`) | Mean error | Max error |
| --- | --- | --- | --- |
| reference = canonical (LW) | 42-43% | 0.66-0.70 ulp | 4 ulp |
| reference = canonical (SW) | 77-79% | 0.22-0.25 ulp | 3-4 ulp |
| plain running sum (LW) | 12-15% | 2.5-2.6 ulp | 14-15 ulp |
| plain running sum (SW) | 60-61% | 0.73-0.85 ulp | 8-10 ulp |

An earlier fused candidate used a plain running sum. It was measurably
**less** accurate and not bitwise, and it was rejected. The canonical order
is both the reference's arithmetic and the more accurate of the two.
Sources: `summation-t4-*.json` in each run.

## CPU: the same headers on the host

The host driver (`native/drivers/radiation_host.cpp`) is built with the
substrate's host flags: `-O2 -std=c++14 -ffp-contract=off -fno-fast-math`.
On the THAI uniform state, layer-linear source:

| Comparison (WSL, Clang 22, NumPy 2.2.6) | Bitwise values | Max difference |
| --- | --- | --- |
| native host vs production NumPy, fluxes | 72-88% | 4 ulp; 5.5e-16 of column scale |
| native host vs production NumPy, heating | 28% | 2.7e-14 of column scale |
| native host vs native CUDA (MX110), fluxes | 65-99% | 719 ulp; 5.6e-15 of column scale |
| **existing:** production NumPy vs production CuPy, fluxes | 56-88% | 719 ulp; 5.7e-15 of column scale |

**Where the differences come from: hypotheses, not established.**
- **Host against NumPy:** the summation order (NumPy's against the canonical
  order) and the host math library. The order part is measured (probe); the
  transcendental part is not isolated.
- **Host against CUDA:** host libm against libdevice transcendentals. That
  is suggested by the summation orders being identical, and by the size
  matching the existing NumPy-against-CuPy difference, which was measured on
  WSL only (`probes/reference_cpu_vs_gpu.py`). The native pair agrees on
  more values because the two now share one summation order.

**Speed.** One single-threaded host call takes 7.3 s, against 12.1 s for the
NumPy path. Before the hoisting pass it took 9.2 s.

These host results are unchanged by the hoisting pass, which moves no
arithmetic. Proposed ruling: PROPOSAL.md, decision A.

**Limit of the host coverage.** The host build has been exercised by the 23
independent tests and one THAI state. The synthetic branch cases have not
been run on the host: closed bottom with tables, diffuse incidence,
per-column albedo, and scattering arrays.

## Performance (T4)

See the two run summaries below:
- `t4-133f077` is before the hoisting pass;
- the second run is after it.

All timings are on a Colab Tesla T4, driver 580.82.07. The reference path is
re-timed in the same session as the native one.

### Headline (T4, after the hoisting pass, `e614997`; medians of 9 calls, step runs of 72 steps, two runs each)

| Measure | Reference (CuPy) | Native (fused) | |
| --- | --- | --- | --- |
| THAI `Radiation.fluxes`, T21L40, 200 + 392 k-terms | 0.885 s | **0.150 s** | 5.9x (measured) |
| of which native kernels | | stellar 112.5 ms, thermal 35.1 ms, prepare 0.45 ms, block sums 0.2 ms | |
| Kernel launches per call (Nsight, 6 minus 2 calls) | 37,256 | **15** | |
| Stream synchronizations per call | 38 | **1** (the out-of-table count) | |
| Device copies per call | 4,169 | 3 | |
| Peak memory-pool use of one call, above the warm baseline | 277 MB | **61 MB** | per-point mode: 799 MB |
| Complete step `dev-thai-ben2-ck` (radiation every 3rd step) | 0.553, 0.556 s/step | **0.284, 0.295 s/step** | 1.9x; end state bitwise (`fa4e581a…`) |
| Earth gray `Radiation.fluxes`, T21L25 | 25.8 ms | **3.1 ms** | |
| Complete step Earth gray (radiation every step) | 0.102, 0.109 s/step | **0.073, 0.073 s/step** | 1.4x; end state bitwise (`b3250f5a…`) |
| Cold compile / warm load of the native module | | 1.9 s / 0.02 s | |

**What this establishes.**
- The launch overhead is eliminated: 37,256 → 15 launches and 38 → 1
  synchronization per call. This is measured.
- The remaining cost is the arithmetic of the kernels: 148 of the 150 ms
  are kernel time.
- The one-to-two-orders-of-magnitude figure suggested earlier is not borne
  out for the call. The measured gain is 5.9x for THAI, and 8x for Earth
  gray.
- At the step level, radiation went from about 57% of the THAI step to about
  50 ms of the 0.29 s step. That is an estimate: the 150 ms call is held for
  3 steps. The step-level speed-up is measured.
- Inferred, not measured component by component: the boundary layer (133 ms
  per step in the baseline) is now the largest component of the THAI step.
- **Launch counts are not comparable with the baseline.** The baseline
  reported 41,497 launches per call, from Nsight ranges inside the
  production run. This study measures 37,256 by differencing isolated calls
  on a captured state. The protocols and states differ, and the gap is not
  explained.
- **A small regression on Earth gray after the hoisting pass:** fused call
  2.7 → 3.1 ms, step 0.069 → 0.073 s. Its stellar stream has array optics,
  so its prepare launch does nothing, and the thermal prepare is a separate
  launch for a single spectral point. Skipping the empty launch would recover
  part of this. Not done here.

**The kernel is compute-bound: a hypothesis, supported but not proven.**
- Block size does not matter: 64, 128 and 256 threads give 0.151, 0.150 and
  0.150 s.
- Removing per-point transcendentals cut the thermal kernel by more than
  half: 80.9 → 35.1 ms.
  - Before the pass, a thermal layer evaluated `log`, `exp` (k), `sqrt`,
    `exp`, `expm1`, and two `pow` (layer-linear: face and centre), plus two
    binary searches.
  - After it, a layer evaluates `exp` (k), `sqrt`, `exp`, `expm1`.
  - The stellar kernel, which lost only `log` and the searches, fell 135 →
    112 ms.
- The T4's FP64 rate is a small fraction of its FP32 rate. That is the
  vendor specification, not a measurement here.

No profiler counters (FP64 pipe use, local-memory traffic) were collected.
The stellar kernel (112 ms) has no comparable point-independent work left.
Its per-point transcendentals are `exp` for k, `sqrt`, `exp`, `expm1`, then
`sqrt`, `exp`, `exp` for the direct beam. Any further gain there would mean
reorganizing arithmetic, which this study does not propose.

**Pre-hoist** (`133f077`): fused call 0.218 s; thermal 80.9 ms, stellar
135.4 ms; THAI step 0.306-0.310 s/step; 13 launches per call. The hoisting
pass moved no arithmetic, and every gate is bitwise in both runs.

**CPU on the T4 VM** (g++ 13.3, NumPy 2.4.6):
- native host against native CUDA: as on WSL (718 ulp, 5.6e-15 of column
  scale), so the g++ and Clang host builds agree with the device equally;
- native host against production NumPy: wider than on WSL, 3,830 ulp and
  6.5e-14 of column scale. The cause is not established. A plausible
  hypothesis is NumPy 2.4's own transcendental implementations on this host.
  The substrate audit recorded a host-dependent NumPy difference of the same
  kind and left its cause open (§14.3).
- single-threaded host: 8.2 s against 11.9 s for NumPy.

### Run `t4-e614997` (after the hoisting pass)

| Gate | Mode | Bitwise (every per-point value and output) | Native launches (glue count) |
| --- | --- | --- | --- |
| earth-gray | fused | True | 6 |
| earth-gray | per_point | True | 4 |
| thai-ben2-stretched-d30-isothermal | fused | True | 6 |
| thai-ben2-stretched-d30-isothermal | per_point | True | 4 |
| thai-ben2-stretched-d30-layer-linear | fused | True | 6 |
| thai-ben2-stretched-d30-layer-linear | per_point | True | 4 |
| thai-ben2-stretched-d30-linear | fused | True | 6 |
| thai-ben2-stretched-d30-linear | per_point | True | 4 |
| thai-ben2-uniform-d760-isothermal | fused | True | 6 |
| thai-ben2-uniform-d760-isothermal | per_point | True | 4 |
| thai-ben2-uniform-d760-layer-linear | fused | True | 6 |
| thai-ben2-uniform-d760-layer-linear | per_point | True | 4 |
| thai-ben2-uniform-d760-linear | fused | True | 6 |
| thai-ben2-uniform-d760-linear | per_point | True | 4 |
| coverage (synthetic cases) | fused | 20 / 20 | |
| coverage (synthetic cases) | per_point | 20 / 20 | |

| Case | Implementation | Block | Median s per call (min-max, n) | Peak pool above warm baseline |
| --- | --- | --- | --- | --- |
| earth-gray-t21l25-s72 | reference | 128 | 0.0258 (0.0250-0.0407, 9) | 11 MB |
| earth-gray-t21l25-s72 | native_per_point_mode | 128 | 0.0132 (0.0131-0.0138, 9) | 12 MB |
| earth-gray-t21l25-s72 | native_fused_mode | 128 | 0.0031 (0.0029-0.0036, 9) | 12 MB |
| thai-ben2-uniform-d760-block256 | native_fused_mode | 256 | 0.1500 (0.1486-0.1513, 9) | 61 MB |
| thai-ben2-uniform-d760-block64 | native_fused_mode | 64 | 0.1514 (0.1495-0.1521, 9) | 61 MB |
| thai-ben2-uniform-d760 | reference | 128 | 0.8850 (0.8567-0.9055, 9) | 277 MB |
| thai-ben2-uniform-d760 | native_per_point_mode | 128 | 0.2785 (0.2778-0.2792, 9) | 799 MB |
| thai-ben2-uniform-d760 | native_fused_mode | 128 | 0.1503 (0.1495-0.1510, 9) | 61 MB |

| Case | Kernel (fused mode) | Median s | Calls per fluxes |
| --- | --- | --- | --- |
| earth-gray-t21l25-s72 | pt_rad_stellar_prepare | 0.00004 | 1 |
| earth-gray-t21l25-s72 | pt_rad_stellar_fused | 0.00087 | 1 |
| earth-gray-t21l25-s72 | pt_rad_sum_blocks | 0.00002 | 2 |
| earth-gray-t21l25-s72 | pt_rad_thermal_prepare | 0.00024 | 1 |
| earth-gray-t21l25-s72 | pt_rad_thermal_fused | 0.00045 | 1 |
| thai-ben2-uniform-d760-block256 | pt_rad_stellar_prepare | 0.00013 | 1 |
| thai-ben2-uniform-d760-block256 | pt_rad_stellar_fused | 0.11157 | 1 |
| thai-ben2-uniform-d760-block256 | pt_rad_sum_blocks | 0.00018 | 2 |
| thai-ben2-uniform-d760-block256 | pt_rad_thermal_prepare | 0.00028 | 1 |
| thai-ben2-uniform-d760-block256 | pt_rad_thermal_fused | 0.03511 | 1 |
| thai-ben2-uniform-d760-block64 | pt_rad_stellar_prepare | 0.00013 | 1 |
| thai-ben2-uniform-d760-block64 | pt_rad_stellar_fused | 0.11361 | 1 |
| thai-ben2-uniform-d760-block64 | pt_rad_sum_blocks | 0.00018 | 2 |
| thai-ben2-uniform-d760-block64 | pt_rad_thermal_prepare | 0.00028 | 1 |
| thai-ben2-uniform-d760-block64 | pt_rad_thermal_fused | 0.03553 | 1 |
| thai-ben2-uniform-d760 | pt_rad_stellar_prepare | 0.00015 | 1 |
| thai-ben2-uniform-d760 | pt_rad_stellar_fused | 0.11254 | 1 |
| thai-ben2-uniform-d760 | pt_rad_sum_blocks | 0.00020 | 2 |
| thai-ben2-uniform-d760 | pt_rad_thermal_prepare | 0.00030 | 1 |
| thai-ben2-uniform-d760 | pt_rad_thermal_fused | 0.03509 | 1 |

| Preset | Implementation | s/step (each run) | Pool (MB, each run) | End-state SHA-256 |
| --- | --- | --- | --- | --- |
| earth-gray-dry | reference | 0.1020, 0.1093 | 68, 78 | b3250f5a996b |
| earth-gray-dry | native | 0.0736, 0.0731 | 69, 69 | b3250f5a996b |
| earth-gray-dry | end states bitwise | True | | |
| dev-thai-ben2-ck | reference | 0.5529, 0.5564 | 358, 367 | fa4e581a4d75 |
| dev-thai-ben2-ck | native | 0.2837, 0.2947 | 146, 154 | fa4e581a4d75 |
| dev-thai-ben2-ck | end states bitwise | True | | |

| Implementation | Kernel launches per call | Stream synchronizations per call | Device copies per call |
| --- | --- | --- | --- |
| reference | 37256 | 38 | 4169 |
| fused | 15 | 1 | 3 |

Compile: cold 1.87 s, warm 0.02 s, warm 0.02 s (seconds to build the module and load its kernels, after CuPy, the glue and a CUDA context are up; cold = empty CuPy cache (NVRTC compile), warm = CuPy's disk cache)

### Run `t4-133f077` (before the hoisting pass; memory and compile figures defective, see Files)

| Gate | Mode | Bitwise (every per-point value and output) | Native launches (glue count) |
| --- | --- | --- | --- |
| earth-gray | fused | True | 4 |
| earth-gray | per_point | True | 2 |
| thai-ben2-stretched-d30-isothermal | fused | True | 4 |
| thai-ben2-stretched-d30-isothermal | per_point | True | 2 |
| thai-ben2-stretched-d30-layer-linear | fused | True | 4 |
| thai-ben2-stretched-d30-layer-linear | per_point | True | 2 |
| thai-ben2-stretched-d30-linear | fused | True | 4 |
| thai-ben2-stretched-d30-linear | per_point | True | 2 |
| thai-ben2-uniform-d760-isothermal | fused | True | 4 |
| thai-ben2-uniform-d760-isothermal | per_point | True | 2 |
| thai-ben2-uniform-d760-layer-linear | fused | True | 4 |
| thai-ben2-uniform-d760-layer-linear | per_point | True | 2 |
| thai-ben2-uniform-d760-linear | fused | True | 4 |
| thai-ben2-uniform-d760-linear | per_point | True | 2 |
| coverage (synthetic cases) | fused | 20 / 20 | |
| coverage (synthetic cases) | per_point | 20 / 20 | |

| Case | Implementation | Block | Median s per call (min-max, n) | Peak pool above warm baseline |
| --- | --- | --- | --- | --- |
| earth-gray-t21l25-s72 | reference | 128 | 0.0256 (0.0247-0.0375, 9) | 13 MB |
| earth-gray-t21l25-s72 | native_per_point_mode | 128 | 0.0089 (0.0086-0.0089, 9) | 5 MB |
| earth-gray-t21l25-s72 | native_fused_mode | 128 | 0.0027 (0.0027-0.0028, 9) | 5 MB |
| thai-ben2-uniform-d760 | reference | 128 | 0.8718 (0.8607-1.2310, 9) | 320 MB |
| thai-ben2-uniform-d760 | native_per_point_mode | 128 | 0.3429 (0.3415-0.3433, 9) | 790 MB |
| thai-ben2-uniform-d760 | native_fused_mode | 128 | 0.2179 (0.2165-0.2181, 9) | 0 MB |

| Case | Kernel (fused mode) | Median s | Calls per fluxes |
| --- | --- | --- | --- |
| earth-gray-t21l25-s72 | pt_rad_stellar_fused | 0.00043 | 1 |
| earth-gray-t21l25-s72 | pt_rad_sum_blocks | 0.00002 | 2 |
| earth-gray-t21l25-s72 | pt_rad_thermal_fused | 0.00037 | 1 |
| thai-ben2-uniform-d760 | pt_rad_stellar_fused | 0.13544 | 1 |
| thai-ben2-uniform-d760 | pt_rad_sum_blocks | 0.00019 | 2 |
| thai-ben2-uniform-d760 | pt_rad_thermal_fused | 0.08087 | 1 |

| Preset | Implementation | s/step (each run) | Pool (MB, each run) | End-state SHA-256 |
| --- | --- | --- | --- | --- |
| earth-gray-dry | reference | 0.1015, 0.1038 | 68, 78 | b3250f5a996b |
| earth-gray-dry | native | 0.0690, 0.0697 | 63, 63 | b3250f5a996b |
| earth-gray-dry | end states bitwise | True | | |
| dev-thai-ben2-ck | reference | 0.5497, 0.5546 | 358, 366 | fa4e581a4d75 |
| dev-thai-ben2-ck | native | 0.3056, 0.3095 | 138, 145 | fa4e581a4d75 |
| dev-thai-ben2-ck | end states bitwise | True | | |

| Implementation | Kernel launches per call | Stream synchronizations per call | Device copies per call |
| --- | --- | --- | --- |
| reference | 37256 | 38 | 4169 |
| fused | 13 | 1 | 3 |

Compile: cold 3.45 s, warm 2.26 s, warm 1.49 s (seconds from the start of the child (import of cupy and the glue included) to the three kernels being loaded; cold = empty CuPy cache)


## Files

| Path | Content |
| --- | --- |
| `t4-133f077/` | T4 run at `133f077`, before the hoisting pass: gates, coverage, summation, compile, flux benchmarks, step benchmarks, Nsight API sums. The flux-benchmark memory figure (0 MB fused) and the compile figure (imports included) were measurement defects there, fixed later |
| `t4-e614997/` | T4 run after the hoisting pass, with the corrected memory and compile measurements, a block-size sweep, the independent tests through the native path on CUDA and on the host (g++ 13), and the host comparison on the T4 VM |
| `mx110-b6d259c/`, `mx110-0aba630/` | the MX110 gates (including Earth gray), coverage, independent tests on CUDA and host, and the WSL host comparison, at a clean commit after the hoisting pass |
| `PROPOSAL.md` | ownership, migration stages, decisions A-E |

The captures are not committed (1.4 MB each). They are reproducible with
`capture_inputs.py` from the archives named above, and their SHA-256 hashes
are in `CAPTURES-SHA256.txt` (the T4 runs verified them after upload).
