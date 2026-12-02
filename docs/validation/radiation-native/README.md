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

**Bitwise.** On the T4 (CuPy 14.0.1, NVRTC 13.0) and the MX110 (CuPy 13.4.1,
NVRTC 11.8), the native implementation is bitwise identical to
`Radiation.fluxes`:
- every per-point flux and every output, heating included;
- both THAI states under all three thermal sources (`linear`,
  `layer-linear`, `isothermal`), and Earth gray;
- both the per-point and the fused mode;
- all 20 coverage cases;
- before and after the hoisting pass.

The complete step's end state is bitwise identical too: 78 steps of
`dev-thai-ben2-ck` and of Earth gray, T4. The tables are in the run
summaries below.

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
  carried up. This held for 100% of random values at widths 16, 10, 8 and 5,
  on CuPy 13 and 14.
- NumPy uses its own order, an eight-way unrolled pairwise sum, measured at
  100% on the host.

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

**Where the differences come from.**
- **Host against NumPy:** the summation order (NumPy's against the canonical
  order) and the host math library.
- **Host against CUDA:** host libm against libdevice transcendentals. This is
  the phenomenon that already separates NumPy and CuPy in production, of the
  same size. The native pair agrees on more values because the two now
  share one summation order.

**Speed.** One single-threaded host call takes 7.3 s, against 12.1 s for the
NumPy path. Before the hoisting pass it took 9.2 s.

These host results are unchanged by the hoisting pass, which moves no
arithmetic. Proposed ruling: PROPOSAL.md, decision A.

## Performance (T4)

See the two run summaries below:
- `t4-133f077` is before the hoisting pass;
- the second run is after it.

All timings are on a Colab Tesla T4, driver 580.82.07. The reference path is
re-timed in the same session as the native one.

<!-- RUN-SUMMARIES -->

## Files

| Path | Content |
| --- | --- |
| `t4-133f077/` | T4 run at `133f077`, before the hoisting pass: gates, coverage, summation, compile, flux benchmarks, step benchmarks, Nsight API sums. The flux-benchmark memory figure (0 MB fused) and the compile figure (imports included) were measurement defects there, fixed later |
| `t4-<commit>/` | T4 run after the hoisting pass, with the corrected memory and compile measurements, a block-size sweep, the independent tests through the native path on CUDA and on the host (g++ 13), and the host comparison on the T4 VM |
| `mx110-hoist/` | the MX110 gates, coverage and host comparison after the hoisting pass |
| `PROPOSAL.md` | ownership, migration stages, decisions A-E |

The captures are not committed (1.4 MB each). They are reproducible with
`capture_inputs.py` from the archives named above, and their SHA-256 hashes
are in `CAPTURES-SHA256.txt` (the T4 runs verified them after upload).
