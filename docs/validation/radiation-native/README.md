# Native radiative transfer: production migration and evidence

Step 1 of the agreed atmospheric order: the radiative-transfer column solver
moves to the canonical portable C++ implementation. The study and the prototype
are in PR #94 (`study/native-radiation`). Its migration proposal, as
approved, is [PROPOSAL.md](PROPOSAL.md). The owner approved decisions A–E on
3 December 2026 and authorized this migration. Stage H (the boundary
layer's tridiagonal solve) is a separate task and is not touched here.

> **Update, 3 December 2026 (owner):** Stage H is deferred indefinitely and is not a prerequisite for any portable C++ work; its specification, evidence and unresolved acceptance criteria are preserved, neither completed nor waived. Priorities now follow measured bottlenecks, with the dynamical core and shared numerical operations first: see [the PE performance record](../pe-performance/README.md).

Throughout, *measured* means a number recorded in the evidence files named
below; anything else is labelled.

## Decisions applied

| | Decision | Where |
| --- | --- | --- |
| A | The canonical summation order is the CPU definition too: the CPU results change by the characterized amount and no longer reproduce NumPy's reduction bit for bit | `radiation_host.cpp` (`pt::pairwise_tree` per block, blocks in order) |
| B | Build tooling in `numerics`; one CPU library per owning layer; physics does not depend on temporal | `numerics/native/build.py`; `<layer>/native/library.py`; `tropoi.numerics._native`, `tropoi.physics._radiation_native`, `tropoi.temporal._substrate_native` |
| C | Pairwise blocks of 16, independent of memory chunking | `numerics/native/pt/numerics/summation.h` (`PAIRWISE_BLOCK`); `Radiation(chunk=...)` removed |
| D | `sqrt` and `log` in `portable.h`, with regression tests | `pt/portable.h`; `tests/test_numerics_native.py` |
| E | Analytic stellar providers stay Python, with the thermal stream native | `tropoi.physics.radiation.native` |

## Stages and pull requests

| Stage | Branch | Content |
| --- | --- | --- |
| R1 | `feature/radiation-r1-native-build` | build tooling and per-layer libraries; numerics lookup and summation; `sqrt`/`log`. The substrate's arithmetic is unchanged |
| R2 | `feature/radiation-r2-native-transfer` (on R1) | the physics headers and drivers; `Radiation.fluxes` delegates to them on CuPy and NumPy; the Python transfer kept as the migration reference `tropoi.physics.radiation._reference` |
| R3 | not started, unscheduled (3 December 2026) | removal of the Python transfer after review of these gates |

The approved proposal makes each stage its own pull request, so R1 and R2
are two stacked pull requests. R1 can be reviewed as architecture alone
(nothing in it changes arithmetic), and R2 as the language migration.

R3 is deliberately a separate change, as stage G was for the substrate: the
reference is what a reviewer needs to reproduce the bitwise gates.

## Architecture

| Responsibility | Location |
| --- | --- |
| Portability (`real`, `__dmul_rn`, libm/libdevice functions) | `numerics/native/pt/portable.h` |
| Table lookup: NaN-propagating `clip`, `searchsorted_left` (NaN last, as NumPy and CuPy), index clip, truncation, interval weight | `numerics/native/pt/numerics/lookup.h` |
| Canonical ordered sum: `pairwise_tree`, `blocked_pairwise_sum` | `numerics/native/pt/numerics/summation.h` |
| Two-stream physics: closures, delta scaling, diffuse layer, linear-in-τ thermal sources, direct beam, adding | `physics/native/pt/physics/radiation/twostream.h` |
| Correlated-k optics: out-of-table test; table weights and evaluation at a point; band-Planck weights and evaluation; gray σT⁴ | `physics/native/pt/physics/radiation/kdist.h` |
| Column composition at one spectral point, in two stages (point-independent preparation, then transfer) | `physics/native/drivers/radiation_column.h` |
| Execution: CUDA (prepare; transfer with the block tree in warp shuffles; block sum) and CPU (loops, `pairwise_tree`) | `physics/native/drivers/radiation_{cuda.cu,host.cpp}` |
| Glue: providers to native descriptions, refusal of unsupported providers at construction, launches, provenance | `physics/radiation/native.py` |
| The contract (`Column`, `LowerBoundary`, `RadiativeFluxes`, heating) | `physics/radiation/scheme.py` |

What stays Python, as single definitions: configuration, table loading and
hashing; the gray optical-depth profiles (they reach the transfer as arrays);
the analytic stellar providers (decision E); the bounds policy and its
refusal message (`_CorrelatedK.refuse_outside`); diagnostics.

**Identity.** Each library's digest covers the `#include` closure of its
driver plus its flags. A radiation change leaves the substrate's digest and
CuPy cache alone, and the reverse (`tests/test_numerics_native.py`). Radiative
runs record `radiation_implementation` (digests, host build or NVRTC
version) in `config.json`, as airless runs record `substrate_implementation`.

**Behaviour changes for users.**
- CPU radiation needs the built CPU library (`pip install -e .` or
  `python setup.py build_ext --inplace`), as the substrate already did; there
  is no Python fallback and no MSVC build.
- A provider with no native form, or a subclass overriding a method the
  native code evaluates (a correlated-k provider's `optical_properties` or
  `planck`, a gray provider's `planck`), is refused when the `Radiation` is
  built. Overriding a gray provider's `optical_properties` stays allowed: it
  is called.
- `Radiation(chunk=...)` no longer exists (no configuration set it).
- A stellar provider with a direct beam and `mu0=None` is now refused with a
  `ValueError` that names the problem. The reference failed inside
  `twostream` with a less specific error.
- **`jupiter-schneider-liu` and any `radiative_convective` start.** The
  initial profile is a single-column equilibrium
  (`run.radiative.model.reference_column`). On `main` a GPU run solved it on
  the CPU with the NumPy transfer. A GPU run now solves it on the GPU with
  the native CUDA transfer, so it needs no CPU library and starts on native
  Windows as before, where `setup.py` builds no CPU library (MSVC).
  - Measured on the MX110 (WSL, CuPy 13.4.1, 3 December 2026): the same
    3,248 iterations, and a profile bitwise equal to the former Python
    transfer run with CuPy arrays. Against `main`'s start (the NumPy
    transfer, which the CPU library reproduces bitwise on WSL) the profile
    differs by at most 2.7e-10 K (2.2e-12 relative), the CuPy-against-NumPy
    difference of the reference itself.
  - The solve takes about 30 s on the MX110 under WSL, warm or cold (about
    9 ms of launches and synchronizations per iteration), against 1.3 s for
    the CPU library and 2.9 s for the NumPy transfer. Not measured on a T4.
  - Verified on native Windows (3 December 2026): a fresh clone of `552dfe1`, a
    fresh venv on Python 3.12.12, `pip install -r requirements.txt` and
    `pip install -e .` from PowerShell on a machine with no C++ compiler (no
    CPU library built; CuPy 13.4.0, NVRTC 11.8, MX110). `python -m
    tropoi.run.radiative run --preset jupiter-schneider-liu --until-day 0`
    exits 0 after initialization (72 s wall) and records 3,248 iterations; its
    profile is bitwise equal to the WSL GPU start. No step was run there.
  - `python -m tropoi.run.radiative column` stays on the CPU and needs the
    CPU library. Without it, the command, like a `run` whose construction
    meets a missing or stale library, refuses with exit status 2 and the
    build instructions (`NativeLibraryUnavailable`), not a traceback.
  - Every other preset starts isothermal, and its GPU run touches no CPU
    radiation.
- Correlated-k mass fractions may be profiles of pressure on both backends
  (the prototype refused them).

## Inputs

The captures are the study's, unchanged (SHA-256 in `CAPTURES-SHA256.txt`):

- THAI Ben 2 correlated-k, uniform σ L40, day 760;
- THAI Ben 2 correlated-k, stretched σ, day 30;
- Earth gray dry, 72 steps.

Each is 2,048 columns. The THAI states have 40 layers, 200 thermal and 392
stellar k-terms. `tools/radiation/native/capture_inputs.py` records them.

## Gates (all measured)

**R1: the substrate's arithmetic is unchanged.**

| Check | Device | Result |
| --- | --- | --- |
| `tools/colab/substrate_trajectory.py`: 300 backward-Euler steps of Mercury VPW99 columns (12 × 24, varied insolation), one SHA-256 over every state, `main` (b7668e0) against R1 (`r1-substrate-300d25b/`) | CPU (Clang via Zig, Python 3.12 and 3.13) | identical (`3f6bd29a…`) |
| same | MX110 | identical (`c9eddd8e…`) |
| `tools/colab/substrate_gate.py`: the audit's representative state regenerated by the production runner | T4 | identical to the audit's `ef413855…` (`t4-e1081b7/substrate-gate.json`) |

The substrate's digests change, as expected, because `portable.h` changed
and the digest now covers the include closure:

| | Before | After |
| --- | --- | --- |
| Host | `1dd0bb10…` | `b026483d…` |
| Device | `36285f1b…` | `5ef0bcfd…` |

**R2 on the GPU: bitwise against the reference.** Bitwise means the same
64 bits (int64 views). The comparisons cover every per-point flux (each
chunk's two-stream result against the native per-point layout) and every
output of `Radiation.fluxes`, heating included.

| Gate | T4 (2,048 columns) | MX110 (256-column subsets†) |
| --- | --- | --- |
| THAI uniform d760, sources linear, layer-linear, isothermal | bitwise ×3 | bitwise ×3 |
| THAI stretched d30, same three sources | bitwise ×3 | bitwise ×3 |
| Earth gray | bitwise | bitwise (2,048 columns) |
| Coverage: 23 cases | 23 / 23 | 23 / 23 |
| Full model step, end state after 6 + 72 steps (THAI `dev-thai-ben2-ck`, Earth gray) | bitwise, both, and equal to the study's hashes of `main` (`fa4e581a…`, `b3250f5a…`, same configuration hashes) | Earth gray: bitwise (2 + 24 steps) |

† The MX110 under WSL hits the display driver's launch watchdog on a full
THAI launch, so it gates every 8th column.

The 23 coverage cases are:
- 19 synthetic gray and mixed cases: every closure with and without delta
  scaling; diffuse incidence; per-column albedo; thin layers; k μ₀ = 1;
  night and grazing columns; closed bottom; emissivity 0.85; scattering in
  the thermal stream; analytic stellar providers with the native thermal
  stream;
- 4 correlated-k cases on the THAI state: a closed bottom; **a mass-fraction
  profile** (new, it changes OLR by up to 34 W m⁻²); `clamp` (identical
  counts, 1,105 and 2,125 on the MX110 subset); `error` (both refuse with the
  identical message).

**Independent references.** The radiation tests compare against
line-by-line spectra, numerical solutions of the two-stream equations,
closed forms and refinement studies:
- On the CPU library (NumPy arrays, the CI-like environment): they pass.
- Routed through CUDA (`cuda_pytest_plugin.py`): 55 passed, 2 skipped, over
  7,876 `Radiation.fluxes` calls, on the T4
  (`t4-e1081b7/pytest-routed-cuda.txt`) and on the MX110 at `084d8bd`
  (`mx110-c23753d/pytest-routed-cuda-084d8bd.txt`).
- On the T4 VM, the radiation and native test files: 127 passed, 2 skipped.

**Full CPU suite, slow tests included** (Python 3.12, the CI pins, Clang via
Zig):
- R1: 2,098 passed, 0 failed.
- R2: 2,104 passed, 0 failed.

**GPU regression suite** (`pytest -m "not slow"`, Tesla T4, in-place
builds; `t4-gpu-regression-084d8bd/`):

| | Passed | Failed | Skipped |
| --- | --- | --- | --- |
| `main` (b7668e0) | 2,415 | 10 | 174 |
| R2 (084d8bd) | 2,456 | 10 | 174 |

The 10 failures are the same pytest node IDs on both, with the same failing
exception and line (after removing temporary paths), so none is new:

| Node ID | Failure on `main` and R2 |
| --- | --- |
| `tests/test_custom_examples.py::test_bve_example_prepares_saves_and_reloads_on_the_cpu` | `AssertionError` at `test_custom_examples.py:41`: the subprocess raised `ModuleNotFoundError: No module named 'tropoi'` |
| `tests/test_custom_examples.py::test_examples_run_end_to_end[bve]` | the same, `test_custom_examples.py:41` |
| `tests/test_custom_examples.py::test_examples_run_end_to_end[swe]` | the same, `test_custom_examples.py:41` |
| `tests/test_terrain_examples.py::test_mars_quickstart_without_cuda_or_raw_data` | the same, `test_terrain_examples.py:24` |
| `tests/test_terrain_height_functions.py::test_cli_samples_without_cuda_and_explains_the_cuda_step` | the same, `test_terrain_height_functions.py:628` |
| `tests/test_monin_obukhov.py::test_a_level_below_its_roughness_length_is_lifted_to_it` | `TypeError: only 0-dimensional arrays can be converted to Python scalars`, `test_monin_obukhov.py:337` |
| `tests/test_monin_obukhov.py::test_the_monin_obukhov_flux_matches_fhz06_in_the_neutral_limit` | the same `TypeError`, `test_monin_obukhov.py:558` |
| `tests/test_monin_obukhov.py::test_the_similarity_functions_are_one_at_neutral_and_continuous` | the same `TypeError`, `test_monin_obukhov.py:626` |
| `tests/test_monin_obukhov.py::test_stable_option_two_joins_continuously_at_the_transition` | the same `TypeError`, `test_monin_obukhov.py:640` |
| `tests/test_saved_run_review_fixes.py::test_public_views_cannot_regain_write_access[False]` | `Failed: DID NOT RAISE <class 'ValueError'>`, `test_saved_run_review_fixes.py:261` |

That is 5 subprocess tests, 4 `monin_obukhov` tests and 1 saved-run test. None
reaches a numerical assertion, so the logs hold no residuals to compare.

The difference in passes (41) is consistent with the change in collected
tests, which the logs alone do not establish. Collected with `-m "not slow"` at
both commits on WSL (CuPy 13.4.1; 29 fewer items than the T4 totals on both
sides, an environment difference), R2 adds 42 node IDs
(23 in `tests/test_numerics_native.py`, 19 in `tests/test_radiation_native.py`)
and removes one (`tests/test_substrate_native.py::test_native_thomas_matches_an_independent_solver`,
moved to `tests/test_numerics_native.py`). The logs are `-q`: they name only the
failures, so they do not show individually that each new test passed on the T4
or that the 174 skipped tests are the same set on both.

## CPU arithmetic (decision A): characterization, not a gate

The CPU build follows the canonical summation order, so it is not required to
reproduce NumPy's reduction order. Measured on the coverage cases, as the
largest difference relative to each column's largest magnitude
(`coverage-*-host.json`):

| Host build against | Cases | WSL: Clang 22, NumPy 2.2.6 | T4 VM: g++ 13.3, NumPy 2.4.6 |
| --- | --- | --- | --- |
| NumPy reference | gray and mixed (one spectral point), fluxes | bitwise (19 / 19) | ≤ 1.4e-13 |
| NumPy reference | gray and mixed, heating | bitwise | ≤ 1.3e-12 |
| NumPy reference | correlated-k, fluxes | ≤ 4 ulp (≤ 5.2e-16) | ≤ 3,830 ulp (≤ 6.4e-14) |
| NumPy reference | correlated-k, heating | ≤ 2.8e-14 | ≤ 4.6e-14 |
| native CUDA | gray and mixed, fluxes / heating | ≤ 1.6e-13 / ≤ 1.1e-12 | the same |
| native CUDA | correlated-k, fluxes / heating | ≤ 50 ulp (1.5e-15) / ≤ 3.0e-14 | ≤ 60 ulp (3.9e-15) / ≤ 3.6e-14 |

Ulp counts are given only where values are far from zero: near-zero values
(heating, night columns) make them meaningless.

**What the gray cases establish.** With one spectral point there is no
summation. So the T4 VM's differences from NumPy in the gray cases (none on
WSL) come from the elementwise functions: NumPy 2.4's vectorized `exp`,
`log` and `pow` against the C library the native build calls. Which function
contributes most was not isolated. The CUDA results differ from both CPU
builds through libdevice. The production NumPy and CuPy paths already
differed from each other by up to 719 ulp on correlated-k fluxes (study,
WSL).

## Performance (T4, measured; `t4-e1081b7/bench-*.json`, `nsys-*`)

| THAI Ben 2 correlated-k, T21L40, 2,048 columns | Reference (the former Python transfer) | Native |
| --- | --- | --- |
| One `Radiation.fluxes` call, median of 9 | 0.962 s | **0.152 s** |
| Kernel launches per call (Nsight Systems) | 37,256 | **15** |
| Stream synchronizations per call | 38 | **1** |
| Device copies per call | 4,169 | **3** |
| Peak memory-pool use above the warm baseline | 277 MB | **61 MB** |
| Complete model step (72 steps after 6 warm, two runs) | 0.572, 0.579 s | **0.303, 0.289 s** |

| Earth gray dry, T21L25 | Reference | Native |
| --- | --- | --- |
| One call | 27.1 ms | **2.1 ms** |
| Complete model step (two runs) | 0.095, 0.099 s | 0.083, 0.075 s |

Of the 15 launches, 6 are the native kernels: per stream, prepare, transfer
and block sum. Gray optics skip the stellar prepare. The other 9 are
attributed to CuPy glue, such as zero arrays, the absorbed-bottom
difference, net flux and heating. That attribution is inferred, not
counted per call site.

**Historical launch count (not a gate).** The baseline (PR #84) counted
41,497 launches for one call, and the study's and this Nsight differencing
count 37,256. The two counts came from different methods and the gap is not
explained. The owner ruled on 3 December 2026 that it does not block review:
the before-and-after comparison above uses one method on both sides.

| Kernel time, THAI call | |
| --- | --- |
| stellar transfer (392 points) | 114.7 ms |
| thermal transfer (200 points) | 35.9 ms |
| prepare ×2, block sums ×2 | 0.8 ms |

**Compile.** NVRTC compiles cold in 1.89 s, and a warm load from CuPy's disk
cache takes 0.02 s, once per layer count.

**Interpretation.** The call is now kernel-bound: 151 of its 152 ms are in
the two transfer kernels. That this is FP64-throughput-bound on the T4 is a
hypothesis consistent with the study's block-size insensitivity; no profiler
counters were collected.

`dev-thai-ben2-ck` calls radiation every third step (`radiation_interval =
3`). The call-time difference predicts a saving of (0.962 − 0.152) / 3 ≈ 0.27
s per step, against 0.28 s measured. So radiation now averages about 0.05 s of
the 0.30 s step. This is an estimate from call times, not a step breakdown.
The rest of the step (dynamics, the boundary layer) is what remains to be
measured when the bottlenecks are reassessed.

## Provenance

- T4: `t4-e1081b7/` (commit `e1081b7`; see its NOTE for the one modified
  launcher line).
- MX110 and WSL: `mx110-c23753d/`. The commit `c23753d` differs from
  `e1081b7` only in the gate tool `coverage.py`, from which a shadowed
  duplicate function was removed.

Library digests at `e1081b7`:

| Library | Digest |
| --- | --- |
| radiation, host | `2e78648d…` |
| radiation, device | `2eb263c0…` |
| numerics | `06bf29cf…` |
| substrate, host | `b026483d…` |

### Study record (PR #94)

PR #94 is to be closed unmerged after this review. Its commits stay
reachable through GitHub's `refs/pull/94/head`, which is kept after a pull
request is closed, so the links below are pinned to commit hashes rather than
to the branch.

- Final state of the study: [`29ed2c3`](https://github.com/AlexandreEros/Palintropos/tree/29ed2c3d7898d605b1b6872ff094a0f076581b03). Its README (method,
  correctness, summation, CPU) is
  [`docs/validation/radiation-native/README.md` at `29ed2c3`](https://github.com/AlexandreEros/Palintropos/blob/29ed2c3d7898d605b1b6872ff094a0f076581b03/docs/validation/radiation-native/README.md).
- Prototype commits:
  - [`16c3a0f`](https://github.com/AlexandreEros/Palintropos/commit/16c3a0f3c7dba2d57334710118eb694a0c8fe45d): one launch per stream, bitwise;
  - [`133f077`](https://github.com/AlexandreEros/Palintropos/commit/133f0778fe02b9f6e4f5fa90300a651fdadaf317): fused warp-tree spectral sum;
  - [`e614997`](https://github.com/AlexandreEros/Palintropos/commit/e6149971b05f8b785cd32dcb6387650fe402b488): point-independent work hoisted into a prepare stage;
  - [`0aba630`](https://github.com/AlexandreEros/Palintropos/commit/0aba630080e81b92fa1f66b442685d376d0852e5): byte-exact comparison, Python analytic stellar with native thermal;
  - [`d5ef5da`](https://github.com/AlexandreEros/Palintropos/commit/d5ef5da1744ac4e561aa46c5a734e80a93b510c3): analytic stellar providers recognized before reading tables.
- Study evidence, at `29ed2c3`:
  - [`t4-133f077/`](https://github.com/AlexandreEros/Palintropos/tree/29ed2c3d7898d605b1b6872ff094a0f076581b03/docs/validation/radiation-native/t4-133f077) and [`t4-e614997/`](https://github.com/AlexandreEros/Palintropos/tree/29ed2c3d7898d605b1b6872ff094a0f076581b03/docs/validation/radiation-native/t4-e614997): T4 gates, benchmarks, Nsight summaries, summation probes;
  - [`mx110-b6d259c/`](https://github.com/AlexandreEros/Palintropos/tree/29ed2c3d7898d605b1b6872ff094a0f076581b03/docs/validation/radiation-native/mx110-b6d259c) and [`mx110-0aba630/`](https://github.com/AlexandreEros/Palintropos/tree/29ed2c3d7898d605b1b6872ff094a0f076581b03/docs/validation/radiation-native/mx110-0aba630): MX110 gates, the CuPy reduction-order probes, the WSL host comparison;
  - [`CAPTURES-SHA256.txt`](https://github.com/AlexandreEros/Palintropos/blob/29ed2c3d7898d605b1b6872ff094a0f076581b03/docs/validation/radiation-native/CAPTURES-SHA256.txt): the captured inputs, the same as in this directory.
- The approved proposal is carried here unchanged in substance as
  [PROPOSAL.md](PROPOSAL.md).

## Open items carried to R3 (not changed here)

- **The closed-bottom normalization** of the re-emitted stellar flux is
  `lw.planck(T_bottom, all points).sum(axis=-1)`, CuPy's (or NumPy's)
  reduction of all points, computed by the provider in Python and passed to
  the native code, so the reference's arithmetic is kept. Making it native in
  R3 means choosing its summation order. The canonical order would change
  closed-bottom correlated-k results by rounding. No preset combines a closed
  bottom with correlated-k today.
- **The clamp counter** counts a clamped layer state once per block of 16
  points, as the reference counted it once per chunk. It is a diagnostic
  that no code reads. R3 may define it per call.
- **`twostream.py`** and the provider methods `_layer_k`, `optical_properties`
  and `planck` of the correlated-k providers are used only by the reference
  (and by the closed-bottom normalization above). They go in R3, and the tests
  that call the layer functions directly move to host exports of the
  canonical code.
