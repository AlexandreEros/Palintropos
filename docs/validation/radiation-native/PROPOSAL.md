# Native radiative transfer: production migration proposal

> **Approved by the owner on 3 December 2026**: A1, B1, C, D and E as
> recommended below, with authorization to begin the production migration
> (stages R1 and R2 here; R3 after review). Stage H remains a separate task.
> This is the proposal as reviewed, carried over unchanged from the study
> (PR #94), except for this note. Its references to the study's README and
> prototype (`tools/radiation_native/`) are to that branch; the production
> record is [README.md](README.md).


This proposal follows the study in [README.md](README.md) and needs the
owner's decisions before any production change. It uses the portable C++
substrate migration as its precedent (`docs/validation/CONSOLIDATION-AUDIT.md`,
§14-§17). Under the 27 November approval, the radiative-transfer column
solver is step 1 of the agreed atmospheric order. Nothing here changes a
governing equation or proposes an acceptance threshold.

## 1. What is canonical, and who owns it

The prototype headers are already arranged as this section proposes. They sit
under `tools/radiation_native/native/` and keep the production layer
direction: numerics includes only `pt/portable.h`, and physics includes
numerics.

| Responsibility | Proposed location | Content | Today |
| --- | --- | --- | --- |
| Portability | `numerics/native/pt/portable.h` | add `sqrt` and `log` next to `exp`/`expm1` (decision D) | `numerics/native/pt/portable.h` |
| Table lookup (numerics) | `numerics/native/pt/numerics/lookup.h` | NaN-propagating `clip`; `searchsorted_left`; index clip; truncating cast; interval weight. No physics. | NumPy/CuPy calls inside `kdist.py` |
| Ordered summation (numerics) | `numerics/native/pt/numerics/summation.h` | `blocked_pairwise_sum`: adjacent pairwise trees over blocks of 16, then a running sum over the blocks (decision C) | implicit: `Radiation.chunk` plus CuPy's/NumPy's reduction |
| Two-stream physics | `physics/native/pt/physics/radiation/twostream.h` | thermal and stellar closures, delta scaling, diffuse layer, linear-in-τ thermal sources, direct beam, adding | `physics/radiation/twostream.py` |
| Correlated-k optics | `physics/native/pt/physics/radiation/kdist.h` | out-of-table test; table weights and evaluation at a point (`layer_k` is their composition); band Planck weights and evaluation; gray `σT⁴` | `physics/radiation/kdist.py` (`_layer_k`, `planck`) |
| Column composition | `physics/native/drivers/radiation_column.h` | the order of `Radiation._thermal`/`_stellar`, in two stages: point-independent preparation, then per-point transfer | `physics/radiation/scheme.py` |
| Execution | `physics/native/drivers/radiation_cuda.cu`, `radiation_host.cpp`; glue `physics/radiation/native.py` | CUDA: prepare + fused transfer + block sum, 6 native launches per call; 15 launches in the whole call, CuPy glue included (Nsight); host: loops, with the same summation | — |

**Why the adding method stays in physics.** Adding is reflectance and
transmittance algebra. It combines layers with physical meaning, and no
other component uses it. The general numerical algorithms it relies on
(lookup, ordered summation) go to `numerics`. Moving adding to `numerics`
would label a physical method as a numerical one, and nothing would gain a
reuse from it.

**Composition and physics stay separate even though execution is fused.**
- The layer formulas know nothing about spectral points, providers, grids or
  devices.
- The k-table and Planck lookups are each split into a point-independent part
  and an evaluation at a point, and the original function is defined as
  their composition. So the per-point path, the fused path and the host
  driver all use one definition.
- Summation is a `numerics` algorithm, called by the drivers.

**What stays in Python:**
- composition, configuration, table loading and hashing;
- provider descriptors, which serialize tables and parameters for the native
  code, as the material laws do for the substrate;
- diagnostics;
- the analytic stellar providers (`SemiInfiniteScatteringShortwave`,
  `VerticalPathShortwave`), which are closed forms of a few array operations
  with no transfer to accelerate (decision E).

Gray optical depths reach the native transfer as arrays computed by their
provider. That costs a few CuPy launches, and those providers remain the
single definition of their profiles.

## 2. Migration stages (each its own pull request, bottom-up)

| Stage | Content | Kind | Gate (to be confirmed by the decisions below) |
| --- | --- | --- | --- |
| R1 | Native build tooling moved below both users (decision B); `numerics` lookup and summation headers; `portable.h` additions (decision D) | architecture | substrate bitwise; substrate digest change recorded |
| R2 | Physics headers, drivers and `physics/radiation/native.py`; `Radiation.fluxes` delegates to native code for the supported providers on CuPy and on NumPy; the Python transfer is kept as a test-only migration reference; mass-fraction profiles passed as (K, ncol) arrays | language migration | GPU: bitwise against the Python/CuPy reference in every per-point flux and output, on recorded THAI and Earth states and the synthetic branch cases, plus the complete step's end state; CPU: decision A; the independent radiation tests unchanged |
| R3 | The Python transfer implementation removed after the gates (U9); the independent tests that call the layer functions directly (`direct_layer`, `adding`, …) call the canonical code through small host exports instead | removal | all R2 gates, the full CPU suite, the T4 CUDA regression |

The per-point mode is a migration gate only. It is not proposed for
production, and it is retired with the reference in R3.

## 3. Decisions requested (presented together)

### A. CPU arithmetic of the migrated radiation

**Measured.**
- **GPU:** the native implementation is bitwise against the production CuPy
  path, so no tolerance is needed there.
- **CPU:** the native host build's difference from the production NumPy
  path depends on the host. In fluxes and heating, relative to column scale:

  | Host | Fluxes | Heating |
  | --- | --- | --- |
  | WSL: Clang 22, NumPy 2.2.6 | ≤ 4 ulp (≤ 5.5e-16) | ≤ 2.7e-14 |
  | Colab T4 VM: g++ 13, NumPy 2.4.6 | ≤ 3,830 ulp (≤ 6.5e-14) | ≤ 3.5e-14 |

  Part of the cause is measured: NumPy sums each chunk in its own order
  (eight-way unrolled pairwise), and the canonical order is the one CuPy
  follows on the GPU. The rest, presumably the transcendental functions, is
  not isolated. Against the native CUDA build, both host builds agree
  equally (≤ 719 ulp, 5.6e-15).
- **For comparison:** the production NumPy and CuPy paths already differ
  from each other by up to 719 ulp (5.7e-15 of column scale), measured on
  WSL only.

| | A1 (recommended) | A2 | A3 |
| --- | --- | --- | --- |
| Rule | the canonical order (C) is the CPU definition too; the CPU results change by the measured amount, characterized as above | emulate NumPy's order on the CPU | keep the NumPy implementation for the CPU |
| Consequence | one definition of the arithmetic; the CPU no longer reproduces today's NumPy results bit for bit | two canonical orders, one per backend | a permanent parallel implementation |

**Needs:** the owner's ruling. It is of the same class as stage H's open
criteria and as the substrate's CPU ruling, where the G-GPU bound was
accepted.

### B. Ownership of shared native CPU infrastructure (also stage H's CPU question)

**Today:**
- the one CPU library, `tropoi.temporal._substrate_native`, is built from
  `temporal/native/build_identity.py`;
- it also exports `pt_numerics_thomas`;
- `physics` may not import `temporal` (`tests/test_layout.py`), so radiation
  cannot use that library or its identity module.

| | B1 (recommended) | B2 | B3 |
| --- | --- | --- | --- |
| Arrangement | build tooling (host flags, source digest, ABI and digest check on load) in `numerics.native`; one extension per owning layer: `tropoi.numerics._native` (Thomas, later stage H), `tropoi.physics._radiation_native`, `tropoi.temporal._substrate_native` | one shared library at the bottom with every C entry | radiation added to the substrate's library |
| Layering | each binary is owned by the layer that composes it | a bottom-layer artefact containing physics and temporal code (inverted ownership) | **violates** the layer rule |
| Digests and provenance | per library: a radiation change leaves the substrate's digest and cache alone | one digest: any native change re-identifies every run | — |
| Build | one `setup.py` entry per library | one entry | — |

B1 also answers stage H's open question: a canonical `numerics` solve gets
its CPU path in `tropoi.numerics._native`.

### C. The canonical spectral summation

Today the order of the k-term sum is set by `Radiation.chunk` = 16, which is
a memory bound, and by the array library's reduction:
- CuPy (CUB) uses an adjacent pairwise tree within each chunk;
- NumPy uses its own order;
- the chunks are then added in sequence.

**Proposal:** `numerics` defines the order as `blocked_pairwise_sum` with
blocks of 16, independent of any memory chunking.
- Every existing GPU result is reproduced bit for bit, which is measured.
- It is more accurate than a running sum: against the exact sum, mean
  0.2–0.7 ulp and max 4 ulp, against 0.7–2.6 and 15. Also measured.
- `chunk` is not part of any configuration today, so no recorded identity
  changes.

**Alternative:** a compensated sum. It is more accurate still, but it would
change every result. Not recommended.

### D. `portable.h` additions

Adding `sqrt` and `log` to `pt/portable.h` changes the substrate's build
digest:
- the CPU library has to be rebuilt;
- the device cache key changes;
- provenance shows a new digest.

The substrate's arithmetic does not change.

**Alternative:** a separate `pt/math.h`. The portability layer would then
no longer be the single owner of the libm and libdevice mapping.

**Recommended:** add the functions to `portable.h`, and record the change of
digest in R1.

### E. Scope of the native path

- Mass-fraction profiles go native as arrays (R2).
- Analytic stellar providers and gray optical-depth profiles stay in Python
  as their single definitions.
  - These are not "the Python transfer" that R3 removes. Removing it does not
    remove them.
  - The Jupiter and Mars presets pair an analytic stellar provider with a
    native thermal stream. The prototype already does this, and two coverage
    cases gate it.
- Any provider with no native form is refused when the model is built, with
  an explanation, and never falls back silently. Today's prototype raises
  `NotImplementedError` in the glue.

## 4. Do the open stage H decisions block this work?

**They do not block the prototype, which is complete.**
- Radiation involves no tridiagonal solve.
- On the GPU it needs no tolerance, because it is bitwise.

**The production migration (R2) needs decisions A and B.**
- A is of the same class as stage H's arithmetic criteria.
- B is the same question as stage H's CPU path.

So these decisions can be taken once for both. Stage H's own criteria for the
boundary-layer solve remain open, and nothing here starts stage H.
