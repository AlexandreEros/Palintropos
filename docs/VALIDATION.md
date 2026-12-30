# Validation

This document collects Palintropos's current validation evidence: the Rossby–Haurwitz
backend comparison, the Williamson (1992) shallow-water suite, the Williamson-5
intercomparison against an external reference model, conservation diagnostics, the geodesic-vs-Gauss
quadrature discussion, orientation/rotation-equivalence tests, and the known
numerical risks that remain open.

> **Standing under the reproducibility policy.** The
> [Williamson suite](#williamson-1992-shallow-water-suite)'s cases 1–6 ran through the
> current framework from commands that state every input; case 7 also needs an external
> file, and the audit does not classify the suite yet. Every other result on this page
> is historical evidence about the implementation and execution path that
> produced it. Under the [reproducibility policy](REPRODUCIBILITY.md) of
> 11 December 2026, none of those yet validates the current general
> simulator. No capsule of theirs records a fully expanded canonical invocation, and
> Held–Suarez, radiative and airless runs went through model-specific
> programs. The [audit](validation/REPRODUCIBILITY-AUDIT.md) classifies each
> claim. The current framework has not been evaluated against those
> benchmarks.

> **Reading guide.** The **Gauss latitude–longitude backend is the stronger
> quadrature reference**: tensor-product Gauss–Legendre × periodic longitude
> gives floating-point-exact analysis for band-limited fields and exact
> quadratic-product projection at the documented dimensions. The **geodesic
> backend is experimental**: its Voronoi quadrature is approximate and
> orientation-dependent, and its overresolved product grid reduces aliasing but
> is not exact dealiasing. Numbers in the tables below are *measurements* of the
> discrete solver, not analytic guarantees.

> **Provenance of the geodesic figures (added 2026-11-16).** Every geodesic
> number and figure on this page was measured when the geodesic grid was the
> implicit default and the dense basis-matrix evaluator was the only one, at
> the commits each row names. **Neither is a default any more**: new runs
> default to the Gauss lat–lon grid with the separable FFT+Legendre
> evaluator, and the `rh4` preset no longer selects geodesic. So the
> geodesic rows are **historical records, not reproducible by today's
> defaults** — `tropoi run rh4` now runs the lat–lon
> configuration. Reproducing a geodesic row means checking out the commit it
> names, or passing `--backend geodesic --resolution 4` explicitly (which
> warns, being deprecated). The figures have not been superseded by new
> measurements; they have not been re-run, and nothing here is restated as a
> current default's behavior.

## RH4 benchmark

The BVE evidence uses an Earth-like rotating sphere
(`day_hours=24`, `Ω≈7.272×10⁻⁵ s⁻¹`), `lmax=21`, tendency cut
`floor(2L/3)=14`, inviscid RK4, and the analytic Rossby–Haurwitz wavenumber-4
initial condition (`ν=K=7.848×10⁻⁶ s⁻¹`).

RH4 is intentionally a shape-preserving traveling wave, not a dramatic flow
showcase: success means that its pattern translates at the analytic phase speed
without deforming. In the tracked one-day geodesic run it moved 12.254° east
versus the analytic 12.260°, while its `(l,m)=(5,4)` amplitude changed by only
−0.031%.

### Measured benchmark results

All rows below are historical measurements on the discretizations named;
see the provenance note above for what today's defaults would run instead.

| Evidence | Exact configuration | Result |
|---|---|---|
| RH4 geodesic, 5 days | res-4 state (2,562 points), res-5 fine product grid (10,242 points), `dt=2204.08 s`, 196 steps | relative energy drift **−4.4555×10⁻⁴**; absolute-enstrophy drift **−8.46×10⁻⁵** |
| RH4 Gauss lat–lon, matched timestep | `32 × 64` state/product grid, same `dt=2204.08 s`, 196 steps | energy drift **−1.34×10⁻¹⁰**; absolute-enstrophy drift **−3.12×10⁻¹¹** |
| Transform round trip | seeded random band-limited coefficients, `L=21`; geodesic res 4 vs Gauss `32 × 64` | relative L2 residual **1.0355×10⁻²** vs **6.8418×10⁻¹⁵** |

The five-day geodesic energy number is locked by
`test_prediction_p1_5day_energy_drift`; the matched-timestep comparison and
quadrature derivation are documented in
[the lat–lon backend review](validation/latlon_backend_review.md). The
geodesic product-grid attribution and preregistered prediction are in
[the R-3 characterization](validation/r3_characterization.md).

The single most important line of this table is the **transform round trip**:
under the same band-limited input the Gauss backend is exact to floating point
(`≈7×10⁻¹⁵`) while the geodesic backend carries a `≈1×10⁻²` residual. Everything
downstream inherits that gap.

![Geodesic and Gauss lat–lon RH4 comparison](assets/rh4_geodesic_vs_latlon.png)

*One-day RH4 visual/backend comparison, commit `4a840226`. Geodesic run
`20260713T022542Z_rh4_rot24h_r4_l21_dt6h_4a840226`: res 4, fine res-5 product
grid, backend-native 40-step sequence. Lat–lon run
`20260713T022748Z_rh4_rot24h_r4_l21_dt6h_4a840226`: `32 × 64` state/product
grid, backend-native 32-step sequence. Both use `L=21`, 24 h rotation,
`ν=0`, one day, 6 h snapshots. These are not the matched-timestep five-day
numbers in the table; full manifests are preserved in
[figure provenance](assets/provenance.json).*

## Williamson (1992) shallow-water suite

All seven cases run through `tropoi run swe`, on the paper's exact sphere, at
several resolutions. The paper defines error norms and no tolerances, so these are
measurements without a verdict.
[**Report, commands and numbers**](validation/williamson-suite.md).

| Case | Compared with | At the T63 grid |
|---|---|---|
| 1. Advected cosine bell | exact | harmonics turn at −*m* u₀/*a* for every degree; the frequency error (≤ 2.6×10⁻⁶) is RK4's own |
| 2. Steady zonal flow | exact | height ℓ₂ ≤ 1.5×10⁻¹⁴ after 5 days, at four angles |
| 3. Steady compact jet | exact | height ℓ₂ 5.2×10⁻¹⁰ after 5 days; spectral convergence |
| 4. Forced translating low | exact | height ℓ₂ 2.2×10⁻⁴ and 2.4×10⁻⁴ after 5 days; about 10⁻⁸ or less at L95 |
| 5. Isolated mountain | MRI-JMA | see the next section; reproduced from composed inputs |
| 6. Rossby–Haurwitz wave | MRI-JMA | within the reference's own spread to day 6; not converged after day 7 |
| 7. Analysed 500 hPa state | NCAR T42 | 1.39 m rms at day 1; no external reference after that |

## Williamson test case 5 — MRI-JMA intercomparison

The strongest **shallow-water** evidence is an external intercomparison:
Williamson et al. (1992) test case 5 (zonal flow over the canonical conical
mountain) run against the high-resolution MRI-JMA reference solution archived
with Yoshimura (2022). Full report, provenance, figures, and machine-readable
receipts:
[**Williamson 5 vs MRI-JMA, 2026-07-30**](validation/williamson5_mri_2026-07-30.md).

Accepted result, at commit `668e6c9a` with a clean worktree, on the Gauss
lat–lon backend, inviscid and with no hyperdiffusion:

| Evidence | T42 (`64 × 128`, `l_max=42`) | T63 (`96 × 192`, `l_max=63`) |
|---|---|---|
| Day-zero physical contract (declared in advance) | **passed** | **passed** |
| Day-0 free-surface difference, `max abs` / rel L2 | `0.011 m` / `1.44×10⁻⁶` | `0.0065 m` / `8.37×10⁻⁷` |
| Day-0 wind difference, `max abs` | `2.60×10⁻⁵ m/s` | `2.72×10⁻⁵ m/s` |
| 15-day integration | completed, 2363 steps | completed, 3535 steps |
| Relative mass drift over 15 days | `0.0` (bit-identical) | `0.0` (bit-identical) |
| Relative energy drift over 15 days | `+3.36×10⁻⁷` | `−7.92×10⁻⁷` |
| Day-15 free-surface difference, wRMS / rel L2 | `5.57 m` / `9.87×10⁻⁴` | `4.67 m` / `8.28×10⁻⁴` |
| Day-15 zonal-wind difference, wRMS | `0.44 m/s` | `0.21 m/s` |

Reading these numbers correctly matters:

- The reference is **another discrete model**, not an analytic solution. These
  are model-to-model differences, not Palintropos's error.
- The raw `layer_depth` difference is much larger (`87 m` / `36 m` peak) and is
  **dominated by terrain representation** — Palintropos carries a band-limited cone,
  the reference an analytic one. Removing that static term returns the
  free-surface difference *identically* (verified to `9×10⁻¹³ m`), so the
  free-surface rows above are the dynamical comparison.
- **No convergence order is claimed**: two truncations cannot measure a rate.
  Wind agreement improves with resolution (factor ≈2 in wRMS from T42 to T63)
  more strongly than height agreement (factor ≈1.2); the report explains why
  and treats it as an observation, not a defect.

The full generated evidence — run capsules, per-step diagnostics and field
packages — is mirrored externally rather than committed; checksums are tracked in
[`validation/williamson5_mri_2026-07-30/CHECKSUMS.txt`](validation/williamson5_mri_2026-07-30/CHECKSUMS.txt).

## Dry PE and Held–Suarez

The dry PE tests cover hydrostatic/continuity/vertical-exchange identities,
nonlinear assembly, rest/BVE reduction, semi-implicit normal modes and
terrain balance. [PE formulation](../src/tropoi/temporal/tendencies/PRIMITIVE_EQUATIONS.md)
links their owning tests. These local identities and short experiments do
not establish arbitrary-terrain accuracy or global energy conservation.

The 1200-day **T42L20 Held–Suarez production run 002**, solver `a52ea20`,
centred damping at 720 s, passed the predeclared implementation (A), stable
execution (B) and matched-Dinosaur climate (C) tiers. Maximum relative mass
drift was 2.016e-6 against B2's 1e-3 limit; zonal-wind correlation was
0.9955, RMSE 0.90 m/s. Run 001 remains **B FAIL** because lagged damping
leaked mass. [Completed results](held_suarez/STATUS.md),
[criteria](held_suarez/ACCEPTANCE.md), [protocol](held_suarez/PROTOCOL.md)
and [reference configuration](held_suarez/REFERENCE_CONFIG.json) define
the claim. This is a dry forced benchmark, not general planetary-climate
validation or evidence of implemented radiative heating. Run 002 was
executed by the benchmark-specific Held–Suarez driver, so under the
[reproducibility policy](REPRODUCIBILITY.md) its verdicts document that
driver and do not validate the general PE simulator.

## Terrain and saved-state visualization

[Validation records](validation/README.md) retain the MOLA rest test,
Mars perturbation/timestep comparison, saved-atmosphere playback and
derived-surface measurements. Visualizations reconstruct saved states;
interpolation, quantization and browser parity checks do not validate the
physical climate. The [climate figure recipe](../src/tropoi/representation/visual/HELD_SUAREZ_CLIMATE.md)
describes sampling and agreement with production statistics.

## Conservation diagnostics and analytic guarantees

- On the continuous inviscid, unforced BVE, kinetic energy, circulation, and
  absolute enstrophy are invariants; RH4 is an analytic traveling solution.
- The spectral Laplacian/inverse use the analytic eigenvalues
  `−l(l+1)/R²`; the `l=0` tendency is explicitly zeroed.
- The Gauss state and quadratic-product transforms have exactness envelopes for
  band-limited inputs, up to floating-point error (see
  [ARCHITECTURE.md](ARCHITECTURE.md#nonlinear-product-quadrature)).
- Classical RK4 is fourth-order for sufficiently smooth solutions, but it does
  not analytically conserve the BVE invariants.

These mathematical properties do not automatically transfer to the whole
discrete geodesic solver. The tables report measurements, not guarantees.

The authoritative per-run conservation record is
`diagnostics/timeseries.csv` in each capsule — one flushed row per accepted
step, including energy, relative and absolute enstrophy, circulation, CFL,
high-degree content, and periodic transform residuals. The viewer summary image
is for visual inspection only and is not the scientific invariant record.

## Geodesic vs Gauss lat–lon

The two backends produce the same `(l,m)` coefficient layout and enter the BVE
through the same `SphericalGridBackend`, so a run can be reproduced on either
grid. Keeping both exposes grid-orientation and quadrature errors that a single
implementation could hide.

- The **Gauss lat–lon backend** is the mathematically controlled reference.
  Tensor-product Gauss–Legendre × periodic-longitude quadrature gives
  floating-point-exact analysis for adequately band-limited fields and exact
  quadratic-product projection at the documented dimensions. It is also much
  faster and smaller at the present dense-transform resolutions.
- The **geodesic backend** exercises arbitrary point-set transforms on a
  quasi-uniform icosahedral mesh. It is the path toward geometry-independent
  spherical numerics and avoids the pole concentration of a structured grid, but
  its Voronoi quadrature is approximate and orientation-dependent.

For the quadrature dimensions that make the Gauss product projection exact, and
the overresolved geodesic co-grid that only approximates it, see
[ARCHITECTURE.md § Nonlinear product quadrature](ARCHITECTURE.md#nonlinear-product-quadrature).

## Orientation and rotation-equivalence tests

The non-rotating control asks whether the geodesic discretization treats rigidly
rotated initial conditions alike. With `Ω=0`, the continuous equations have no
preferred axis, and these antipodal vortex pairs are nearly steady, so any
measured drift difference between orientations is pure grid-orientation
sensitivity.

![Rotation-equivalent two-vortex runs](assets/two_vortices_rotation_comparison.png)

*Three one-day, non-rotating geodesic runs at commit `4a840226`: res 4,
`L=21`, fine res-5 product grid, inviscid, 12 h snapshots, antipodal Gaussian
vortices of amplitude `±5×10⁻⁵ s⁻¹` and width 10°. Positive centers and run IDs:
north pole — `20260713T024849Z_two-vortices-north-pole_norot_r4_l21_dt12h_4a840226`;
`0°N, 0°E` — `20260713T024900Z_two-vortices-equator-0e_norot_r4_l21_dt12h_4a840226`;
`0°N, 90°E` — `20260713T024914Z_two-vortices-equator-90e_norot_r4_l21_dt12h_4a840226`.
The non-rotating configuration makes the three initial conditions physically
equivalent under rigid rotations; measured drift differences expose residual
grid-orientation sensitivity. Exact centers, configs, commits, and dirty flags
are in [figure provenance](assets/provenance.json).*

Turning on a 24-hour planetary rotation changes the question. The polar axis now
has physical meaning: only longitude rotations remain equivalent, while a
pattern rotated from the pole to the equator encounters a different planetary-
vorticity gradient. In the BVE this Coriolis influence enters through absolute
vorticity `q = ζ + f`, with `f = 2Ω sin φ`; its meridional gradient is the
classical beta effect. Wind is diagnosed from the evolving streamfunction, so
the streamlines below show how the resulting circulation changes direction and
structure.

![Wind streamlines for rotated vortex pairs on a rotating planet](assets/two_vortices_rotating_streamlines.png)

*Initial and five-day wind streamlines on a 24-hour rotating sphere; color is
physical wind speed. The pole-aligned pair remains almost axisymmetric, while
the equatorial pairs develop strongly reorganized flow. The `0°E` and `90°E`
cases remain longitude-shifted counterparts, as axial rotation preserves
longitude symmetry. All runs use commit `4a840226`, geodesic res 4, `L=21`, a
fine res-5 product grid, `ν=0`, and daily snapshots. Run IDs: north pole —
`20260713T044006Z_two-vortices-north-pole_rot24h_r4_l21_dt24h_4a840226`;
`0°N, 0°E` —
`20260713T044027Z_two-vortices-equator-0e_rot24h_r4_l21_dt24h_4a840226`;
`0°N, 90°E` —
`20260713T044053Z_two-vortices-equator-90e_rot24h_r4_l21_dt24h_4a840226`.
The displayed invariant drifts make this a qualitative Coriolis/beta-effect
comparison rather than a conservation benchmark; exact manifests are in
[figure provenance](assets/provenance.json).*

## Remaining limits and test environments

[Current limitations](KNOWN_LIMITATIONS.md) covers the geodesic quadrature,
state/tendency band mismatch, timestep restrictions, PE mass drift and
scientific claims still unsupported. Fixed defects are covered by current
regression tests rather than a surviving severity-ranked audit.

CPU CI runs configuration, storage, host reconstruction, provenance,
visualization and architecture checks without CuPy. CUDA numerical tests
skip there; CPU passes are not evidence that GPU numerics ran. The
[architecture test instructions](ARCHITECTURE.md#tests) distinguish routine
regression, long convergence tests and release checks.
