# Measured results: GPU viewer

These are the measurements behind `tropoi viewer`, taken 20–28 Dec 2026.
The raw outputs are in [`results/`](results/), and every number below
comes from those files.

All comparison numbers are diagnostics. No acceptance criterion has been
approved for this tool, so nothing here is a pass or fail verdict.

## Setup

**Device.** NVIDIA GeForce MX110 (2 GiB) under WSL2/WSLg, CuPy 13.4.1,
Python 3.13 (`~/.venvs/ben2-viewer`).

**Display.** Mesa's D3D12 driver. WSL2 has no CUDA–OpenGL interop, so each
frame goes from the GPU to pinned host memory and then to an OpenGL texture.

**Test archives.** Archives are found generically, and these five were
compared with the Viewer:

| Archive | Model | Resolution | Saved states used |
|---|---|---|---|
| `runs/colab-mirror/runs/hs-T42L20-public-001` | PE (Held–Suarez) | T42, 20 levels | 5 |
| `docs/runs/20261027T175327Z_orographic-thermal-wave_…` | PE | L = 21, 4 levels | 8 |
| `docs/runs/20260730T011700Z_williamson5_…` | SWE | L = 63 | 8 |
| `docs/runs/20260713T022748Z_rh4_…` | BVE (latitude–longitude) | L = 21 | 8 |
| `runs/ben2-976/mirror/out-spongeC/dev-thai-ben2-ck-layer-linear-sand-9899fb49` (Ben 2 run C) | PE | L = 22, 40 levels | 12; 96; all 960 for benchmarks |

Ben 2 run C holds 960 saved states × 121 rows on the device: 245 MiB,
loaded in 0.9–2.7 s.

**Code revisions.**

- The [display benchmark](#display-modes) was produced with a533bb2, next to
  75136b3 as its baseline.
- The [range reductions](#reductions-over-part-of-a-coordinate) were measured
  and checked with 857718a.
- [Vertical means, pₛ weights, bands and spectra](#vertical-means-ps-weights-bands-and-spectra)
  were measured and checked on branch `experiment/spectral-gpu-viewer-spectra`,
  next to 985d402 as its baseline.
- All other benchmark, comparison and window results are from the code of
  75136b3 (`compare.py` then gained the Viewer revision). a533bb2 does not
  change how a selection is evaluated: repeating the comparison on the three
  small archives with 8 saved states gave the same maximum and rms
  differences, bit for bit, on all 200 selections
  ([`display-compare-small.jsonl`](results/display-compare-small.jsonl)).
- The comparison files named `compare-*.jsonl` were produced against the
  Viewer of `main` at 5437fdd, with a clean `src/`.
- The `viewer-e1194e5-*` files are the same comparison against branch
  `fix/viewer-conductive-archives` (e1194e5). That branch changes the
  Viewer's manifest, selection and quantity modules.
- The two Viewer revisions gave identical results on all 436 selections.

## Comparison with the Viewer

The same role assignments were run through `ViewerSession.select` (CPU,
float64, unchanged) and through the GPU engine, using the Viewer payload's
own sample points. There were 16 perspectives per quantity: maps, time
means and maxima, Hovmöller diagrams, time × latitude, meridional and
zonal sections, time–height diagrams, profiles, zonal means and maxima,
area-mean time–height diagrams, and a time-mean zonal mean.

Files: [`compare-small.jsonl`](results/compare-small.jsonl),
[`compare-ben2.jsonl`](results/compare-ben2.jsonl), and
[`viewer-e1194e5-*`](results/).

| | Result |
|---|---|
| Selections | 436 (5 archives; every quantity both paths offer) |
| Shape mismatches | 0 |
| NaN-mask disagreements | 0 |
| Max \|Δ\| / max \|value\|: temperature, ζ, δ, φ, layer depth | ≤ 9.9e-7 |
| Same, for p, ρ, pₛ | ≤ 7.2e-6 |
| Same, for u, v, \|V\| | ≤ 6.8e-4; for the PE and SWE archives the largest differences are at the clipped poles (±90°); BVE Rossby–Haurwitz ≤ 5.1e-7 |
| Selections that are zero analytically | 6 (global means of ζ and δ; zonal-mean v of a non-divergent BVE run); absolute \|Δ\| ≤ 3.7e-13 |
| Viewer time per selection | 0.01–15.6 s |
| GPU time per selection (cold, no reused stages) | 1.8–99 ms |

**Wind differences at the poles.** Away from the poles the winds agree to
about 1e-6 relative, and rms differences are about 2.5e-5 m s⁻¹ (HS).

At the poles the Viewer's rule clips latitude to ±(90 − 1e-5)°, where
1/cos φ ≈ 6e6. The GPU uses ∂P/∂φ and P / cos φ tables computed in double
precision but stored and summed in float32.

Against the host float64 wind synthesis at interior latitudes, the GPU u
and v differ by ≤ 1.6e-6 m s⁻¹.

**Larger window.** In
[`viewer-e1194e5-compare-ben2-w96.jsonl`](results/viewer-e1194e5-compare-ben2-w96.jsonl),
7 time perspectives × 2 quantities were run over 96 saved states of Ben 2.

- Temperature: ≤ 8.9e-7.
- Wind speed: ≤ 4.8e-4, at the poles.
- The Viewer took 21–150 s per selection, the GPU 2–61 ms.
- This run predates the final choice of wind Legendre kernel. The kernel
  choice changes only the summation order, not the arithmetic.

**Refusals.** No selection in the comparison set was refused. In a
separate check, both paths refused the same two selections, for the same
stated reasons:

- a vertical mean (no approved mass weighting);
- a latitude mean on a geodesic BVE archive (no Gaussian quadrature).

**Time chunks.** Evaluation over all 960 states with 1 MiB time chunks was
compared with single-chunk evaluation, on 21 selections (temperature, u,
wind speed; time max, mean and min, time axes, area means). The results
were bit-identical except a time-mean wind-speed map, which differs by
5.9e-7 relative (summation order). This check was run in a scratch script,
not by the tool.

**Not compared.**

- Time blending between saved states: the Viewer has no counterpart.
- Pixel-resolution axes: the comparison used the Viewer's 2° mesh points.
- Rendering and colour mapping.

## Elevation, geopotential and surface pressure

Measured 24 Dec 2026 on two capsules of `main` at b1848ae: Williamson 5 (SWE, L = 63, 361 hourly
states) and Ben 2 days 915–976 (PE, L = 22, 40 levels, 245 states), and on the orographic
thermal-wave run for terrain. `run.sh fields` compares the engine with the host's
double-precision synthesis of the same stored coefficients
([`fields-check.txt`](results/fields-check.txt)); `run.sh compare` with Viewer 3.1
([`fields-compare-w5.jsonl`](results/fields-compare-w5.jsonl),
[`fields-compare-ben2.jsonl`](results/fields-compare-ben2.jsonl)).

| Field | Archive | Largest difference | Field range |
|---|---|---|---|
| Elevation | W5 | 0.0007 m | −11 to 1807 m |
| Elevation (prepared terrain) | orographic | 0.0033 m | −7791 to 8416 m |
| Φ, free surface | W5 | 0.013 m² s⁻² | 48 953 to 58 445 m² s⁻² |
| Φ, σ levels and between them | Ben 2 | 0.29 m² s⁻² (top level) | 1070 to 446 753 m² s⁻² |
| ln(pₛ / Pa), as stored | Ben 2 | 6 × 10⁻⁶ | 11.46 to 11.54 |
| pₛ | Ben 2 | 0.75 Pa | 95 045 to 102 284 Pa |
| ψ | W5 | 66 m² s⁻¹ | ± 1.2 × 10⁸ m² s⁻¹ |
| χ | Ben 2 | 10 m² s⁻¹ | −3.0 to 2.3 × 10⁷ m² s⁻¹ |

These are the rounding of float32.

**The initial free surface of Williamson 5.** The published surface is
η = h₀ − (C/g) sin²φ, C = aΩu₀ + u₀²/2: a mean and one zonal mode. In the first saved state,
φ′ + g hₛ has that mode with C/g = 967.94 m, which gives Ω = 7.292 × 10⁻⁵ s⁻¹, and everything
else is at most 9 × 10⁻⁶ m. The surface stands 5960 m high at the equator and 4992 m at the poles.
At the summit it is 5718.0 m, the same as 180° away, while the layer is 3821 m thick there and
5718 m on the other side. So Φ shows the equatorial bulge without the mountain, and the layer thickness
shows the mountain.

**Existing displays.** Two interleaved window runs of `main` (da5d9e3) and of this change, 150 frames
each on Ben 2, gave medians of 11.6 / 10.9 ms and 10.6 / 10.7 ms for the temperature map, 11.2 /
10.7 and 10.6 / 10.9 ms for the zonal mean, and 16.8 / 15.4 and 14.0 / 12.9 ms for contours.

## Lines over the maps

Measured 24 Dec 2026 on the same two capsules.

![The five kinds of lines on Ben 2, and geopotential height on Williamson 5, in the window](results/lines-maps.jpg)

![Williamson 5: wind speed, vorticity, divergence and geopotential with their lines](results/lines-maps-w5.jpg)

**Against the host** ([`lines-check.txt`](results/lines-check.txt), `run.sh overlays`, last saved
state, σ level 13 on Ben 2, longitude on x and on y). What the kernels drew is read back and compared
with the double-precision synthesis of the same coefficients:

| Drawn | Compared with | Median | 99 % below | Largest |
|---|---|---|---|---|
| Labels of ψ, Φ/g and pₛ contours | the field there, in intervals | 0.005–0.014 | 0.049 | 0.056 |
| Arrows on ψ contours | the rotational wind | 0.003–0.026° | 0.27° | 0.29° |
| Streamlines of the full wind (500 segments) | the wind at their middle | 0.01–0.02° | 0.37° | 2.8° |
| Streamlines of the conservative wind (500 segments) | ∇χ at their middle | 0.03° | 2.7° | 62° |

Angles above 5° are at calm points: the 9 such segments of the conservative wind (of 2000, both capsules
and orientations) are where it is at most 0.03 of its median speed; the full wind has none. The ends of 12 lines per field were also at
most 0.05° of arc from where the globe's integrator (`sphere_streamlines`, RK4 on the sphere) passes
from the same seeds; it was sampled every 0.1°, so that is its own resolution.

**Relation to the two earlier tracers.** The Ben 2 clip (`ben2_wind_clip.py`, #151) gave the
method: short midpoint traces both ways from fixed positions, equal lengths on the map, made
again in every frame from a blended wind. The globe's (#91) gave the golden-ratio seeds and the
orientation of ψ. Two things differ from the clip: cos φ is not clamped at 0.12, which turned the
lines poleward of 83°, and a line ends where it meets a calm point instead of crossing it to and fro.

**Frame times** in the 1360 × 760 window, wind speed map, time playing, 200 frames each, alternating
([W5](results/lines-window-w5.json), [Ben 2](results/lines-window-ben2.json)):

| Capsule | Lines off, median | Streamlines on, median | Streamlines on, 99 % below |
|---|---|---|---|
| Williamson 5, L = 63 | 17.1 / 17.0 ms | 24.5 / 24.6 ms (41 FPS) | 28.4 / 28.4 ms |
| Ben 2, L = 22, 40 levels | 10.3 / 11.4 ms | 16.6 / 18.1 ms (60 / 55 FPS) | 20.5 / 25.7 ms |
| Ben 2, σ playing | | 17.2 ms (58 FPS) | 35.9 ms |

The owner's aim was 15 FPS or better (66.7 ms) on the MX110: met. With the lines off, the temperature
map took 10.9 / 11.3 ms against 11.0 / 11.5 ms before this change
([raw](results/lines-window-off.json)).

## Display modes

This compares the colour map, contours and line plots of a533bb2 with the
colour map of 75136b3 (baseline). It uses Ben 2 run C with the same window
and sweep limits, and 200 presented frames per perspective. Two rounds ran
in the order baseline, colour map, contours, because the MX110 drifts
between runs. The vertical scale was linear for a533bb2; the baseline has
only the logarithmic one.

Median frame time, round 1 / round 2 (p99 is in the files):

| Perspective (playing) | Baseline | Colour map | Contours with labels |
|---|---|---|---|
| Temperature map (time) | 10.9 / 11.0 ms | 10.8 / 10.6 ms | 12.5 / 11.8 ms |
| Time–height at a point (longitude) | 12.1 / 12.4 ms | 11.7 / 11.6 ms | 13.6 / 13.8 ms |
| Hovmöller (latitude) | 16.1 / 12.3 ms | 12.0 / 12.3 ms | 15.0 / 14.4 ms |
| Zonal mean (time) | 14.2 / 11.0 ms | 10.9 / 13.5 ms | 12.0 / 11.9 ms |
| Time × latitude zonal mean (σ) | 16.8 / 17.0 ms | 16.9 / 17.0 ms | 17.4 / 17.4 ms |
| Wind-speed meridional section (longitude) | 11.9 / 12.0 ms | 11.6 / 12.4 ms | 13.4 / 13.5 ms |

Frames over 16.7 ms, round 1 / round 2:

| Perspective (playing) | Baseline | Colour map | Contours with labels |
|---|---|---|---|
| Temperature map (time) | 0.5 / 0.0 % | 1.6 / 1.6 % | 6.9 / 4.8 % |
| Time–height at a point (longitude) | 0.0 / 5.8 % | 0.0 / 0.0 % | 2.1 / 9.5 % |
| Hovmöller (latitude) | 31.2 / 2.6 % | 3.2 / 10.1 % | 23.8 / 13.2 % |
| Zonal mean (time) | 19.0 / 0.5 % | 0.0 / 12.7 % | 0.0 / 4.8 % |
| Time × latitude zonal mean (σ) | 54.0 / 66.1 % | 59.8 / 67.7 % | 84.7 / 92.6 % |
| Wind-speed meridional section (longitude) | 12.2 / 0.0 % | 0.0 / 6.3 % | 2.6 / 5.8 % |

| Line plot (playing) | Median, round 1 / round 2 |
|---|---|
| Temperature profile (time) | 10.8 / 11.1 ms |
| Zonal-mean wind along latitude (time) | 12.0 / 11.4 ms |
| Temperature series, 960 states (longitude) | 13.1 / 13.2 ms |

- The colour map's cost did not change measurably.
- Contours added 0.4–3.0 ms to the median frame in 11 of the 12 pairs. In the
  other (zonal mean, round 2) the colour map was slower; the baseline of the
  same perspective also moved, from 14.2 to 11.0 ms, between rounds.
  Contours ran at 57–85 FPS. They push more frames past 16.7 ms, most of all
  in the time × latitude zonal mean, which was already at that limit.

The display stage alone, on an 860 × 560 plot of an already evaluated result
(median of 60, cases alternating, device time):

| Result | Colour map | Contours without labels | Contours with labels | Writing the labels (CPU) |
|---|---|---|---|---|
| Map, 860 × 560 samples | 1.02 ms | 1.92 ms | 2.49 ms | 0.84 ms (30 labels) |
| Zonal-mean section, 860 × 40 | 0.35 ms | 1.24 ms | 1.82 ms | 0.72 ms (27 labels) |
| Time–height, 960 × 40 | 0.33 ms | 1.23 ms | 1.79 ms | 0.81 ms (30 labels) |

A line plot takes 0.82 ms (profile, 40 samples) or 2.51 ms (series, 960
samples).

**Checks.** `run.sh check` passed on Ben 2 run C and on HS T42L20. It sends
clicks, keys and typed text to the window's own handlers, and compares the
contour and line kernels with NumPy references: concentric circles with a
masked strip, and a sine with a missing sample.

Files (archive labels shortened to repository-relative paths):
[`display-window-*.json`](results/),
[`display-stage.json`](results/display-stage.json). Screenshots are
`results/display-*.png`.

## Reductions over part of a coordinate

From 857718a, a mean, minimum or maximum of σ, latitude or longitude can
cover part of the coordinate. The Viewer has no such rule, so nothing here
compares with the Viewer.

**Reference.** `run.sh check` evaluates the field with the reduced
coordinate as an axis at its native nodes and reduces the same samples on
the host. It does this for temperature (a folded scalar), u (folded,
through the wind tables) and wind speed (expanded). On the last saved
state at σ = 0.5, max |GPU − host| / max |host|:

| Reduction | Ben 2 run C (64 × 32 grid) | HS T42L20 (128 × 64 grid) |
|---|---|---|
| Temperature, longitude mean, night side 90° → −90° E | 5.4e-7 (33 columns) | 6.3e-7 (65 columns) |
| Temperature, longitude mean, day side −90° → 90° E | 5.4e-7 | 5.7e-7 |
| Temperature, latitude mean 0–90° N | 5.0e-7 (16 rows) | 5.1e-7 (32 rows) |
| u, longitude mean, night side | 3.6e-7 | 4.2e-7 |
| u, longitude mean, day side | 2.7e-7 | 4.1e-7 |
| u, latitude mean 0–90° N | 2.5e-7 | 4.6e-7 |
| Wind speed, longitude mean, night side | 1.1e-7 | 1.2e-7 |
| Wind speed, longitude mean, day side | 6.6e-8 | 1.6e-7 |
| Wind speed, latitude mean 0–90° N | 1.4e-7 | 1.6e-7 |

- Minima and maxima over the same longitude ranges, and a maximum over a σ
  range, equalled the host's exactly.
- The whole circle given as a range equalled the zonal mean bit for bit.
- An empty range was refused.
- Both sides include the two columns on the terminators (±90°), so day and
  night together count 66 of 64 columns.
- Without a range, evaluation is unchanged. The comparison with the Viewer on
  the three small archives, repeated at 857718a, gave the same maximum and rms
  differences, bit for bit, on all 200 selections
  ([`range-compare-small.jsonl`](results/range-compare-small.jsonl)).

**Cost.** On the whole circle, a longitude mean keeps only the m = 0 terms.
On part of it every order survives. Summing all of them in the Legendre
kernel took 45 ms per frame for the time × latitude temperature plot below
(95 ms for u), against 4.7 ms for the zonal mean. Folding each order's mean
phase into the coefficients reduces it to real matrix products: 1.5 ms
(3.2 ms for u). One cold evaluation of 960 states at a fixed σ, device time:

| Stage | Zonal mean | Night side, all orders in the kernel | Night side, matrix products |
|---|---|---|---|
| Legendre, temperature | 4.7 ms | 44.8 ms | 1.5 ms |
| Legendre, u | 9.7 ms | 94.6 ms | 3.2 ms |

Window frames on Ben 2 run C, 200 presented frames per perspective, two
rounds in a row, sweep limits, colour map. Median (p99), round 1 / round 2:

| Perspective (playing) | Zonal mean | Night side (90° → −90° E) |
|---|---|---|
| Time × latitude temperature (σ) | 16.7 (22.4) / 16.9 (28.2) ms | 13.2 (17.3) / 13.7 (20.6) ms |
| u, latitude × σ (time) | 10.7 (18.3) / 10.9 (15.8) ms | 10.5 (13.8) / 11.0 (14.2) ms |
| Wind speed, latitude × σ (time) | 15.2 (24.5) / 15.9 (24.8) ms | 17.6 (25.6) / 18.2 (25.7) ms |

- Linear quantities over part of the circle ran as fast as the zonal mean or
  faster.
- Wind speed is nonlinear, so it is synthesised on the columns in range and
  then averaged. It was 2.3–2.4 ms slower than its zonal mean, although it
  uses about half the columns. Fewer than 64 columns use the
  one-thread-per-sample Fourier kernel; this cause has not been measured
  separately.
- Frames over 16.7 ms: 2.1 / 6.9 % for the night-side time × latitude plot
  against 48.7 / 58.7 % for its zonal mean; 77.8 / 84.7 % for night-side wind
  speed against 28.0 / 37.6 %.

Files: [`range-window-1.json`](results/range-window-1.json),
[`range-window-2.json`](results/range-window-2.json). Screenshots of the
night and day sides, rendered with `run.sh png`:
[`range-night-mean.png`](results/range-night-mean.png),
[`range-day-mean.png`](results/range-day-mean.png).

## Vertical means, pₛ weights, bands and spectra

None of these exists in the Viewer, which refuses a vertical mean, so they
are checked against host references on the same native samples and against
identities of the representation (`run.sh check`). The numbers are
diagnostics; no acceptance threshold has been set.

**References.** Last saved state; max |GPU − host| / max |host| unless
stated:

| Check | Ben 2 run C | HS T42L20 |
|---|---|---|
| Δσ mean, temperature, whole column / an interval (folded) | 5.6e-7 / 6.6e-7 | 9.0e-7 / 8.7e-7 |
| Δσ mean, u (folded) | 3.4e-7 / 3.6e-7 | 7.8e-7 / 7.6e-7 |
| Δσ mean, wind speed (expanded) | 1.3e-7 / 1.4e-7 | 2.3e-7 / 2.2e-7 |
| Column mean of pressure against pₛ(a + b)/2, whole column (relative) | 1.2e-7 | 1.2e-7 |
| pₛ-weighted zonal-mean section, T / u / wind speed | 2.9e-7 / 1.8e-7 / 2.1e-7 | 2.9e-7 / 2.4e-7 / 2.4e-7 |
| pₛ-weighted night-side profile, T / u / wind speed | 1.8e-7 / 1.4e-7 / 1.1e-7 | 2.0e-7 / 1.3e-7 / 9.4e-8 |
| Band: low plus high degrees against the field, T / u / v / ζ | 8.3e-7 / 5.4e-7 / 4.1e-7 / 3.9e-7 | 8.8e-7 / 7.2e-7 / 2.8e-7 / 5.7e-7 |
| Sum of power against the Gauss-grid mean square, T / ζ / δ / ln pₛ | 1.1e-7 / 1.8e-7 / 3.6e-7 / 1.9e-7 | 3.9e-7 / 1.3e-7 / 1.3e-9 / 7.4e-8 |
| Sum of kinetic-energy power against the grid mean of ½\|V\|² | 2.3e-8 | 1.7e-7 |
| Magnitude against the stored coefficients | 2.5e-8 | 6.4e-8 |
| Phase against the stored coefficients (where \|c\| > 1e-6 of the largest) | 3.1e-5° | 3.1e-5° |
| Band n 2–9, m ≥ 1, power per degree | 1.4e-7 | 1.5e-7 |

- Gauss quadrature on the native grid is exact for the square of a
  band-limited field, so the sum of power should equal the grid mean square
  to rounding. This holds for ½|V|² too: with ψ and χ of degree ≤ L it is of
  degree ≤ 2L.
- An interval inside one layer returns that layer exactly; a band of m = 0
  equals the zonal mean exactly; the whole band is bit for bit the field
  without one; a time mean of power over 4 states equals the weighted mean
  of the 4 totals exactly (the totals range from 69 620 to 78 396 K² on HS T42L20).
- A pₛ-weighted time mean is the time mean of each state's ⟨pₛX⟩/⟨pₛ⟩:
  the zonal-mean temperature section over 4 states matches the host's to
  8.3e-8 (Ben 2) and 8.6e-8 (HS), where the states differ from their mean by
  up to 1.2e-2 and 5.8e-2.
- Refused: a vertical mean without interfaces, pₛ weights for ln pₛ itself
  or next to a horizontal maximum, an empty band, a spectrum of u, the phase
  of kinetic energy, and a sum of complex coefficients over n or m.
- The window drives the new controls (σ range drag, R, M, the pₛ button and
  P, band drag, B, D and the domain button, E, G and their buttons, order m
  played) and checks the selection and frame each produces.
- Ben 2 run C stores degree 22 as zeros (its retained truncation is 21), so
  that degree is masked on the log scale.

**Unchanged evaluation.** The comparison with the Viewer on the three small
archives, 8 saved states, gave the same maximum and rms differences, bit for
bit, on all 200 selections as at 857718a
([`spectra-compare-small.jsonl`](results/spectra-compare-small.jsonl)).

**Cost of the existing perspectives.** Interleaved runs on Ben 2 run C,
base 985d402 then this branch, twice. Window, 200 presented frames, median
(ms):

| Perspective (playing) | Base 1 | Branch 1 | Base 2 | Branch 2 |
|---|---|---|---|---|
| Map (time) | 11.7 | 12.3 | 12.0 | 12.2 |
| Time–height (longitude) | 14.3 | 13.5 | 13.5 | 14.1 |
| Hovmöller (latitude) | 16.7 | 12.9 | 13.6 | 13.8 |
| Zonal mean (time) | 13.8 | 12.9 | 15.5 | 12.2 |
| Time × latitude zonal mean (σ) | 17.1 | 17.3 | 17.3 | 18.5 |
| Meridional section (longitude) | 12.8 | 14.2 | 12.9 | 12.7 |
| Profile (time) | 11.5 | 12.3 | 11.8 | 11.3 |

The window differences change sign between rounds. Device time of evaluation alone
(sum of stages, median of 40 distinct states), base / branch, two rounds:
map 1.08 / 1.02 and 1.02 / 1.05 ms; zonal-mean u section 1.42 / 1.52 and
1.52 / 1.55 ms; time × latitude zonal T over 960 states 8.26 / 8.31 and
8.24 / 8.34 ms; meridional wind-speed section 8.53 / 8.59 and 8.84 / 8.51 ms
([`spectra-regression-*.json`](results/)). The time × latitude case is
slower on the branch in both rounds, by about 1 % (0.05–0.1 ms), consistent
with the band factor's one load and multiply per coefficient in `prepare`;
the others change sign.

**Cost of the new options.** Evaluation only (synchronized wall time, 860 ×
560 points, one coordinate stepped through distinct values; median, ms):

| Selection | Median |
|---|---|
| Map T, fixed σ (reference) | 2.22 |
| Map T, column mean / σ 0.2–0.55 mean (folded) | 2.26 / 2.21 |
| Map wind speed, vertical max (reference) | 53.7 |
| Map wind speed, column mean (expanded) | 74.5 |
| Zonal-mean u, without / with pₛ weights | 1.33 / 9.18 |
| Night-side mean T, without / with pₛ weights | 1.02 / 7.25 |
| Zonal-mean T, time mean of all 960 states, without / with pₛ weights | 12.0 / 5865 |
| Map T, band n 0–6 | 2.46 |
| Spectrum T: power against n / n × m / magnitude and phase n × m | 1.59 / 1.24 / 1.22 |
| Spectrum K: n × time (960 states) / n × σ | 7.24 / 1.86 |
| Spectrum K: time mean of 960 states of the column mean | 238 |

- A linear quantity's Δσ mean folds into the coefficients and costs nothing.
- A nonlinear one synthesises every layer in range, like a vertical
  maximum.
- pₛ weights need the field and pₛ on the full horizontal samples before the
  mean, so they cannot fold. With a time mean, every state is synthesised:
  about 6 s over 960 states. The window warns when this is selected.

Window frames, 200 presented frames, two rounds, median (p99), ms:

| Perspective (playing) | Round 1 / round 2 |
|---|---|
| Zonal mean u (time), reference | 12.2 (19.9) / 12.5 (20.9) |
| Column-mean temperature map (time) | 12.1 (18.1) / 13.5 (19.0) |
| Wind-speed map, mean over σ 0–0.3 (time) | 51.6 (63.7) / 51.2 (67.2) |
| Zonal mean u, smooth along σ (time) | 11.5 (16.2) / 12.7 (24.9) |
| Zonal mean u, pₛ weights (time) | 16.2 (22.8) / 16.3 (23.6) |
| Night-side mean T (time), reference | 12.1 (18.1) / 12.7 (19.1) |
| Night-side mean T, pₛ weights (time) | 16.4 (20.7) / 16.7 (22.0) |
| Power against degree (time) | 13.3 (18.9) / 13.9 (19.1) |
| Power n × m (σ) | 13.4 (24.5) / 14.2 (19.8) |
| Magnitude and phase n × m (time) | 13.6 (28.3) / 13.9 (21.7) |
| Kinetic energy, n × time (σ) | 17.4 (30.5) / 17.5 (23.9) |
| Kinetic energy, n × σ (time) | 13.9 (27.4) / 14.1 (20.9) |

Files: [`spectra-check-ben2.txt`](results/spectra-check-ben2.txt),
[`spectra-check-hs.txt`](results/spectra-check-hs.txt),
[`bench-options.json`](results/bench-options.json),
[`spectra-window-*.json`](results/). Screenshots are `results/spectra-*.png`.

## Window frame rates

These are the measurements of 75136b3 (colour map, logarithmic σ), and so are
the `win-*.png` screenshots.

The window was measured on Ben 2 run C: a 1360 × 760 window with an
862 × 546 plot, 400 presented frames per perspective, and colour limits in
sweep mode. Each perspective plays one fixed coordinate. The two runs were
separated by a pause.

Files: [`window.json`](results/window.json) and
[`window-2.json`](results/window-2.json). Screenshots are `results/win-*.png`.

| Perspective (playing) | Median frame, run 1 / run 2 | p99 | Frames over 16.7 ms |
|---|---|---|---|
| Temperature map (time) | 10.4 / 11.1 ms (96 / 90 FPS) | 15.3 / 15.6 ms | 0.5 / 0.3 % |
| Time–height at a point (longitude) | 14.9 / 12.9 ms (67 / 78 FPS) | 19.9 / 22.6 ms | 11.6 / 9.5 % |
| Hovmöller (latitude) | 16.0 / 12.4 ms (63 / 80 FPS) | 23.9 / 16.8 ms | 31.1 / 1.5 % |
| Zonal mean (time) | 13.6 / 11.4 ms (74 / 88 FPS) | 20.9 / 14.8 ms | 15.2 / 0.3 % |
| Time × latitude zonal mean (σ) | 16.1 / 16.9 ms (62 / 59 FPS) | 18.7 / 20.8 ms | 27.2 / 68.4 % |
| Wind-speed meridional section (longitude) | 11.4 / 12.0 ms (88 / 83 FPS) | 14.4 / 20.1 ms | 0.0 / 7.7 % |

The two runs differ by up to about 30% for the same perspective.

## Layout benchmark

The question: should the data be rearranged when the perspective changes,
or read strided every frame?

### Spectral archive

[`bench.json`](results/bench.json) has Ben 2 run C with an 860 × 560 plot.
[`bench-hs.json`](results/bench-hs.json) has HS T42L20.

Each frame is evaluated, rendered and copied to pinned host memory, with
the host synchronized. Each perspective scrubs one fixed coordinate. The
two layouts alternate within each perspective (strided, rearranged,
rearranged, strided), with 60 scrub frames per block.

- **Strided:** `A[state, row, k]` is read in place.
- **Rearranged:** the rows a quantity reads are copied into
  `Q[row, state, k]` on a perspective change.

"Change" is the first frame after a perspective change with nothing
reusable, including the copy when rearranged.

| Perspective (quantity) | Samples x × y | Change, strided | Change, rearranged (copy, extra memory) | Scrub median strided / rearranged | Scrub p99 strided / rearranged |
|---|---|---|---|---|---|
| Map: scrub time (T) | 860 × 560 | 7.3 ms | 30.8 ms (23.5 ms, 80 MiB) | 3.2 / 3.2 ms | 4.8 / 3.7 ms |
| Map: scrub σ (T) | 860 × 560 | 7.2 ms | 30.8 ms (23.6 ms, 80 MiB) | 3.1 / 3.2 ms | 3.7 / 4.8 ms |
| Zonal section, scrub latitude (T) | 860 × 40 | 3.0 ms | 26.8 ms (23.5 ms, 80 MiB) | 2.1 / 2.0 ms | 2.5 / 2.2 ms |
| Meridional section, scrub longitude (u) | 860 × 40 | 23.5 ms | 70.1 ms (46.7 ms, 161 MiB) | 3.2 / 3.2 ms | 3.5 / 5.5 ms |
| Zonal mean u, scrub time | 860 × 40 | 16.3 ms | 62.9 ms (46.7 ms, 161 MiB) | 2.7 / 2.5 ms | 2.9 / 2.8 ms |
| Zonal max \|V\|, scrub time | 860 × 40 | 34.2 ms | 79.7 ms (47.3 ms, 161 MiB) | 19.5 / 18.5 ms | 26.7 / 25.0 ms |
| Time–height at a point, scrub longitude (T) | 960 × 40 | 44.4 ms | 82.8 ms (38.2 ms, 80 MiB) | 3.5 / 3.5 ms | 4.3 / 4.1 ms |
| Time–height \|V\| at a point, scrub latitude | 960 × 40 | 115.1 ms | 254.5 ms (116.7 ms, 161 MiB) | 35.8 / 37.4 ms | 41.4 / 41.7 ms |
| Time–height area mean, scrub window end (T) | 960 × 40 | 57.2 ms | 115.8 ms (58.6 ms, 80 MiB) | 45.0 / 45.3 ms | 56.0 / 56.0 ms |
| Hovmöller, scrub latitude (T) | 860 × 960 | 11.8 ms | 70.6 ms (58.6 ms, 80 MiB) | 9.4 / 9.5 ms | 10.2 / 10.2 ms |
| Time × latitude zonal mean, scrub σ (T) | 960 × 560 | 33.7 ms | 90.8 ms (58.7 ms, 80 MiB) | 24.6 / 24.5 ms | 29.6 / 25.4 ms |
| Time-mean map, all states (folded), scrub σ (T) | 860 × 560 | 19.7 ms | 78.2 ms (58.6 ms, 80 MiB) | 10.4 / 10.2 ms | 10.8 / 11.6 ms |
| Time-mean \|V\| map, all states (expanded), scrub σ | 159 × 104 | 173.3 ms | 291.6 ms (117.0 ms, 161 MiB) | 173.2 / 165.7 ms | 186.6 / 177.0 ms |
| Vertical-max map, scrub time (T) | 783 × 510 | 93.7 ms | 167.2 ms (73.3 ms, 80 MiB) | 86.1 / 86.2 ms | 87.6 / 87.7 ms |

On these runs the rearranged layout never repaid its copy:

- Scrub medians agree within run-to-run noise, except the time-mean
  wind-speed map (173 vs 166 ms).
- Every perspective change costs 24–117 ms more when rearranged.

A frame reads at most a few coefficient rows per state, and its time goes
into synthesis and reductions, not into those reads.

### Native-grid cube

The same benchmark file has a temperature cube `T[time, level, lat, lon]`
of 960 × 40 × 32 × 64 (300 MiB), built from the archive by a complex GEMM
in 1.3 s. Each frame copies the plotted slice into a new contiguous array.

| Slice | Strided read per frame | One-time transpose | Contiguous read per frame | Break-even |
|---|---|---|---|---|
| Map (lat × lon), scrub time | 0.031 ms | none needed | 0.030 ms | — |
| Zonal section (level × lon), scrub latitude | 0.029 ms | 121.6 ms | 0.037 ms | no gain |
| Meridional section (level × lat), scrub longitude | 0.033 ms | 560.5 ms | 0.031 ms | no measurable gain |
| Time–height at a point, scrub longitude | 0.382 ms | 758.3 ms | 0.038 ms | about 2,200 frames |
| Hovmöller (time × lon), scrub latitude | 0.057 ms | 153.8 ms | 0.054 ms | no measurable gain |
| Time × latitude zonal mean, scrub level | 7.379 ms | 119.6 ms | 13.786 ms | strided faster |
| Time–height area mean, no scrub | 61.5 ms | none needed | 61.5 ms | — |

Every transpose also needs a second 300 MiB copy.

### Run-to-run variation

Absolute frame times on the MX110 varied by up to about 2× between runs of
the same code, for example time × latitude zonal-mean scrubs of 105 and
216 ms in two benchmark runs before the final kernels.

I did not find the cause. `nvidia-smi` reported the SM clock at its
1006 MHz maximum, and its throttle reasons are unavailable under WSL. The
interleaving above is there so that this drift affects both layouts
equally.

## Kernel choices measured on the MX110

All of these are recorded in `engine.py`.

**Legendre stage.** Two kernel shapes were compared back to back in one
process:

- *flat:* one thread per (row, latitude, order);
- *block:* one block per (row, latitude).

| Case | Flat | Block |
|---|---|---|
| Scalar quantities | equal or faster | — |
| Time × latitude zonal mean (only m = 0 needed) | 4.5 ms | 28.6 ms |
| Wind, most cases | 20–30% slower | faster |
| Time × latitude zonal-mean wind speed | 62 ms | 79 ms |

Default: flat for scalars, block for winds.

**Fourier stage.** It uses one thread per longitude column, with phases in
registers. Below 64 columns it switches to one thread per (row, column),
because a fixed longitude or a longitude mean would otherwise leave most
of each block idle. The intermediate is sized to the orders that survive
the longitude stage: only m = 0 after a longitude mean.

**Host side.** Two changes cut the host cost of a map frame from 8.0 ms to
under 3 ms:

- the small per-frame arrays go to the device in one pinned asynchronous
  copy;
- min and max use reduction kernels that never synchronize the host,
  instead of `cupy.nanmin` and `cupy.nanmax`.

## Known limitations

**Quantities not evaluated.** See the
[guide](../../src/tropoi/representation/visual/gpu_viewer/README.md#what-it-does-not-cover).

**Differences from the Viewer.**

- Latitude and longitude axes are sampled at pixel resolution (up to 16 M
  samples per frame), not on the 2° mesh.
- Fixed points do not snap to native nodes by default.
- Optional time blending (I).
- The SWE dry mask is not applied.
- Contours interpolate linearly between samples, and signed colours stay
  centred on zero under asymmetric limits.

**Display.**

- On the linear scale, Ben 2's upper levels share a few pixels at the top of
  the plot; the logarithmic scale separates them.
- Contour labels are placed per tile, so small or tightly packed contours can
  go unlabelled, and labels can jump between frames during playback. The
  colour bar always shows the levels, every few when they are dense.

**Numerics.**

- Everything is float32. The winds at the clipped poles differ from the
  Viewer by up to 6.8e-4 of the field's largest value.
- A vertical mean is Δσ-weighted between the archive's interfaces, an
  extension the Viewer does not have; archives without interfaces refuse it.
- Ranges use whole native samples. On Ben 2's 64 columns a longitude range
  moves in 5.6° steps, so a range end between two columns decides whether
  one of them is included.

**Slow perspectives on the MX110.** These run well under 60 FPS:

| Perspective | Frame time |
|---|---|
| Time-mean wind-speed map over all states (expanded, not folded) | about 170 ms |
| Vertical-max map | about 86 ms |
| Area-mean time–height | about 45 ms |
| Wind-speed map, vertical mean (expanded) | about 51 ms |
| Any pₛ-weighted time mean over all states | about 6 s |
| Time–height wind speed at a point | about 36 ms |

**Platform.**

- GPU memory: the archive must fit in device memory next to a working set
  bounded by a 256 MiB cache and 96 MiB time chunks. Ben 2 run C (245 MiB)
  fits on a 2 GiB MX110.
- A frame can stay unfinished for good while another viewer runs, on a card that is neither full nor busy
  ([below](#a-full-card-and-frames-that-never-finish-174)); the cause is not known.
- Tested only on the MX110, under WSLg and on Windows. A machine with CUDA–OpenGL interop
  could skip the host round trip, but this code does not use interop.

**Tests.** CI has no GPU: it covers finding and filtering runs and the
command's refusals, not the kernels or the window.

## The window layout of #159

The same Ben 2 capsule on the MX110 under WSL, the 1360 × 760 window, 120 frames per
perspective, before (054e188) and after (25f3cbb) in turn, twice each. The plot went from
862 × 558 to 948 × 474 pixels (7 % fewer), so the two sides do not draw the same image.
Raw figures: [`layout-159.json`](results/layout-159.json).

| Perspective | Before: medians (ms) | p99 | After: medians (ms) | p99 |
|---|---|---|---|---|
| `map_play_time` | 11.3 / 11.2 | 17.2 | 11.6 / 11.4 | 20.6 |
| `vorticity_map_play_time` | 11.3 / 11.9 | 28.4 | 11.5 / 11.8 | 21.9 |
| `wind_speed_map_play_time` | 11.7 / 11.7 | 20.1 | 12.1 / 12.7 | 25.6 |
| `geopotential_map_play_time` | 11.6 / 12.8 | 17.7 | 14.2 / 12.0 | 23.5 |
| `time_height_play_longitude` | 12.6 / 12.3 | 21.0 | 12.9 / 13.8 | 26.0 |
| `zonal_mean_play_time` | 11.4 / 13.2 | 16.9 | 11.8 / 12.4 | 25.8 |
| `profile_play_time` | 11.2 / 14.0 | 18.7 | 11.8 / 13.6 | 20.9 |
| `time_lat_night_mean_play_sigma` | 12.4 / 16.0 | 18.8 | 12.4 / 12.2 | 19.5 |
| `power_vs_degree_play_time` | 12.7 / 15.6 | 19.9 | 13.8 / 13.7 | 21.9 |
| `phase_triangle_play_time` | 15.3 / 15.6 | 19.4 | 13.2 / 12.7 | 21.5 |
| `map_play_time+contours` | 18.3 / 17.0 | 22.4 | 13.3 / 13.5 | 19.5 |
| `vorticity_map_play_time+lines` | 16.8 / 16.8 | 30.5 | 16.4 / 16.6 | 24.3 |
| `wind_speed_map_play_time+lines` | 17.0 / 18.3 | 25.0 | 17.8 / 16.4 | 24.7 |

Most medians agree within the scatter of the two repeats. Filled contours are faster. The
99th percentile is higher after on most plots without lines or contours: drawing the retained
text takes a little longer (`gl_draw` median 0.8–1.0 ms against 0.5–0.7), and frames that change
the texts update more of them (`ui_update` 90th percentile, median over the perspectives:
1.7 ms before, 5.1 after).

## Logarithmic spectra and the cascade of #162

The Ben 2 capsule on the MX110 under WSL, the 1360 × 760 window, 300 frames per perspective,
main (b967fa5) and the change (740dc35) in turn, twice each. The cascade was new, so main has no
figure for it. Raw output: [`cascade-162.txt`](results/cascade-162.txt).

| Perspective | Before: medians (ms) | Frames over 16.7 ms | After: medians (ms) | Frames over 16.7 ms |
|---|---|---|---|---|
| `map_play_time` | 11.7 / 11.3 | 9 / 6 % | 11.5 / 11.4 | 9 / 8 % |
| `power_vs_degree_play_time` | 15.8 / 16.1 | 35 / 41 % | 16.0 / 15.8 | 36 / 34 % |
| `power_triangle_play_sigma` | 16.2 / 16.3 | 37 / 41 % | 16.9 / 16.8 | 61 / 54 % |
| `energy_by_degree_play_time` | | | 21.1 / 20.4 | 99 / 98 % |
| `energy_by_degree_play_sigma` | | | 31.0 / 31.2 | 100 / 100 % |
| `energy_by_degree_play_time`, Williamson 5 | | | 22.0 / 22.2 | 98 / 98 % |

The map and the power by degree did not change. The triangle is about 0.6 ms slower in both pairs,
and since it was already near 16.7 ms, more of its frames now miss it. The cascade runs at 45 to
49 frames per second while time plays, and at 32 while σ plays.

## Surfaces of constant pressure (#163)

`run.sh surfaces` compares the engine with
[`pe_surfaces.py`](../../src/tropoi/representation/diagnostics/pe_surfaces.py), in double precision on
the CPU, at nine pressures of the first and last saved states. The expected difference is the engine's own
error on the native levels plus its error in ln pₛ times the steepest slope between two levels.
Raw output, with the frame times below: [`pressure-163.txt`](results/pressure-163.txt).

| Largest difference | THAI Ben 2, L22, 40 levels | Expected up to | Orographic wave, L21, 4 levels | Expected up to |
|---|---|---|---|---|
| Temperature (K) | 0.0031 | 0.0039 | 0.00011 | 0.00011 |
| Geopotential (m² s⁻²) | 0.54 | 0.74 | 0.13 | 0.15 |
| Eastward wind (m s⁻¹) | 0.0020 | 0.0032 | 0.000008 | 0.000013 |
| Northward wind (m s⁻¹) | 0.0014 | 0.0035 | 0.000006 | 0.000012 |

Both kinds of mask are the reference's, sample by sample, on the orographic wave. On Ben 2 one or two of about
340 000 samples per state differ, all within 10⁻⁶ in ln σ of the limit, which is less than the
engine's error in ln pₛ (7 × 10⁻⁶). Means over time and longitude, interpolated first, agree within
0.0013 K.

Frame times on Ben 2, in the 1360 × 760 window on the MX110 under WSL; 250 frames per perspective
twice, and 200 frames once for the means:

| Perspective | Medians (ms) | Frames over 16.7 ms |
|---|---|---|
| `map_play_time` (σ, to compare) | 12.6 / 12.0 | 14 / 15 % |
| `map_on_pressure_play_time` | 15.6 / 14.4 | 34 / 23 % |
| `map_on_pressure_play_pressure` | 18.6 / 15.4 | 90 / 32 % |
| `wind_speed_on_pressure_play_pressure` | 17.8 / 17.0 | 72 / 57 % |
| `geopotential_on_pressure_play_time` | 17.4 / 17.7 | 74 / 65 % |
| `geopotential_on_pressure_play_time+lines` | 20.9 / 19.7 | 100 / 99 % |
| `zonal_mean_play_time` (σ, to compare) | 12.7 | 20 % |
| `zonal_mean_on_pressure_play_time` | 89 | 100 % |
| `time_mean_on_pressure_play_pressure` | 74 | 100 % |

A map on pressure costs 2 to 6 ms more than on σ. The means run at 11 to 13 frames per second,
because every sample of the reduced coordinate is interpolated before the average.

## Surfaces of constant geopotential height (#165)

The same comparison at nine heights of the first and last saved states. The expected difference is the
engine's own error on the native levels plus its error in the geopotential of the levels (0.32 m² s⁻² on
Ben 2, 0.04 on the orographic wave) times the steepest slope between two levels.
Raw output, with the frame times below: [`height-165.txt`](results/height-165.txt).

| Largest difference | THAI Ben 2, L22, 40 levels | Expected up to | Orographic wave, L21, 4 levels | Expected up to |
|---|---|---|---|---|
| Temperature (K) | 0.00016 | 0.0041 | 0.000113 | 0.000110 |
| Pressure (Pa) | 0.72 | 1.7 | 0.0021 | 0.0039 |
| Eastward wind (m s⁻¹) | 0.00029 | 0.0034 | 0.000001 | 0.000006 |
| Northward wind (m s⁻¹) | 0.00023 | 0.0031 | 0.000001 | 0.000006 |

The temperature of the orographic wave exceeds the expected figure by 0.000003 K. That figure leaves out the rounding
of the interpolation itself, and neighbouring single-precision numbers near 250 K are 0.000015 K apart.

At most one mask per state and field differs from the reference: a sample exactly on a limit, since some of the
heights were chosen to be the extremes of a level. A zonal-mean section agrees within 0.0001 K, every mask included.

Frame times on Ben 2 as above; 200 frames per perspective twice, and 80 frames once for the means:

| Perspective | Medians (ms) | Frames over 16.7 ms |
|---|---|---|
| `map_play_time` (σ, to compare) | 12.2 / 12.1 | 13 / 13 % |
| `map_on_height_play_time` | 18.5 / 18.6 | 91 / 96 % |
| `map_on_height_play_height` | 17.6 / 17.5 | 74 / 71 % |
| `wind_speed_on_height_play_height` | 20.0 / 19.7 | 94 / 92 % |
| `pressure_on_height_play_time` | 17.4 / 17.2 | 80 / 70 % |
| `pressure_on_height_play_time+lines` | 20.8 / 20.9 | 100 / 100 % |
| `zonal_mean_on_height_play_time` | 113 | 100 % |
| `time_mean_on_height_play_height` | 58 | 100 % |

A map at a height costs 5 to 8 ms more than on σ. The first change to height reads the geopotential of every
level in every state: 0.08 s for these 25 states, 0.42 s for a Ben 2 run of 145 and 0.68 s for one of 245.

## A full card, and frames that never finish (#174)

MX110 (2048 MiB) under WSL, driver 522.06. `texts` on W5 beside a process that holds memory: idle, or writing
1664 MiB per pass, about 20 ms apart, whatever it holds. Before is 98f847c.

| Held by the other process | Before | After |
|---|---|---|
| nothing | 25 s | |
| 1664 MiB, idle | 22, 21, 20 s | |
| 256 MiB, writing | 30, 31, 28 s | 29, 29 s |
| 1664 MiB, writing | 80, 95, 80, 76, 82 s | 38, 39, 40 s |

Several of these runs carried timers around the GPU calls. On the full card the time went in waits of up to 1.8 s, most of them in the
engine's `fetch`; every run ended. With 29 MiB left on the card CUDA still reported 1676 MiB free to the viewer,
and NVML 2044 of 2048 MiB in use. Before, CuPy's pool held up to 577 MiB on W5 and 643 on Ben 2, of which 280 were in use; after,
36 MiB on W5 on the full card and 288 to 332 beside the small process.

Frame times on Ben 2, 14 perspectives, twice each in turn: medians 11.2 to 19.7 ms before and 11.4 to 19.7 after.

While a range end is dragged (longitude or σ, three plots, twice each in turn) the medians are 31 to 58 ms before and 32 to 57 after.
Native Windows gives the same two answers: beside 1024 MiB held by another process CUDA reports 1693 MiB free,
NVML 1077 MiB in use.

**Frames that never finish.** With two viewers at once, W5 beside Ben 2, the Ben 2 one stopped in 2 of 8 rounds. On 98f847c its frame was
still unfinished after 167 s: the card held 517 MiB, its load was 0 %, and it did not resume when the other
viewer closed. The other, with the pool emptied at each change of plot, did not end within 85 s; where it waited was not
recorded. In 15 rounds of 98f847c beside the new code, both on Ben 2, the old one failed once with
`cudaErrorIllegalAddress` and the new one never, too few to tell them apart. So the card need not be full, and the cause is open.

Two explanations were tested on 98f847c and not found: index arrays of the plot and its lines
overwritten while a frame still reads them (0 of 1158 frames, each held back on the GPU), and indices outside the arrays read by
`resample`, `present`, `ground`, `present_phase`, `present_line` and the Fourier stage (0 of 19 788 checks). Not
checked: `prepare`, the Legendre stage, `contour_labels`, `label_ground` and the kernels of `strokes.py`.
Raw output: [`gpu-memory-174.txt`](results/gpu-memory-174.txt).

The new code was then run in the same pairing, 13 rounds: Ben 2 stopped once, on a plain map. The GPU was asked directly: the frame's event
answered "not done" at once each time, work on a new stream did not finish in 5 s, and a normal exit had not ended the process after 12 s.
The window went on drawing and counting. A viewer in that state cannot recover, so it now says after 30 s that it
should be opened again, and closing it ends the process at once (checked with an event that never finishes, not
in a real case).

## Frequency

`run.sh periods` compares each kind of plot with NumPy in double precision on the synthesis of the host, for the Williamson 5 sample
(361 states, L63), the 100 orbits of THAI Ben 1 (601 states, L22, 40 levels) and the THAI Ben 2 sample (25 states over 3 days).
Pressure and height are compared with `pe_surfaces.py` at each state, gridded quantities with the run's own array. Differences are shares of the
largest value. Raw output, with the frame times below: [`periods.txt`](results/periods.txt).

| Largest difference | Williamson 5 | Ben 1 | Ben 2 |
|---|---|---|---|
| Maps of one frequency, from coefficients | 2.5 × 10⁻⁶ | 1.4 × 10⁻⁶ | 3.1 × 10⁻⁵ |
| Maps of wind speed and kinetic energy | 5.7 × 10⁻⁶ | 1.0 × 10⁻⁶ | 1.4 × 10⁻⁴ |
| Map of surface pressure | | 2.7 × 10⁻⁴ | 0.066 |
| Surface temperature, on its nodes | | 4.2 × 10⁻⁶ | 2.1 × 10⁻⁴ |
| Ground temperature, on its nodes | | | 0.0051 |
| Temperature and wind speed at 250 hPa | | | 0.0065 |
| Temperature and wind speed at 5 km | | | 0.0016 |
| Power by time and frequency at a point | 9.5 × 10⁻⁷ | 6.2 × 10⁻⁷ | 6.7 × 10⁻⁷ |
| Zonal mean of power by frequency and latitude | 3.0 × 10⁻⁷ | 5.2 × 10⁻⁷ | 2.6 × 10⁻⁷ |
| Coherence with a point | 8.2 × 10⁻⁶ | 8.9 × 10⁻⁷ | 6.7 × 10⁻⁶ |
| Power by order and frequency, both senses | 2.3 × 10⁻⁷ | 2.5 × 10⁻⁷ | 1.9 × 10⁻⁷ |

Coefficients are transformed as differences from the first saved state. Values that are synthesised first keep the rounding of
the whole value in 32 bits, which shows where the oscillation is small beside it: surface pressure oscillates by 2.8 Pa of 10⁵ in the
three days of Ben 2, with an error of 0.18 Pa, and ground temperature by 0.002 K, with one of 0.00001 K. The raw output also has the
quantities of the first row by that second route. The power of the coefficients summed over orders and frequencies is the variance of
the field over the sphere to the six digits printed, in the three runs.

Frame times in the 1360 × 760 window, medians of 100 frames of each, every frame a new value of what plays:

| Perspective | Williamson 5 (ms) | Ben 1 (ms) |
|---|---|---|
| `map_play_time` (to compare) | 12.5 | 13.1 |
| `waves_map_play_frequency` | 20.1 | 16.5 |
| `waves_map_play_window` | 16.9 | 15.6 |
| `waves_map_kinetic_energy_play_frequency` | 19.1 | 19.8 |
| `order_vs_frequency_play_sigma` | | 16.9 |
| `latitude_vs_frequency_play_longitude` | 20.7 | 19.0 |
| `coherence_map_play_frequency` | 82 | 38 |
| `spectrogram_play_latitude` | 179 | 60 |
| `latitude_vs_time_play_frequency` | 262 | 47 |
| `zonal_mean_power_vs_frequency_play_sigma` | | 74 |

A map of one frequency plays at 50 to 60 frames per second. Plots with an axis of time synthesise every window, 100 or more, in each frame. The limits of the
whole run take 48 such frames, or 12 where another slice has the track: the window stands still for 0.3 to 0.5 s on Ben 1, and for 1.2 to 2.5 s on Williamson 5, when a plot changes to or from one of these.

### Other climate models

The four models of THAI Ben 1 as `.gcm` files (244 to 250 states of their own grids, up to 90 × 144 × 41), against the host in double precision
([`periods-gcm.txt`](results/periods-gcm.txt)): maps of one frequency differ by at most 7.7 × 10⁻⁷ of the largest value, spectra of
the power averaged over the sphere by 1.3 × 10⁻⁷. The wind speed of the UM was not compared. In the window, every quantity, role and value was shown
for ROCKE-3D (179 views) and the UM (167), with no text cut off or overlapping. The five atmospheres in turn, 61 days of
the eastward wind near 250 hPa: the variance per octave is largest at 15.2 days in ExoCAM and the UM, 10.2 in LMD-G, 7.6 in ROCKE-3D and
8.8 in Palintropos. In a window of 61 days the nearest periods to 15.2 are 12.2 and 20.3.

A quantity is read when it is first shown: 6 to 14 s for most, 86 s for the wind speed of the UM from a disk of Windows, and then
stays in GPU memory until another needs the room.

## Waves round each parallel

`run.sh parallels` compares latitude × order with NumPy's Fourier transform of the field synthesised in double precision, for the
Williamson 5 sample (361 states, L63) and the THAI Ben 2 sample (25 states, L22, 40 levels). Differences are shares of the largest value; there is
no threshold. Raw output: [`parallels.txt`](results/parallels.txt).

| Largest difference | Williamson 5 | Ben 2 |
|---|---|---|
| Power by latitude and order | 1.1 × 10⁻⁶ | 8.9 × 10⁻⁷ |
| The same, of the waves m > 0 | 6.7 × 10⁻⁷ | 4.1 × 10⁻⁷ |
| Magnitude | 5.6 × 10⁻⁷ | 4.4 × 10⁻⁷ |
| Phase, where the magnitude is above a thousandth of the largest | 1.7 × 10⁻⁴ ° | 1.4 × 10⁻⁴ ° |
| Mean of the power over latitude, whole or in part | 2.9 × 10⁻⁷ | 2.5 × 10⁻⁷ |
| Minimum and maximum of the power over latitude, whole or in part | 1.2 × 10⁻⁶ | 3.5 × 10⁻⁶ |
| Mean of the complex value over latitude, whole or in part | 4.1 × 10⁻⁷ | 2.4 × 10⁻⁷ |
| Power by order and frequency at a latitude, both senses | 1.2 × 10⁻⁶ | 3.2 × 10⁻⁷ |
| Sum of the power over order, against the zonal mean of the square | 3.5 × 10⁻⁷ | 1.2 × 10⁻⁶ |
| Mean of the power over latitude, against the coefficients' power summed over degree (share of each order) | 3.5 × 10⁻⁷ | 2.3 × 10⁻⁷ |

The engine takes about 3 ms a frame. In the 1360 × 760 window on Ben 2, medians: `latitude_vs_order_play_time` 17.5 ms,
`latitude_vs_order_play_sigma` 17.4, `order_vs_frequency_play_latitude` 23.4; to compare, `map_play_time` 12.2 and
`order_vs_frequency_play_sigma` 17.5.

## Vertical modes

`run.sh modes` on the THAI Ben 2 sample (25 states, L22, 40 levels). The reference projects the levels in double precision, from fields
synthesised on the host; for geopotential, pressure and density the levels are the viewer's own, so only the projection is tested there. Differences are
shares of the largest value; there is no threshold. Raw output: [`modes.txt`](results/modes.txt).

| Largest difference | Ben 2 |
|---|---|
| Amplitude by latitude and mode, ten quantities | 8.5 × 10⁻⁸ to 5.2 × 10⁻⁷ |
| Its square | 1.9 × 10⁻⁷ to 1.1 × 10⁻⁶ |
| Sum of the squares over the modes, against the mean of the square through the column | 1.3 × 10⁻⁷ to 1.2 × 10⁻⁶ |
| The levels, from all modes | 1.3 × 10⁻⁷ to 6.0 × 10⁻⁷ |
| Maps of one mode, temperature and wind speed | 1.9 × 10⁻⁷ to 3.6 × 10⁻⁶ |
| Power by degree or by order, and mode | 2.1 × 10⁻⁸ to 7.8 × 10⁻⁸ |
| Round a parallel, temperature, u and kinetic energy | 5.5 × 10⁻⁸ to 3.6 × 10⁻⁷ |
| Oscillations of the modes, power and magnitude | 5.9 × 10⁻⁷ to 6.2 × 10⁻⁶ |
| Signal of a band of periods, against that of the levels | 5.4 × 10⁻⁷ and 1.6 × 10⁻⁵ |
| Coherence with a mode at a point, 5 windows (absolute) | 1.6 × 10⁻³ |
| Spectrum on the frequency track with mode j on an axis, against the same with σ there (`run.sh waves`) | 3.4 × 10⁻⁶ |

**High modes are small differences of large terms.** The engine adds in FP32, so a mode's error is a share of the column's size, not of its own. As a share of
its own largest value it is at most 2.9 × 10⁻⁵ for temperature, 1.7 × 10⁻⁶ for the winds and 2.2 × 10⁻⁴ for geopotential. Pressure is pₛσ, which has no mode above 1: what
modes 2 and up show of it is rounding, about 10⁻⁷ of the pressure. Coherence, a ratio, suffers most from it:
where both oscillations have more than 10⁻⁴ of the largest amplitude it differs by at most 1.6 × 10⁻⁴, and by ten times that among the weaker ones.

**The basis is orthonormal and complete on the levels**, both to 10⁻¹⁵, and departs from Legendre's polynomials as j grows (rms over the mass, where the polynomial
itself has 1):

| Mode | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 20 |
|---|---|---|---|---|---|---|---|---|---|
| Distance | 0.0011 | 0.0058 | 0.020 | 0.049 | 0.10 | 0.18 | 0.42 | 0.74 | 1.4 |

Modes 30 to 39 have 99 to 100 % of their square in the 14 layers above σ = 0.01.

A frame takes the engine 2 to 4 ms for a quantity that is linear in the coefficients, and 39 ms for a map of wind speed, which needs the 40 levels of every
column. In the 1360 × 760 window, medians of one run: `mode_map_play_time` 16.9 ms, `mode_map_play_mode` 17.0, `mode_vs_latitude_play_time` 13.9 and
`mode_map_wind_speed_play_time` 46.6; to compare, `map_play_time` 15.8.

## Native Windows

Everything above ran under WSL2. The same MX110 was then used from Windows
itself, without WSL: Python 3.12.12, CuPy 13.4.0, CUDA 11.8, pyglet 2.1.19.
OpenGL there runs on the laptop's Intel UHD 620.

- The `check` command passes on HS T42L20, the run chooser included
  ([`windows-check-hs.txt`](results/windows-check-hs.txt)).
- The window on Ben 2 run C (960 states, 245 MiB, on the Windows disk),
  one run of 200 frames per perspective
  ([`windows-window-ben2.json`](results/windows-window-ben2.json)):

| Perspective | Median frame | p99 |
|---|---|---|
| Map, play time | 3.6 ms | 9.1 ms |
| Zonal mean, play time | 3.5 ms | 6.6 ms |
| Time × latitude zonal mean, play σ | 10.3 ms | 13.9 ms |
| Hovmöller, play latitude | 5.0 ms | 8.4 ms |
| Power triangle, play σ | 6.8 ms | 10.7 ms |

Moving the viewer into the package left its values alone: the comparison with
the Viewer on the three small archives gives bit-identical maximum and rms
differences on all 200 selections
([`package-compare-small.jsonl`](results/package-compare-small.jsonl)).
