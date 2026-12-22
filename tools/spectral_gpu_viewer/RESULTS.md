# Measured results: experimental GPU spectral archive explorer

These are the measurements behind the experiment, taken 20–21 Dec 2026.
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

**Quantities not evaluated** (listed in `engine.NOT_COVERED` and shown in
the window):

- hydrostatic geopotential and height;
- σ̇, mass-flux divergences and the surface-pressure tendency;
- the meridional mass streamfunction;
- surface and ground temperatures (grid resources);
- terrain;
- fixed pressure or height surfaces;
- recorded series;
- wind layers.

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
- A vertical mean is refused, as in the Viewer, also over a σ range: a range
  does not supply the mass weighting a vertical mean needs. Only min and max
  take a σ range.
- Ranges use whole native samples. On Ben 2's 64 columns a longitude range
  moves in 5.6° steps, so a range end between two columns decides whether
  one of them is included.

**Slow perspectives on the MX110.** These run well under 60 FPS:

| Perspective | Frame time |
|---|---|
| Time-mean wind-speed map over all states (expanded, not folded) | about 170 ms |
| Vertical-max map | about 86 ms |
| Area-mean time–height | about 45 ms |
| Time–height wind speed at a point | about 36 ms |

**Platform.**

- GPU memory: the archive must fit in device memory next to a working set
  bounded by a 256 MiB cache and 96 MiB time chunks. Ben 2 run C (245 MiB)
  fits on a 2 GiB MX110.
- Tested only on the MX110 under WSLg. A machine with CUDA–OpenGL interop
  could skip the host round trip, but this code does not use interop.

**Not part of the project.** This is not part of `tropoi`, the CLI or the
test suite. CI has no GPU and does not exercise it.
