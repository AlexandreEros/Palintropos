# Experimental GPU spectral archive explorer

A standalone experiment. It is not part of `tropoi`, and nothing in `src/`
imports it. It loads every saved state of one spectral archive (BVE, SWE or
PE) onto the GPU as complex64. Each of time, sigma, latitude and longitude
then takes one role:

- horizontal axis;
- vertical axis;
- play (moved by playback);
- fixed (scrub it);
- reduced (mean, min or max), over its whole range or part of it.

Maps, meridional and zonal sections, Hovmöller diagrams, time–height
diagrams, profiles and series are all role assignments of a single GPU
evaluator.

It reads archives only through the Viewer's own manifest reader
(`viewer_manifest`). It never writes to an archive, and the simulation and
checkpoint code are not involved.

```
tools/spectral_gpu_viewer/run.sh                       # window, largest archive found
tools/spectral_gpu_viewer/run.sh list                  # archives under runs/ and docs/runs/
tools/spectral_gpu_viewer/run.sh view --archive DIR    # a specific archive (repeatable)
tools/spectral_gpu_viewer/run.sh compare --archive DIR # same selections through the Viewer and the GPU
tools/spectral_gpu_viewer/run.sh bench --archive DIR   # frame costs and the layout benchmark
tools/spectral_gpu_viewer/run.sh check --archive DIR   # window handlers and display kernels (PE archive)
tools/spectral_gpu_viewer/run.sh png --archive DIR --selection '{...}' [--contours --limits=-40,60 --interval 10]
```

Archives are looked for under `runs/` and `docs/runs/` of the checkout
that holds this directory. In a worktree without `runs/`, pass
`--roots DIR...` or `--archive DIR`.

`run.sh` uses `~/.venvs/ben2-viewer` (override it with
`SPECTRAL_VIEWER_VENV`). That environment adds pyglet to the
`consolidation-gpu` CuPy environment. The script also sets
`GALLIUM_DRIVER=d3d12`; without it, WSLg's OpenGL runs on the CPU
(llvmpipe). New results go to `runs/spectral-gpu-viewer/`, which is git-ignored. The evidence behind RESULTS.md is committed in [`results/`](results/).

Archive discovery is generic. Any directory `viewer_manifest` accepts is
listed, and identical copies are listed once. No solver, run name or
resolution is assumed. Ben 2 is just one of the test archives.

## Window

The right-hand panel holds the archive and quantity buttons. For each
coordinate it has a row of role buttons (x, y, play, fixed, mean, min, max)
and a slider. The slider sets the coordinate's value; for time on an axis or
reduced, it has two knobs for the first and last saved state. The display
controls are below.

**Ranges.** A reduced σ, latitude or longitude also has two knobs: the mean,
minimum or maximum covers only the native samples between them (ends
included), and the shaded part of the track shows which. The label gives the
count, e.g. "33 of 64 columns". A longitude range runs eastward from the
first knob to the second and wraps across 180° when the second is further
west, so W, which swaps the ends, turns the day side (−90° → 90° E, on Ben 2)
into the night side (90° → −90° E). Latitude ends snap to whole degrees and
longitude ends to 5°. R gives the selected coordinate its whole range back.

**Plots.** The number of axes decides the plot:

- two: a field, as a colour map or as contours;
- one: a line. On x it is a series; on y it is a profile, with the
  coordinate on y and the value on x, as in Viewer 3.1;
- none: the single value.

Choosing x or y swaps roles with the coordinate that held it. Any other role
leaves the axis empty. A quantity without a vertical coordinate ignores the
vertical's role, which returns with the next quantity that has one.

**Playback.** At most one coordinate has the play role, and only the role
buttons change which one. Moving another slider, selecting a coordinate or
stepping it leaves playback alone. Clicking play on a coordinate starts it
there (the previous one becomes fixed); clicking it again, or Space, pauses.
If the playing coordinate takes another role, nothing plays until play is
assigned again.

**Sigma scale.** Linear by default: cells are bounded by the archive's layer
interfaces, as in the Viewer. Logarithmic is optional. The slider and
playback of sigma follow the same scale. The scale is display only: a fixed
sigma surface is always interpolated linearly in ln σ.

**Contours.** Filled bands with a line and labels at every multiple of the
interval; the colour bar shows the same bands. An empty interval field picks
a round step (1, 2, 2.5 or 5 × 10ⁿ) giving at most 12 bands. More than 200
levels are never drawn: a finer interval is coarsened, and the window says so.

**Limits.** These set the colours of a field and the value axis of a line.

- *sweep:* the range over the play coordinate's values. For a field this is
  12 coarse samples, so an unsampled extreme can saturate. For a line it is
  every saved state or native level, unless that exceeds 16 M samples.
- *frame:* the range of each frame.
- *manual:* the typed minimum and maximum. Typing either one selects this
  mode; clearing one returns to sweep.

Click a number field and type; Enter, Tab or a click elsewhere applies it, and
Esc cancels. Limits and interval are remembered per quantity, also when the
archive changes.

| Key | Action |
|---|---|
| Space | Play or pause the coordinate with the play role |
| ←/→ | Step the selected coordinate (Shift: 10 steps) |
| ↑/↓ | Select a coordinate (or click its name) |
| Q / Shift-Q | Next / previous quantity |
| A / Shift-A | Next / previous archive |
| V | Sigma scale: linear / logarithmic |
| C | Colour map / contours |
| K | Limits: sweep / frame / manual |
| W | Swap the ends of a longitude range (the other side of the planet) |
| R | Whole range of the selected coordinate |
| I | Blend linearly between saved states (off by default) |
| N | Snap sigma to native levels |
| L | Layout: strided / rearranged |
| +/− | Playback speed |
| S | Save a PNG |
| H | Help |

## Rules

The selection rules are the existing Viewer's
(`representation/visual/selection.py`, `viewer_atmosphere.py`):

- **Reduction order:** longitude, latitude, vertical, time.
- **Ranges (an extension):** a reduction of σ, latitude or longitude may name
  `first` and `last` (σ or degrees). It then uses the native samples in that
  range, ends included: Gauss weights renormalised over the rows in range, a
  plain mean over the longitudes in range. The Viewer has no such rule, so
  results with a range are checked against the same samples reduced on the
  host (`run.sh check`), not against the Viewer. Without a range, or with
  the whole circle, evaluation is unchanged.
- **Time mean:** cell weights `(t[i+1] − t[i−1]) / 2`, with mirrored ends.
- **Latitude mean:** Gauss weights on the native nodes. Refused when the
  archive's grid is not Gaussian.
- **Longitude mean:** a plain mean over the native longitudes.
- **Vertical:** no mean (the Viewer has no approved weighting rule). Only
  min and max are offered.
- **NaN:** min and max ignore NaN; a mean propagates it.
- **Fixed sigma:** linear in ln σ between the bracketing full levels.
  Masked outside the outermost full levels.
- **Wind:** latitude is clipped to ±(90 − 1e-5)°.

A linear quantity has its means folded into the coefficients before
synthesis. This is exact, and only done while every earlier reduction in
the order is also folded. A longitude mean over the whole circle keeps only
m = 0. Over part of it, every order survives: each coefficient is weighted
by the mean of `e^{imλ}` over the longitudes in range, and the Legendre sum
becomes one real matrix product (two for u or v). Everything else is synthesised on the full sample
set and then reduced on the GPU.

### Differences from the Viewer

- **Axis resolution.** Latitude and longitude axes are sampled at pixel
  resolution (capped at 16 M samples per frame), not on the Viewer's 2°
  mesh.
- **Snapping.** Fixed points do not snap to native nodes by default.
- **Time.** Time can optionally blend between saved states (I).
- **SWE dry mask.** The SWE dry-cell mask is not applied.
- **Contours.** The colour map never averages between samples. Contours need a
  continuous field, so they interpolate linearly between neighbouring samples
  (in ln σ along the vertical, on either scale). The outer half-cells keep
  the edge sample's value.
- **Signed quantities with asymmetric limits.** Zero keeps the neutral
  colour here. The Viewer puts the neutral colour halfway between the limits.

`engine.NOT_COVERED` lists the Viewer quantities that this path does not
evaluate:

- hydrostatic geopotential and height;
- σ̇, mass-flux divergences and the surface-pressure tendency;
- the meridional streamfunction;
- surface and ground temperatures (grid resources, not spectral);
- terrain;
- fixed pressure or height surfaces;
- recorded series;
- wind layers.

## GPU path

Each evaluation runs these stages on one CUDA stream:

1. `prepare` sums the time and vertical taps (CSR) of the stored
   coefficients. For winds it maps ζ and δ to ψ/a and χ/a.
2. `legendre` (or `legendre_wind`) sums over degree for each output
   latitude:
   - Scalars use orthonormal P_lm, computed in double and stored as
     float32.
   - Winds use ∂P/∂φ and P / cos φ, so `u = −∂ψ/∂φ + ∂χ/∂λ / cos φ` and
     `v = ∂ψ/∂λ / cos φ + ∂χ/∂φ` (divided by a).
3. `fourier` evaluates one longitude column per thread, with the phases in
   registers, and applies the quantity's pointwise function.
4. CuPy reductions run, then one display stage fills the RGBA image:
   - `present`: the colour map, through a colour table;
   - `resample`, `contour_shade` and `contour_labels`: the field at every
     pixel, its bands and lines, and one label position per 150 × 90 pixel
     tile. The CPU writes the label text into the same frame, so labels stay
     on their lines during playback;
   - `present_line`: a line plot.

The frame then goes from the GPU to pinned host memory and on to an OpenGL
texture. WSL2 has no CUDA–OpenGL interop. Frame N+1 is computed while frame
N is drawn.

## Layout benchmark

The benchmark asks: when the perspective changes, should the data be
rearranged so the next frames read contiguously, or should every frame read
the strided array in place?

`bench` measures this two ways:

- **Spectral archive.**
  - *Strided:* read `A[state, row, k]` in place.
  - *Rearranged:* copy the rows the quantity needs into
    `Q[row, state, k]` when the perspective changes.

  For each perspective it times the first frame after a change (including
  the copy), the scrub frames, and the stage split.
- **Native-grid cube** `T[time, level, lat, lon]`, built from the archive by
  a complex GEMM. For each perspective it compares:
  - extracting a strided view every frame, against
  - transposing once on the change and then reading contiguous slices.

  It reports the break-even frame count and the extra memory.

The measured results are in [RESULTS.md](RESULTS.md#layout-benchmark).

The explorer therefore reads strided and never rearranges on a perspective
change. `L` toggles the rearranged layout for comparison.

## Comparison with the Viewer

`compare` runs the same role assignments through
`ViewerSession.select` (CPU, float64, unchanged) and through the GPU
engine. It covers 16 perspectives, from maps to time–height diagrams and
area-mean series. The GPU gets the Viewer payload's own sample points and
snapped values.

It records, as diagnostics rather than pass/fail gates:

- the maximum and rms differences;
- the maximum difference relative to the largest |value|, and where it
  occurs;
- mask agreement;
- the time each path takes.

No acceptance threshold has been set for this tool.

The measured results are in [RESULTS.md](RESULTS.md#comparison-with-the-viewer).
