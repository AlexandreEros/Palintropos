# Experimental GPU spectral archive explorer

A standalone experiment. It is not part of `tropoi`, and nothing in `src/`
imports it. It loads every saved state of one spectral archive (BVE, SWE or
PE) onto the GPU as complex64. Each of time, sigma, latitude and longitude
then takes one role:

- horizontal axis;
- vertical axis;
- fixed (scrub or play it);
- reduced (mean, min or max).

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
tools/spectral_gpu_viewer/run.sh png --archive DIR --selection '{...}'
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
coordinate it has a row of role buttons (x, y, fixed, mean, min, max) and a
slider. The slider sets the fixed value; for time on an axis or reduced, it
has two knobs for the first and last saved state.

Choosing x or y for a coordinate swaps roles with the coordinate that held
it. Giving an axis coordinate any other role hands the axis to the next free
coordinate, so a plot always has two axes.

| Key | Action |
|---|---|
| Space | Play or pause the active fixed coordinate (click a coordinate's name to make it active) |
| ←/→ | Step the active coordinate |
| ↑/↓ | Choose the active coordinate |
| Q / Shift-Q | Next / previous quantity |
| A / Shift-A | Next / previous archive |
| I | Blend linearly between saved states (off by default) |
| N | Snap sigma to native levels |
| K | Colour limits: sweep / frame / hold |
| L | Layout: strided / rearranged |
| +/− | Playback speed |
| S | Save a PNG |
| H | Help |

## Rules

The selection rules are the existing Viewer's
(`representation/visual/selection.py`, `viewer_atmosphere.py`):

- **Reduction order:** longitude, latitude, vertical, time.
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
the order is also folded. Everything else is synthesised on the full sample
set and then reduced on the GPU.

### Differences from the Viewer

- **Axis resolution.** Latitude and longitude axes are sampled at pixel
  resolution (capped at 16 M samples per frame), not on the Viewer's 2°
  mesh.
- **Snapping.** Fixed points do not snap to native nodes by default.
- **Time.** Time can optionally blend between saved states (I).
- **SWE dry mask.** The SWE dry-cell mask is not applied.
- **1-D plots.** The window draws only 2-D plots; `compare` covers 1-D
  selections.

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
4. CuPy reductions run, then `present` turns the plot into RGBA through a
   colour table.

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
