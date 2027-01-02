# GPU viewer: checks, comparison and benchmarks

The viewer is `tropoi viewer`
([guide](../../src/tropoi/representation/visual/gpu_viewer/README.md)). This
directory measures it; CI has no GPU, so these are run by hand.

```
tools/spectral_gpu_viewer/run.sh check --archive DIR   # picker, window handlers and kernels (PE archive)
tools/spectral_gpu_viewer/run.sh texts --archive DIR   # no text cut off or on another, for every quantity, plot and menu
tools/spectral_gpu_viewer/run.sh grids --archive RUN.trop  # a capsule: arrays, gridded quantities, their window
tools/spectral_gpu_viewer/run.sh fields --archive RUN   # derived fields against the host in double precision
tools/spectral_gpu_viewer/run.sh surfaces --archive RUN  # constant pressure and height against pe_surfaces.py
tools/spectral_gpu_viewer/run.sh overlays --archive RUN  # contours, labels and streamlines against the host
tools/spectral_gpu_viewer/run.sh eddies --archive RUN   # zonal anomalies and eddy products against the host, the six sections against the CPU's
tools/spectral_gpu_viewer/run.sh periods --archive RUN  # frequencies: maps, spectrograms, coherence against the host
tools/spectral_gpu_viewer/run.sh parallels --archive RUN  # waves round each parallel against the host in double precision
tools/spectral_gpu_viewer/run.sh texts --archive RUN --part fewer  # every text again, with the row for fewer frequencies open
tools/spectral_gpu_viewer/run.sh kept --archive RUN     # the run rebuilt from its strongest frequencies against the host in double precision
tools/spectral_gpu_viewer/run.sh compact --archive COMPACT.trop  # a compact file against its states held one by one
tools/spectral_gpu_viewer/run.sh waves --archive RUN    # frequencies in the window: keys, clicks, values and texts
tools/spectral_gpu_viewer/run.sh waves --archive RUN --archive A.gcm ...  # the same pressure and period from one to the next
tools/spectral_gpu_viewer/run.sh clip --archive RUN --selection '{"quantity": "wind_speed"}' --out DIR  # film a map (clip.py)
tools/spectral_gpu_viewer/run.sh compare --archive DIR # same selections through the Viewer and the GPU
tools/spectral_gpu_viewer/run.sh bench --archive DIR   # frame costs and the layout benchmark
tools/spectral_gpu_viewer/run.sh bench --archive DIR --options-only  # vertical means, pₛ weights, bands, spectra
tools/spectral_gpu_viewer/run.sh view --archive DIR --measure all    # frame times in the window (NAME+lines: with its lines)
tools/spectral_gpu_viewer/run.sh png --archive DIR --selection '{...}' [--contours --limits=-40,60 --interval 10]
tools/spectral_gpu_viewer/run.sh list                  # archives under runs/ and docs/runs/
```

`png` draws the plot area alone, in the colours of saved images: ink on white.

`bench_compact.py` measures the memory, time and error of a compact file beside its run
([results](../../docs/validation/compact-runs/README.md)).

`run.sh` is for WSL: it uses `~/.venvs/ben2-viewer` (override it with
`SPECTRAL_VIEWER_VENV`), puts that environment's CUDA libraries on the
library path and sets `GALLIUM_DRIVER=d3d12`. On Windows, run
`python tools/spectral_gpu_viewer/spectral_gpu_viewer.py` with the same
arguments. New results go to `runs/spectral-gpu-viewer/`, which is
git-ignored. The evidence behind RESULTS.md is committed in
[`results/`](results/).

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
