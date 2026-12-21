# Experimental Ben 2 GPU temperature viewer

A standalone experiment, not part of `tropoi` and not used by the
[Viewer](../viewer/). It loads every archived THAI Ben 2 spectral state
under `runs/` into device memory as complex64 and plays or scrubs
temperature maps at any sigma, rendered on the GPU.

```
tools/ben2_gpu_viewer/run.sh            # all Ben 2 runs under runs/, window
tools/ben2_gpu_viewer/run.sh --list     # what it found
tools/ben2_gpu_viewer/run.sh PATH...    # specific run directories or roots
```

`run.sh` uses `~/.venvs/ben2-viewer`, which adds pyglet to the
`consolidation-gpu` CuPy environment through a `.pth` file. It also sets
`GALLIUM_DRIVER=d3d12`: without it, WSLg's OpenGL is llvmpipe on the CPU,
not the MX110.

Controls: Space play/pause; Left/Right step a snapshot; drag the bottom bar
to scrub time; Up/Down, the mouse wheel or the right-hand bar to change
sigma; Tab/Shift-Tab switch runs; I toggles linear time blending between
snapshots (off by default, so you see archived states); K cycles colour
limits (per level over the run, global over the run, per frame); +/-
change speed; S saves the current frame as a PNG.

## What runs where

- **Load.** Each `state-[sd]*.npy` (121 × 23 × 23 complex128: ζ, δ, T,
  ln ps) is packed to the 276-mode triangle, cast to complex64 and copied
  into one preallocated device array. A day-named file that duplicates a
  step-named file at the same time is dropped, as are identical copies of a
  run (same `config_sha256` and file list).
- **Frame** (one CUDA stream, no host computation):
  1. `legendre_rows` blends four coefficient sets: two snapshots ×
     two full levels, linear in ln σ (clamped to the outermost full levels).
     It then sums over l for each output latitude. The transform is linear,
     so blending coefficients equals blending the grid fields.
  2. `zonal_rows` takes one thread per longitude column, keeps
     e^{imλ} in registers and evaluates `Re G₀ + 2 Σ Re(G_m e^{imλ})`
     straight into RGBA8 through a 256-entry colour table. In per-frame
     limit mode it writes floats first, and a CuPy min/max kernel plus a
     colour-map kernel follow.
- **Display.** CUDA–OpenGL interop is not available under WSL2, so the
  finished RGBA image (2 MiB at 1024 × 512) is copied to pinned host memory
  and uploaded as a texture. The loop is pipelined: frame N+1 is submitted
  before frame N is drawn and presented, so it is one frame behind the
  input.
- The basis tables (normalized P̄ₗᵐ with the Condon–Shortley phase, and the
  longitude phases) are built once on the host at start-up. The
  conventions are those of `src/tropoi/spatial/CONVENTIONS.md` §2. σ levels
  come from `tropoi.spatial.sigma_coordinate.SigmaGrid`.

## Checks and measurements

```
run.sh --verify       # float32 GPU path vs the repo's float64 separable transform, 32x64 grid
run.sh --headless-bench 600
run.sh --bench 1800 [--screenshot window.png]   # window, new snapshot + random sigma each frame
run.sh --measure-play 1800                       # window, ordinary playback with time blending
run.sh --png RUN SNAPSHOT SIGMA                  # headless PNG
```

Add `--out DIR --json NAME.json` to keep the numbers.

### Results (20 Dec 2026, MX110, CuPy 13.4.1)

The raw outputs are committed in [`results/`](results/). The loaded data
was 2,455 saved states from four Ben 2 runs: 625 MiB on the device, read in
2.2 s.

**Accuracy** (`--verify`): the float32 GPU temperature was compared with
the repository's float64 separable transform on a 32 × 64 grid. The 18
level and snapshot cases, plus one ln σ blend and one time blend, differ by
at most 1.5e-4 K (rms ≤ 4.3e-5 K), for temperatures of 170–319 K. All three
colour-limit modes render. These are diagnostics; no threshold was set.

**Headless** (600 frames, 1024 × 512 map):

| Measurement | Median | Slowest 1% |
|---|---|---|
| Compute | 0.64 ms (0.46 ms of GPU kernels) | 3.1 ms |
| Compute and read back to the host | 1.52 ms | 1.77 ms |

**Window** (1,800 presented frames per run, three runs each):

| Mode | Median frame time | Share of frames over 16.7 ms |
|---|---|---|
| Ordinary playback with time blending | 10.9–16.2 ms (92–62 FPS) | 2–33% |
| New snapshot and random σ every frame | 8.7–16.7 ms (116–60 FPS) | 1–50% |

The spread between runs is larger than the difference between the two
modes. Display goes through pinned host memory and an OpenGL texture,
because WSL2 has no CUDA–OpenGL interop.

**Limitations.**

- Temperature only.
- Maps only: there are no sections, reductions or other quantities.
- Ben 2-specific discovery: archives are found by state-file name and
  shape.
- σ outside the outermost full levels is clamped, not masked.

[`../spectral_gpu_viewer/`](../spectral_gpu_viewer/) generalizes this
prototype; this one is kept for comparison.
