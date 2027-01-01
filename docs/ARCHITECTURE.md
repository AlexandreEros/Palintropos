# Architecture

This document describes how Palintropos is put together today: package layout, the
two grid backends, the spectral transform flow, the run-capsule/provenance
model, and how to add or compare a backend.

The [source-layer index](../src/tropoi/README.md) leads to subsystem
READMEs and their detailed references. [Generated architecture](architecture/README.md)
covers every package and class and every CLI or declared Python entry path,
checked in CI: start at [its index](architecture/current/index.md). Subsystem
narratives such as [the sky](architecture/subsystems/sky.md) are linked from
there. Equations and normalizations live in the
[numerical conventions](../src/tropoi/spatial/CONVENTIONS.md).

## Package layout

The implementation is organized by responsibility into three layers, plus
the orchestration that wires them together:

```text
src/tropoi/
├── spatial/             what a state is and how it is discretized
│   ├── environment.py       PlanetaryParameters: the prescribed environment (CPU-only)
│   ├── specification.py     versioned Planet/FluidLayer/Topography/Discretization specs (CPU-only)
│   ├── williamson5.py       Williamson (1992) case-5 prescribed world constants (stdlib)
│   ├── planet.py            Planet facade: environment + discretization resources + decorative elevation
│   ├── terrain/             model topography (Topography), elevation-file import (raster.py, CPU)
│   │                        and decorative terrain generation
│   ├── grids/               geodesic, uniform and Gauss lat-lon geometries, quadrature, interpolation
│   ├── transforms/          spherical-harmonic transforms; cuda/ holds the .cu kernel sources;
│   │                        host_synthesis.py evaluates the same basis on the CPU (previews)
│   ├── spherical_backend.py backends and the ProductSpace nonlinear-product sampling
│   ├── operators/           SpectralOperators (Laplacian, derivatives, velocity, Jacobian)
│   ├── sigma_coordinate.py  PE vertical coordinate and column operators
│   ├── states/              BVE / SWE / PE state dataclasses over packed coefficient stacks
│   ├── modes.py             immutable field specifications and read-only host coefficient views
│   ├── initialization/      named preset initial states (bve, swe, pe)
│   └── truncation.py        the 2/3 product cut and the preset support guards (stdlib)
├── temporal/            how states evolve, and how a saved evolution is read
│   ├── integration.py       IntegrationScheduler, advective CFL arithmetic, RK4, driver loop (stdlib)
│   ├── tendencies/          BVE, SWE and PE tendency implementations (coupled dissipation included)
│   ├── models.py            the planet/model a resolved run configuration builds (one builder per solver)
│   └── simulation.py        read-only Simulation / Snapshot over a small storage protocol
├── representation/      what is recorded and shown
│   ├── identity.py          which configuration keys carry a run's scientific identity (stdlib)
│   ├── diagnostics/         per-core recorders, CSV/NPZ records and diagnostic figures
│   ├── archive/             capsule reader (open_simulation), versioned schema, run-directory writer,
│   │                        the .trop capsule format (trop.py, CPU-only),
│   │                        output of other climate models (external.py, CPU-only),
│   │                        saved resolved initial states (initial_state.py, CPU-only),
│   │                        saved prepared terrain (prepared_terrain.py, CPU-only),
│   │                        Held–Suarez experiment directories (held_suarez.py, CPU-only),
│   │                        PE column constants and terrain of a saved run (pe_context.py, CPU-only)
│   ├── diagnostics/pe_levels.py  native-level PE fields of a saved state on the CPU (Simulation.view)
│   └── visual/              figure fields/specs/timelines/renderers, per-core compositions, Snapshot.plot adapter,
│                            terrain previews (terrain.py: static figure and self-contained HTML globe),
│                            the 3-D atmosphere page (atmosphere.py, sphere_streamlines.py; same globe template),
│                            the standalone sky page (sky.py + sky_view.html; its own template, no globe),
│                            the GPU viewer (gpu_viewer/: CuPy and pyglet, imported only by `tropoi viewer`; `tropoi compact` uses its CPU parts)
├── run/experiment/      experiment documents (TOML), the built-in definitions and the catalogue
│                        behind `tropoi run|inspect|list experiments`; resolves into each model's config
├── run/{bve,swe,pe}/    orchestration: resolved run configuration and the runners
├── run/{held_suarez,radiative,airless}/  checkpointed and periodic experiment runners
├── run/custom/          custom planets/initial states: preparation, configuration, execution, preset export,
│                        prepared planets with terrain previews (planet.py)
└── cli/                 tropoi (main.py), the single command-line entry point
tests/                   asserting GPU tests plus standalone audit scripts
examples/                runnable custom-planet examples (BVE, SWE, terrain import)
docs/                    cross-cutting architecture/validation, experiments and tracked assets
```

The saved-run interface (`spatial.modes`, `temporal.simulation`,
`representation.archive`) is CPU-only; `representation.visual` is imported
only by an explicit `Snapshot.plot` or by a runner rendering its products.
It is documented in [SAVED_RUNS.md](../src/tropoi/temporal/SAVED_RUNS.md).

### Dependency direction

`numerics` (shared numerical algorithms such as batched tridiagonal
solution, with their hardware-specific implementations) is the bottom
layer: it imports no other `tropoi` package and contains no planetary
physics, and every other layer may import it. Physical models supply their
own equations and admissibility constraints to it.

`physics` (the shared physical world: species/composition/star/orbit data
and the column physics — gas properties, radiation, convection, surface;
NumPy/CuPy-agnostic) imports no other `tropoi` package, so it can serve any
dynamical core and the sky view alike; `temporal` and the layers above may
import it ([radiation status](radiation/README.md),
[shared physics](radiation/SHARED_PHYSICS.md)). Its scientific data are
packaged TOML/CSV files loaded through `importlib.resources` and identified
by SHA-256 in run provenance.

`spatial` imports only `spatial` (and `numerics`); `temporal` imports
`physics`, `spatial` and `temporal` (and `numerics`); time stepping of a
physical model, such as the substrate's backward Euler
(`temporal.substrate`), lives here and not in `physics`; `representation` imports all three layers. Orchestration
(`run`, `cli`) sits above them. Mathematical helpers stay below their
consumers: the product cut lives in `spatial.truncation`, which the
operators, the tendencies, the diagnostics and the configuration layer all
consume, so no spatial operation depends on a tendency implementation. The
initializers receive a model object but reference its class only for type
annotations. `tests/test_layout.py` enforces this direction by parsing every
import. Every runtime dependency points down, so the runtime layer
graph is acyclic and the layers can be levelized (`cli` -> `run` ->
`representation` -> `temporal` -> `spatial`/`physics` -> `numerics`).

Two shared rules that orchestration might seem to own live below it,
because the representation layer needs them with no configuration object in
sight — it reads finished runs:

- *What makes a run's science identical.* `representation.identity`
  (stdlib only) holds the hash-exclusion rule. The archive applies it to a
  saved capsule's `config.json`, where no config object exists any more;
  each solver's `*RunConfig.scientific_config_dict` applies the same rule
  through `run.bve.config`, which re-exports it.
- *What model a resolved configuration builds.* `temporal.models` holds one
  builder per solver (`build_planet`, `build_swe_model`, `build_pe_model`).
  They read a plain mapping and never validate it, so `Snapshot.plot` can
  rebuild a legacy capsule's model without newer preset guards re-running.
  `run.{bve,swe,pe}.model` re-export them at their historical paths.

[architecture/current/packages.mmd](architecture/current/packages.mmd) draws
every package import edge inside these layers, as declared in
`DEFAULT_LAYERS` (`tools/architecture/layers.py`). An edge that points up is
drawn in red and listed under `layer_graph` in that snapshot's
`metrics.json`, `TYPE_CHECKING`-only ones included. A new upward runtime
import fails `tests/test_layout.py`; regenerating the snapshot then shows it
as a red edge and a `layer_graph` diff, and CI rejects a push that skips the
regeneration.

One red edge is drawn today, and it is `TYPE_CHECKING`-only:
`spatial.initialization.pe` and `.swe` import `PrimitiveEquationsModel` and
`ShallowWaterModel` under `if TYPE_CHECKING:` to annotate their factory
parameters. Nothing runs it, so `tests/test_layout.py` (which skips
`TYPE_CHECKING` blocks) passes. No type checker is configured, so for now
the edge is documentation; a type checker would follow it upward.

Prescribed environment and discretization are separate objects.
`PlanetaryParameters` (radius, rotation, mass) is importable without CuPy
from `spatial.environment`; grids, transforms, backends and their cached
`ProductSpace`s are discretization resources built from it and shared by
every field and snapshot. `Planet` remains the facade that bundles them
for the cores. Radius, gravity and rotation defaults are unchanged.

### Canonical imports

New code imports from the layer modules, for example:

```python
from tropoi.spatial.environment import PlanetaryParameters
from tropoi.spatial.planet import Planet
from tropoi.spatial.truncation import product_truncation_cut
from tropoi.spatial.states.shallow_water import ShallowWaterState
from tropoi.spatial.initialization.swe import make_swe_ic
from tropoi.temporal.tendencies.shallow_water import ShallowWaterModel
from tropoi.temporal.integration import rk4_step_array
from tropoi.representation.archive import open_simulation
from tropoi.representation.diagnostics.bve import plot_diagnostics
```

The initializers of `spatial`, `temporal`, `representation` and their
subpackages import nothing, so importing one module never drags in CuPy or
Matplotlib through a parent package. The one exception is
`representation.archive`, whose initializer exposes the CPU-only reader
API (`open_simulation`, the schema types).

### Imports and persisted historical names

Use the canonical layer imports above and the single `tropoi` command.
The distribution is `palintropos`, the import package is `tropoi`.
Older numerical evidence and pinned notebooks retain the module, command
and documentation names of their recorded commit. Descriptive strings in
saved manifests are provenance, not instructions for importing today's
code. They remain unchanged so published capsule identities and checksums
continue to verify. The [notebook README](../notebooks/README.md) explains
the pinned pre-rename Williamson-5 workflow.

### CPU and GPU requirements

- **CPU only** (no CuPy import, no CUDA initialization, no Matplotlib):
  CLI help, `list`, configuration resolution and validation,
  `tropoi inspect` with or without `--snapshot/--field`, `open_simulation`
  and host coefficient views, `spatial.truncation`,
  `spatial.environment`, `spatial.williamson5`, `spatial.modes`,
  `spatial.specification`, `temporal.integration`, `temporal.simulation`,
  experiment documents and their resolution (`run.experiment`:
  `tropoi list experiments`, `tropoi inspect EXPERIMENT`,
  `tropoi run EXPERIMENT --show-config`),
  saved initial states (`representation.archive.initial_state`: build,
  validate, save, load, inspect) and the custom-run configuration
  (`run.custom`), and coefficient-space (`"spectral"`) BVE/SWE snapshot
  plots; saved prepared terrain (`representation.archive.prepared_terrain`,
  `PreparedPlanet.save`/`load`) and `tropoi run pe --terrain` configuration
  resolution; reading elevation files (`spatial.terrain.raster`), sampling
  height functions and expressions (`spatial.terrain.height_function`;
  `tropoi terrain prepare --sample-only`), host synthesis
  (`spatial.transforms.host_synthesis`) and terrain previews of resolved
  coefficients (`PreparedPlanet.from_initial_state(...).plot()` /
  `.view()`, Matplotlib for `plot` only); opening Held–Suarez experiment
  directories and the 3-D atmosphere page of a saved PE run
  (`Simulation.view`, Matplotlib for colour tables; a preset-mountain
  terrain is rebuilt on the GPU only with `allow_cuda=True`); the shared
  physics (`tropoi.physics`: species/composition data, Rayleigh optics,
  columns, stars, orbits, rotation) and the sky page
  (`sky.write_sky_page` for a hypothetical atmosphere, which needs no run,
  planet, terrain or archive; `Simulation.sky` for a saved PE column). Fresh-interpreter tests enforce these boundaries.
- **CUDA required**: running any solver (including `run_initial_state`); resolving terrain
  (`prepare_planet`); anything that builds grids,
  transforms, backends, operators, states, initial conditions or
  tendencies; the per-step diagnostics recorders; and every physical-space
  plot (fields are synthesized through the run's own transform).
- **Packaged CUDA sources**: the kernels are package data of
  `tropoi.spatial.transforms.cuda` and are read through
  `importlib.resources`, so an installed wheel compiles them without a
  source checkout.

Numerical conventions matter more than style (there is no configured formatter
or linter yet): use SI units; keep live arrays on the GPU as CuPy arrays;
preserve the `m >= 0` coefficient convention; put grid-specific decisions behind
`GridGeometry`/`SphericalGridBackend`; reject unsupported product modes instead
of silently falling back; and add asserting backend-parity tests for numerical
changes.

## Spectral transform flow

The dependency direction is deliberately narrow:

```text
GridGeometry
    +
SphericalHarmonicTransform
    +
SphericalGridBackend
    +
ProductSpace
    →
SpectralOperators
    →
BarotropicVorticity
    →
Runner / Diagnostics
```

- `GridGeometry` owns points, areas/weights, shape, and the geometry-specific
  CFL length proxy.
- The transform maps between backend sampling and the shared dense `(l,m)`
  coefficient layout.
- `SphericalGridBackend` pairs geometry and transform, caches a `ProductSpace`,
  and is the sole authority on nonlinear-product sampling.
- `SpectralOperators` contains Laplacian, derivative recurrence, velocity, and
  pseudospectral Jacobian operations without branching on grid family.
- `BarotropicVorticity` (`temporal/tendencies/barotropic.py`) owns the equation
  and exact spectral Coriolis mode; the runner (`run/bve/runner.py`) drives
  `temporal/integration.py` and owns snapshot storage, capsules, and
  diagnostics recording.
- `run/bve/config.py` (`BVERunConfig`) owns configuration resolution for the
  CLI: preset layering (explicit flag > preset > ordinary default), snapshot
  scheduling, and plot selection — all validated before CUDA initialization.
  It also owns the two CPU-testable time-stepping seams: `advective_cfl_timestep`
  (the sole advective-CFL arithmetic) and `IntegrationScheduler` (time + snapshot
  bookkeeping, independent of CuPy/physics), which the runner steps one event at
  a time so a ceiling recomputed from each accepted state governs the next step.
  The runner consumes the resolved explicit snapshot schedule and clips
  integration steps to land exactly on the requested output times.

The runner selects its execution semantics from an explicit `snapshot_mode`
passed at its boundary (never inferred from whether a schedule was supplied):

- **Count mode** (`--n-snapshots`, canonical) consumes the authoritative
  `snapshot_times` with **exact target-time** semantics. Every scheduled time,
  including `t = 0` and `t_end` (`N >= 2`), is landed on exactly by clipping the final
  step and snapping off floating-point drift; every representably positive
  pre-target residual is integrated, never absorbed by a tolerance. If a
  positive CFL-limited step is too small to advance the floating-point clock,
  the run aborts rather than enlarging the step past the CFL ceiling. Thus the
  stored snapshot times and final diagnostic time equal the requested targets
  exactly, including deliberately non-aligned durations such as
  `t_end = 600.0000003 s`.
- **Interval mode** (`--snapshot-interval-seconds`)
  reproduces the historical countdown bit-for-bit: it stores `t = 0` and each
  interval boundary, and stops within the legacy `1e-6 * dt_snapshots`
  tolerance. When the duration is not a multiple of the interval, the state
  reached at the end is stored too; no step changes.

The prognostic variable is relative vorticity, represented by complex
spherical-harmonic coefficients for `m >= 0`:

```text
∂ζ/∂t + J(ψ, ζ + f) = ν∇²ζ + F
∇²ψ = ζ
f = 2Ω sin φ
u = k × ∇ψ
```

The CLI uses classical explicit RK4, exact spectral Laplacian eigenvalues,
and no forcing (`F=0`). The timestep policy is a **state-adaptive advective
CFL ceiling** (`0.5 · cfl_length_scale / max|u|`): formed from the initial
velocity for the first step and recomputed from every accepted state
thereafter, reusing the max speed the per-step diagnostics record already
produces. Individual steps are shortened only to land exactly on a requested
snapshot time or on `t_end`, never lengthened past the ceiling. This governs
only the advective condition — not explicit-viscosity (`ν∇²`) stability, and
it is not embedded-error RK adaptivity. SI units and a perfect spherical
surface are used throughout. Equation conventions and normalizations are
detailed in [spatial/CONVENTIONS.md](../src/tropoi/spatial/CONVENTIONS.md).

User-facing configuration is fully validated *before* CuPy is imported or
CUDA is initialized: the CLI parses with all defaults set to `None`, and
[`BVERunConfig.resolve`](../src/tropoi/run/bve/config.py) layers
explicit values over the selected preset over ordinary defaults, checks
finiteness/domains, and resolves the snapshot schedule and plot selection.
Ordinary user errors (invalid backend, negative viscosity, NaN duration,
`--n-snapshots 1`, which would lack the initial state) therefore fail with a clear
parser message instead of a mid-run CUDA traceback.

## Backends

Both backends produce the same coefficient layout and enter the BVE through
`SphericalGridBackend`. Keeping both exposes grid-orientation and quadrature
errors that a single implementation could hide.

- The **geodesic backend** exercises arbitrary point-set transforms on a
  quasi-uniform icosahedral mesh. It is the path toward geometry-independent
  spherical numerics and avoids the conceptual pole concentration of a
  structured grid.
- The **Gauss lat–lon backend** provides a mathematically controlled reference:
  tensor-product Gauss–Legendre × periodic-longitude quadrature gives
  floating-point-exact analysis for adequately band-limited fields and exact
  quadratic-product projection at the documented dimensions. It is also much
  faster and smaller at the present dense-transform resolutions.

The measured quality gap between the two is documented in
[VALIDATION.md](VALIDATION.md); the Gauss backend is the stronger quadrature
reference and the geodesic backend is experimental.

### Nonlinear product quadrature

Backend-owned `ProductSpace` sampling handles the nonlinear term. The
distinction between the backends is scientifically important:

- **Geodesic `fine`:** synthesize derivatives on a resolution-`(r+1)` geodesic
  co-grid, form the pointwise Jacobian, analyze with Voronoi weights, and then
  apply the spectral cut. This is an empirically useful **overresolved product
  quadrature**, not mathematically exact dealiasing.
- **Gauss lat–lon `fine`:** a product of two degree-`L` fields has degree at
  most `2L`; projecting it against harmonics through degree `L` requires
  integrating degree `3L`. The periodic longitude rule therefore needs
  `nlon >= 3L + 1`, while Gauss–Legendre exactness through degree
  `2*nlat - 1` requires `nlat >= ceil((3L + 1)/2)`. The code uses at least
  those sizes (or retains a larger state grid), making quadratic-product
  projection exact up to floating-point error for band-limited inputs.

For the state transform alone, the corresponding requirements are
`nlat >= L + 1` and `nlon >= 2L + 1`. The code warns rather than aborts when a
state grid is under-resolved.

## Output capsules and provenance

Visualization data and rendering are separated under `representation/visual/`: `fields.py`
represents latitude-longitude scalar fields and unpacked triangular
spherical-harmonic fields; `normalization.py` and `specs.py` describe numeric
scaling, scalar maps, streamline maps, complex-coefficient maps, and generic
panel groups without plotting objects; `renderers.py` is the
small backend protocol; `timeline.py` owns timestamped figure sequences,
cross-frame normalization, representative-frame selection, deterministic
filenames, and transactional whole-product publication; and
`matplotlib_renderer.py` is the initial backend. The per-core
adapters (`bve.py`, `swe.py`, `pe.py`, `pe_snapshots.py`) choose their own physical fields, labels, panels, and layouts and
reconstruct frames from persisted run arrays. PNGs are written to
same-directory temporary siblings and atomically replaced, so only complete
images can become run artifacts.

**The result of a completed run is one `.trop` file** (`representation/archive/trop.py`,
format `palintropos.trop/1`): a ZIP file with `atmosphere.npy`, `surface.npy`,
`substrate.npy` and `radiation.npy`, `trop.json`, and the run's records under `run/`.
Every array has the axes (time, variable, layer or interface, latitude or degree,
longitude or order) and its own times. Values are stored in the precision the
model holds them in: a gridded temperature is its anomaly plus a recorded offset.
`surface.npy` mixes a spectral variable (ln pₛ, in the corner `[:L+1, :L+1]`) and a
gridded one (`[:nlat, :nlon]`), so it is complex, and `trop.json` gives each variable's
extent. The atmosphere and surface arrays share their times. The fluxes are those of the
radiation call in force at the sampled step, and `state_steps` names the state each was
computed from.

`run/finalize.py` makes it, after the run has recorded its completion:

Every capsule holds the run's initial and final states: the runners write them, and a
directory without them is refused.

1. stream the directory's samples and records into `<run>.trop.partial`;
2. read that file back and compare every value and record with its source;
3. rename it to `<run>.trop` (atomic), and point `latest_run.txt` at it;
4. unless `--keep-intermediates`, rename the directory to `<run>.removing` and delete it.

A failure before step 3 leaves the directory as it was. After it, the same command (or
`tropoi finalize`) verifies the capsule against the configuration and finishes step 4. A run that
has not completed is never finalized, so it stays resumable. Checkpoints are not
in the capsule: they only serve to resume or continue a run.

`run/consolidate.py` makes one capsule of a run and the forks that carried it on unchanged. It
requires each fork to start from the checkpoint the part before it ended with, the same bytes in
the state both saved there, and the same earlier daily series. `segments` in `trop.json` gives the
steps, command, code and environment of each part.

The GPU viewer reads the arrays directly. Readers written for run directories
(`open_simulation`, `tropoi view`, `plot`, `inspect`) open an unpacked copy in a cache directory
(`TROPOI_CACHE_DIR`), removed when the process ends; its layout is that of a run directory,
below. Airless runs are independent columns without an atmosphere and keep only their
last cycles, so they still end as a directory.

#### Compact files

`tropoi compact RUN.trop` writes a second file, `RUN-compact.trop` (`representation/archive/compact.py`, format
`palintropos.compact/1`), for exploring a long run in little memory. The run is only read, and stays the
record: a compact file is lossy and names its run by SHA-256. It holds the state as

x(t) = Σⱼ wⱼ(t) Fⱼ

with real functions of time wⱼ and one packed set of spectral coefficients Fⱼ for each:

- **clocks**: the products of the harmonics of the solar day and of the orbit, functions of the phases H and M. Their
  coefficients are those of the lattice at the frequencies q·ω_sol + p·ω_orb. A clock that the saved
  states do not resolve, or of which the run covers less than one cycle, is left out;
- **trend**: two Legendre polynomials over the run;
- **modes**: the series that hold most of the rest, from a randomized singular value decomposition in which wind (as
  kinetic energy), T and ln pₛ each count by their share of variance;
- **exact states**: the first and the last, whole.

Coefficients and series are integers times steps chosen so that rounding adds 2 % to what is left out. Gridded fields sampled
with the state are on the same functions; the others keep their samples in 16 bits. `left_out` in `trop.json`
records the share of each variance held, the rms error, the worst state and the error by row.

`gpu_viewer` holds Fⱼ in place of the states. `Engine._coefficients` forms the coefficients of the samples that a plot
asks for as W·F, at saved states, between them (the clocks at that very time) or, in a selection of the engine
(`time: {phases: {...}}`), at phases of the clocks. A mean over time of products uses the QR factor of W, and a transform in
time is that of the functions, so neither forms the states. Every other reader refuses the format by name:
there is no fallback to the run, and none from it.
[Measurements](validation/compact-runs/README.md).

#### Output of other climate models

`tropoi import-gcm FILE.nc ... --out NAME.gcm` keeps the published NetCDF output of another
model in one `.gcm` file (`representation/archive/external.py`, format
`palintropos.external-gcm/1`): every variable with its stored bits, dimensions and
attributes, and for each source its size, SHA-256, address, licence and citation. It is a ZIP file of
NumPy arrays and `external.json`. Only the byte order of the numbers may change.

`display` in `external.json` says how `tropoi viewer` reads the model's own variables:
names, units, grid, level order and area weights. It is separate from the data, and nothing is
regridded: the viewer shows the model's own columns and levels. The layouts known are
those of ExoCAM, LMD-G, ROCKE-3D and the UM as published by THAI. A file of another
layout, or one that ends before its data does, is refused.

A `.gcm` file is not a run. It has no configuration, spectral state or checkpoint, so
`--continue-from`, `--fork-from`, `--initial-state` and `tropoi finalize` refuse it, and the
viewer offers no spectral view of it.

A run directory holds its evidence (configuration and manifest, saved
states, time axis, `diagnostics/`), any image products explicitly requested
from the runner with `--plot` (none by default), and `assets/`. `assets/` holds
figures and sidecars drawn later from the saved run (`tropoi plot`,
`Simulation.plot`, via `representation/visual/compose.py`), or `<run>-assets/` beside a
capsule. It is the only place post-run plotting writes. It never enters the run id or
the completion status, and `--overwrite` sweeps it. Runs committed on
purpose live in `docs/runs/<run-id>/` with a `SHA256SUMS` receipt that
covers the evidence only, never `assets/` ([docs/runs/README.md](runs/README.md)).

The archive Explorer draws circulation from scalar streamfunctions using one
oriented contour pipeline. For horizontal circulation it uses the streamfunction
computed by applying the inverse Laplacian to relative vorticity. For meridional
overturning it uses the mass streamfunction evaluated on latitude and σ
interfaces. Canonical axes and the diagnostic's sign convention orient the
paths before the display transform positions the arrowheads.
[Explorer circulation rendering](../src/tropoi/representation/visual/README.md#circulation-contours).

Physical snapshot frames use backend-neutral panel-group metadata to display
`Prognostic state` and `Diagnostic fields` headings with a subtle separator;
the renderer knows only group geometry and styling. BVE places relative
vorticity in the prognostic group and derives streamfunction and velocity
streamlines from the same state. SWE places relative vorticity, horizontal
divergence, and `h' = Phi'/g` in the prognostic group and derives velocity
streamlines instantaneously. History-dependent diagnostics remain in the
diagnostic time-series products rather than snapshot frames.

Complex spectral panels use the shared `SpectralCoefficientMapSpec` with an
explicit encoding. The default `phase-magnitude` encoding maps the fixed
coefficient phase interval `[-pi, pi)` to cyclic hue and maps amplitude dB
relative to the timeline-wide valid-coefficient maximum onto saturation at
value 1 (default floor `-60 dB`), so weak coefficients fade
toward white without losing phase information in strong coefficients. The
optional `magnitude` encoding retains the scalar magnitude view. Both use the
complete persisted `0 <= l,m <= l_max` array extent in every frame; no
cumulative-power crop is applied, and the invalid `m > l` triangle is neutral
gray rather than an ordinary zero. `FigureTimeline` freezes one magnitude
normalization from the complete sequence before rendering either individual
frames or the representative overview.

A BVE run directory looks like this:

```text
runs/
├── latest_run.txt
└── <run-id>/
    ├── manifest.json
    ├── config.json
    ├── diagnostics/
    │   ├── timeseries.csv
    │   └── spectra.npz
    ├── figures/
    │   ├── invariant_drift.png
    │   ├── cfl_history.png
    │   ├── spectral_health.png
    │   └── spectra.png
    ├── vorticity_coeffs.npy
    ├── vorticity_grid.npy
    ├── bve_snapshot_times.npy
    ├── bve_summary.png
    └── snapshots/
        ├── physical/
        │   ├── timeline.png
        │   └── t<seconds>s.png
        └── spectral/
            ├── timeline.png
            └── t<seconds>s.png
```

An SWE capsule uses `swe_coeffs.npy` (shape `(N, 3, L+1, L+1)`, ordered as
relative vorticity, horizontal divergence, and perturbation geopotential),
`swe_snapshot_times.npy`, and `swe_summary.png` in place of the BVE state and
summary products. Its physical and spectral snapshot products and final
summary are regenerated from those persisted arrays.

The intended semantic categories are:

```text
runs/
└── <run-id>/
    ├── manifest.json
    ├── config.json
    ├── diagnostics/
    ├── states/       # currently BVE's three state/time .npy files at capsule root
    ├── figures/      # diagnostic figures; summaries are currently at root
    ├── snapshots/    # physical/spectral frames and representative overviews
    └── logs/         # reserved; CLI stdout is not persisted yet
```

Which figures exist depends on the run's plot selection (`--plot` /
`--no-plots`): `figures/` comes from the `diagnostics` plot product,
`snapshots/{physical,spectral}/` comes from `snapshots`, and the model summary
comes from `summary`. Each snapshot representation has one deterministic
frame per stored state and a vertically assembled overview of at most five
physical-time representatives. The `.npy` state files and `diagnostics/`
data are written regardless of plot selection.

`config.json` is the authoritative model/CLI configuration: the historical
psx-bve key set plus the additive keys `snapshot_mode`, `n_snapshots`,
`snapshot_times` (the resolved schedule in seconds), and `plots`.
`dt_snapshots` is the interval between states (`duration/(N-1)` in count mode). `manifest.json`
adds the exact command, UTC creation time, run **status**
(`running` → `completed` or `failed`, with a concise error record on
failure), Git commit/branch/dirty flag, Python and library versions, GPU,
transform, state sampling, and actual product sampling.

Run ids encode UTC timestamp, scenario, rotation state, resolution, l_max,
and a snapshot tag (`dtNh`; `snapN` in earlier runs that stored fewer than two
states). Legacy interval-mode runs keep the
historical run-id form byte-for-byte. New canonical (count-mode) runs also
append a short 8-hex-character deterministic hash of the resolved
scientific configuration (backend, dimensions, duration, viscosity,
quadrature, snapshot schedule); purely locational fields (`out`,
`experiment`, `overwrite`) and derived artifacts (`plots`) are excluded
from the hash. Two runs that differ only in output location share a hash;
two runs that differ scientifically are strongly disambiguated by it (the
digest is 32-bit, so a same-second collision between distinct scientific
configurations is very unlikely, not impossible). Figures embed
run metadata; `--overwrite` reuses a directory but first removes known
generated artifacts so a stale plot selection cannot survive alongside a
new run configuration.

The authoritative scientific diagnostics are `diagnostics/timeseries.csv` (one
flushed row per accepted step, including energy, relative and absolute
enstrophy, circulation, CFL, high-degree content, and periodic transform
residuals) and `diagnostics/spectra.npz` (degree spectra). The viewer summary is
useful for visual inspection but is not the scientific invariant record.
`vorticity_coeffs.npy` is the saved spectral state; `vorticity_grid.npy`
contains plotting snapshots; and `bve_snapshot_times.npy` is their
authoritative time axis in seconds. BVE and SWE timeline frames can be
regenerated from these persisted arrays without rerunning either model.

New manifests also carry two additive, versioned blocks derived from the
resolved configuration: `state_schema` (the stored fields' row layout,
dimensions, units, conventions, support, geometry, vertical coordinates and
environment provenance) and `diagnostic_definitions` (the CSV column
meanings, including the structured `high_l_enstrophy_frac` definition). They
are descriptive only — never part of `run_config` or the scientific hash —
and `open_simulation` reads them, inferring the known historical layouts for
older capsules and saying so ([SAVED_RUNS.md](../src/tropoi/temporal/SAVED_RUNS.md)).

A capsule is reproducible when it archives the fully expanded canonical CLI
invocation that produced it ([reproducibility policy](REPRODUCIBILITY.md));
a `.trop` capsule keeps the exact arguments given to the public CLI, but not yet
their full expansion (issue #124). Beyond that, a capsule is reproducible
only to the extent recorded by its manifest. Runs from
a dirty tree require the uncommitted patch as well as the commit, and the
current `random_low_l` scenario does not record an RNG seed. Treat those as
explicit exceptions, not bitwise-reproducible experiments.

Diagnostic plots can be regenerated from the saved authoritative CSV/NPZ data
without rerunning the model:

```powershell
python -c "from pathlib import Path; from tropoi.representation.diagnostics.bve import plot_diagnostics; r=Path('runs'); plot_diagnostics(r/'<run-id>')"
```

## How to add or compare a backend

1. Implement `GridGeometry` for coordinates, point count, areas/weights,
   optional structured shape, and a documented CFL length scale.
2. Provide a transform with `transform`, `inv_transform`, `weights`, and
   `l_max`, producing the shared dense coefficient layout.
3. Subclass `SphericalGridBackend`; define supported quadrature names and
   construct/cache each `ProductSpace` with a provenance label.
4. Register the pairing in `make_backend` (`spatial/spherical_backend.py`) and in
   `Planet.generate` (`spatial/planet.py`)/the CLI if it
   is a user-facing grid.
5. Run the same transform, Jacobian, velocity, diagnostics, RH4, provenance, and
   end-to-end tests used for both current backends.

### Native code (C++)

The conductive substrate's step, the semi-implicit leapfrog step, the column
radiative transfer, the boundary layer's implicit diffusion, the sigma-coordinate column operators
and the coupling step of the spectral curl and divergence, with the numerical
algorithms they use, have one canonical implementation in portable C++:

* `src/tropoi/numerics/native/pt`: the portability layer, Thomas,
  safeguarded Newton, the table-lookup primitives and the canonical ordered
  summation (`blocked_pairwise_sum`, adjacent pairwise trees over blocks of
  16);
* `src/tropoi/physics/native/pt`: material laws and the substrate's
  pointwise terms; the two-stream layer formulas and adding, and the
  correlated-k and band-Planck lookups (`pt/physics/radiation`);
* `src/tropoi/physics/native/drivers`: the radiative transfer's column
  composition (`radiation_column.h`) and its CUDA and CPU drivers;
* `src/tropoi/spatial/native`: the sigma-coordinate column operators and the
  weak-form curl and divergence, with their CUDA and CPU drivers;
* `src/tropoi/temporal/native`: the backward-Euler composition and the CUDA
  and CPU drivers; the semi-implicit leapfrog step and its CUDA driver.

Python composes and configures; `tropoi.temporal.substrate_native` launches
the native code. One launch per step validates the forcing, forms the
absorbed constant, solves every column and writes the converged evaluation
and each column's temperature extent. The host then reads one three-integer
summary: the largest iteration count, whether any column failed, and whether
any forcing was invalid. Python works out the exact error message only after
a failure. The report's sums stay CuPy reductions, in the reference order
(decision U3). Its elementwise remainder and the airless runner's per-step
accumulation are each one CuPy kernel, written in the reference's operation
order with `__dmul_rn` products; tests check them bit for bit against the
plain-expression forms.

**Libraries and their identity.** Each owning layer declares its native
library in `tropoi/<layer>/native/library.py`, with the build tooling of
`tropoi/numerics/native/build.py` (host flags, NVRTC options, digest, and
the ABI and digest check on load). A library's identity is the
`#include` closure of its driver with the flags, so a change to one owner's
headers re-identifies only the libraries that include them:

| Library | Owner | Drivers | Content |
| --- | --- | --- | --- |
| `tropoi.numerics._native` | numerics | `numerics/native/drivers/host_driver.cpp` | the numerical algorithms on their own, for tests against independent implementations |
| `tropoi.physics._radiation_native` | physics | `physics/native/drivers/{radiation_host.cpp,radiation_cuda.cu}` | the radiative transfer (`tropoi.physics.radiation.native`) |
| `tropoi.physics._column_diffusion_native` | physics | `physics/native/drivers/{column_diffusion_host.cpp,column_diffusion_cuda.cu}` | the boundary layer's implicit solve (`tropoi.physics.column_diffusion`) |
| `tropoi.spatial._sigma_native` | spatial | `spatial/native/drivers/{sigma_column_host.cpp,sigma_column_cuda.cu}` | the sigma-coordinate column operators (`tropoi.spatial.sigma_native`) |
| `tropoi.spatial._curl_div_native` | spatial | `spatial/native/drivers/{curl_div_host.cpp,curl_div_cuda.cu}` | the coupling step of the weak-form curl and divergence (`tropoi.spatial.curl_div_native`), called by `SpectralOperators` on CuPy arrays only |
| `tropoi.temporal._substrate_native` | temporal | `temporal/native/drivers/{host_driver.cpp,cuda_driver.cu}` | the substrate step |
| `LEAPFROG` (no CPU library) | temporal | `temporal/native/drivers/leapfrog_cuda.cu` | the semi-implicit leapfrog step of the primitive equations (`tropoi.temporal.leapfrog_native`), around the model's batched transforms; templated on its number type (`pt::real`, and `pt::single` for the experimental FP32 modes, SEMI_IMPLICIT.md §11) |

`Radiation.fluxes` runs the native transfer on CuPy arrays (CUDA) and on
NumPy arrays (the CPU library); there is no Python fallback, so CPU radiation
needs the built library. Per stream, the GPU path is one prepare launch, one
launch that solves every (column, spectral point) and adds each block of 16
points with warp shuffles, and one launch that adds the blocks; the
table-bounds check reads back once per call. Optical-depth profiles of the
gray providers and the analytic stellar providers stay Python, as their
single definitions. The Python transfer it replaced is kept, until its
removal (stage R3), as the migration reference in
`tropoi/physics/radiation/_reference.py`.

* **GPU.** Nothing needs to be built. The headers ship as package data and
  NVRTC compiles them through CuPy at run time, specialized for each
  configuration. CuPy caches the result on disk, and the digest of the
  driver's include closure is part of the cache key.
* **CPU.** The libraries are built once, by setuptools, with GCC or Clang.
  Nothing is compiled at run time. Build them in either of these ways:

  ```bash
  pip install -e .                      # editable install (also builds it)
  python setup.py build_ext --inplace   # a source tree used with PYTHONPATH=src
  ```

  The extensions are optional, so a machine without a C++ compiler still
  installs the package and runs on the GPU. CPU execution then fails, and
  says how to build the libraries. A library built from other sources or
  flags is refused at load, so rebuild after changing a header. Each
  worktree builds its own copy. CI builds the libraries and asserts that
  they load. Windows/MSVC is not supported for the CPU build yet. Colab has
  `g++`, so `pip install -e .` there builds it.
* **Floating point.** FP64. No product is contracted into an FMA: on the
  device every product is `__dmul_rn` and CuPy's default flags are used, and
  the host builds with `-ffp-contract=off`.
* **Execution policy.** Runs execute on CUDA. The CPU build is for
  verification, selected only explicitly: `backend="numpy"`, the hidden
  `--device cpu` of the airless command, or
  `TROPOI_EXECUTION=cpu-verification` (`tropoi.run.execution`; decisions
  D6/U6). There is no fallback: without a usable GPU a run fails and says
  how to request CPU verification.
* **Provenance.** Every airless run records the implementation in
  `config.json` (`substrate_implementation`): the source digests, the
  backend, the device specialization and NVRTC version, or the host
  library's compiler and flags. Its `environment` records what ran: the
  backend, `precision: float64`, and the GPU for a CUDA run or the CPU
  model for a CPU run (`execution_identity`, which does not import CuPy for
  a CPU run).

### Tests

```powershell
pytest
```

The full suite needs a working CUDA GPU. Without CuPy or a GPU, the tests that
need CUDA skip themselves and the host-only tests still run. On a Windows
machine whose global pytest temp directory has stale ACLs, use a
workspace-local directory:

```powershell
pytest --basetemp .pytest-tmp
```

`requirements-dev.txt` includes the runtime pins, an editable package install,
pytest, and ipykernel.

#### Continuous integration

`.github/workflows/tests.yml` runs the suite on every push, on `ubuntu-latest`
with Python 3.12 and without CuPy, since GitHub-hosted runners have no GPU. It
installs the runtime pins minus CuPy and the architecture-tool pins, then
installs the package with `--no-deps` so CuPy is not pulled back in. CI
therefore covers the host-only tests: configuration, CLI, run capsules,
saved-run API, provenance, layout, and the architecture tool. It does not run
the CUDA numerics (transforms, tendencies, runners, benchmarks).

For routine changes, run the GPU regression suite with the long convergence
checks excluded:

```powershell
python -m pytest -m "not slow"
```

Four two-day T21 L10 convergence tests carry the registered `slow`
marker: the centred complete-scheme check in `test_centred_damping.py`, the
two Held–Suarez convergence checks in `test_held_suarez_scheme.py`, and the
semi-implicit thermal-wave check against RK4 in `test_semi_implicit.py`. Their numerical
criteria, resolutions, timesteps and durations are unchanged. Other GPU
tests, including short rest checks and the five-day stability checks, remain
in the routine suite; this selection is not a fixed runtime guarantee.

Run the long checks when changing their numerical dependencies (the PE
tendencies, transforms, semi-implicit solver, startup, damping or RAW filter),
and run the full suite before releases:

```powershell
python -m pytest -m slow -vv -s --durations=10
python -m pytest
```

Bare `pytest` still selects everything; no default skip or exclusion is
installed. CPU CI also keeps its full selection and naturally skips the
CUDA tests. Changes confined to documentation, viewer presentation or
unrelated interfaces do not require repeating long convergence experiments.
Record the tested commit, environment and selection with each result; call
a result "full suite" only when the full selection was actually run.

The BVE coefficient-only import check runs in a fresh interpreter, so CuPy
imports by earlier GPU tests cannot cause a false failure.

A test that needs CuPy must skip without it, not fail:

- If its module imports CuPy, directly or through `src`, call
  `pytest.importorskip("cupy", reason=...)` before those imports. A
  `pytestmark` can't skip a module whose imports fail.
- If only one test needs CuPy, make the same call its first line.
- If it needs a GPU, not just an importable CuPy, add the file's `_has_cuda()`
  guard (`cupy.is_available()`).

`.github/workflows/architecture.yml` checks the generated architecture graphs;
see [docs/architecture/README.md](architecture/README.md).

### Benchmarks and audits

These scripts are intentionally outside normal pytest collection and write their
artifacts beneath ignored `runs/` directories:

```powershell
python tests/audit_r3_product.py res4
python tests/audit_r3_product.py res5
python tests/audit_r4_convergence.py
python tests/audit_r5_mechanism.py
```

`audit_r3_product.py res5` and fine-product configurations can require much more
GPU memory than the default run. Read each script's header before running it.
The README's Williamson-5 figure is an asset of its published run, drawn by
the pinned recipe [`figures/williamson5_t63_overview.py`](figures/williamson5_t63_overview.py).
The legacy BVE and RH4 figures in `docs/assets/` come from
[`readme_figures.py`](readme_figures.py) and ignored local runs
([docs/assets/README.md](assets/README.md)).
