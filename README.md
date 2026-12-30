# Palintropos

**A planetary physics laboratory: make a world, change its rules, and watch
the physics respond.**

What happens to an atmosphere if the planet spins faster, if its gas is
replaced, if a continent-sized mountain range is raised, or if it starts from
a temperature field nobody would choose on purpose? Palintropos exists to try
such experiments and let the consequences come out of real mathematical and
physical models: spherical-harmonic dynamics on the GPU, physical
parameterizations, and diagnostics that show what the system actually did.

What it can do today:

- **Fluid dynamics on a rotating sphere.** Barotropic vorticity, rotating
  shallow water and a dry hydrostatic primitive-equation (PE) atmosphere,
  with conservation diagnostics. The PE core reproduced the Held–Suarez
  benchmark climate and shallow water agreed with an external model on
  Williamson test case 5, both measured at earlier commits
  ([validation](#validation-measured-not-guaranteed)). Under the
  [reproducibility policy](docs/REPRODUCIBILITY.md), neither result yet
  validates the current general simulator
  ([audit](docs/validation/REPRODUCIBILITY-AUDIT.md)).
- **Atmospheric physics for the PE core.** Two-stream gray radiation, dry
  convective adjustment, a slab surface with sensible-heat exchange, and
  frictional heating, plus optional boundary-layer diffusion, a
  Monin–Obukhov surface layer and a top sponge. Real-gas (correlated-k)
  optics exist at development level.
- **Worlds.** Orbits, rotation and illumination from one geometry
  (eccentric, oblique, tidally locked, resonant or retrograde); gas
  compositions, thermodynamics and stars; terrain from a formula, your own
  Python function or elevation data such as Mars MOLA.
- **Airless worlds.** Heat conduction through layered, temperature-dependent
  regolith under a radiative surface and a geothermal flux, for bodies such
  as Mercury, run from a preset or a configuration file.
- **Exploration.** An offline browser viewer (`tropoi view`) with maps,
  sections, profiles, time series, reductions, streamlines and
  streamfunctions; a GPU viewer in a desktop window (`tropoi viewer`) that
  holds every saved state of a run in GPU memory and plays through any
  coordinate; and saved runs that reopen from Python or the shell with their
  configuration and provenance.

**Where it stands (v0.4.0).** Palintropos is research software in active
development. Experiments are currently set up from presets, configuration
files or Python; making the whole experiment lifecycle usable without
writing code is the main direction of the project. The physics is dry: there
is no moisture, cloud or aerosol model, and terrain is fixed. Held–Suarez and
Williamson 5 passed their acceptance criteria at earlier commits, Held–Suarez
through a benchmark-specific driver; neither has yet been evaluated through
the general framework as the [reproducibility policy](docs/REPRODUCIBILITY.md)
requires; gray radiation is tested in a restricted
regime; the Mars, THAI and correlated-k work is development. Running over a
real planet's terrain or with its parameters does not make a run a model of
that planet's climate. Details: [limitations](#limitations),
[changelog](CHANGELOG.md).

![Williamson test case 5 at T63: static terrain; free-surface perturbation with streamfunction contours at days 0, 5, 10 and 15 on one colour scale; conservation drift and kinetic-energy spectral complexity](docs/runs/20260730T011700Z_williamson5_rot23p93h_r4_l63_dt120h_45406d82_668e6c9a/assets/overview.png)

*Williamson test case 5, flow over an isolated mountain, from the canonical T63
run (Gauss–Legendre grid 96 × 192, ℓ ≤ 63, inviscid; commit `668e6c9a`,
2026-07-30, one GPU run). A zonal jet meets a conical mountain (top left: the
band-limited terrain) and sets up a global wave train over 15 days. The maps
share one colour scale for the free-surface perturbation η′ = H − H̄ (blue
above the resting level H̄ = 5637 m, red below; the blue band is the
equatorial bulge of the balanced jet). The lines are evenly spaced contours of
the streamfunction ψ, closer where the flow is faster; they omit the divergent
wind, which carries at most 0.08 % of the kinetic energy. The circles are the terrain at 500, 1000 and
1500 m. Layer mass stays bit-identical to day 0 at every step. Over 15 days,
total energy drifts by −7.9 × 10⁻⁷ (recorded every step) and potential
enstrophy by −8.5 × 10⁻⁶ (evaluated at the four saved states only). In
kinetic-energy mode space, the flow starts as a single mode (mean degree
⟨ℓ⟩ = 1) and spreads to ⟨ℓ⟩ ≈ 2.7 and about 4.4 effective modes by day 15.
[Definitions and full evidence →](docs/validation/williamson5_mri_2026-07-30.md#41-spectral-complexity-of-the-t63-snapshots)*

The figure is an asset of the run it draws, which is published with a
checksum receipt in [docs/runs](docs/runs/README.md). It is drawn by a
pinned recipe, and every number it shows is in
[overview.json](docs/runs/20260730T011700Z_williamson5_rot23p93h_r4_l63_dt120h_45406d82_668e6c9a/assets/overview.json).
To redraw it (needs CUDA), or to draw the same kind of overview for any saved
run:

```powershell
python docs/figures/williamson5_t63_overview.py   # this figure, from its recipe
tropoi plot RUN_PATH                               # default overview of any saved run
```

### Real terrain in the interactive viewer

![Interactive globe of Mars from MOLA topography: the model terrain at l_max 42 with radial relief exaggerated twenty times, centred on the Tharsis region with Olympus Mons near the upper-left limb; side panel with the Model/Source layer switch, the exaggeration slider at x20, and an elevation colour bar in metres](docs/validation/mola_terrain_2026-10-22/mola_globe_l42.png)

*Mars topography from NASA PDS MOLA MEGDR (4 px/deg), resolved at ℓ ≤ 42 on a
Gauss grid and shown in the self-contained terrain viewer (browser capture).
Layer: Model, the coefficients the solver uses. Relief exaggerated ×20 for
display only. The colour bar is in metres and spans both layers. Details and
provenance:
[docs/validation/mola_terrain_2026-10-22](docs/validation/mola_terrain_2026-10-22/README.md).*

```bash
python examples/mola_mars.py show mola/megt_4ppd.nc --lmax 42 --units m --centre 0 -95 --exaggeration 20 --out mola --open
```

The command needs CUDA and the converted MOLA grid; see
[src/tropoi/spatial/terrain/IMPORT.md](src/tropoi/spatial/terrain/IMPORT.md#real-data-mars-from-mola).

Terrain for your own planet can also come from a formula or from a function
in your own Python file. Sampling is done on the CPU and preparation on CUDA:

```bash
tropoi terrain prepare --expression "1200*cos(radians(lat))**2*cos(2*radians(lon))" --resolution-deg 2 --lmax 21 --solver pe --out terrain/my_planet
tropoi terrain prepare --function "./my_terrain.py:height" --resolution-deg 2 --lmax 21 --solver pe --out terrain/my_planet
```

See [src/tropoi/spatial/terrain/IMPORT.md](src/tropoi/spatial/terrain/IMPORT.md#a-height-expression-or-a-python-function).

## What you can study with it today

- **How rotating flow organizes itself.** Vortex interaction, Rossby–Haurwitz
  waves, mountain-forced wave trains and forced jets, measured against the
  invariants the continuous equations conserve.
- **How a planet's parameters shape its circulation.** Rotation, radius,
  gravity, composition, orbit, obliquity and stellar forcing are inputs, and
  a dry atmosphere can be forced by Held–Suarez relaxation or by gray
  radiation with a surface and boundary layer.
- **How energy moves between scales and between components.** Saved states,
  per-step diagnostics and energy-budget series show spectral redistribution,
  conservation drift and where radiative energy goes.
- **How the surface of an airless world heats and cools.** Diurnal and
  seasonal temperature cycles through layered regolith under any orbit and
  rotation.
- **How much the numerics affect the result.** The same model can run on two
  grids that share one spectral layout, exposing quadrature and orientation
  error.

These are experiments with idealized models. The Held–Suarez baseline passed
the declared comparison with Dinosaur under stated parameters; that is a dry
benchmark, not a predictive climate for arbitrary planets. The radiative
path shares one description of composition, molecular properties and stellar
illumination ([shared physics](docs/radiation/SHARED_PHYSICS.md)) with the
standalone single-scattering sky page ([sky view](docs/SKY_VIEW.md)), which is
a visual prototype, not a validated sky colour. What each radiative and
boundary-layer component has and has not established is in the
[radiation status](docs/radiation/README.md).

## Model cores

All three cores are spectral (spherical harmonics, `float64`/`complex128`).
BVE and SWE use explicit RK4. PE also has a semi-implicit stepper, used for
the long forced runs ([SEMI_IMPLICIT.md](src/tropoi/temporal/SEMI_IMPLICIT.md)).

| Core | Command | Prognostic state | Evidence so far | Limits |
|---|---|---|---|---|
| **Barotropic vorticity (BVE)** | `tropoi run bve` | relative vorticity | RH4 traveling wave on both grids; conservation and rotation-equivalence tests | Single layer, non-divergent. Optional Laplacian viscosity has no stability control of its own |
| **Rotating shallow water (SWE)** | `tropoi run swe` | vorticity, divergence, perturbation thickness geopotential | Linear gravity-wave dispersion, Williamson 2, exact lake at rest over terrain, Williamson 5 compared with an external model; [cases 1–7 measured](docs/validation/williamson-suite.md) | Single layer; optional ∇⁴ damping. Terrain is an analytic Gaussian mountain, the benchmark cone, or imported from an elevation file through a saved initial state ([TERRAIN_IMPORT.md](src/tropoi/spatial/terrain/IMPORT.md)) |
| **Dry hydrostatic primitive equations (PE)** | `tropoi run pe` (RK4); `python -m tropoi.run.held_suarez` (HS experiment) | per-level vorticity, divergence, temperature; ln surface pressure | Exact rest; smooth short evolution; analytic orographic balance (to roundoff on the Gauss grid); Held–Suarez forced climate, 1200 days at T42L20: all three acceptance tiers passed with the benchmark-specific driver ([STATUS.md](docs/held_suarez/STATUS.md)); not yet evaluated through the general framework ([reproducibility audit](docs/validation/REPRODUCIBILITY-AUDIT.md)) | Fixed user-chosen step, no CFL controller, no energy-conservation claim. Forcing is Held–Suarez only (Newtonian relaxation + Rayleigh friction, ∇⁸ hyperdiffusion); no moisture; radiation only through the radiative experiment driver |

Two further drivers build on these cores and on the shared physics:

| Driver | Command | What it runs | Status |
|---|---|---|---|
| **Radiative–dynamical** | `python -m tropoi.run.radiative run --preset … --run-dir DIR` | The PE core with radiation, convection, surface and optional boundary-layer physics | Gray Earth and Jupiter presets tested at T21 ([radiation status](docs/radiation/README.md)); the THAI presets are development |
| **Airless worlds** | `python -m tropoi.run.airless run --preset … \| --config FILE` | Conduction through stratified regolith under orbital illumination | Verified against analytical solutions and an independent code ([Planet One status](docs/validation/PLANET-ONE-STATUS.md)) |

Both drivers, and the Held–Suarez experiment, are separate programs selected
by the experiment's model, reached through presets or launchers. Their
results are historical evidence about those programs; the
[reproducibility audit](docs/validation/REPRODUCIBILITY-AUDIT.md) records
what the [policy](docs/REPRODUCIBILITY.md) still requires.

BVE and SWE recompute their timestep ceiling after every accepted state;
SWE includes the gravity-wave speed. The PE command uses a fixed RK4 step;
the separate Held–Suarez driver uses fixed-step semi-implicit integration.
Details: [SHALLOW_WATER.md](src/tropoi/temporal/tendencies/SHALLOW_WATER.md),
[PE runner guide](src/tropoi/run/pe/GUIDE.md),
[numerical conventions](src/tropoi/spatial/CONVENTIONS.md).

**Two grids, one coefficient layout.** Every core runs on either grid, chosen
with `--backend`:

- **`gauss-latlon` (default): the reference grid.** A Gauss–Legendre
  latitude–longitude grid. It transforms band-limited fields exactly to
  floating-point precision: in one measured round trip at `L = 21`, the
  relative L2 residual was ≈ 7 × 10⁻¹⁵. Its `--nlat`/`--nlon` default to the
  sizing for `--l-max` (the 3/2 quadratic rule, even `nlat`, `nlon = 2·nlat`,
  so `L = 21` → 32×64 and `L = 42` → 64×128); giving either one overrides it.
- **`geodesic`: deprecated, experimental.** An icosahedral grid. Its
  quadrature is approximate and depends on how the grid is oriented: the same
  round trip left a residual of ≈ 1 × 10⁻². Its unstructured points admit no
  separable transform either, so every transform on it is a dense
  basis-matrix product. It is retained and selectable (`--backend geodesic`,
  which warns) for the validation work that uses it, never implicitly.

## Install

You need Git and an NVIDIA GPU with its driver. Simulations and the GPU viewer run
on the GPU; without one you can still open, inspect, view (`tropoi view`) and read
saved runs, and airless runs can execute on the CPU for verification.

### Linux and WSL 2

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # uv, if you do not have it
git clone https://github.com/AlexandreEros/Palintropos.git
cd Palintropos
uv sync --extra viewer
source .venv/bin/activate
tropoi viewer examples/W5.trop      # a run that comes with the repository
```

`uv sync` needs no `sudo` and no system Python. It creates `.venv` with Python 3.13
(`.python-version`), downloading it if necessary, and installs the exact versions in
`uv.lock`: CuPy, pyglet, which draws the viewer's window, and NVIDIA's CUDA 11.8
libraries (NVRTC, cuBLAS, cuFFT, cuRAND). The download is about 0.9 GB. No CUDA toolkit
is needed and there is no `LD_LIBRARY_PATH` to set: `tropoi` loads those libraries
from the environment itself. In each new terminal, activate the environment again, or put
`uv run` before the command.

- **Python must be 3.12 or 3.13.** CuPy 13.4.0 has no build for 3.14, the default
  `python3` of recent Ubuntu releases.
- **Under WSL 2** the driver is the one installed in Windows; do not install an NVIDIA
  driver inside WSL. The window appears through WSLg, which Windows 11 includes.
- **The window needs OpenGL and X11 libraries** that desktop systems have. On a minimal
  Ubuntu: `sudo apt install libgl1 libglx-mesa0 libgl1-mesa-dri libx11-6 libxext6
  libxinerama1 libxrandr2 libxxf86vm1 libfontconfig1 libfreetype6`.
- **`uv sync` installs exactly the extras you name** and removes others, so name all you use:
  `uv sync --extra viewer --extra terrain`. `terrain` reads NetCDF:
  [elevation files](src/tropoi/spatial/terrain/IMPORT.md) and
  [other models' output](docs/ARCHITECTURE.md#output-of-other-climate-models). For simulations without the
  viewer, `--extra cuda` is enough; with a CUDA 11.x toolkit of your own already on
  the library path, no extra is.
- **Without uv**, with Python 3.12 or 3.13: `python3.13 -m venv .venv`, activate it, then
  `pip install -e ".[viewer]"`.

If something is still missing, `tropoi viewer` lists all of it before it reads any data.

### Windows

The viewer and the simulations run natively; WSL is not needed. Install Python 3.12 and
the [CUDA Toolkit 11.8](https://developer.nvidia.com/cuda-11-8-0-download-archive), which
supplies the CUDA libraries there. In PowerShell:

```powershell
git clone https://github.com/AlexandreEros/Palintropos.git
cd Palintropos
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -e ".[viewer]"
tropoi --help
```

If PowerShell blocks the activation, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, which applies to the current
session only, and activate again.

### Versions and native libraries

Recorded environments, not a compatibility guarantee: Windows with Python 3.12.12, CuPy
13.4.0 and CUDA 11.8 on a GeForce MX110; WSL 2 (Ubuntu) with Python 3.13.18 and the locked
versions on the same GPU; and, for the completed Held–Suarez runs, Colab Tesla T4 / CuPy
14.0.1 / CUDA 12.9–13.0 ([provenance](docs/held_suarez/STATUS.md)). CUDA 11.8 predates the
GeForce RTX 50 series. For CUDA 12.x the CuPy package is `cupy-cuda12x==13.4.0` instead
of `cupy-cuda11x`; install only one of the two. That combination has not been tested.

Installing also builds the native CPU libraries when a GCC or Clang compiler is
available; without one (as on native Windows, where MSVC is not supported) it
installs without them. GPU runs do not need them, including the `jupiter-schneider-liu`
preset, whose initial column is solved on the GPU. CPU execution does, for example
`python -m tropoi.run.radiative column`, which otherwise refuses (exit status 2) with the
build instructions ([native code](docs/ARCHITECTURE.md#native-code-c)).

Package names:

| What | Name |
|---|---|
| Distribution | `palintropos` |
| Python import | `tropoi` |
| Command-line tool | `tropoi` |

Use `tropoi` for all commands. The former `aeolus` and `psx-*` commands and
the pre-reorganization Python import paths have been retired; see the
[current import conventions](docs/ARCHITECTURE.md#imports-and-persisted-historical-names).

## Quick start

This runs a short two-vortex BVE smoke test: `l_max = 8`, about half an hour of
simulated time.

```powershell
tropoi run two-vortices-quick
```

On an MX110 the whole run took about 30 s (measured 2026-09-23). The command
prints the absolute path of the `.trop` file it wrote under `runs/` and updates
`runs/latest_run.txt`.

Every experiment is a named definition, a document of your own, or one that
extends another:

```powershell
tropoi list experiments              # what can be run: BVE, SWE, PE, Held–Suarez, radiative, airless
tropoi inspect earth-gray-dry        # the resolved configuration, before anything runs (no CUDA)
tropoi run rh4                       # one-day Rossby–Haurwitz wave-4 validation configuration
tropoi run williamson5               # Williamson 5 at T42; williamson1, 2-tilted, 3, 4 and 6 are there too
tropoi run earth-gray-dry --duration "10 d"              # gray-radiation dry Earth, checkpointed
tropoi run rh4 --set planet.rotation_period="12 h"       # change one physical input
tropoi run my_planet.toml            # a document of your own (extends = "earth-gray-dry", ...)
tropoi view runs/<run>.trop          # explore a saved run in the browser
tropoi viewer                        # choose a run under runs/ and explore it on the GPU
tropoi viewer runs/<run>.trop        # the same, for one run
tropoi viewer runs/<run>.trop --quantity u --x latitude --y vertical --mean longitude   # open on a selection
tropoi import-gcm Ben1_ExoCAM.nc --out exocam.gcm   # another climate model's published output
tropoi viewer runs/<run>.trop exocam.gcm            # open it beside a run
```

A document is TOML in sections that mean the same thing for every model
(planet, orbit, star, atmosphere, surface, terrain, initial, physics,
discretization, integration, time, output): see the
[experiment documents](src/tropoi/run/experiment/README.md).
`tropoi run <bve|swe|pe|airless> --help` lists the older per-model flags,
which remain available for those four models:

```powershell
tropoi run bve --backend gauss-latlon --scenario two_vortices --days 10
tropoi run airless --config tests/fixtures/airless/ceres-equatorial-column.airless.json --steps 8640 --out runs/ceres
```

## Outputs and saved runs

A completed run is one self-contained file, `runs/<run>.trop`. It opens in
anyone's viewer, without the run's directory, its dataset or this checkout. It is
an ordinary ZIP file holding four NumPy arrays, all with the same five axes (time,
variable, layer or interface, latitude or degree, longitude or order) and each with
its own sample times:

| Array | Contents | Space |
|---|---|---|
| `atmosphere.npy` | the prognostics on levels: ζ, δ, T (PE), ζ, δ, φ (SWE) or ζ (BVE) | spectral |
| `surface.npy` | ln pₛ (PE), surface temperature | spectral, grid |
| `substrate.npy` | ground temperature, by depth | grid |
| `radiation.npy` | longwave and shortwave fluxes at the layer interfaces | grid |

`trop.json` says what each variable is (units, representation, scale and offset),
gives the times, levels, grid and constants, and keeps the exact command line and the
resolved configuration. `run/` holds the run's own records: diagnostics time series,
spectra, the manifest. An array the model has no use for has no samples.

```python
import numpy as np, json, zipfile
arrays = np.load("runs/my-run.trop")         # arrays["atmosphere"], arrays["surface"], ...
about = json.loads(zipfile.ZipFile("runs/my-run.trop").read("trop.json"))
```

While it runs, a simulation writes a directory (states, checkpoints), so that an
interrupted run can be resumed by the same command. When it completes, the capsule is
written, compared value by value with that directory, and only then is the directory
deleted. `--keep-intermediates` keeps it; a run that others will continue from
(`--continue-from`) or fork (`--fork-from`) needs its checkpoints, so keep them there. `tropoi finalize RUN_DIR`
does the same for a completed directory. Airless runs still write a directory.
`tropoi finalize RUN_DIR FORK_DIR --out FILE.trop` joins a run and the fork that carried it on
unchanged from its last checkpoint into one capsule: the state they share is stored once, the
records of both are kept, and neither directory is deleted.

A run renders no images. Draw them afterwards with `tropoi plot RUN`
(written to `RUN-assets/` beside the capsule), or ask the run for its older image products with
`--plot diagnostics`, `--plot snapshots`, `--plot summary` or `--plot all`.

Every completed capsule holds the initial state (`t = 0`) and the final one. How many are
saved is controlled by `--n-snapshots N` (default 5, at least 2, both ends included), or by
an interval, which adds the end when the duration is not a multiple of it. A run
started with `--continue-from` begins with the state it continues from.
`--fork-from CHECKPOINT` starts a new trajectory from the complete restart state of a
radiative run instead. The duration, the physics, the code and the environment may differ;
the grids, the ground's cells and the time step must be the parent's. The run is recorded as
a fork, with what was changed, never as a replay. States and
diagnostics are always written, whatever `--plot` selects.

Radiative runs save the fluxes less often than the states, every fourth saved state
by default; `output.radiation_interval_steps = N` saves them every N steps instead.
Fluxes are computed by the steps, so there are none at `t = 0`.
`output.radiation_steps = [0, 122, 610]` saves instead the fluxes of the states at those steps,
0 being the initial state, and always those of the last state.

**Spin-ups.** `time.stop = {kind = "toa_balance", limit_w_m2 = 1.0, hold_orbits = 10,
block_orbits = 3, blocks = 10, confidence = 0.95}` ends a radiative run at the first orbit where
the net flux at the top of the atmosphere, averaged over the last 30 orbits, and the average its
trend gives for the next 10 both lie within the limit by their margins of error. The margins come
from the scatter of 3-orbit means, since swings that last a few orbits cancel in a longer mean
([`equilibrium.py`](src/tropoi/run/radiative/equilibrium.py)); `time.duration` is then the
longest it may run. `time.stop = {kind = "orbits", orbits = 110}` ends the run with that orbit,
which need not end on a whole day. Either rule writes the orbit means to `events.jsonl`.
`output.precision = "single"` writes everything but the checkpoints as 32-bit floats,
`output.ground = false` leaves the ground below the skin to the checkpoints, and
`output.keep_final_checkpoint = true` keeps the last checkpoint beside the
`output.keep_checkpoints` rolling ones. A checkpoint carries its run's configuration, so
`--fork-from` needs only that one file. With `--no-capsule` the result stays a directory.

**Inspect a run from the shell.** This works without a GPU and never
initializes CUDA:

```powershell
tropoi inspect runs                              # summary of the latest run
tropoi inspect runs --snapshot -1 --field zeta   # one saved state: time, units, shape, convention checks
```

**Read a run from Python.** The Simulation/Snapshot API is read-only. Opening a
run memory-maps its arrays without CUDA:

```python
from tropoi.representation.archive import open_simulation

sim = open_simulation("runs")                # a .trop file, a run directory, or a base dir with latest_run.txt
sim.times                                    # saved times in seconds
snap = sim[-1]                               # index of a saved output, not a time
snap.state["zeta"].coeffs                    # read-only (l, m) coefficient view
snap.plot(output_path="zeta_last.png")       # renders the same figure the run produced
```

**Draw a run.** `Simulation.plot` and `tropoi plot` draw any saved BVE, SWE or
PE run; you choose the filled quantity, contours, the wind overlay, the saved
times and the diagnostics panels:

```python
from tropoi.representation.visual.views import Map, StreamfunctionContours

sim.plot()                                   # default overview -> RUN-assets/overview.png
sim[-1].plot("flow.png", Map(None, vectors=StreamfunctionContours()))  # streamlines alone
sim.quantities()                             # what this run can draw: meaning, units, cadence
```

**Look at a PE atmosphere in 3D.** `sim.view()` writes one self-contained HTML
page that opens offline. It shows the terrain globe and a translucent native σ
surface placed at its hydrostatic geopotential height, coloured by temperature,
pressure, vorticity or divergence, with optional horizontal streamlines and
sliders over saved times, levels, exaggeration and opacity. It runs on the CPU
and also opens Held–Suarez experiment directories:

```python
sim = open_simulation("runs/hs-T42L20-prod-002")
sim.view("hs.html", times=[0, -1], levels=[0, 10, 19])
```

![Held–Suarez day 1200: relative vorticity on native level 6 of 20 (σ = 0.275) drawn as a translucent surface at its geopotential height, with instantaneous streamlines over a breaking jet](docs/validation/atmosphere_view_2026-10-23/held_suarez_vorticity_sigma0275.png)

*Held–Suarez run 002 at day 1200: relative vorticity on σ = 0.275 (8.8–10.0 km),
×20, in the exported page (browser capture). See
[src/tropoi/representation/visual/ATMOSPHERE_VIEW.md](src/tropoi/representation/visual/ATMOSPHERE_VIEW.md).*

**Draw a Held–Suarez climate.** On a Held–Suarez experiment, `sim.plot()` draws
the six latitude–σ sections from the saved states, on the CPU, as a PNG plus a
PDF beside it. A strip under the sections shows the run's daily mass drift,
kinetic energy and temperature:

```python
sim = open_simulation("runs/hs-T42L20-prod-002")
png = sim.plot()                                   # RUN/assets/overview.png + overview.pdf
png = sim.plot("hs.png", interval=(1000, 1200), sidecar=True)   # 1000 < day <= 1200; numbers in hs.json
```

![Held–Suarez run 002: zonal-mean wind and temperature, eddy momentum and heat fluxes, eddy kinetic energy and temperature variance on native σ levels, with daily mass drift, kinetic energy and temperature below](docs/validation/held_suarez_climate_2026-11-04/hs-T42L20-prod-002_climate.png)

Held–Suarez run 002 (T42L20). The sections are equal-weight means of the 100
saved states in 200 < day ≤ 1200. [ ] is the zonal mean on a native σ level and
\* the departure from it in each state; eddy products are formed before
averaging. The bottom strip draws every simulated day (grey: the averaging
window):
- mass, which the dry forcing conserves, drifts by 2.0 × 10⁻⁶ over 1200 days;
- kinetic energy and temperature, which are not conserved, have settled
  before the window.

This is a description of the run's climate, not validation evidence. Its
acceptance verdicts are in [STATUS.md](docs/held_suarez/STATUS.md).
Definitions, sampling, scales, and the round-off match with the production
statistics are in
[climate figure reference](src/tropoi/representation/visual/HELD_SUAREZ_CLIMATE.md).
[PDF](docs/validation/held_suarez_climate_2026-11-04/hs-T42L20-prod-002_climate.pdf).

```powershell
tropoi plot runs                                            # -> <latest run>/assets/overview.png
tropoi plot runs --list-quantities                          # no GPU needed
tropoi plot runs --map vorticity --vectors arrows --snapshots 0,-1
tropoi plot runs --vectors streamfunction                   # psi contours (SWE/PE: rotational wind)
```

- The fields are `zeta` (BVE), `zeta`/`delta`/`phi` (SWE), and
  `zeta`/`delta`/`temperature`/`ln_ps` (PE).
- `Snapshot.plot` and `Simulation.plot` build nothing until you call them.
  Maps of physical fields need CUDA: the run's model is rebuilt once. Without a
  view, `Snapshot.plot` draws the run's own snapshot figure;
  `representation="spectral"` renders that on the CPU, for BVE and SWE only.
- Figures belong to their run: by default they go to `RUN/assets/`, the only
  place inside a run that plotting writes. `assets/` holds derived,
  reproducible products; it is not part of the run's evidence, identity or
  checksums. `-o PATH` writes elsewhere.
- Values that exist only at saved states, such as potential enstrophy, are
  drawn as markers, never as a per-step line.
- BVE winds are drawn as evenly spaced contours of the streamfunction ψ. They
  are the exact streamlines, and closer lines mean faster flow. SWE and PE
  overviews use ψ contours too when the divergent wind carries at most 1 %
  of the kinetic energy in every map shown. Otherwise they draw streamlines
  integrated through the full wind, where line width, not line density,
  shows speed. The key states which was chosen and why.
- SWE overviews colour the free-surface perturbation η′ = H − H̄: white at
  the level the same volume would have at rest, blue above it, red below.
- The API does not interpolate in time or restart runs.

Full reference: [src/tropoi/temporal/SAVED_RUNS.md](src/tropoi/temporal/SAVED_RUNS.md).

**Run your own planet and initial state (BVE, SWE).** Define a planet,
discretization, and resolved spectral state in Python, save them as
versioned JSON plus `.npy` arrays, reload them in any process (no GPU
needed), and run them through the same lifecycle as the presets:

```python
from tropoi.run.custom import load_initial_state, run_initial_state

state = load_initial_state("my_state")      # CPU only: validated, verified, digest-checked
run_dir = run_initial_state(state, duration_days=1.0, n_snapshots=5)
```

or, from the shell, `tropoi run bve|swe --initial-state my_state --days 1`.

States are prepared from callables `f(lat, lon)`, sampled arrays or
spherical-harmonic coefficients, with projection residuals, mean modes and
(SWE) positive thickness checked and reported. See
[src/tropoi/run/custom/INITIAL_STATES.md](src/tropoi/run/custom/INITIAL_STATES.md) and the
runnable examples in [examples/](examples).

**Terrain from elevation files.** Read a global NetCDF, 16-bit PNG or TIFF
elevation map, resolve it on the model grid, and look at exactly what the
solver will use before running anything: `world.plot()` for a static figure,
`world.view()` for an interactive 3D globe (one self-contained HTML file).
The resolved terrain and its source provenance go into SWE initial states
and the runs made from them, and into PE runs (`tropoi run pe --terrain DIR`).
See [src/tropoi/spatial/terrain/IMPORT.md](src/tropoi/spatial/terrain/IMPORT.md),
[examples/terrain_planet.py](examples/terrain_planet.py) (synthetic terrain),
and [examples/mola_mars.py](examples/mola_mars.py) (real Mars topography from
MOLA).

![Two opposite-signed vortices on a rotating sphere: relative vorticity with streamfunction contours at days 0, 10, 15 and 25 on one colour scale; conservation drift and kinetic-energy spectral complexity](docs/runs/20260926T051829Z_two-vortices_rot24h_r4_l21_dt120h_e5dfc047_50ae9e93/assets/overview.png)

*A BVE example: two compact vortices of opposite sign on a sphere with a
24 h rotation break up into a turbulent, planetary-scale flow over 25 days.
This is the published run
[`20260926T051829Z_two-vortices_…`](docs/runs/20260926T051829Z_two-vortices_rot24h_r4_l21_dt120h_e5dfc047_50ae9e93)
(Gauss–Legendre grid 128 × 256, ℓ ≤ 21, inviscid), drawn by the default
`tropoi plot`. The lines are contours of the streamfunction ψ, the exact
streamlines of this non-divergent flow, and closer lines mean faster flow.
Recorded every step, the kinetic energy stays within 6.1 × 10⁻⁴ of its
initial value and the absolute enstrophy within 1.1 × 10⁻⁴.*

## Validation: measured, not guaranteed

The numbers below are measurements of the discrete solvers in specific
configurations. They are not analytic guarantees. Conservation is measured, not
proven: the saved state keeps modes above the cut at which nonlinear tendencies
are truncated.

Except for the Williamson suite, they are historical evidence about the
implementation and execution path that produced them, and none of them yet
validates the current general simulator in the sense of the
[reproducibility policy](docs/REPRODUCIBILITY.md): see the
[audit](docs/validation/REPRODUCIBILITY-AUDIT.md). The suite's cases 1–6 ran
through the current framework from commands that state every input
([what was checked](docs/validation/williamson-suite.md#is-each-run-composable-by-an-ordinary-user));
case 7 also needs an external file. The audit does not classify the suite yet.

| Evidence | Result | When and where |
|---|---|---|
| Williamson 5 vs the MRI-JMA reference model, day-0 check with tolerances fixed in advance (T42, T63) | **passed** by 3–4 orders of magnitude | commit `668e6c9a`, 2026-07-30; Gauss grid; NVIDIA RTX PRO 6000 Blackwell on Google Colab |
| Williamson 5, 15-day inviscid runs (T42, T63) | completed; mass drift **0.0** (bit-identical); energy drift **+3.4 × 10⁻⁷ / −7.9 × 10⁻⁷** | same |
| Williamson 5, day-15 free surface vs MRI-JMA | weighted RMS difference **5.6 m / 4.7 m**, on a layer about 5620 m deep | same |
| Williamson (1992) cases 1–7 against exact solutions, MRI-JMA and NCAR | measured, no verdict: the paper sets no tolerances ([numbers](docs/validation/williamson-suite.md)) | commits `a7c6175` and `3c1726a`, 2026-12-30; MX110 |
| RH4, 5 days, matched timestep | relative energy drift: geodesic **−4.46 × 10⁻⁴**, Gauss **−1.34 × 10⁻¹⁰** | `feat/latlon-grid` review, 2026-07-12; MX110 |
| Held–Suarez forced climate, 1200 days, T42L20, semi-implicit, criteria fixed in advance (run `hs-T42L20-prod-002`) | **A PASS, B PASS, C PASS** | solver `a52ea20`, 2026-10-03/04; Colab Tesla T4; 1200 days in 9.9 h wall |
| Held–Suarez, the earlier run `hs-T42L20-prod-001` (lagged damping, Δt 900 s) | A PASS, **B FAIL** (B2 only; cause measured), C PASS | solver `206ef25`, 2026-09-30/10-01. Kept in the record: verdicts as reported, never edited |

Each result was measured with the implementation at the commit shown. Later
changes, such as v0.4.0's default transform and grid, have not yet been
re-evaluated against these benchmarks; that needs fresh runs against the same
acceptance criteria, not the old runs' checksums, composed through the public
CLI and the general framework ([policy §8](docs/REPRODUCIBILITY.md#8-acceptance-criteria)).

**Williamson 5 is a comparison between two numerical models.** Williamson 5
has no exact solution: the reference is another model's high-resolution
output, which has its own discretization error. The results do not claim
agreement with truth, identical agreement with MRI-JMA, or a convergence
order (two resolutions cannot measure one).
[Full report →](docs/validation/williamson5_mri_2026-07-30.md)

The day-zero field contract checks that the MRI reference and solver use
the same free surface, fluid depth and mountain before comparing evolved
states. The source-cited [field semantics](notebooks/W5_MRI_SEMANTIC_AUDIT.md)
and [pinned notebooks](notebooks/README.md) preserve that contract.

**Tests.** [CPU CI](.github/workflows/tests.yml) runs configuration, storage,
host reconstruction, visualization and architecture checks without CuPy;
CUDA numerical tests skip there. For routine GPU regression use
`python -m pytest -m "not slow"`; run the long convergence selection when
its numerical dependencies change, and the full suite before releases.
[Test instructions](docs/ARCHITECTURE.md#tests) explain the selections and
environment boundaries. Historical suite counts are not current coverage.

## Limitations

- No moisture or time-varying terrain in any solver. Radiation is the
  idealized gray scheme of the radiative–dynamical experiments (prescribed
  optical depths), correlated-k optics in development presets only (tables
  imported locally, not shipped), and the standalone single-scattering sky
  page, a visual prototype. None validates a planetary climate or a sky
  colour. Real terrain can be imported (SWE initial states,
  `tropoi run pe --terrain`), but only as fixed band-limited bottom
  topography. PE forcing is Held–Suarez or the radiative driver; boundary-
  layer diffusion is opt-in and used only by development presets. BVE and
  SWE are unforced. The terrain from `Planet.generate` is decorative only.
- Airless worlds are conduction-only, with no atmosphere. The Mercury
  evaluation is incomplete, and the Ceres fixture is a short idealized
  transient, not an equilibrated or validated Ceres climate.
- BVE and SWE are single-layer.
- The semi-implicit stepper exists for PE and was used for the Held–Suarez
  runs; BVE and SWE are explicit RK4 only. There is no stability control for
  explicit viscosity. The PE core has no CFL control.
- The geodesic grid's quadrature is approximate and depends on how the grid is
  oriented. The Gauss grid is the reference.
- Atmospheric integration requires CUDA/CuPy; saved-run reading, host
  synthesis, many views and CPU CI work without it. There is no independent
  CPU dynamical core to cross-check the GPU solver. Airless runs use CUDA by
  default and the CPU only for explicit verification, which needs the native
  libraries (GCC or Clang; not MSVC).
- The separable transform needs a Gauss grid it can factorize; other grids,
  including the geodesic grid, fall back to the dense evaluator, whose memory
  limits resolution on small GPUs. Windows display GPUs can hit driver
  timeouts (TDR) on large kernels.

Details: [current limitations](docs/KNOWN_LIMITATIONS.md).

## License

Original Palintropos material is under the [BSD Zero Clause License](LICENSE)
(0BSD): use it for anything, commercial or proprietary, without attribution.
Third-party material keeps its own terms: the Monin–Obukhov surface layer is
under Apache-2.0 and the CIE colour-matching data under CC BY-SA 4.0. The THAI comparison figures contain CC BY 4.0 data.
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the files.

## Navigating the repository

The [technical reference index](docs/README.md) connects current capability
claims to equations, code, tests and dated evidence. The [source index](src/tropoi/README.md)
explains each layer and leads to concise directory READMEs and subsystem guides:

- [Spatial numerics](src/tropoi/spatial/README.md): coefficient conventions,
  grids, transforms, operators, terrain and states.
- [Temporal models](src/tropoi/temporal/README.md): BVE/SWE/PE formulations,
  steppers and the saved-run interface.
- [Representation](src/tropoi/representation/README.md): archives, diagnostics,
  saved-atmosphere playback and climate figures.
- [Run orchestration](src/tropoi/run/README.md): configuration, fixed-step PE,
  custom preparation and the Held–Suarez experiment driver.
- [Architecture](docs/ARCHITECTURE.md) and [generated diagrams](docs/architecture/README.md):
  layer contracts, execution boundaries and static structure.
- [Validation](docs/VALIDATION.md), [Held–Suarez](docs/held_suarez/README.md)
  and [measurement records](docs/validation/README.md): accepted results,
  frozen criteria, scientific limits and reproducibility assets.
- [Changelog](CHANGELOG.md) and [release procedure](docs/RELEASING.md): what
  each version contains, what changed numerically and how releases are cut.
- [Examples](examples/README.md), [notebooks](notebooks/README.md) and
  [figure recipes](docs/figures/README.md): reproducible workflows.

Directories are meaningful navigation nodes when imported into a wiki.
Historical plans and resolved reviews remain in Git history; supporting
measurements, protocols, published capsules and figure recipes stay in the tree.
