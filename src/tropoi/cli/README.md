# Command-line interface

`main.py` is the single `tropoi` entry point declared in `pyproject.toml`.
It parses arguments and dispatches to [run orchestration](../run/README.md);
`terrain.py` prepares terrain, `generate_planet.py` builds the procedural
planet view and `clear_cache.py` manages compiled CUDA cache files.

`capsule.py` implements explicit `tropoi capsule fetch` and offline
`tropoi capsule verify`. The [published-run catalogue](../../../docs/runs/README.md)
owns archive locations, full checksums, core file lists and retrieval examples.

`experiment.py` implements `tropoi run EXPERIMENT`, `tropoi list
experiments|models` and `tropoi inspect EXPERIMENT` over the
[experiment catalogue](../run/experiment/README.md): listing, inspection and
execution resolve names through the same code, so what is listed is what
runs. `main.py` sends `tropoi run X` there unless X is one of the
flag-configured solvers (`bve`, `swe`, `pe`, `airless`).

Run `tropoi --help`, `tropoi run --help`, `tropoi list experiments` and
`tropoi inspect EXPERIMENT|RUN_PATH` for discovery. Help, configuration validation and
inspection work without CUDA. Numerical runs and terrain projection require
CUDA; the [architecture](../../../docs/ARCHITECTURE.md#cpu-and-gpu-requirements)
defines the boundary. Detailed examples live with their
[owning subsystems](../README.md), rather than in duplicate CLI guides.

`tropoi run airless` runs an airless-body experiment of independent conductive
columns. It takes the options of `python -m tropoi.run.airless run`, which
stays available unchanged, plus `--show-config` in place of its
`show-config` command.

`tropoi view RUN_DIR [RUN_DIR ...]` opens the local offline viewer. The same
page explores atmospheric capsules and airless archives.
Pass the intended capsule directories explicitly. See the
[interactive viewer guide](../representation/visual/README.md#interactive-capsule-viewer)
for quantities, the four-coordinate explorer, vertical coordinates, backend
selection and PNG export.

`tropoi viewer [RUN ...]` opens the GPU viewer in a desktop window. With runs
named, it opens the first; with a directory of runs, or nothing (`runs/` and
`docs/runs/` of the current directory), it lists what it finds in a window to
choose from. It needs a CUDA GPU and the `viewer` extra (pyglet), on Windows or
Linux. See the [GPU viewer guide](../representation/visual/gpu_viewer/README.md),
which also says what only `tropoi view` can show.
