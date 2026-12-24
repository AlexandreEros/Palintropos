# Examples

## Saved runs

Two completed runs to open without simulating anything:

```sh
tropoi viewer examples/W5.trop examples/THAI-Ben2-3d.trop    # on a CUDA GPU; press O for the lines
tropoi view examples/W5.trop                                 # in the browser, on the CPU
```

| File | Run | Saved |
|---|---|---|
| `W5.trop` (22 MiB) | Williamson et al. (1992) case 5: shallow-water zonal flow over an isolated mountain, triangular truncation 63, 96 × 192 grid, 15 days | every hour, 361 states |
| `THAI-Ben2-3d.trop` (25 MiB) | THAI Ben 2, a tidally locked planet with a dry CO₂ atmosphere, over a sand ground: truncation 21, 40 levels, days 970–973 | state, surface and ground every 3 hours, 25 samples; radiative fluxes once a day |

Each file records its command, configuration and commit in `trop.json`. Williamson 5 starts
from its analytic initial state, so its command can be run again as it is. Ben 2 starts from the day-970
checkpoint of a longer run, which is not in the repository, and needs opacity tables that are
not either; `run/fork.json` in the file identifies the checkpoint. It is a sample to look at, not
evidence for a benchmark.

## Scripts

These scripts exercise public preparation, persistence and visualization
interfaces. [Custom initial states](../src/tropoi/run/custom/INITIAL_STATES.md)
and [terrain import](../src/tropoi/spatial/terrain/IMPORT.md) explain their
contracts and CPU/CUDA requirements.

- `terrain_planet.py`: synthetic terrain preparation and preview.
- `mola_mars.py`: real Mars MOLA terrain and isothermal-rest checks.
- `mola_mars_evolving.py`: idealized dry perturbation, resting control and
  timestep comparison, with [dated evidence](../docs/validation/mars_evolving_2026-10-27/README.md).

Use each script's `--help` where provided and inspect its explicit physical
parameters. Worked examples demonstrate the documented path; they do not
establish real planetary climates or arbitrary-terrain accuracy.
