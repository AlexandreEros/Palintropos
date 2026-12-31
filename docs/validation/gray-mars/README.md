# Gray Mars over MOLA: two Martian years

`dev-mars-gray-mola` at T42 with 25 levels, run on a Colab T4 at `1523f77` on 31 December 2026: 641 856 steps,
day 1373.96, two orbits, 6.9 hours at 0.038 s per step, without a restart or a non-finite value. These are
measurements of a gray model, not a validation against Mars. No pass or fail criterion has been set.

![Surface temperature through the seasons, and the wind at the solstices](seasons-and-jets.png)

| | Year 1 | Year 2 |
| --- | --- | --- |
| Absorbed sunlight, W/m² | 107.555 | 107.552 |
| Outgoing thermal radiation, W/m² | 107.649 | 107.581 |
| Net at the top, W/m² | −0.094 | −0.029 |
| Net into the ground, W/m² | −0.068 | −0.034 |
| Mean surface temperature, K | 198.0 | 197.9 |
| Energy residual, W/m² | −0.0035 | −0.0035 |
| Strongest wind anywhere, m/s | 254 (day 504) | 221 (day 1160) |
| Coldest and warmest air, K | 89.9, 295.6 | 90.1, 301.7 |

The first four rows are means over whole orbits of every step; the rest come from samples
once a day (`analyse.txt`), which can miss an extreme. At the same season, year 2 is 0.05 K cooler at the surface.
At the solstices the zonal-mean westerly jet of the winter hemisphere reaches 141–142 m/s.

**Limits**

- **The atmosphere gained mass.** Mean surface pressure went from 667.09 to 671.33 Pa (+0.64 %), though the
  model has no source of air. The run is FP64 and this revision has no mass fixer for FP64 (#193 adds one, on by default).
  About 0.0013 W/m² of the energy residual is that added air; without it the residual would be −0.0048.
- No CO₂ condensation, so no seasonal pressure cycle, and the polar night falls to 90 K, far below the frost
  point near 148 K.
- Gray radiation; a constant dust haze whose optical depth, 0.3, is a choice without a source.
- One albedo (0.25) and one regolith everywhere; the deep ground still loses a little heat in year 2.

**Checks:** a second program, which does not use tropoi's reader, compared all 1691 states, 22 flux samples and
8 records of the capsule with the run's files: identical. The last checkpoint, alone in an empty directory,
continued for 486 steps exactly as it did beside its run. The capsule opens and plays in the GPU viewer on a 2 GB card,
except its `L` key, which needs a second copy of the data in memory.

The capsule is 972 MiB and is not in the repository: SHA-256
`7b90f1ab91c15599fb69796072f59d1a720e478b3b77490f991c067646a80d49`. It holds the full command line that made it.
`analyse.py` and `figure.py` read the run directory.
