# Mars without a boundary-layer scheme: two years, six states a sol

`dev-mars-gray-mola-drag` at T21 with 25 levels, run on a Colab T4 at `448a8d6` on 31 December 2026: 641 856 steps
of 184.948425 s (480 a sol), day 1373.96, two orbits, without a restart or a non-finite value. It took 2 h 47 min at
0.0156 s per step, snapshots included. These are measurements of a gray model, not a validation against Mars. No pass
or fail criterion has been set.

It differs from [`dev-mars-gray-mola`](../gray-mars/README.md) in resolution (T21, not T42), in precision (FP32 leapfrog
steps with the mass held), and in what acts near the ground: Rayleigh drag instead of the FHZ06 boundary layer.

![Surface temperature through the seasons, solstice winds, spectrum of surface pressure, and its daily lines](seasons-and-days.png)

| | Year 1 | Year 2 |
| --- | --- | --- |
| Absorbed sunlight, W/m² | 107.552 | 107.553 |
| Outgoing thermal radiation, W/m² | 107.653 | 107.590 |
| Net at the top, W/m² | −0.100 | −0.037 |
| Net into the ground, W/m² | −0.080 | −0.040 |
| Mean surface temperature, K | 197.5 | 197.4 |
| Energy residual, W/m² | −0.0030 | −0.0031 |
| Strongest wind anywhere, m/s | 220 (day 542) | 210 (day 1181) |
| Strongest wind at the lowest level, m/s | 143 (day 482) | 132 (day 1157) |
| Coldest and warmest air, K | 89.9, 274.5 | 87.4, 276.2 |

The first four rows are means over whole orbits of every step; the rest come from samples once a day (`analyse.txt`),
which can miss an extreme. At the same season, year 2 is 0.09 K cooler at the surface than year 1. Mean surface pressure stayed at 666.1098 Pa, to 3e-9 %, because the mass fixer holds it.

**Days and seasons**

- In the spectrum of ln(surface pressure), the lines at 1 and 2 cycles a sol stand about 5 000 and 17 000 times above
  the median within 0.1 cycle a sol of them. Averaged over the planet they are 0.97 % and 0.51 % of surface pressure (rms).
- The daily line is strongest near both solstices (up to 1.4 %) and weakest near the equinoxes (0.8 %), in both years.
- Weather shows as a broad rise around a period of 6 sols, and another between 2 and 3 sols.
- At the solstices the zonal-mean westerly jet of the winter hemisphere reaches 138 and 143 m/s.

**The drag** is Held & Suarez's (1994): 1.157e-5 s⁻¹ (1 per 86 400 s) at the surface, falling linearly in σ to zero at
0.7. These are Earth's idealized numbers, chosen before the run and not fitted to anything. The kinetic energy that the
drag, the sponge and the hyperdiffusion remove goes back as heat.

**Limits**

- **Winds near the ground are strong.** The lowest level reaches 143 m/s, against 66 m/s in the T42 run with FHZ06.
  Resolution and precision differ too, so this does not isolate the drag.
- The surface heat exchange still takes its coefficient from FHZ06 (equations 12–14, with Mars's roughness).
- FP32 steps have not been compared with FP64 for Mars.
- With 6 states a sol, the 4th and 5th harmonics of the day fold onto the 2nd and the 1st.
- No CO₂ condensation, so no seasonal pressure cycle, and the polar night falls to about 90 K, far below the frost point
  near 148 K.
- Gray radiation, a constant dust haze whose optical depth (0.3) is a choice without a source, one albedo and one
  regolith everywhere.

**In the viewer**

![Amplitude and phase of the daily temperature wave at σ = 0.366](viewer-daily.png)

The daily temperature wave at σ = 0.366, up to 5.7 K. Colour is phase, strength is amplitude, and *Limits* is set to
*This frame*; with the whole run's limits the map is almost white. The capsule takes 1177 MiB of GPU memory for the
states and opens on a 2 GB MX110 with #198: loading took 14 to 51 s, the first daily map 8 to 17 s, later ones 1 s, a spectrum 9 to
15 s. Other programs on that computer take up to about 430 MiB of the card at times. In two of three openings the radiative
fluxes, and in one of them the surface temperature too, were left out for lack of memory, with a message; the rest worked. The frequency view uses 8024 of the 8025 states, because the last one falls 16 steps after the one before. The
frequency amplitude of wind speed does not fit in 2 GB.

**Checks:** a second program, which does not use tropoi's reader, compared all 8025 states and surfaces, 50 flux samples
and 8 records of the capsule with the run's files: identical. The zonal-mean wind that `figure.py` makes from the saved
states of year 2 differs from the run's own time mean (686 daily samples of the second half) by 0.05 m/s rms, of 23. The viewer's daily and
twice-daily temperature waves at σ = 0.366, over the planet, match a double-precision calculation on the CPU to 3e-7 of
their maximum.

The capsule is 1205 MiB and is not in the repository: SHA-256
`2ede53ccb70dd0c4362e68317aa971314568d9a558533a64bec25f5b66fd5840`. It holds the full command line that made it,
also in `command.txt`. `tropoi run dev-mars-gray-mola-drag` resolves to the same configuration (SHA-256 `e200a235…`) and
packs the capsule itself. The four Python programs here read the run directory.
