# Column physics: where a gray Mars step spends its time

Gray Mars over MOLA, T42L25, FP64 unless stated, 31 December 2026. "Before" is `aff68c1` and "after" is
`668b492`, both on the branch `experiment/mars-precision` (#191 and #193); "after" adds the one-pass
convection kernel and the batched boundary layer. Measured with `tools/mars_precision/profile_step.py` of
that branch: three repeats in one process, synchronized only at the ends.

| ms per step | Before | After |
| --- | --- | --- |
| MX110, FP64 (40 steps, day 900) | 218, 231, 237 | 155, 156, 167 |
| MX110, FP32 (`single`) | 197, 205, 215 | 138, 147, 149 |
| T4, FP64 (300 steps, day 1374) | 40, 35, 41 | 30, 23, 30 |
| T4, FP32 (`single`) | 39, 41, 37 | 23, 30, 23 |

**On the MX110 the arithmetic dominates.** Convection went from 49 to 4 ms and the boundary layer from about
84 to 60 ms, by the synchronized profile.

**On a T4 the host dominates.** The host side takes about 25 ms a step (cProfile over 100 steps, its own
overhead and the waits for results included), most of it launching thousands of small GPU operations, while the native dynamics take 2.5 ms. FP32 shows no gain beyond the scatter of the
repeats, because it only makes those 2.5 ms and their transforms cheaper. Fewer launches would help there:
the boundary layer takes about 14 ms (25 before), and the hydrostatic integral inside it is the largest single item.

**Held–Suarez on the same T4**, T42L20, three repeats of 2000 steps, no output: 2.27–2.33 ms in FP64 with the
mass free, 2.35–2.40 with it held, 0.81–0.84 in FP32. FP32 is 2.9 times as fast with the mass held in both.

**Same results.** From the day-900 state the boundary layer's tendency is identical bit for bit, and the
convective target differs by at most 1.1e-10 K (`compare_state.py`: a record of what
was run, not a tool. It needs two checkouts of `experiment/mars-precision` at the paths written in it).

`raw/t4` and `raw/mx110` hold the profiler's output: `bare` timings, `no-convection` and
`no-boundary_layer` with that part left out, `sync` with every part synchronized (for attribution only), and
`host` from cProfile.
