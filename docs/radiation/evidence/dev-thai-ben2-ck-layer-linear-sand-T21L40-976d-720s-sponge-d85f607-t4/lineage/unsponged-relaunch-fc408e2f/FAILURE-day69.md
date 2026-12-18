# The 976-day sand run stopped at day 69.25 (2026-12-14)

Config fc408e2f…, code d85f607, T4. The k-table refused an air temperature of 99.95 K (table: 100-400 K,
`bounds = "error"`). All 228 files on the VM were mirrored and matched by sha256.

Restarts from the day-65 checkpoint (`vm/diag.py`, `mirror/out-diag/*/rows.json`). "exact" restores both leapfrog
levels; the others restart from the current level alone, r720 being their control:

| Run | Step | Radiation | Result |
|---|---|---|---|
| exact720 | 720 s | hourly | same failure, 99.95 K, last good step day 69.25 |
| r720 | 720 s | hourly | refused, last day 69.38 |
| r360 | 360 s | hourly | refused, last day 69.42 |
| r180 | 180 s | hourly | refused, last day 69.00 |
| rad1 | 720 s | every step | refused, last day 69.37 |
| clamp30 | 720 s | hourly, `bounds = "clamp"` | 30 days completed to day 95; crossings in cross.txt |

- Not the issue-#47 time-step instability: independent of a factor 4 in step, and comp_mode does not grow.
- Not the radiation hold.
- A transient at 2-8 Pa: winds rise from ~240 to 350-450 m/s, then fall to ~200-240 m/s by day 95.
- Vorticity coherence between the top levels rises and the l >= 15 energy share falls during the run-up.

Not established: whether the size of the transient is physical. The model has no sponge, and T21 and the
40-level grid were not varied. clamp30 recorded no surface or gyre fields.
