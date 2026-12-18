# Below 100 K: the THAI archive, SOCRATES, and two more diagnostics (2026-12-14)

Supplements `FAILURE-day69.md` and corrects its scope (end of this file).

## Archive minima (`tmin.py`, `tmin-*.json`, `meta.py`)
All 6-hourly samples, all levels of T (UM: top 12 of 38 levels only).

| Model | top level | coldest T anywhere read | at | samples < 100 K |
|---|---|---|---|---|
| LMD-G | 4.1 Pa | 115.4 K | 4.1 Pa | 0 / 244 |
| UM | 13 Pa | 132.2 K | 13 Pa | 0 / 244 |
| ExoCAM | 1.1 Pa | 134.0 K | 19.8 Pa | 0 / 244 |
| ROCKE-3D | 14.1 Pa | 149.6 K | 14.1 Pa | 0 / 250 |

UM is labelled `hourly: point`. The other files do not say whether samples are
instantaneous or 6 h means; a mean would hide short extremes. The archive is the
equilibrated 61 days, so it says nothing about spin-up. Only ExoCAM and LMD-G
have levels in the 2-8 Pa region where our run failed.

## SOCRATES (MetOffice/socrates main, `1a0edea2`)
- `inter_pt_lookup.F90` clamps T (and p) to the table edge, silently. Clamp already
  present in the 2015 initial import; `2985c5fe` (2015) fixed it for tables whose
  T grid varies with pressure, which this one's does not.
- `planck_flux_band_mod.F90`/`interp1d.F90`: emission uses the actual T; the
  Planck table in `sp_lw_17_dsa_mars_k` spans 1-500 K.
- Our `bounds="clamp"` does the same: clipped T for k, actual T for Planck.
- The exact SOCRATES revisions used by the THAI runs were not identified.

## Restarts from day 55 (re-initialised, not exact, continuation)
720 s: refused, last good day 67.54. 360 s (hourly radiation): last good day 63.38.

## Slab ground, same grid/step/radiation, from day 0
`dev-thai-ben2-ck-layer-linear`, config `bddd7da4...`: refused between days 65
and 70 at 94.99 K. The sand is not needed for the failure.

## Corrections to FAILURE-day69.md
- It is not the time-step instability diagnosed under #47. The issue's other
  subject, the unresolved, unsponged top of this grid, is NOT excluded.
- `clamp30` shows the model gets through when opacities are held at 100 K; it
  does not show that the 78 K / 500 m/s episode is physical.
- The adjacent-level "coherence rise" rests on few snapshots; do not cite it.
