# THAI Ben 2 over the sand: the last ten orbits at six-hourly cadence (verified replay)

DEVELOPMENT EXPERIMENT: not a THAI reproduction or a validation.

This is a continuation of run C, the 976-day run of #134 (`dev-thai-ben2-ck-layer-linear-sand-9899fb49`, commit `d85f607`). It restarts from run C's day-915 checkpoint and integrates the last ten orbits of TRAPPIST-1e (days 915–976, 7,320 steps of 720 s), writing the full state every 30 steps (6 h). Everything else is run C's configuration.

## Invocation

Run on 16 Dec 2026 at commit `70d991b` (#136) on a Colab Tesla T4, through the public CLI. The VM ran `python -m tropoi.cli.main` with the arguments in [`argv.json`](argv.json), followed by `--out /content/out-replay30`. In short:

```bash
tropoi run dev-thai-ben2-ck-layer-linear-sand \
  --set ...                                   # run C's fully expanded settings (argv.json)
  --set output.state_interval_steps=30 \       # the only change: 122 -> 30
  --continue-from /content/parent/dev-thai-ben2-ck-layer-linear-sand-9899fb49/checkpoints/checkpoint-s000109800.npz \
  --out /content/out-replay30
```

The parent inputs, which are run C's files uploaded to the VM, are identified by SHA-256 in [`parent-inputs-sha256.json`](parent-inputs-sha256.json):
- the day-915 checkpoint and the 13 later ones;
- the coincident state files;
- `config.json`, `series.json` and `means.npz`.

These run-produced inputs are permitted under REPRODUCIBILITY.md §4 (owner ruling, 16 Dec 2026).

- **Run directory:** `dev-thai-ben2-ck-layer-linear-sand-2e34f06a`.
- **`config_sha256`:** `f6993bf3f30d12b91669f19030b56bdb2e02a1e695cc45e401b9543c58ba590c`.

## Verified replay

The commit differs from run C's, so the continuation was admitted only as a verified replay (`capsule/parent.json`). Before the run started:
- the VM's environment was checked against run C's recorded environment and was identical: Python 3.13.18, NumPy 2.4.6, CuPy 14.0.1, CUDA runtime and driver 13000, Tesla T4, `Linux-6.6.159+-x86_64-with-glibc2.39` ([`vm-setup.json`](vm-setup.json));
- the parent checkpoint passed its SHA-256 and `meta_sha256` checks;
- the configuration matched run C's except for `state_every_steps`.

During the run, every output both runs write was compared bit for bit as it was written ([`capsule/verification.json`](capsule/verification.json), status `ok`):

| Compared with run C | Count | Result |
|---|---:|---|
| Checkpoints, steps 109,800–117,120: all arrays (both leapfrog levels, skin, sand, held radiation, accumulators) plus trajectory metadata | 14 | identical |
| State, skin and substrate files at the coincident steps 111,630, 113,460, 115,290 and 117,120, and `d00976` | 15 | identical |
| `series.json`, `means.npz` | 2 | identical |

A separate script compared the mirrored files with run C's mirror afterwards and reached the same result: 224 arrays in 14 checkpoints, their metadata, 15 state files, the series and the means are all identical.

This establishes that commit `70d991b` reproduces run C's trajectory over this interval in this environment. It does not establish general equivalence of the two commits.

## The six-hourly record

There are 244 snapshots, at days 915.25–976.00, each a state, skin and substrate triple. That is the ten-orbit, six-hourly sampling of the THAI protocol ([Fauchez et al. 2020](https://doi.org/10.5194/gmd-13-707-2020)). ExoCAM's THAI time-mean file likewise records 244 time samples.

Means over days 916–976, from `series.json`, which is identical to run C's:

| | Palintropos | THAI GCMs ([Turbet et al. 2022](https://doi.org/10.3847/PSJ/ac6cf0), Table 4, as quoted in #134) |
|---|---:|---|
| Global mean surface temperature (K) | 238.99 | 239–245 |
| OLR (W m⁻²) | 182.0 | 174–184 |
| Bond albedo | 0.191 | 0.18–0.22 |
| TOA net downward (W m⁻²) | +0.10 | |

The albedo is 1 − absorbed / 225 W m⁻², i.e. the global-mean incident flux for S = 900 W m⁻².

Time-mean fields over the 244 snapshots ([`thai-metrics-915-976.json`](thai-metrics-915-976.json)), set beside the THAI archive's time means (`runs/ben2-976/gcm-metrics.json`):

| | Ts mean | Ts max | Ts min | Nightside mean | Zonal-mean u, equator, 250 hPa (m s⁻¹) |
|---|---:|---:|---:|---:|---:|
| Palintropos | 239.0 | 336.8 | 185.5 | 201.5 | 50.5 |
| LMD-G | 242.7 | 324.7 | 186.2 | 210.1 | 52.0 |
| ExoCAM | 245.1 | 328.2 | 183.0 | 216.5 | 17.0 |
| ROCKE-3D | 242.2 | 338.8 | 190.4 | 205.6 | 55.0 |
| UM | 239.3 | 332.7 | 188.7 | 206.0 | 34.6 |

These are measurements, not a verdict. No acceptance criterion has been set for them.

## Figures

All three compare time means over the 244 snapshots with the four THAI GCMs' time means.

![surface temperature](figures/ben2-surface-temperature.png)

![zonal-mean zonal wind](figures/ben2-zonal-wind.png)

![temperature profiles](figures/ben2-temperature-profiles.png)

- **Surface temperature:** the time-mean field, with the substellar point at the centre of each map.
- **Zonal-mean zonal wind:** on pressure levels, with the colour scale capped at ±100 m s⁻¹. LMD-G and ExoCAM exceed that near their model tops.
- **Temperature profiles:** the global mean, and the substellar and antistellar columns.
- **Method:** each model is interpolated in log p from its own time-mean pressure, with no extrapolation.
- **Reproduction:** the scripts and their inputs are in [`analysis/`](analysis/):
  - `fields.py` turns each snapshot into grid fields (CuPy);
  - `analyze.py` computes the window means and the metrics, using `gcm.py`;
  - `thai_figs.py` draws the figures;
  - `window-replay30-915-976.npz` holds the window means the figures were drawn from;
  - `gcm-metrics.json` holds the GCM metrics.

  The scripts expect the layout of `runs/ben2-976/`, with the THAI time-mean files under `thai/`. Those files are public (CC-BY) at `https://ckan-files.emac.gsfc.nasa.gov/thai/Ben2_time_mean_{LMDG,ExoCAM,UM,ROCKE3D}.nc` and are identified by SHA-256 in `analysis/thai-time-mean-SHA256SUMS`. `gcm.load` also opens the 760-day archive under `runs/diagnostics/`; the figures do not use it.

### What differs

These are descriptions, not judgements:
- **Nightside:** the nightside is the coldest of the five models (mean 201.5 K).
- **Surface minimum:** Palintropos's 185.5 K, in the mid-latitude nightside gyres, is the second lowest; ExoCAM's 183.0 K is lower.
- **Upper atmosphere:** above about 1 hPa Palintropos's zonal-mean wind is weak, under 10 m s⁻¹: easterly over the equator and westerly poleward of about 45°. In the same region:
  - LMD-G and ExoCAM superrotate at more than 100 m s⁻¹;
  - ROCKE-3D has weak mid-latitude easterlies;
  - the UM has easterlies of up to 90 m s⁻¹ near its top.

  This is the region of run C's sponge, whose angular-momentum behaviour is an open item of #134.

## Not produced, not evaluated, and open

- **Radiative flux maps** (OLR, absorbed stellar) were not produced. The snapshots hold the state, skin and sand, so the fluxes can be recomputed from them; this run did not do it.
- **Temporal standard deviations** over the window were not computed.
- **Open items from #134** are unchanged by this replay, because the trajectory is run C's:
  - the sponge's angular-momentum behaviour;
  - the energy residuals.
- **The canonical invocation** still starts from the named definition `dev-thai-ben2-ck-layer-linear-sand`. REPRODUCIBILITY.md §3 forbids that, and it is an open gap for every run of this experiment, not for this replay alone.

## The full capsule

The full run directory is 416 MB: 244 snapshot triples, 14 checkpoints and the run records. It is too large for Git. It is kept outside the repository, at `runs/ben2-976/mirror/out-replay30/dev-thai-ben2-ck-layer-linear-sand-2e34f06a/` in the owner's working tree.

Each of its 757 files is identified by SHA-256 in [`capsule-sha256.json`](capsule-sha256.json). Its small records are copied in [`capsule/`](capsule/): the configuration, the experiment record, the invocation, events, the parent record and the verification record.
