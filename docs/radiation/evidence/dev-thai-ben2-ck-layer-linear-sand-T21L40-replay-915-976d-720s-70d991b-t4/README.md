# THAI Ben 2 over the sand: the last ten orbits at six-hourly cadence (verified replay)

DEVELOPMENT EXPERIMENT: not a THAI reproduction or a validation.

This is a continuation of run C, the 976-day run of #134 (`dev-thai-ben2-ck-layer-linear-sand-9899fb49`, commit `d85f607`). It restarts from run C's day-915 checkpoint and integrates the last ten orbits of TRAPPIST-1e (days 915–976, 7,320 steps of 720 s), writing the full state every 30 steps (6 h). Everything else is run C's configuration.

## Invocation

### As executed

Run on 16 Dec 2026 at commit `70d991b` (#136) on a Colab Tesla T4, through the public CLI. The VM ran `python -m tropoi.cli.main` with the arguments in [`invocation/argv-executed.json`](invocation/argv-executed.json), followed by `--out /content/out-replay30`. That file is the executed invocation, kept unchanged; the run's own record of it is [`capsule/invocations.jsonl`](capsule/invocations.jsonl). In short:

```bash
tropoi run dev-thai-ben2-ck-layer-linear-sand \
  --set ...                                   # run C's fully expanded settings (invocation/argv-executed.json)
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

### An explicit equivalent, without the named definition

The executed invocation names the definition `dev-thai-ben2-ck-layer-linear-sand`, which REPRODUCIBILITY.md §3 does not allow in a canonical invocation. An equivalent invocation without it can be built, with one limitation. The owner accepted it for this historical capsule on 18 Dec 2026 as an accommodation of the current CLI's limitations. That is not an amendment to the reproducibility policy, nor an endorsement of the configuration architecture. Both invocations are kept: the executed one above, and its verified explicit equivalent below.

- **What the definition contributes.** With all 70 overrides of the executed invocation applied, the definition's chain (`dev-thai-ben2` → `-ck` → `-layer-linear` → `-sand`) contributes only its `description` and `model = "radiative"`. Every other value of the merged document comes from an override.
- **The remaining preset.** One override pair, `atmosphere.composition="thai_ben2"` with `atmosphere.cp_temperature_k=250.0`, names a gas mixture (pure CO₂ in `tropoi/physics/data/mixtures.toml`) from which the gas constant and c_p are derived. The explicit invocation states the values it resolves to instead: `atmosphere.gas_constant_j_kg_k=188.926415463956` and `atmosphere.cp_j_kg_k=791.4851590100508`. The `thai_ben2` that remains in `physics.{longwave,shortwave}.mass_fractions` is not a preset: it is the absorber label recorded in the two k-tables (their `species`), which are §4 data identified by content hash.
- **Code defaults, made explicit.** In the executed invocation three resolved values come from defaults in the code rather than an override:
  - `convection`: absent, so no convective adjustment;
  - `drag`: absent, so no drag beyond the sponge and the boundary layer;
  - `mean_last_days`: 0, so no statistics window.

  The current CLI can state all three, and the explicit invocation does: `physics.convection=false`, `physics.drag=false` and `output.statistics_window="0 d"`. With them no resolved value comes from a code default; `check.py`'s resolution confirms it.
- **The limitation.** `tropoi run` always needs a document: a definition name or a document path, which must name the model. The public command has no other way to select the model. Its older per-model interfaces (`tropoi run bve|swe|pe|airless`) have no radiative model, and the module entry point `python -m tropoi.run.radiative` takes a `--preset` or a complete `--config` file, both of which §3 also excludes. The explicit invocation therefore uses [`invocation/radiative.toml`](invocation/radiative.toml), two lines holding only the schema and `model = "radiative"`, with no scientific or numerical value. Selecting the model without a document belongs to the broader CLI and configuration refactoring (follow-up 7).
- **The command.** [`invocation/command-explicit.txt`](invocation/command-explicit.txt) gives it in full: `tropoi run radiative.toml` followed by the 73 overrides of [`invocation/sets-explicit.json`](invocation/sets-explicit.json). Adding `--continue-from <run C's day-915 checkpoint>` gives this continuation. Without it the command would start a run from day 0 with this replay's 30-step snapshot cadence; whether that would reproduce run C at this commit has not been tested (the equivalence of `70d991b` with run C is established for days 915–976 only).
- **The check.** [`invocation/check.py`](invocation/check.py), CPU only, resolves both invocations. The resolved configuration, the `config_sha256` (`f6993bf3…`) and the execution fingerprint are identical, so the explicit one also names the run directory `…-2e34f06a`. Running it through the real command-line parser with `--show-config` gives the same `config_sha256`. The explicit command was not itself executed: it resolves to the same configuration, and no new integration was wanted.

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

The albedo is 1 − absorbed / 225 W m⁻², i.e. against the nominal global-mean incident flux S/4 for S = 900 W m⁻². The model's own incident flux, its Gauss quadrature of the configured illumination on this grid, averages 224.82 W m⁻²; against that the albedo is 0.190.

Time-mean fields over the 244 snapshots ([`thai-metrics-915-976.json`](thai-metrics-915-976.json)), set beside the THAI archive's time means ([`analysis/gcm-metrics.json`](analysis/gcm-metrics.json)):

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
  - `thai_figs.py` draws the three figures above;
  - `radflux.py` recomputes the fluxes (CuPy, with the k-tables on `TROPOI_OPACITY_PATH`);
  - `thai_flux_figs.py` draws the flux, provenance and variability figures, and writes `flux-variability-summary.json`;
  - `window-replay30-915-976.npz` holds the window means;
  - `gcm-metrics.json` holds the GCM metrics;
  - `fluxes-replay30-summary.npz` holds the per-snapshot global means, the time-mean and standard-deviation maps, and the complete held and reconstructed checkpoint fields.

  `radflux.py`'s full output (all 244 maps, 31 MB, SHA-256 `49357965ac68e36853e3752034e773d7e82aebb7e6bc11ac21da3becc00d232a`) is not committed; it is regenerated from the capsule.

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

### Publication versions

[`figures/publication/`](figures/publication/) holds all seven figures at 300 dpi and as vector PDF. [`analysis/publication.py`](analysis/publication.py) made them by running `thai_figs.py` and `thai_flux_figs.py` unchanged with a higher-resolution `savefig`.
- [`figures/publication/PROVENANCE.json`](figures/publication/PROVENANCE.json) records the scripts' and inputs' SHA-256, the software versions and each output's SHA-256.
- The regenerated `flux-variability-summary.json` is identical to the committed one.
- The 150 dpi figures above are unchanged.

## Top-of-atmosphere fluxes: recomputed, and what the integration used

The snapshots hold the state, skin and sand but no fluxes. Three flux records exist, and they are kept apart:

| Record | What it is | Where |
|---|---|---|
| **Used by the integration** | Radiation is refreshed every 5 steps from the RAW-filtered previous time level and held in between. Its daily global means are in `series.json`; its full fields only in the 14 checkpoints (`radiation_*` arrays), as held at each. | `capsule/` (series), the checkpoints in the capsule archive |
| **Recomputed from each snapshot** | The same code path (`ColumnPhysics.compute` with run C's configuration and k-tables, their content hashes checked on load), at source identical to `70d991b`, on the owner's GeForce MX110 (Python 3.13.18, NumPy 2.2.6, CuPy 13.4.1, CUDA runtime 11080), applied after the fact to each snapshot: state X^S, skin T_s^S, model time S Δt. The integration never evaluated radiation on exactly these inputs. | `analysis/radflux.py` |
| **Reconstructed next refresh** | The same code applied to each checkpoint's continuation inputs (filtered X^(S−1), skin T_s^S, time (S−1) Δt). These are exactly the inputs of the integration's next refresh, so this reconstructs the flux it used for steps S+1 to S+5. It was computed on the MX110 and stack above, not the integration's T4 environment, so it is not guaranteed bitwise equal to the integration's. | `analysis/radflux.py` |

The flux held at checkpoint S was computed at call S−5, from filtered X^(S−6), the skin after step S−5, and time (S−6) Δt.

How far apart the records are:
- **Global means.** Over the window, recomputed and used agree: OLR 182.021 W m⁻² both, absorbed stellar 182.123 W m⁻² both. Daily means of the recomputed snapshots differ from the integration's daily means by at most 0.022 W m⁻² (OLR) and 0.0006 W m⁻² (absorbed stellar).
- **Maps, at the 13 checkpoints that coincide with a snapshot.**

  | Field (W m⁻²) | Held − recomputed | Reconstructed next − recomputed |
  |---|---|---|
  | OLR | RMS 0.07, max 1.0 | RMS 0.004, max 0.03 |
  | Absorbed stellar | max 0.02 | max below 0.005 |
  | Net flux into the surface | RMS 0.12, max 3.4 | RMS 0.03, max 0.26 |

  The held fields are six steps (72 min) older than the snapshot, which accounts for most of the difference. The reconstructed next refresh differs from the snapshot only by the RAW filter and one step.

![provenance](figures/ben2-flux-provenance.png)

![outgoing longwave](figures/ben2-olr.png)

![absorbed stellar](figures/ben2-absorbed-stellar.png)

The maps are time means over the 244 snapshots, Palintropos recomputed. The GCM fields come from the THAI time-mean files:
- **LMD-G:** `OLR` and `ASR`.
- **ExoCAM:** `FLNT` and `FSNT`.
- **UM:** `02i205`, and `01i207` − `01i205`.
- **ROCKE-3D, both fields derived here.** The panels are titled "ROCKE-3D (derived)", and `flux-variability-summary.json` records the derivations under `derived_gcm_fields`.
  - **OLR** is `olrcs` − `lwcrf_toa`: clear-sky OLR minus the longwave cloud forcing. `lwcrf_toa` is zero everywhere in the file, so this equals `olrcs`.
  - **Absorbed stellar** is `incsw_toa` − `swup_toa_clrsky`: incident minus *clear-sky* outgoing shortwave. The file has no all-sky outgoing shortwave.
  - **The supplied variable is not used.** The file's own `srnf_toa` ("NET SOLAR RADIATION, TOA") has a cos-latitude mean of 288 W m⁻², more than the incident 225 W m⁻². The derived field (183.6 W m⁻²) is not presented as equivalent to it, and why they differ is not known (follow-up 6).

The panel means are cos-latitude-weighted means on each model's grid. On this measure, OLR is 182.0 (Palintropos), 174.6 (LMD-G), 179.8 (ExoCAM), 183.7 (ROCKE-3D) and 182.2 (UM) W m⁻².

## Temporal variability

These are sample standard deviations over the 244 snapshots, for Palintropos only: the THAI files hold time means. Successive snapshots are correlated, so these describe variability, not uncertainty. Winds and temperatures come from `fields.py`'s float32 grid fields; the skin is the saved float64 field.

![variability](figures/ben2-variability.png)

From [`flux-variability-summary.json`](flux-variability-summary.json):

| Quantity | Area mean | Maximum |
|---|---:|---:|
| Skin temperature (K) | 1.31 (dayside 1.51, nightside 1.24) | 5.7 |
| OLR, recomputed (W m⁻²) | 1.86 | 7.3 |

- **Global-mean series:** OLR varies by 0.11 W m⁻², absorbed stellar by 0.005 W m⁻², and skin temperature by 0.08 K.
- **Zonal-mean zonal wind:** at most 5.0 m s⁻¹, near 640 hPa and 75° S.
- **Temperature:** the zonal mean of the local standard deviation is at most 5.0 K, near the surface at high latitudes.

## Follow-up investigations

None of these is a prerequisite for completing this experiment. They are questions it leaves, recorded so they can be taken up separately:

1. **The sponge and angular momentum (#137; run C: #134).** The trajectory is run C's, so the sponge's angular-momentum behaviour is unchanged. Above about 1 hPa Palintropos's winds are weak, where LMD-G and ExoCAM superrotate at more than 100 m s⁻¹.
2. **The atmospheric energy residual (#138).** Over days 916–976 the daily residual, d(total energy)/dt minus the flux-implied tendency, averages −0.080 W m⁻², with daily values between −0.065 and −0.104 W m⁻². The substrate's residual is zero to the printed precision. The residual has not been attributed among hyperdiffusion, drag, the time filter and the truncation of the heating.
3. **The cold nightside (#139).** The nightside mean, 201.5 K, is the lowest of the five models (205.6–216.5 K), and the gyre minimum, 185.5 K, is the second lowest.
4. **Structure at the eastern terminator (#140).** Near longitude +90° there is grid-scale structure in the time-mean skin temperature, and a narrow meridional line in the standard deviations of skin temperature and OLR. Not investigated.
5. **The radiation interval (#141).** Fluxes held for 5 steps differ locally from instantaneous ones by up to 1 W m⁻² (OLR) and 3.4 W m⁻² (net surface flux). How the climate responds to `radiation_interval` has not been evaluated.
6. **The ROCKE-3D archive (#142).** Its `srnf_toa` exceeds its incident flux. To be raised with the THAI data or checked against the paper before it is used. The comparison here uses a derived field instead.
7. **A canonical invocation (#111, #124).** The explicit invocation still needs the two-line model document. Selecting the model without a document, and expanding named compositions to R and c_p in recorded invocations, belong to the broader CLI and configuration refactoring.

## The full capsule

The full run directory is 416 MB: 244 snapshot triples, 14 checkpoints and the run records. It is too large for Git.

- **Archive on Google Drive.** A lossless `tar.xz` of the whole directory is in the owner's Drive at `Ben 2/ben2-976/mirror/out-replay30/`, beside run C's `out-spongeC/`.
  - Folder: https://drive.google.com/drive/folders/1SD5o699hw-qcgFzMCzJ4kN0EtuB2kyre
  - Archive: `dev-thai-ben2-ck-layer-linear-sand-2e34f06a.tar.xz`, 218,331,988 bytes, SHA-256 `c88cfe8c64f01531a80b531af9df8331ade8143d21784505d9f58e3eb6e06ce6`.
  - It is stored as 34 parts of 6.5 MB, because the upload route accepts about 7 MB per file, with a `README.txt` that says how to reassemble them.
  - [`drive-archive.json`](drive-archive.json) records each part's SHA-256 and Drive ID, and how the archive was made.
- **Verified after upload (16 Dec 2026).** Every part was downloaded back from Drive and matched its SHA-256. The downloaded parts concatenate to the archive's SHA-256. Extracted, all 757 files match [`capsule-sha256.json`](capsule-sha256.json).
- **Local copies, kept.** The run directory at `runs/ben2-976/mirror/out-replay30/dev-thai-ben2-ck-layer-linear-sand-2e34f06a/`, and the archive at `runs/ben2-976/archives/`, in the owner's working tree.

Each of its 757 files is identified by SHA-256 in [`capsule-sha256.json`](capsule-sha256.json). Its small records are copied in [`capsule/`](capsule/): the configuration, the experiment record, the invocation, events, the parent record and the verification record.
