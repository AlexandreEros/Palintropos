# THAI Ben 2 over the THAI sand, with a sponge: 976 days at 720 s (run C; T4, commit d85f607)

Run C is the only Ben 2 integration in Palintropos that reached the full 976 days, 160 orbits of TRAPPIST-1e. It ran on a Colab Tesla T4 on 14–15 December 2026. It has an upper-atmosphere sponge, which the owner keeps as a **diagnostic, not an accepted configuration**: the sponge removes angular momentum where ROCKE-3D's redeposits it (#137). The run is evidence of what this configuration does, not a THAI reproduction.

![run C over 976 days](figures/ben2-spinup.png)

## Which run is which

Four records share this definition, commit and time step. Only run C is this directory.

| Record | `config_sha256` | Sponge | Outcome | Evidence |
|---|---|---|---|---|
| First launch, 13 Dec | `7b659ecb…` | none | lost: Colab reclaimed the runtime near day 5, nothing survives | [`../dev-thai-ben2-ck-layer-linear-sand-T21L40-976d-720s-d85f607-t4/`](../dev-thai-ben2-ck-layer-linear-sand-T21L40-976d-720s-d85f607-t4/README.md) |
| Unsponged relaunch, 14 Dec | `fc408e2f…` | none | stopped at day 69.25: 99.95 K near 2–5 Pa, below the k-tables' 100 K floor | [`lineage/unsponged-relaunch-fc408e2f/`](lineage/unsponged-relaunch-fc408e2f/) |
| **Run C**, 14–15 Dec | **`9995318a…`** | 321.14 Pa, 0.1876 d | **completed 976 days** | this directory |
| Replay of run C's days 915–976, 16 Dec | `f6993bf3…` | as run C | bitwise identical to run C, snapshots every 6 h (#136) | [`../dev-thai-ben2-ck-layer-linear-sand-T21L40-replay-915-976d-720s-70d991b-t4/`](../dev-thai-ben2-ck-layer-linear-sand-T21L40-replay-915-976d-720s-70d991b-t4/README.md) |

- **Relaunch versus run C.** Their resolved configurations differ in one field, `sponge`.
- **Why the sponge.** The relaunch's failure is analysed in [`lineage/unsponged-relaunch-fc408e2f/FAILURE-day69.md`](lineage/unsponged-relaunch-fc408e2f/FAILURE-day69.md) and [`lineage/THAI-COLD-TOP.md`](lineage/THAI-COLD-TOP.md), the working notes of 14 Dec. Those notes cite local analysis scripts (`tmin.py`, `cross.txt` and others) that are not committed.
  - It is a transient in the unsponged top layers, independent of a factor 4 in time step and of the radiation hold.
  - It is not the #47 time-step instability.
  - A slab ground on the same grid fails the same way, so the sand is not the cause.
  - The sponge was added to get through it. Whether the transient is physical was not established.

## Invocation

- **As executed:** [`invocation/argv-executed.json`](invocation/argv-executed.json). This is taken from the supervisor's job record ([`job/legs.jsonl`](job/legs.jsonl); a single leg) and the run's own [`capsule/invocations.jsonl`](capsule/invocations.jsonl):

  ```
  python -m tropoi.cli.main run dev-thai-ben2-ck-layer-linear-sand \
    --set 'integration.step="720 s"' --set physics.radiation_interval_steps=5 \
    --set 'time.duration="976 d"' --set output.state_interval_steps=122 \
    --set 'output.state_interval="976 d"' --set 'output.checkpoint_interval="5 d"' \
    --set output.keep_checkpoints=40 \
    --set 'physics.sponge={bottom_pressure = 321.14, efold_days = 0.1876}' \
    --out /content/out-spongeC
  ```
- **Source:** commit `d85f607f9c3f9e929f31313a0a3351d1e4b49f7c`, clean tree. Its resolved configuration is [`capsule/config.json`](capsule/config.json) (`config_sha256` `9995318a7b9d9e86e8a4d924fea5866f2e8605fe3da6ee310b60475c5d3e2435`) and its merged document is [`capsule/experiment.json`](capsule/experiment.json). The k-tables are named there by content hash.
- **Environment:** Python 3.13.18, NumPy 2.4.6, CuPy 14.0.1, CUDA 13000, Tesla T4. This is recorded in the checkpoints and was matched by the replay ([`../…replay…/vm-setup.json`](../dev-thai-ben2-ck-layer-linear-sand-T21L40-replay-915-976d-720s-70d991b-t4/vm-setup.json)).
- **Explicit equivalent:** [`invocation/command-explicit.txt`](invocation/command-explicit.txt), under the owner's temporary accommodation for historical capsules (18 Dec 2026). That accommodation is not an amendment to [REPRODUCIBILITY.md](../../../REPRODUCIBILITY.md).
  - It is `tropoi run radiative.toml` with 74 overrides. [`radiative.toml`](invocation/radiative.toml) is two lines, the schema and `model = "radiative"`, because the CLI cannot select a model without a document (#111).
  - The `thai_ben2` mixture is replaced by its R and c_p.
  - The experiment id and every value left to a code default are stated explicitly.
  - [`tools/evidence/explicit_invocation.py`](../../../../tools/evidence/explicit_invocation.py) checked it at `d85f607`, on CPU, with no integration. Both invocations resolve to the same configuration, `config_sha256` `9995318a…` and execution fingerprint, so both name the run directory `dev-thai-ben2-ck-layer-linear-sand-9899fb49`. No value comes from a code default.
  - The written command gives `9995318a…` through the real CLI parser (`--show-config`). The result is [`invocation/equivalence.json`](invocation/equivalence.json).
  - The unsponged relaunch (`fc408e2f…`, `…-cde3ce3a`) and the lost launch (`7b659ecb…`, `…-6664caeb`) have equivalents checked the same way, in their own `invocation/` folders. The lost launch's executed command is the one its README recorded at launch, because its own records were lost with the runtime.

## What ran

| Item | Value |
|---|---|
| Resolution | T21L40, 64 × 32 Gauss grid, 40 stretched σ levels (top σ = 4e-5) |
| Steps | 720 s dynamics, radiation every 5 steps (hourly); 117 120 steps |
| Sponge | Rayleigh, from 321.14 Pa upward, e-folding 0.1876 d (a proxy for ROCKE-3D's "enhanced" sponge) |
| Ground | THAI sand: C = 2e6 J m⁻³ K⁻¹, I = 2000 SI, 3 m in 19 cells, insulating base |
| Output | full state, skin and substrate every 122 steps (six per orbit; 2 883 files), checkpoints every 5 days (the last 40 kept on the VM) |
| Wall time | 12 111 s (3 h 22 min), 0.1034 s/step ([`job/supervisor-status.json`](job/supervisor-status.json)) |

## Results: the last ten orbits against THAI

The 61 daily global means with 915 < day ≤ 976 are the THAI window ("10 orbits (i.e., 61 Earth days)", Turbet et al. 2022 §II.1). They come from [`capsule/series.json`](capsule/series.json), the fluxes the integration used, through [`analysis/thai_scalars.py`](analysis/thai_scalars.py), which writes [`thai-comparison.json`](thai-comparison.json).

| Model | Surface temperature (K) | OLR (W m⁻²) | Bond albedo |
|---|---:|---:|---:|
| ExoCAM | 245 | 179 | 0.21 |
| LMD-G | 242 | 174 | 0.22 |
| ROCKE-3D | 242 | 184 | 0.18 |
| UM | 239 | 182 | 0.19 |
| **Palintropos, run C** | **238.99** | **182.02** | **0.1906** (0.1899) |

- **Reference values:** the THAI rows are Turbet et al. (2022), *Planet. Sci. J.* 3, 211, Table 4, verbatim; [doi:10.3847/PSJ/ac6cf0](https://doi.org/10.3847/PSJ/ac6cf0). The table states no averaging window.
- **Albedo:** 1 − 182.123 / 225 W m⁻², the nominal S/4. In parentheses, against 224.823 W m⁻², the model's own quadrature of the same illumination on this grid (from the replay's recomputed fluxes).
- **Balance:** net downward flux at the top 0.102 W m⁻².
- **Energy residual:** the system residual averages −0.080 W m⁻² (−0.104 to −0.065), not attributed (#138).
- **Scope:** three global scalars that agree do not establish that the three-dimensional climate agrees. The maps, sections and profiles are in the replay's evidence, from 6-hourly snapshots of this same trajectory.

## Archive and checksums

- **Google Drive** (the owner's): `Ben 2/ben2-976/mirror/out-spongeC/dev-thai-ben2-ck-layer-linear-sand-9899fb49/`, folder ID `1uAQ30WhzkIc__q2XkAWyPZ-jyWmxq6PH`. It holds the raw run directory, not an archive: the six records, `states/` and `checkpoints/`. Details are in [`drive.json`](drive.json).
- **Checksums:** [`capsule-sha256.json`](capsule-sha256.json).
  - SHA-256 of the 2 929 files the run held at its end. These were computed on the VM by the supervisor's manifest phase, and the 40 checkpoints it kept are among them.
  - SHA-256 of 157 earlier checkpoints, which the run pruned on the VM after they had been mirrored. These were computed from the local mirror.
  - In all, 2.64 GB.
- **What was verified on 18 Dec 2026:**
  - The owner's local mirror matches all 2 929 VM checksums, and the four job files match too.
  - The six records on Drive (config, experiment, invocations, events, series, means) were downloaded and match the VM checksums.
  - The replay's 35 uploaded parent inputs match these checksums ([`../…replay…/parent-inputs-sha256.json`](../dev-thai-ben2-ck-layer-linear-sand-T21L40-replay-915-976d-720s-70d991b-t4/parent-inputs-sha256.json)), as do its `capsule/parent.json` checkpoint (day 915) and its `config_sha256`.
  - **Not verified:** the `states/` and `checkpoints/` files on Drive were not downloaded and checked one by one. Their verified copy is the local mirror.
- **Committed here:** the run's six records under [`capsule/`](capsule/) (0.8 MB), the job's leg record, log and exit status under [`job/`](job/), and the relaunch's records under [`lineage/`](lineage/).

## Figures

- [`figures/ben2-spinup.png`](figures/ben2-spinup.png) (300 dpi) and `.pdf`, drawn by [`analysis/spinup_fig.py`](analysis/spinup_fig.py) from `capsule/series.json`. The panels are global-mean surface temperature, OLR and absorbed stellar flux, and their difference on a symmetric-log axis, with the THAI GCMs' values marked.
- The THAI comparison maps, sections and profiles, at 300 dpi and as PDF, are in the replay's [`figures/publication/`](../dev-thai-ben2-ck-layer-linear-sand-T21L40-replay-915-976d-720s-70d991b-t4/figures/publication/).

## Open questions (follow-ups, not prerequisites)

| Issue | Question |
|---|---|
| #137 | the sponge and angular momentum; weak winds above about 1 hPa |
| #138 | the energy residual of −0.08 W m⁻² |
| #139 | the cold nightside |
| #140 | structure at the eastern terminator |
| #141 | the radiation refresh interval |
| #142 | ROCKE-3D's `srnf_toa` |
| #47 | the time-step instability of the definition's 1200 s default |
