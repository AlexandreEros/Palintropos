# THAI Ben 2 over the slab: the comparison run for the sand (T4, 2026-12-13)

`tropoi run dev-thai-ben2-ck-layer-linear` at commit `3f37a2e` on the same
Colab T4 runtime as
[the sand run](../dev-thai-ben2-ck-layer-linear-sand-T21L40-5d-3f37a2e-t4/README.md).
It has the same five days and the same atmosphere; the surface is the
2e6 J m⁻² K⁻¹ slab. Configuration `1efcfafb…` (`config.json`).

- **Throughput:** 0.121 s/step (43.6 s for 360 steps; one run).
- **Reproduction:** every `series.json` entry matches the recorded laptop
  run `../dev-thai-ben2-ck-heated-T21L40-9b2060c-layer-linear` to 1.1e-10
  relative. The slab path is therefore unchanged by the conductive-ground
  work.
- **What is kept here:** the run's records and `means.npz`. The states
  (days 1–5) and both checkpoints are not kept: their hashes are in
  `files-sha256.json`, and the checkpoints' hashes were read on the
  runtime.

## Invocation: as executed, and an explicit equivalent

This follows the owner's temporary accommodation for historical capsules (18 Dec 2026). It is not an amendment to [REPRODUCIBILITY.md](../../../REPRODUCIBILITY.md) and does not endorse the current configuration architecture.

- **As executed** (`invocations.jsonl`): `tropoi run dev-thai-ben2-ck-layer-linear`. This names a definition, which REPRODUCIBILITY.md §3 does not allow in a canonical invocation. That record is kept unchanged.
- **Explicit equivalent:** [`invocation/command-explicit.txt`](invocation/command-explicit.txt). It is `tropoi run radiative.toml` with the 66 overrides of [`invocation/sets-explicit.json`](invocation/sets-explicit.json).
  - [`radiative.toml`](invocation/radiative.toml) is two lines, the schema and `model = "radiative"`. `tropoi run` cannot select a model without a document (#111).
  - The named mixture `atmosphere.composition="thai_ben2"` with `cp_temperature_k=250.0` is replaced by the values it resolves to: `atmosphere.gas_constant_j_kg_k` and `atmosphere.cp_j_kg_k`.
  - The experiment id and every value the executed run took from a code default are stated: `integration.t_ref=300.0`, `integration.raw_nu=0.1`, `integration.raw_alpha=0.53`, `integration.damping_scheme="centred"`, `integration.hyperdiffusion_order=4`, `integration.hyperdiffusion_efold="0.1 d"`, `physics.convection=false`, `physics.drag=false`, `physics.sponge=false`, `physics.internal_heat_flux_w_m2=0.0`, `initial.perturbation_wind_m_s=0.1`, `initial.perturbation_lmax=8`, `initial.seed=20261110`, `output.keep_checkpoints=2`, `output.statistics_window="0 d"`, and the integration, initial-state and output fields listed in `equivalence.json`.
- **Checked at `3f37a2e`**, the commit that ran, on CPU, with no integration: [`../../../../tools/evidence/explicit_invocation.py`](../../../../tools/evidence/explicit_invocation.py). Both invocations resolve to the same configuration, `config_sha256` `1efcfafb…` (the capsule's recorded value) and execution fingerprint, so both name the run directory `dev-thai-ben2-ck-layer-linear-eb71bb58`. No resolved value comes from a code default. The written command also gives that `config_sha256` through the real command-line parser (`--show-config`). The result is [`invocation/equivalence.json`](invocation/equivalence.json).
