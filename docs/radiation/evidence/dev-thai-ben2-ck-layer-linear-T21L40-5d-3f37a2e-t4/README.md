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
