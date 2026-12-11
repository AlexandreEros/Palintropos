# Advertised benchmarks against the reproducibility policy

This page classifies each validation claim the repository advertises against
the [reproducibility policy](../REPRODUCIBILITY.md) of 11 December 2026. It
was compiled from the code and the archived evidence at `main` 2537a5a.

The classifications below apply the policy's own tests (§2, §3, §6 and §7).
They are not scientific verdicts. No run was repeated for this audit, and no
archived capsule, manifest or evidence directory was changed (§7, §9). Every
measured number stays in the documents linked here, as historical evidence
about the implementation that produced it.

## Summary

None of the advertised benchmarks currently meets the policy:

- **No canonical invocation is recorded.** No capsule holds a complete,
  fully expanded canonical invocation (§2, §7). The current run record
  (`run/experiment/record.py`) stores the experiment's name, its document,
  its sources and its overrides. It does not store the ordered argument
  sequence passed to the CLI. The older BVE/SWE manifests do record `argv`,
  but those arguments name a scenario and leave defaults unexpanded.
- **Experiment identity selects the program.** The document's `model` key
  selects the program that runs (`run/experiment/models.py`: `bve`, `swe`,
  `pe`, `held_suarez`, `radiative`, `airless`). Each value hands off to its
  own configuration class and its own orchestration package under
  `src/tropoi/run/`. Selecting Held–Suarez forcing or radiation therefore
  replaces the PE simulation framework instead of adding a process to it
  (§6). A single `tropoi run` entry point does not change that (§6, last
  sentence).
- **Most capabilities need a name or a private launcher.** Most of them are
  reachable only through a named experiment, a named preset, a saved
  configuration document or a `python -m tropoi.run.*` launcher (§3).

**The current general framework is not evaluated against any of these
benchmarks.** That status changes only when the §8 procedure has been carried
out for the benchmark.

## Per benchmark

| Claim (where advertised) | How it was executed (recorded) | How a user reaches it today | Standing under the policy |
| --- | --- | --- | --- |
| **RH4 traveling wave**, geodesic and Gauss lat–lon ([VALIDATION](../VALIDATION.md#rh4-benchmark)) | The manifest `argv` records the public CLI of its time (`psx-bve --grid geodesic --resolution 4 --lmax 21 --scenario rh4 ...`, July 2026). That command no longer exists. | `tropoi run rh4` (a named experiment), or `tropoi run bve` with flags | The recorded `argv` is a real historical invocation, but it is not fully expanded: the initial-condition parameters hide behind `--scenario rh4`, and the planet behind `--day-hours`. BVE is a model-family runner, not a benchmark-specific one. The §8 procedure has not been carried out. |
| **Williamson 5 vs MRI-JMA** ([report](williamson5_mri_2026-07-30.md)) | `aeolus run swe --scenario williamson5 --backend gauss-latlon --nlat 64 --nlon 128 --l-max 42 --days 15 ...` (T42; T63 likewise), recorded verbatim in the manifests. The `aeolus` command is retired. | `tropoi run williamson5`, or `tropoi run swe` with flags | Historical invocation, not fully expanded: `u0`, `h0`, the mountain geometry and the planet are implied by `--scenario williamson5`. The report says the equivalent command today is `tropoi run swe` with identical flags; that has not been verified by running it. The §8 procedure has not been carried out. |
| **Held–Suarez T42L20, run 002, tiers A/B/C** ([STATUS](../held_suarez/STATUS.md), README model table) | The benchmark-specific driver `python -m tropoi.run.held_suarez`, on a notebook-launched GPU runtime | `tropoi run held-suarez` (which resolves to run 001's settings, not run 002's), or a lab document; the model `held_suarez` is its own program (`run/held_suarez/`) | Fails §1 and §6: reproduction requires a benchmark-specific implementation. Under the policy, run 002's verdicts are historical evidence about that driver, not validation of the general PE simulator. |
| **Radiative–dynamical: gray Earth, Jupiter (Schneider–Liu), Mars and THAI development runs** ([radiation status](../radiation/README.md), evidence under `docs/radiation/evidence/`) | `python -m tropoi.run.radiative run --preset NAME [--days N] --run-dir DIR`; `config.json` is recorded, no argv | `tropoi run NAME` (named experiments) | Fails §3 (named presets, private launcher) and §6 (selecting radiation replaces the PE framework with the `radiative` program). The 38 recorded configurations that match their definitions show configuration equivalence, not reproducibility (§1). |
| **Airless Mercury (Planet One), VPW99 models TWO/TOP/BOT** ([PLANET-ONE-STATUS](PLANET-ONE-STATUS.md)) | `python -m tropoi.run.airless run --preset mercury-vpw99 ...` or `--config FILE`; the L3 metric comes from `tools/planet_one/` | `tropoi run mercury-vpw99`, `tropoi run airless --config FILE` | Fails §3 (presets, configuration documents, named material strata) and §6 (selecting a substrate without an atmosphere selects the separate `airless` program). The built-in definition's grid (`max_stretch` 1.1) is not the production grid (stretch 1.0488, [L3 evidence](planet-one-evidence/l3-vpw99.json)). |
| **Mars MOLA terrain records** ([validation records](README.md)) | `examples/mola_mars.py` (a private Python launcher) | No public CLI path for MOLA preparation | Advertised as visualization and terrain evidence, not as climate validation. Execution fails §3 (private launcher). The terrain dataset itself is a permitted §4 category, once it is identified by checksum, format and source. |

## What closes the gap

These are engineering consequences of the policy, recorded in the v0.4.0
milestone (`docs/UNIFIED-EXPERIMENT.md` on `feature/unified-experiment`):

- **Capsule invocation records.** Every new run writes, at run time, the
  exact argument sequence passed to `tropoi run`: once as an executable
  command line and once as a JSON array. Convenience forms are expanded
  before execution, and the expansion is what gets archived (§5, §7).
- **Public flags for every independent input.** Defaults are expanded into
  the recorded invocation, and disabled processes are named as disabled (§2).
- **One simulation framework.** Held–Suarez forcing, radiation, convection,
  surface physics and substrate conduction become processes that are
  selected and parameterized inside it. The per-model runners are retired as
  their replacements are verified, not kept beside them (§6, §8).
- **Benchmark acceptance under §8.** For each benchmark: run its explicit
  invocation with every definition and preset absent, apply its scientific
  criteria, then make a one-input perturbation and confirm that the changed
  value took effect.
- **Reconstructed invocations.** Any canonical invocation written now for a
  historical run is labelled as reconstructed and kept apart from the
  run's own records (§9).
