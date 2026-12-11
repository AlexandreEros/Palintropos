# Advertised benchmarks against the reproducibility policy

This page classifies each validation claim the repository advertises against
the [reproducibility policy](../REPRODUCIBILITY.md) of 11 December 2026. It
was compiled from the code and the archived evidence at `main` 2537a5a. The
Held–Suarez row describes the public composition that replaced the
Held–Suarez driver after that audit.

The classifications below apply the policy's own tests (§2, §3, §6 and §7).
They are not scientific verdicts. No run was repeated for this audit, and no
archived capsule, manifest or evidence directory was changed (§7, §9). Every
measured number stays in the documents linked here, as historical evidence
about the implementation that produced it.

## Scope

This page covers:

- the benchmark claims in [VALIDATION.md](../VALIDATION.md);
- the evidence column of the README model and driver tables;
- the Planet One and radiation status pages.

Test-suite checks, such as Williamson 2, gravity-wave dispersion, the lake at
rest and transform round trips, are pytest evidence and not run capsules.
They are not classified here.

## Summary

The §8 procedure has been carried out only for Held–Suarez; its outcome,
including an open criterion, is in its row below. None of the other
advertised benchmarks currently meets the policy:

- **No capsule records a complete, fully expanded canonical invocation**
  (§2, §7).
  - The BVE, SWE and PE runners write `sys.argv` into their manifests
    (`representation/archive/writer.py`). That records what was typed:
    often a named experiment or scenario, with defaults left unexpanded.
  - The experiment record (`run/experiment/record.py`) stores the
    experiment's name, its document, its sources and its overrides. It does
    not store an ordered argument list.
  - Runs composed with `tropoi run --equations` archive their canonical
    invocation (`invocation.json`). Radiative runs started from a document
    or preset, and airless runs, record a `config.json` and no argument
    list.
- **The document's `model` key selects the program that runs**
  (`run/experiment/models.py`).
  - Each of `bve`, `swe`, `pe`, `radiative` and `airless`
    hands the document to its own configuration class and its own package
    under `src/tropoi/run/`.
  - Held–Suarez forcing is now a composition on the semi-implicit PE
    driver (`run/radiative`), which also runs radiation. The unforced `pe`
    model still runs a separate RK4 orchestration (`run/pe/runner.py`), so
    the PE equations still have two programs (§6).
  - The owner's test (11 Dec 2026): different governing equations may use
    different solvers, state representations, time-step algorithms and
    modules. That permission concerns numerical algorithms. It does not
    make the existing runners, configuration systems or the boundaries
    between them worth keeping. What §6 requires is that the user selects the equations and
    composes the supported physics, initial conditions and numerical
    methods through the ordinary public framework, and that no experiment
    identity selects an independent orchestration path. A path is assessed
    by tracing what executes. That trace has been done for Held–Suarez: it
    was an independent orchestration, and its driver has been removed. For
    BVE, SWE and airless it has not been done yet.
  - A single `tropoi run` entry point does not by itself establish a common
    framework (§6).
- **Most experiments are reachable only through a shortcut.** That means a
  named experiment, a named preset, a saved configuration document or a
  `python -m tropoi.run.*` launcher (§3).

**Apart from Held–Suarez, the current general framework has not been
evaluated against any of these benchmarks.** That status changes only when the
§8 procedure has been carried out for the benchmark.

## Per benchmark

| Claim (where advertised) | How it was executed (recorded) | How a user reaches it today | Standing under the policy |
| --- | --- | --- | --- |
| **RH4, one-day geodesic/lat–lon figure runs** ([VALIDATION](../VALIDATION.md#rh4-benchmark)) | Manifest `argv` holds the public CLI of its time: `psx-bve --grid geodesic --resolution 4 --lmax 21 --scenario rh4 --day-hours 24 ...` (July 2026). That command no longer exists. | `tropoi run rh4` (a named experiment), or `tropoi run bve` with flags | A real historical invocation, but not fully expanded: the initial-condition parameters are implied by `--scenario rh4`. The §8 procedure has not been carried out. |
| **RH4 five-day drifts and the matched-timestep row** ([VALIDATION](../VALIDATION.md#measured-benchmark-results), [lat–lon review](latlon_backend_review.md)) | Measurement scripts kept in a session scratchpad (`review_runs.py`, `verify_quadrature_cfl.py`), not committed. The geodesic energy drift is locked by a pytest harness. | The native-CFL five-day runs can be expressed through `tropoi run bve`. The matched-timestep row cannot: `tropoi run bve` has no timestep option, and the step comes from its CFL controller. | The original commands are not recoverable (§1, §9). The matched-timestep configuration has no public interface (§6). |
| **Williamson 5 vs MRI-JMA** ([report](williamson5_mri_2026-07-30.md)) | `aeolus run swe --scenario williamson5 --backend gauss-latlon --nlat 64 --nlon 128 --l-max 42 --days 15 ...` (T42; T63 likewise), recorded verbatim in the manifests, and driven by the pinned Colab notebooks. The `aeolus` command is retired. | `tropoi run williamson5`, or `tropoi run swe` with flags | A historical invocation, not fully expanded: `u0`, `h0`, the mountain geometry and the planet are implied by `--scenario williamson5`. The report says the equivalent command today is `tropoi run swe` with identical flags; that has not been checked by running it. The §8 procedure has not been carried out. |
| **Two-vortex orientation and rotation runs** ([VALIDATION](../VALIDATION.md#orientation-and-rotation-equivalence-tests)) | Manifest `argv` is `rotation-runs --out ...`, a private script. | The `--scenario` choices fix each vortex pair's position, amplitude and width in code (`spatial/initialization/bve.py`). `polar_vortices` and `equatorial_vortices` (±90°E) exist; the 0°E equatorial placement does not, and no flag sets a position. | Fails §3 (private launcher). Vortex position, amplitude and width are not public inputs (§2, §6), so the three-way comparison cannot be composed. |
| **Held–Suarez T42L20, run 002, tiers A/B/C** ([STATUS](../held_suarez/STATUS.md), README model table) | Run 002: the benchmark-specific driver `python -m tropoi.run.held_suarez`, on a notebook-launched GPU runtime. Its command was never recorded. | `tropoi run --equations primitive-dry` with every input stated. Run 002 in that grammar is labelled reconstructed ([RECONSTRUCTED-INVOCATION.json](held-suarez-public/RECONSTRUCTED-INVOCATION.json)). The driver, its definitions, its launcher and the `held_suarez` model key are removed. | Run 002 stays historical evidence about the retired driver (§9). The current solver was run on the reconstructed experiment with the separable evaluator (`hs-T42L20-separable-001`), which archived its invocation. §8 was carried out for it: the archived command replayed with every definition, notebook and example absent gives B1–B4 and C1–C5 PASS and B5 FAIL (the deletions make the tree dirty; owner decision pending), and a changed drag timescale reaches the solver. Tier A is not evaluated. ([RESULTS](held-suarez-public/RESULTS.md)) |
| **Radiative–dynamical: gray Earth, Jupiter (Schneider–Liu), Mars and THAI development runs** ([radiation status](../radiation/README.md), `docs/radiation/evidence/`) | `python -m tropoi.run.radiative run --preset NAME [--days N] --run-dir DIR`; `config.json` recorded, no argument list | `tropoi run NAME` (named experiments) | Fails §3 (named presets, private launcher) and §6 (selecting radiation runs the separate `radiative` program). `tests/test_experiments.py` shows that the definitions, with each run's duration and frictional heating given as overrides, state the 38 recorded configurations. The 16 runs recorded with the older `instantaneous` insolation are compared through a documented correspondence, and their hour angle has since gained the equation of time, a model change. That is configuration equivalence, not reproducibility (§1). |
| **Airless Mercury (Planet One), VPW99 models TWO/TOP/BOT** ([PLANET-ONE-STATUS](PLANET-ONE-STATUS.md)) | `python -m tropoi.run.airless run --preset mercury-vpw99 ...` or `--config FILE`; the L3 metric comes from `tools/planet_one/` | `tropoi run mercury-vpw99`, `tropoi run airless --config FILE` | Fails §3 (presets, configuration documents, named material strata). Selecting a substrate without an atmosphere runs the separate `airless` program. Its §6 standing under the owner's test has not been traced yet. The built-in definition's grid (`max_stretch` 1.1) is not the production grid (stretch 1.0488, [L3 evidence](planet-one-evidence/l3-vpw99.json)). |
| **Mars MOLA terrain records** ([validation records](README.md)) | `examples/mola_mars.py`, a private Python launcher | `tropoi terrain prepare` takes a height expression or a Python height function (a file it executes). Nothing prepares MOLA from the CLI. | Advertised as terrain and visualization evidence, not as climate validation. Execution fails §3: a private launcher, and an executable height file. The terrain dataset itself is a permitted §4 category, once it is identified by checksum, format and source. |

## What closes the gap

These are engineering consequences of the policy. They are tracked under the
v0.4.0 milestone, "Unified experiment interface" (issues #111, #112, #116,
#117 and #124):

- **Capsule invocation records.** Every new run writes, at run time, the
  exact argument sequence passed to `tropoi run`: once as an executable
  command line and once as a JSON array. Convenience forms are expanded
  before execution, and the expansion is what gets archived (§5, §7).
- **Public flags for every independent input.** Defaults are expanded into
  the recorded invocation, and disabled processes are named as disabled (§2).
- **One simulation framework.** Distinct governing equations may keep
  distinct solvers, state representations and time-step algorithms, but not
  independent execution systems. Held–Suarez forcing, radiation,
  convection, surface physics and substrate conduction become processes
  that are selected and parameterized inside the ordinary framework.
  Substrate conduction is a reusable physical component, meant for
  atmospheric simulations such as THAI Ben 2; the Mercury runs validate
  that component, and the airless program does not own it. The independent
  model-specific runners and their configuration systems are retired as
  their replacements are verified, not kept beside them (§6, §8).
- **Benchmark acceptance under §8.** For each benchmark: run its explicit
  invocation with every definition and preset absent, apply its scientific
  criteria, then make a one-input perturbation and confirm that the changed
  value took effect.
- **Reconstructed invocations.** Any canonical invocation written now for a
  historical run is labelled as reconstructed and kept apart from the
  run's own records (§9).
