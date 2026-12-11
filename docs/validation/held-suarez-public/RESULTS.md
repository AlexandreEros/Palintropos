# Held–Suarez through the public CLI: results

**What this is.** A validation of the current solver, using the
reconstructed run 002 experiment
([RECONSTRUCTED-INVOCATION.json](RECONSTRUCTED-INVOCATION.json)). The
experiment is the Held–Suarez composition run through
`tropoi run --equations primitive-dry`. The transform evaluator is the
current default, `separable`. Run 002 itself used `dense`, the only
evaluator at its commit. No other argument differs.

Bitwise agreement with run 002, or with the dense run below, is not an
acceptance criterion.

## What ran through the public interface

- **Environment.** Colab Tesla T4 (CuPy 14.0.1, CUDA 13), commit
  `83efdd8`, clean clones, installed with `pip install --no-deps -e`.
  - The Held–Suarez driver fails to import there.
  - No Held–Suarez definition and no launcher exist.
  - `tropoi run held-suarez` is an unknown experiment.
  - Raw log: [evidence/t4/setup.txt](evidence/t4/setup.txt).
- **Command.** The installed `tropoi` entry point, with every input stated:
  [evidence/t4/separable-command.txt](evidence/t4/separable-command.txt).
  - The run archived its own canonical argv:
    [separable-001/invocation.json](evidence/t4/separable-001/invocation.json).
  - Its only difference from the dense run's archived argv is token 19,
    `transform=dense` → `transform=separable`
    ([separable-argv-diff.json](evidence/t4/separable-argv-diff.json)).
- **Initial conditions.** Isothermal 300 K at 10⁵ Pa, plus the seeded
  per-level vorticity perturbation, as in run 002.

## The separable run, `hs-T42L20-separable-001`

- **Duration.** Day 0 to day 1200: 144 000 steps of 720 s, with no resume
  and no abort. Completed 2026-12-11 11:07:25 UTC.
- **Speed.** The T4 ran this run alone. Sustained wall time was 0.0161 s
  per step, measured over days 10–110 (12 000 steps) after warm-up. Each
  10-day interval took between 0.0158 and 0.0167 s/step. The projected
  completion, 11:07:22 UTC, matched the actual 11:07:25 UTC.
- **Checkpoints.** All retained checkpoints verify. Their SHA-256 sums are
  in [SHA256SUMS-not-committed](evidence/t4/separable-001/SHA256SUMS-not-committed);
  the files themselves are on the owner's machine under `runs/colab-mirror/`.

## Scientific criteria (`python -m tropoi.run.held_suarez report`)

The criteria are the frozen ones of [ACCEPTANCE.md](../../held_suarez/ACCEPTANCE.md),
unchanged. The reference is the Dinosaur T42L20 run; its `series.npz`
SHA-256 begins `baa7cffd`, matching the archived checksum. Full output:
[REPORT.md](evidence/t4/separable-001/REPORT.md),
[report.json](evidence/t4/separable-001/report.json).

| Criterion | Verdict | Measured |
| --- | --- | --- |
| B1 stable to day 1200 | PASS | 1200/1200 days, 0 aborts, 0 resumes |
| B2 mass drift ≤ 1e-3 | PASS | max relative change of mean p_s 2.08e-6 |
| B3 stationarity | PASS | KE trend 2.0 % of mean (≤ 10 %); ⟨T⟩ trend 0.099 K (≤ 0.5 K) |
| B4 spectrum | PASS | log-log slope −10.4 over (28, 42]; KE(42) < KE(28) |
| B5 one config, clean commit | PASS | one hash, `83efdd8`, clean |
| C1 zonal-mean u | PASS | corr 0.9925 (≥ 0.98), RMSE 1.17 m/s (≤ 2.0) |
| C2 jet maxima | PASS | NH 33.15 m/s at 43.3°, ref 32.82 at 46.0°; SH 33.20 at −43.3°, ref 32.63 at −40.5°; level 4 in both |
| C3 zonal-mean T | PASS | RMSE 0.34 K (≤ 1.5) |
| C4 eddy variance and heat flux | PASS | [T′²] corr 0.992; peaks and latitudes within tolerance |
| C5 hemispheric symmetry | PASS | mean NH−SH jet difference 0.78 m/s and 1.1° |
| C6 paper figures | INFO | jet 33.2 m/s at 43.3°, surface easterlies in the tropics |
| A1–A4 | **not evaluated** | Tier A is worded about the historical branch, its test suite and its notebook. The report has no evidence for it here, so it shows INCOMPLETE. The implementation tests of this PR are reported in the PR, not as tier A. |

## Policy §8 for `hs-T42L20-separable-001`

Evidence: [evidence/t4/s8](evidence/t4/s8). Colab Tesla T4, a fresh clone at
the recorded revision `83efdd8`, installed with `pip install --no-deps -e`.

- **Absent.** Every experiment definition (`src/tropoi/run/experiment/definitions`),
  every notebook and every example were deleted with `git rm` before the
  install: 36 deletions, the only change to the tree. `tropoi list experiments`
  lists none, and `tropoi run held-suarez` is an unknown experiment
  ([setup.txt](evidence/t4/s8/setup.txt)).
- **Replay.** The `command` of the archived
  [invocation.json](evidence/t4/separable-001/invocation.json), executed
  verbatim through the installed `tropoi`, with only the run controls `--out`,
  `--name` and `--allow-dirty` added
  ([replay-command.txt](evidence/t4/s8/replay-command.txt)). It ran days
  0–1200, 144 000 steps, no resume, no abort, at 0.0156 s/step.
- **Criteria** (the unchanged `report`,
  [REPORT.md](evidence/t4/s8/replay/REPORT.md)):
  - B1–B4 and C1–C5 PASS, with the same measured values as the original
    run; C6 INFO.
  - **B5 FAIL.** B5 requires one clean commit, and the replay's tree is
    `83efdd8` with the 36 deletions above, so it records `git_dirty=True`.
    The deletions are what §8 asks for. Whether B5 applies to a §8 replay is
    the owner's decision.
  - Tier A not evaluated (see above).
- **Changed physics.** The drag timescale was changed from 1 day to 2 days
  (argv token 50; [drag2d-argv-diff.json](evidence/t4/s8/drag2d-argv-diff.json)),
  with `transform=separable`, for 10 days in the same clone
  ([drag2d-day10.json](evidence/t4/s8/drag2d-day10.json)).
  - The configuration's `k_f_per_day` goes from 1.0 to 0.5.
  - The drag rates the solver builds (`build_processes`) are exactly 0.5× on
    vorticity and divergence at the 6 levels below σ_b = 0.7, and zero above
    it in both runs.
  - At day 10 the evolved vorticity and divergence differ from the replay by
    15.2 % and 23.6 % (relative L2). KE is 2.385 against 2.491.
- **Diagnostic, not a criterion.** The replay's canonical argv, configuration
  hash, daily series, block statistics and all 120 saved states are bitwise
  equal to the original run's
  ([replay-vs-original.json](evidence/t4/s8/replay-vs-original.json)). Its
  package digest differs, by the deleted files.

## The dense run, `hs-T42L20-public-001` (stopped)

This was the same invocation with `transform=dense`. It was stopped at day
50 at the owner's request, to give the T4 to the separable run. It is kept
under its own identity: [evidence/t4/dense-stopped](evidence/t4/dense-stopped)
holds its invocation, configuration, events and checksums. Its states
through day 50 and its last checkpoint are on the owner's machine under
`runs/hs-public-dense/`. It is not evaluated against the criteria.

Its day-10 evidence stands
([side-runs-day10.json](evidence/t4/side-runs-day10.json)):

- **Replay.** The archived command was executed verbatim through a second
  clean clone's `tropoi`. Its day-10 state, daily series, configuration
  hash, commit and package digest equal the original's.
- **Changed physics.** The drag timescale was changed from 1 day to 2 days;
  only that argv token differs.
  - The drag rates the solver builds halve at every level below σ_b = 0.7
    and stay zero above it.
  - At day 10 the evolved vorticity and divergence differ from the original
    by 15 % and 24 % (relative L2).

These demonstrate that the solver reads the archived arguments. They are
not acceptance thresholds.

## Not covered

- The unforced RK4 `tropoi run pe` remains a second PE orchestration (W3).
- Durations are whole 86 400 s reporting days in the driver (#99).
