# Palintropos — instructions for coding agents

Read by Codex directly and by Claude Code through `CLAUDE.md`. Keep it short.
Detail belongs in the documents it links to; history belongs in Git.

## What Palintropos is for

An interactive planetary physics laboratory: create a world, change its
geometry, composition and orbit, set initial conditions, choose the physics,
run the experiment, watch it evolve, and keep the interesting results to
start new experiments from. The goal is a scientifically defensible
simulator that is as approachable as a simulation game. Configuration files
and Python scripts are a means, not the product: a basic experiment should
not require writing either. Weigh work by whether it moves toward that.

## Owner decisions that stand

These are the owner's explicit decisions. They outrank handoffs, plans,
audits and earlier agent conventions that say otherwise.

- **Bitwise identity is not a default acceptance criterion** (5 Dec 2026).
  Judge a numerical change by the evidence its mathematics calls for:
  analytic or independent references, error bounds, conservation,
  convergence. Require bitwise equality only where something actually
  depends on it: archived artifact integrity, exact continuation of one run,
  or an equivalence contract the owner approved for a named migration. Old
  run hashes are reproduced from their recorded revision, not by freezing
  today's code. See [docs/RELEASING.md](docs/RELEASING.md#evidence-identity-and-numerical-acceptance).
- **A benchmark validates Palintropos only when an ordinary user can
  compose and execute it through the documented public CLI and the ordinary
  simulation framework** (11 Dec 2026). A public command that dispatches to
  a private benchmark runner still fails this requirement. Every capsule
  must record the complete, fully expanded CLI invocation that produced it; no
  presets, named components, documents or launchers stand in for it. The
  policy is normative as written: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).
  It supersedes the 9 Dec rulings wherever they let a component definition
  or experiment document count as end-to-end evidence on its own; a
  document may remain a convenience (§5). Different equations may use
  different solvers and time-step algorithms; what is required is that the
  user composes equations, physics, initial conditions and methods through
  the ordinary public framework, and that no experiment identity selects an
  independent orchestration path. That freedom concerns numerical
  algorithms; it does not preserve today's per-model runners, configuration
  systems or the boundaries between them. The direction is fewer execution
  systems and composable physics. Assess a path by tracing what executes.
- **Agents do not invent pass/fail criteria** (5 Dec 2026). Act with
  autonomy on engineering: branches, PRs, refactors, measurements. But a
  verdict of PASS or FAIL on a scientific claim must rest on a criterion
  with a source: published reference, the method's own error analysis, or
  an owner decision. A threshold an agent chose, or one copied from a
  different experiment, is a diagnostic to report, not a gate. Report
  "not evaluated" as not evaluated.
- **Run states are inputs; bitwise belongs to continuation** (16 Dec 2026).
  A saved state or checkpoint from any run may start a new experiment,
  modified or not, or continue its parent exactly; only the latter must
  reproduce the parent bit for bit. A continuation on another commit is
  admitted only in the recorded environment and only while every array it
  shares with the parent matches. See
  [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md#4-restricted-exceptions-for-scientific-datasets).
- **Git is the historical record** (5 and 9 Dec 2026). Documentation
  describes the project as it is now. Rewrite, consolidate or delete
  outdated prose instead of appending dated corrections, and do not create
  `history/` or superseded-copy directories. Keep raw experimental evidence
  and the provenance needed to assess a claim; link old material by commit.
- **Infrastructure serves the experiment** (issue #99). Output cadence,
  checkpointing and scheduling must not decide which time steps or planets
  are admissible. Earth's 86 400 s day is a supported case, not a unit of
  the architecture.
- **The native C++/CUDA migration is a central priority**: it consolidates
  the mathematics in one engine (`pt/`), not only speed. Migrate by
  capability; retire the Python implementation a stage replaces once the
  native one is verified.

## Before enforcing or adding a constraint

When a constraint blocks the task, ask where its authority comes from
before obeying or extending it:

- Is it required by the equations, the numerical method (stability,
  quadrature, conditioning), a reference experiment being matched, a
  supported interface, or an owner decision? Then follow it within that
  scope.
- Is it only a past result, a test that pins old numbers, a preregistered
  threshold, or a handoff's wording? Then it is evidence, not a
  requirement: keep the existing behaviour visible, say what the constraint
  protects, and propose the smallest change.
- Does it live in the layer that needs it? A runner or file format limiting
  a physical parameter is usually in the wrong place.

Ask the owner only when progress depends on changing a governing model, an
approved criterion, the architecture's policy, or the product's scope.
Otherwise decide, record why in the PR, and keep going.

## Working in this repository

- Stage files by explicit path. The owner keeps untracked work under
  `docs/`, `plans/` and elsewhere; never `git add docs` or `git add -A`.
- CI checks the architecture snapshot with Python 3.12, the version set in
  [`.github/workflows/architecture.yml`](.github/workflows/architecture.yml).
  Regenerate it with that version, from a clean worktree after committing
  the source change.
- CI has no GPU. GPU checks run on the owner's MX110 or a Colab T4; commit
  raw profiling outputs before releasing a Colab runtime.
- Layer rules: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#dependency-direction).
  Native code: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#native-code-c).
