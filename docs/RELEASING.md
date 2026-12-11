# Releases and the changelog

A version of Palintropos should answer, long after the fact, what it
contained, what had been validated, what changed numerically, and what users
should expect. The [changelog](../CHANGELOG.md) records those answers per
version, and a tag fixes the exact commit they describe. This page states the
principles behind those answers, when a change needs a changelog entry, and
how a release is cut.

## Evidence, identity and numerical acceptance

Three questions are kept apart, because each has its own kind of answer:

| Question | What answers it | Example |
| --- | --- | --- |
| **Artifact identity**: has an archived artifact kept its original bytes? | Checksums and receipts (`SHA256SUMS`, `tropoi capsule verify`) | A Held–Suarez capsule's states are the bytes that run wrote |
| **Experiment identity**: which physical and numerical experiment was run? | The canonical CLI invocation archived in the capsule, fully expanded, with the source revision, environment and dataset checksums ([reproducibility policy](REPRODUCIBILITY.md)). Required, and not yet recorded by any run (#124). A configuration hash is a diagnostic, not the identity | A `tropoi run` command line that states every planetary, orbital, physical and numerical input, at a stated commit |
| **Numerical equivalence**: does an implementation meet the mathematical and physical requirements of what it computes? | Requirements derived from the mathematics and physics (below) | A new transform agrees with exact spherical-harmonic analysis to round-off |

From this follow four rules.

1. **Bitwise identity is not a default acceptance criterion.** It is neither
   necessary nor sufficient for correctness: equivalent implementations
   differ in the last bits through reduction order, fused operations,
   compilers, libraries and hardware, and two implementations can agree to
   the last bit while both are wrong. A numerical implementation, migration,
   optimization or refactoring is accepted against requirements derived from
   what it computes: independent reference solutions, analytical and
   manufactured solutions, justified tolerances, convergence, conservation
   and budget closure, statistical diagnostics for chaotic flows, and its
   performance and resource budget. A bitwise check is a useful tool, for
   instance to show that a pure refactoring changed nothing; a bitwise
   *requirement* is a narrow exception that states the purpose it serves.
   Contracts that the owner has already approved, such as the bitwise gates
   of the substrate, radiation and σ-column migrations, stand as approved;
   they are not a precedent for new work.
2. **A historical checksum never by itself justifies keeping an
   implementation.** Checksums establish artifact identity. They do not make
   the arithmetic that produced the artifact worth preserving in current
   code. Archived runs keep their bytes, their configuration and the commit
   that produced them; reproducing one byte for byte means checking out that
   commit, not freezing `main`.
3. **Benchmarks are re-run, not inherited, and only through the public
   interface.** A run made with an earlier implementation documents that
   implementation. Evidence about the current implementation comes from
   running the benchmark again against an acceptance specification that
   exists independently of earlier runs' checksums, by the procedure of
   [the reproducibility policy, §8](REPRODUCIBILITY.md#8-acceptance-criteria):
   the explicitly composed invocation through the documented `tropoi` CLI
   and the ordinary simulation framework, with no preset, experiment
   definition or benchmark-specific runner present, followed by a
   one-input perturbation. A benchmark that needs a benchmark-specific
   implementation does not validate the general simulator. Until the
   procedure has been carried out, say that the current implementation has
   not been evaluated against the benchmark.
4. **A change in floating-point bits is not by itself a compatibility
   event.** Users are affected when results change beyond what the
   requirements of the quantity allow, when defaults, configurations,
   formats or interfaces change, or when what has been validated changes.

What deserves preservation is capability continuity: the new version can
still do the useful things the previous one could, and the changelog says
where it cannot.

## The changelog convention

Every pull request that makes a **user-visible change** either adds an entry
under `## [Unreleased]` in [CHANGELOG.md](../CHANGELOG.md), or states in its
description why none is needed. The
[pull request template](../.github/pull_request_template.md) asks for one or
the other.

A change is user-visible when it changes any of:

- **functionality**: a new capability, command, preset or viewer product, or
  one removed;
- **interfaces**: a public function, class, argument or default, or a
  command-line option;
- **numerical behaviour**: a default grid, evaluator, scheme, tolerance or
  time step, or results that change beyond the tolerance their requirements
  allow;
- **configuration and formats**: configuration fields, preset contents,
  experiment identities, run ids, saved files, checkpoints, and what a resume
  accepts;
- **execution and installation**: device selection, native libraries,
  dependencies and supported platforms;
- **validation status**: new evidence, a changed verdict, or a limitation
  found, removed or narrowed.

No entry is needed for internal changes that alter none of these, for tests,
CI and tooling, or for documentation corrections. Say so in one line, for
example "Changelog: not needed, internal refactor."

### Writing an entry

- Put it under **Added**, **Changed**, **Performance**, **Validation** or
  **Limitations**. Compatibility notes lead **Changed**.
- Give each **Added** entry its maturity label, as defined at the top of the
  changelog. When in doubt, choose the less mature label.
- Cite the pull request, and link the record behind any claim of accuracy,
  validation or speed.
- For a numerical change, say what changed and which requirement it was
  checked against.
- Say what the change does **not** establish where a reader could assume
  more: a development run is not a reproduction, agreement between two
  implementations is not physical validation, and a measurement on one GPU
  is not a guarantee on another.

An entry is a short summary with links, not a copy of the pull request.

## Release procedure

Versions are `MAJOR.MINOR.PATCH`, tagged `vMAJOR.MINOR.PATCH`. While the
major version is 0, a minor release may change defaults and interfaces, and
the changelog says how. Other tags, such as `substrate-cpu-verified-v1`,
mark provenance milestones and are not releases.

1. **Set the version.** One pull request changes `version` in
   `pyproject.toml`, the only place it is declared, and the version named in
   [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md). Between releases, a run is
   identified by the commit its manifest records.
2. **Review the changelog and the limitations.** Move the `Unreleased`
   entries under `## [X.Y.Z] — not yet tagged`, and check the range against
   `git log --first-parent --oneline vPREVIOUS..origin/main`. The entry's
   **Limitations**, [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md),
   [VALIDATION.md](VALIDATION.md) and the README must agree; correct
   whichever is stale, and never weaken a limitation that no evidence has
   removed.
3. **Run what the release claims.** CI passes on the commit to be tagged.
   Re-run the benchmarks whose results the release presents as current, or
   say they were not re-run. Record which suites and benchmarks ran, where
   and at which commit.
4. **Date, merge and tag.** The last pull request dates the entry; its merge
   commit is the release commit. Tag it with an annotated tag after checking
   the declared version:

   ```bash
   git fetch origin main
   git show origin/main:pyproject.toml | grep '^version'
   git tag -a vX.Y.Z origin/main -m "Palintropos X.Y.Z"
   git push origin vX.Y.Z
   ```

   A published tag is never moved; a mistake is corrected by a new release.
5. **Publish release notes for the tag**: the changelog entry followed by
   the record from step 3.

   ```bash
   gh api repos/AlexandreEros/Palintropos/releases -f tag_name=vX.Y.Z -f name="Palintropos X.Y.Z" -F body=@release-notes.md
   ```

A release preserves historical artifacts and their provenance: capsules are
not renamed, evidence records and frozen protocols are not rewritten, and
records keep the version and commit they were produced with. It does not
preserve old arithmetic on their behalf.

There is no `v0.3.0` tag. The v0.4.0 entry measures its changes from the
commit that set version 0.3.0, `0c6883f`, and no earlier release is
reconstructed after the fact.
