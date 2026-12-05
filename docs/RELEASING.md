# Releases and the changelog

A version of Palintropos should answer, long after the fact, four
questions: what it contained, what had been validated, what changed
numerically, and what users should expect. The [changelog](../CHANGELOG.md)
records those answers per version, and a tag fixes the exact commit they
describe. This page states when a change needs an entry and how a release
is cut.

## The changelog convention

Every pull request that makes a **user-visible change** either adds an entry
under `## [Unreleased]` in [CHANGELOG.md](../CHANGELOG.md), or states in its
description why none is needed. The
[pull request template](../.github/pull_request_template.md) asks for one or
the other.

A change is user-visible when it changes any of:

- **functionality**: a new capability, command, preset or viewer product, or
  one removed;
- **APIs**: a public function, class, argument or default, or a command-line
  option;
- **numerical defaults or results**: a default grid, evaluator, scheme,
  tolerance or time step, or arithmetic that is no longer bitwise identical;
- **configuration**: configuration fields, preset contents, or anything that
  moves a recorded `config_sha256`, experiment id or signature;
- **archive formats**: run ids, saved files and their keys, manifests,
  checkpoints, and what a resume accepts or refuses;
- **execution and installation**: device selection, fallbacks, native
  libraries, dependencies and supported platforms;
- **validation status**: new evidence or criteria, a changed verdict, or a
  limitation found, removed or narrowed.

No entry is needed for internal refactors whose results are bitwise
unchanged and whose public API is unchanged, for test, CI and tooling
changes that alter nothing above, or for documentation corrections. Say so
in one line, for example "Changelog: not needed, internal refactor, bitwise
unchanged."

### Writing an entry

- Put it under the section that fits: **Added**, **Changed**,
  **Performance**, **Validation** or **Limitations**. Compatibility notes
  lead **Changed**.
- Give each **Added** entry its maturity label (**production**, **opt-in**,
  **development**, **prototype**, **migration** or **tooling**), as
  defined at the top of the changelog. When in doubt, choose the less
  mature label.
- Cite the pull request, and link the record that supports any claim of
  agreement, accuracy or speed.
- For a numerical change, say whether results are bitwise unchanged; if not,
  give the measured difference and what it was measured against.
- For an identity change, name the presets or configurations whose hashes
  or ids move, and what happens to runs and checkpoints made before it.
- Say what the change does **not** establish where a reader could assume
  more: a development run is not a reproduction, agreement between two
  implementations is not physical validation, and a measurement on one GPU
  is not a guarantee on another.
- A stacked pull request's entry belongs to the pull request that reaches
  `main`.

An entry is a short summary with links, not a copy of the pull request. The
evidence stays in its own record.

## Release procedure

Versions are `MAJOR.MINOR.PATCH`, tagged `vMAJOR.MINOR.PATCH`. While the
major version is 0, a minor release may change defaults and identities, and
the changelog says how. Other tags in the repository, such as
`substrate-cpu-verified-v1`, mark provenance milestones and are not
releases.

1. **Set the version deliberately.** One pull request changes `version` in
   `pyproject.toml`, the only place it is declared; code that needs it
   reads the installed metadata (`importlib.metadata`). Update the version
   named in [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md). Versions change
   only here, never between releases: a run between releases is identified
   by the commit its manifest records.
2. **Review the changelog.** Move the `Unreleased` entries under a new
   `## [X.Y.Z] — not yet tagged` heading and leave `Unreleased` empty.
   Check the range against Git:

   ```bash
   git log --first-parent --oneline vPREVIOUS..origin/main
   ```

   Every merged pull request is either in the entry or deliberately left
   out. Check each maturity label, each compatibility note and each claim
   against its record.
3. **Review the current limitations.** The entry's **Limitations**,
   [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) and
   [VALIDATION.md](VALIDATION.md) must agree. Correct whichever is stale in
   the release pull request; never weaken a limitation that no evidence has
   removed.
4. **Verify the release commit.** CI (`tests`, `architecture`) passes on
   the commit to be tagged. Record which GPU suites ran, where, and at which
   commit, in the release notes; do not claim a suite that did not run.
5. **Date the entry and merge.** The last pull request before tagging
   replaces "not yet tagged" with the release date (`YYYY-MM-DD`). Its merge
   commit on `main` is the release commit.
6. **Tag the exact release commit** with an annotated tag, after checking
   that the commit declares the version:

   ```bash
   git fetch origin main
   git show origin/main:pyproject.toml | grep '^version'
   git tag -a vX.Y.Z origin/main -m "Palintropos X.Y.Z"
   git push origin vX.Y.Z
   ```

   A published tag is never moved or deleted. A mistake is corrected by a
   new patch release.
7. **Publish GitHub release notes for that tag.** The body is the
   changelog's entry for the version, verbatim, followed by the
   verification record from step 4:

   ```bash
   gh api repos/AlexandreEros/Palintropos/releases -f tag_name=vX.Y.Z -f name="Palintropos X.Y.Z" -F body=@release-notes.md
   ```

8. **Preserve historical evidence and identities.** A release never
   renames a capsule, rewrites an evidence record or a frozen protocol, or
   re-hashes a recorded configuration. Records keep the version and commit
   they were produced with; for example, the 0.3.0 wheel record in
   [SHARED_PHYSICS.md](radiation/SHARED_PHYSICS.md#packaging) stays 0.3.0.
   When a release changes a default or an identity, the changelog explains
   how the old results remain reachable, usually from their recorded
   commit.

There is no `v0.3.0` tag. The v0.4.0 entry measures its changes from the
commit that set version 0.3.0, `0c6883f`, and no earlier release is
reconstructed after the fact.
