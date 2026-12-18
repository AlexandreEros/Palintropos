# Reproducibility, public accessibility and canonical CLI invocations

The owner set this policy on 11 December 2026. Its text below is normative and
is reproduced as the owner wrote it; it is not to be paraphrased. How the
project's current benchmarks stand against it is recorded in
[validation/REPRODUCIBILITY-AUDIT.md](validation/REPRODUCIBILITY-AUDIT.md).

> A benchmark validates Palintropos only when an ordinary user can compose
> and execute that experiment through the documented public CLI and the
> ordinary simulation framework. A public command that dispatches to a
> private benchmark runner still fails this requirement.

## 1. Meaning of reproducibility

The term *reproducibility* has repeatedly been used in this project to describe properties that do not establish whether an experiment can actually be reproduced: preservation of configuration hashes, bitwise agreement, compatibility with historical execution paths, and successful execution of benchmark-specific programs.

These properties may be useful engineering diagnostics. None of them substitutes for the ability of a human user to reproduce an experiment.

It is particularly unacceptable for the preservation of supposedly reproducible experiments to obstruct the development of the very software those experiments were intended to validate, while the commands required to reproduce them remain unavailable.

A benchmark for which the reproduction command is irrecoverable shall not be designated reproducible.

A benchmark whose reproduction requires an alternative, benchmark-specific implementation shall not be presented as validation of the general-purpose simulator.

## 2. Mandatory canonical CLI invocation

Every simulation capsule must contain an immutable, complete, fully expanded CLI invocation specifying the experiment that produced it.

This invocation must be directly executable by a human user of Palintropos at the recorded source revision, subject only to the documented environment and availability of explicitly identified scientific datasets.

The canonical invocation must contain every independent scientific and numerical input needed to define the experiment, including, where applicable:

- Planetary masses, radii, geometry and gravitational parameters.
- Stellar masses, luminosities and other relevant properties.
- Orbital elements, epochs, reference frames and initial orbital states.
- Rotation vectors, orientations and initial rotational phases.
- Atmospheric composition and thermodynamic properties.
- Surface optical and thermophysical properties.
- Material constitutive laws and their numerical coefficients.
- Substrate stratification and layer geometry.
- Initial conditions, their parameters and random seeds.
- Enabled physical processes, selected formulations and all their parameters.
- Spatial discretization, resolution, truncation and vertical coordinates.
- Integration methods, timestep controls, tolerances and numerical dissipation.
- Simulation duration, termination conditions and output schedules.

All applicable defaults must be expanded into explicit arguments. Disabled physical processes must be unambiguously identified as disabled.

No scientifically relevant input may remain implicit merely because its current default happens to coincide with the desired value.

Mathematically derived quantities need not be supplied independently. Their derivation must be performed by the ordinary implementation from the explicitly supplied independent inputs, using the recorded source revision.

## 3. Prohibition of shortcuts in canonical invocations

The canonical invocation must not contain:

- Complete experiment presets.
- Complete experiment configuration files.
- Named planetary or stellar presets concealing numerical parameters.
- Named material presets concealing constitutive properties.
- Configuration inheritance or references to another experiment.
- Environment variables supplying scientific parameters.
- Private Python launchers, executable configuration files or generated simulation programs.
- Benchmark-specific execution families.
- References to mutable definitions whose contents may change between commits.
- Any other mechanism that conceals independently selectable scientific or numerical inputs.

This prohibition applies even when the shortcut is convenient, documented, version-controlled, or itself nominally reproducible.

A command such as `tropoi run hs-T42L20-prod-002` is not a canonical reproduction command.

The purpose of recording the full invocation is precisely to eliminate the need to discover what such a name means.

## 4. Restricted exceptions for scientific datasets

External input files may be referenced where embedding their complete numerical contents in a command-line invocation would be genuinely impractical.

The initially permitted categories are:

- High-resolution terrain and geographic datasets.
- Tabulated stellar spectra.
- Correlated-k opacity coefficient tables.
- Saved states and checkpoints written by Palintropos runs, and states derived from them through explicitly documented transformations (owner approval, 16 December 2026). Such a file may start a new experiment as its initial condition or, when it carries the continuation data, continue its parent run exactly. Bitwise agreement with the parent is a requirement of exact continuation only, never of using a state as an initial condition. The parent run and step, the file's SHA-256 and any transformation are recorded with the run that consumes it.

Every such asset must be identified by an immutable content checksum, documented format and recoverable source. A filename or mutable URL alone is insufficient.

These exceptions authorize scientific data, not configuration systems.

An external dataset must not select the simulation runner, integration method, governing equations or unrelated physical processes. It must not contain executable behavior.

Additional categories of external assets require explicit approval. They must not be introduced unilaterally as a means of circumventing the canonical invocation requirement.

## 5. Convenience interfaces

Convenience presets and input documents may be considered separately from the canonical reproduction interface.

If supported, they must be strictly equivalent to shorthand for ordinary public CLI arguments. They must introduce no capabilities, defaults, execution paths or configuration semantics unavailable through those arguments.

Before execution, all such shorthand must resolve to a complete canonical invocation.

The capsule must preserve that expanded invocation, not merely the original shorthand.

The experiment must remain reproducible after every convenience preset and experiment definition has been removed from the repository.

## 6. Public accessibility and architectural validity

Every capability exercised by a benchmark must be available to an ordinary human user through the documented public interface.

No experiment identity may select a specialized simulation program.

Selecting a physical process, numerical method, material law or initial-condition family must not implicitly replace the general simulation framework.

Efficient specialized mathematical operators remain permissible. Independent benchmark-specific orchestration systems do not.

The presence of a common command-line entry point does not establish the existence of a common simulation framework.

## 7. Immutable capsule provenance

The fully expanded, ordered CLI arguments archived in the capsule must be the exact arguments passed to the documented public CLI to execute the original simulation. The capsule must preserve that invocation alongside the following records:

- The source revision and source-tree identity.
- The identities of relevant dependencies and execution backends.
- The checksums of permitted external scientific datasets.
- The original results and scientific acceptance evidence.

The invocation must be stored both as a human-readable executable command and as a lossless ordered argument sequence, avoiding ambiguity introduced by shell quoting.

It must never be regenerated retrospectively from the current implementation, reconstructed from current defaults, or silently updated during a schema migration.

Historical capsule identities and contents must remain unchanged.

## 8. Acceptance criteria

Reproducibility must be demonstrated by executing the archived canonical invocation in an appropriate clean environment at the recorded revision.

At the recorded source revision, execute the archived canonical invocation with all convenience presets, experiment definitions and benchmark-specific launchers absent. Evaluate the resulting simulation against the benchmark’s scientific acceptance criteria. Then change one independently selectable scientific input in the invocation to another supported value and execute the modified invocation through the same documented public CLI and ordinary simulation framework. Both runs must be possible without registering an experiment or editing code. Verify that the simulation uses the changed value. The benchmark’s scientific acceptance criteria apply only to the original experiment.

The reproduction must not depend on an AI agent reconstructing missing parameters, inspecting internal source files, calculating omitted derived inputs, writing additional code or selecting undocumented execution paths.

For the current implementation, scientific validation must exercise the ordinary simulation framework using the corresponding explicitly composed experiment.

A benchmark-specific runner cannot be retained merely to make this acceptance test pass.

Bitwise agreement, historical configuration-hash agreement and regression-test success are subordinate to these requirements. They cannot compensate for an unavailable reproduction command or an invalid execution architecture.

## 9. Historical experiments

Historical evidence must be preserved, including evidence that does not satisfy this policy.

Missing reproduction commands, unavailable inputs and reliance on specialized historical implementations must be explicitly acknowledged.

An invocation reconstructed retrospectively must be identified as reconstructed, rather than represented as the original immutable command.

Git exists to preserve historical implementations. The current source tree is not required to preserve obsolete execution machinery in order to preserve history.

## Governing principle

The purpose of reproducibility is to enable reproduction.

The purpose of benchmarks is to validate Palintropos.

Neither objective is served by preserving an expanding collection of specialized programs that an AI agent can invoke but a human user cannot.
