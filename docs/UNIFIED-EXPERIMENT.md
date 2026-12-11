# Milestone: Unified Experiment Interface (v0.4.0)

This milestone brings Palintropos's existing scientific capabilities together
behind one data-driven experiment interface. It removes the fragmentation left
by seven separate run-configuration systems. The owner approved it on
2026-12-09 with clarifications, which are summarised below. The work builds
on PR #109, which introduced experiment documents, the catalogue and
experiment identity.

This file is both the milestone record and its status document. Each work
item is a GitHub issue under the milestone "v0.4.0 — Unified experiment
interface". Each item lands as one or more PRs, and every merge to `main`
needs the owner's approval.

## Owner rulings, 2026-12-11: reproducibility policy

The owner's [reproducibility policy](REPRODUCIBILITY.md) governs this
milestone: a benchmark validates Palintropos only when an ordinary user can
compose and run it through the documented public CLI and the ordinary
simulation framework. The audit of the current benchmarks is in
[validation/REPRODUCIBILITY-AUDIT.md](validation/REPRODUCIBILITY-AUDIT.md).
The owner answered the audit's three questions:

- **Supersession.** The policy supersedes the 2026-12-09 rulings wherever
  they allowed a component definition or an experiment document to count as
  end-to-end evidence on its own. A document may remain a convenience
  interface under §5. To claim benchmark validation, execute the fully
  expanded public invocation through the ordinary simulator and evaluate the
  results under §8. The affected parts of the 2026-12-09 rulings below are
  marked as superseded and kept for the chronology.
- **One framework, not one loop.** BVE, SWE, PE and airless conduction may
  use different solvers, state representations, timestep algorithms and
  modules. The requirement is that the user selects the governing equations
  and composes the supported physics, initial conditions and numerical
  methods through the ordinary public framework; an experiment identity
  never selects an independent orchestration path. For Held–Suarez, the
  user selects the PE solver and the forcing and damping formulations,
  supplies their parameters and runs it without the simulator knowing the
  combination's name. Each existing path is assessed by tracing what
  actually executes; a separate module or a shared executable name is not
  evidence either way.
- **#119 before W2.** #119 may precede W2 if it delivers shared
  implementation that the public CLI will exercise directly. Component
  definitions whose public arguments do not exist yet are preparatory work:
  they establish no CLI equivalence, satisfy no end-to-end acceptance and
  are never a second source of execution semantics. (A sequencing answer,
  not approval to merge.)
- **First case: Held–Suarez run 002.** #124 and W2 are designed around one
  complete experiment: a fresh run of run 002 through the ordinary PE
  simulator from archived expanded arguments, replayed in a clean
  environment without the benchmark definitions or launcher, evaluated
  against the existing acceptance criteria, then repeated with one changed
  scientific input (such as the drag timescale) whose use by the solver is
  demonstrated.

## Owner clarifications (2026-12-09)

- **Experiment documents.** The TOML/JSON documents from #109 stay. A
  document and a CLI invocation must resolve to the same experiment. Every
  experiment a document can express must also be constructible through
  public CLI flags, using reusable component definitions. Presets are
  conveniences only.
  *Superseded in part on 2026-12-11:* semantic equivalence between a
  document and a CLI invocation does not establish reproducibility or
  validation. A document remains a convenience (policy §5); the run archives
  the fully expanded invocation that executed.
- **Orbit and rotation are separate.**
  - Orbits come from one of three places: a system definition (`j2000`, with
    sourced Keplerian initial conditions, an explicit epoch, frame and
    primary), N-body propagation (designed-for, deferred), or elements given
    directly. Given directly, only `a` or `period` is required and every
    other element has a documented default.
  - Rotation comes from the planet definition: angular speed, obliquity and
    pole azimuth, plus a prime meridian at an epoch that an experiment may
    override. The existing `Rotation` representation is kept.
  - If the angular speed cannot be resolved, that is an error; there is no
    Earth default. Zero is a valid value.
- **Time units.**
  - The public units are `s`, `min`, `h`, `rot` (one sidereal rotation of
    the simulated body) and `orbit` (one orbital period). There is no `d` and
    no solar day.
  - A period unit is rejected when its period is undefined.
  - No part of the integration, scheduling, coupling, checkpointing or
    execution machinery gives 86 400 s any special meaning.
  - `--orbit a=locked` means `period=1rot`. It implies nothing about
    eccentricity, obliquity or substellar position.
- **Terrain.** The shipped Mars asset should be practical while keeping
  enough resolution for foreseeable use. There is no permanent truncation
  cap, and the preparation resolution is configurable. Mercury, Moon and
  Earth terrain are desirable, limited to the Mars degree, and must not
  block the milestone. Historical run outputs are never modified.
- **Criteria.** Published benchmarks use their published convergence
  criteria. Routine engineering defaults, tolerances and termination
  policies are chosen by the implementer, justified in the change, and made
  inspectable and configurable.
- **Benchmarks.** The benchmark directory covers the experiments behind the
  current advertised validation claims, recovered from existing evidence
  without inventing missing parameters. Historical evidence, reconstructed
  definitions and newly verified public execution are kept distinct.
  Rerunning benchmarks is not required, but the option is evaluated
  separately.
  *Superseded in part on 2026-12-11:* the directory holds reconstructed
  canonical invocations, not definitions, and no benchmark validates the
  current simulator until the policy's §8 procedure has been run for it.
- **End-to-end evidence** comes only from the installed `tropoi` command,
  with no complete preset or experiment document. Component definitions are
  allowed. Preset loading and document loading are tested separately.
  *Superseded on 2026-12-11:* a component definition or document can no
  longer count as end-to-end evidence on its own. Benchmark validation runs
  the fully expanded public invocation through the ordinary simulator and
  evaluates it under §8.
- **GPU.**
  - The MX110 is used for development, smoke tests and bounded regressions.
  - Colab is used for large runs, spectral preparation and performance
    work.
  - CPU CI verifies everything it meaningfully can.
  - Local and CI hardware limits are not product limits.

## Work items

### Required

| # | Item | Issue | Status |
|---|---|---|---|
| W1 | **Component definitions.** Planets, stars, atmospheres, surfaces and orbital systems become data files read by one loader, as shorthand that expands to explicit CLI arguments (policy §5), with built-in and user definitions on one search path. Includes `tropoi list <collection>` and `tropoi inspect <kind> <name>`. Physical constants move out of Python factories (`physics/planets.py` `PLANETS`, the airless Mercury constants, the VPW99 and Hayne 2017 strata). Adds the `thai-sand` surface and the J2000 orbital initial-condition catalogue. | #110 | first slice: PR #119; remainder open |
| W2 | **Composition from the CLI.** A public flag for every independent input listed in the policy's §2. Named components, documents and presets expand to the full argument list before execution, and `--show-config` shows that expansion. `tropoi run` gains `--planet/--star/--orbit/--atmosphere/--surface/... NAME k=v...`, uses the same resolver as documents, selects the model and numerical method automatically with expert overrides, and offers `--show-config`. Includes the orbit forms `a=`, `period=`, `a=locked` and spin-orbit resonance, and the units `s/min/h/rot/orbit`. | #111 | planned |
| W3 | **One simulation framework (policy §6).** Held–Suarez forcing, radiation, convection, surface physics and substrate conduction become processes selected and parameterized inside one framework; no model key selects its own program. Each solver reads the resolved experiment directly: airless first, then BVE/SWE/PE, Held–Suarez and radiative. This removes the seven configuration classes and the runners they hold up. | #112 | planned |
| W4 | **Common temporal semantics (#99).** One physical clock. Durations in `s/min/h/rot/orbit`. Snapshot intervals or counts. Independent schedules for diagnostics, coupling and checkpoints. Spin-up and sampling windows. Equilibrium and periodic termination with stated criteria. Recorded observation times. No calendar assumptions. | #99 | planned |
| W5 | **Terrain datasets.** A discoverable MOLA Mars asset with provenance and a reproducible preparation pathway inside the package (moved out of `examples/mola_mars.py`), at configurable resolution. | #113 | planned |
| W6 | **Opacity datasets.** Metadata for the existing tables, selection from the resolved atmosphere and radiation, explicit overrides, a supported acquisition and import interface, and clear errors for missing data. | #114 | planned |
| W7 | **Initial states.** Reusable analytic generators, kept distinct from persisted numerical states, with the existing compatibility checks preserved. | #115 | planned |
| W8 | **Benchmark directory.** A canonical invocation for each experiment behind an advertised validation claim, recovered from evidence, labelled as reconstructed and kept apart from the runs' own records (policy §9). | #116 | planned |
| W9 | **End-to-end tests** through the installed `tropoi` command, without presets, documents or component definitions, following the policy's §8 (canonical run, then a one-input perturbation whose effect is verified): BVE, SWE, PE, radiative and airless experiments; a user-created definition; overrides; rejections; persistence, reload and inspection. CPU CI runs everything it can, and GPU evidence comes from the MX110 or Colab with the commands recorded. | #117 | planned |
| W10 | **Documentation, examples and release claims.** Examples consume public capabilities. Documentation distinguishes implemented, publicly accessible and scientifically validated. | #118 | planned |
| W11 | **Usable scientific visualization and CLI analysis parity.** Review and integrate the applicable work of Viewer v0.3.1 (#103) on the existing four-coordinate selection machinery and the direction of #70/#71. Make the supported prognostic fields and derived diagnostics discoverable and usable, including material sigma velocity, pressure velocity and geometric vertical velocity wherever they can be recovered from saved states, without duplicating existing diagnostics. Offer the same analysis operations through the viewer and the public CLI on shared field, selection and evaluation machinery: coordinate transforms, axis assignments, fixed-coordinate selections, spatial and temporal reductions, maps, sections, profiles, time series, scalar diagnostics, and numerical and graphical exports. Where practical, the viewer shows a reproducible CLI form of its query. Profile and fix significant viewer performance problems, with usability verified in a real browser. Unified-interface runs are viewable without adapters or bespoke scripts. Not a rewrite. Deferred: celestial rendering, spectral goggles, new cameras, substantial new diagnostics. | #120 | planned |
| W12 | **Repository licensing and third-party compliance.** BSD-3-Clause as the preferred candidate, subject to compatibility and the owner's final approval. Review the provenance and licensing of incorporated code, translated implementations, dependencies and redistributed datasets: Isca / Monin–Obukhov (unresolved), the transforms inspired by torch-harmonics, SOCRATES opacity data, CIE colour matching, and the planetary datasets (NAIF, JPL SSD, MOLA). Separate independent implementations of published methods from adaptations of copyrighted code. After approval: root license, package metadata, distribution notices. A release prerequisite that does not block other work; no compliance framework. | #121 | planned |
| W13 | **Capsule invocation records (policy §7).** Each run writes the ordered argument list it was given, after expansion, as JSON and as an executable command line. The record also carries the revision, the source-tree identity, the backend identities and the dataset checksums. It is written once and never regenerated. It is added alongside the execution fingerprint and the directory-reuse rules approved on 2026-12-09; how the two relate is for the owner to decide. | #124 | planned |

### Designed for, deferred

These are not required for v0.4.0. The architecture must be able to take
them on without another reorganisation, and no placeholders are added for
them.

- N-body propagation of system definitions from their epoch.
- Catalogues beyond the J2000 planets and the eight most massive moons.
- Mercury, Moon and Earth terrain assets (desirable; same machinery, at or
  below the Mars degree).
- General gravitational fields.
- New atmospheric physics: clouds, chemistry, new subgrid schemes.
- New integrators or numerical cores.
- A solar-day time unit.

## Known limitations

- **thai-sand in the atmospheric model.** The coupled radiative model has a
  slab surface (a heat capacity per unit area), not a conductive substrate.
  A `thai-sand` definition (volumetric heat capacity 2×10⁶ J m⁻³ K⁻¹,
  thermal inertia 2×10³ J m⁻² K⁻¹ s⁻½, so k = I²/(ρc) = 2 W m⁻¹ K⁻¹, depth
  3 m) is used by the airless columns. Under an atmosphere it is refused
  as unsupported until the substrate is coupled. It is never collapsed
  into a slab.
- **Hardcoded days.** About 90 references to day-based bookkeeping
  (`DAY_SECONDS`, `_whole_days`, `_until_day`, `DAY`) remain in the runners.
  W4 removes them, and until then definitions are respelled in `h` or `s`.

## Current status

**W1, component definitions** (first slice, PR #119):

- Implemented:
  - `tropoi.inputs` holds planets (the 8 planets, the 8 most massive moons,
    and TRAPPIST-1e as THAI states it), stars, surfaces (VPW99 TWO/TOP/BOT,
    Hayne 2017, `thai-sand`) and the `j2000` system catalogue;
  - one search path for built-in and user definitions;
  - `tropoi list <collection>` and `tropoi inspect <kind> <name|path>`;
  - component references in the planet, star and surface sections of
    documents; a reference anywhere else is refused;
  - obliquity and the solar longitude of perihelion, derived from the IAU
    pole and the J2000 orbit;
  - the airless Mercury factories and `tropoi run airless --preset` are
    removed. The research tools build their configurations from the
    definitions (`tools/planet_one/configs.py`).
- Open:
  - atmospheres as definitions;
  - planets' default orbits feeding experiments (with W2);
  - `tropoi.physics.planets.PLANETS` onto the definitions;
  - a TRAPPIST-1 star definition from sourced values.
- For W2: Earth's J2000 inclination is slightly negative (-1.5e-5°).
  Normalise it (i ≥ 0, node + 180°) where orbits are composed.

**Evidence, by kind:**

- The recorded scientific runs (`docs/radiation/evidence`, `docs/runs`,
  Planet One) are unchanged.
- Configuration equivalence only, not scientific validation:
  - the Mercury definitions state the seven retired factory
    configurations, recorded at `main` 2537a5a in
    `tests/data/airless_factory_configs.json`;
  - the radiative and Held–Suarez definitions state their recorded runs.
- Preset-free end-to-end evidence through the installed `tropoi` command
  is W9 and does not exist yet.
- No run records a canonical invocation yet (W13). None of the advertised
  benchmarks validates the current simulator under the policy.

**Data sources:**

- Planets: `tools/inputs/planets_from_naif.py` reproduces the planet
  definitions from NAIF `pck00011.tpc` and `gm_de440.tpc`; the kernels'
  URLs and SHA-256 are in its header.
- The J2000 catalogue: Standish & Williams (1992) Table 1 (JPL SSD
  "Approximate Positions of the Planets") for the planets, and the JPL SSD
  "Planetary Satellite Mean Elements" for the moons.
- Mean radii: the JPL SSD "Physical Parameters" pages.
- `tools/inputs/check_jpl_tables.py` compares the catalogue with those
  pages.
