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

## Owner clarifications (2026-12-09)

- **Experiment documents.** The TOML/JSON documents from #109 stay. A
  document and a CLI invocation must resolve to the same experiment. Every
  experiment a document can express must also be constructible through
  public CLI flags, using reusable component definitions. Presets are
  conveniences only.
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
- **End-to-end evidence** comes only from the installed `tropoi` command,
  with no complete preset or experiment document. Component definitions are
  allowed. Preset loading and document loading are tested separately.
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
| W1 | **Component definitions.** Planets, stars, atmospheres, surfaces and orbital systems become data files read by one loader, with built-in and user definitions on one search path. Includes `tropoi list <collection>` and `tropoi inspect <kind> <name>`. Physical constants move out of Python factories (`physics/planets.py` `PLANETS`, the airless Mercury constants, the VPW99 and Hayne 2017 strata). Adds the `thai-sand` surface and the J2000 orbital initial-condition catalogue. | #110 | first slice in draft PR #119; remainder open |
| W2 | **Composition from the CLI.** `tropoi run` gains `--planet/--star/--orbit/--atmosphere/--surface/... NAME k=v...`, uses the same resolver as documents, selects the model and numerical method automatically with expert overrides, and offers `--show-config`. Includes the orbit forms `a=`, `period=`, `a=locked` and spin-orbit resonance, and the units `s/min/h/rot/orbit`. | #111 | planned |
| W3 | **Adapter retirement.** Each solver reads the resolved experiment directly: airless first, then BVE/SWE/PE, Held–Suarez and radiative. This removes the seven configuration classes and the runners they hold up. | #112 | planned |
| W4 | **Common temporal semantics (#99).** One physical clock. Durations in `s/min/h/rot/orbit`. Snapshot intervals or counts. Independent schedules for diagnostics, coupling and checkpoints. Spin-up and sampling windows. Equilibrium and periodic termination with stated criteria. Recorded observation times. No calendar assumptions. | #99 | planned |
| W5 | **Terrain datasets.** A discoverable MOLA Mars asset with provenance and a reproducible preparation pathway inside the package (moved out of `examples/mola_mars.py`), at configurable resolution. | #113 | planned |
| W6 | **Opacity datasets.** Metadata for the existing tables, selection from the resolved atmosphere and radiation, explicit overrides, a supported acquisition and import interface, and clear errors for missing data. | #114 | planned |
| W7 | **Initial states.** Reusable analytic generators, kept distinct from persisted numerical states, with the existing compatibility checks preserved. | #115 | planned |
| W8 | **Benchmark directory.** Definitions for the experiments behind the advertised validation claims, recovered from evidence and labelled as reconstructed. | #116 | planned |
| W9 | **End-to-end tests** through the installed `tropoi` command, without presets: BVE, SWE, PE, radiative and airless experiments; a user-created definition; overrides; rejections; persistence, reload and inspection. CPU CI runs everything it can, and GPU evidence comes from the MX110 or Colab with the commands recorded. | #117 | planned |
| W10 | **Documentation, examples and release claims.** Examples consume public capabilities. Documentation distinguishes implemented, publicly accessible and scientifically validated. | #118 | planned |
| W11 | **Usable scientific visualization and CLI analysis parity.** Review and integrate the applicable work of Viewer v0.3.1 (#103) on the existing four-coordinate selection machinery and the direction of #70/#71. Make the supported prognostic fields and derived diagnostics discoverable and usable, including material sigma velocity, pressure velocity and geometric vertical velocity wherever they can be recovered from saved states, without duplicating existing diagnostics. Offer the same analysis operations through the viewer and the public CLI on shared field, selection and evaluation machinery: coordinate transforms, axis assignments, fixed-coordinate selections, spatial and temporal reductions, maps, sections, profiles, time series, scalar diagnostics, and numerical and graphical exports. Where practical, the viewer shows a reproducible CLI form of its query. Profile and fix significant viewer performance problems, with usability verified in a real browser. Unified-interface runs are viewable without adapters or bespoke scripts. Not a rewrite. Deferred: celestial rendering, spectral goggles, new cameras, substantial new diagnostics. | #120 | planned |
| W12 | **Repository licensing and third-party compliance.** BSD-3-Clause as the preferred candidate, subject to compatibility and the owner's final approval. Review the provenance and licensing of incorporated code, translated implementations, dependencies and redistributed datasets: Isca / Monin–Obukhov (unresolved), the transforms inspired by torch-harmonics, SOCRATES opacity data, CIE colour matching, and the planetary datasets (NAIF, JPL SSD, MOLA). Separate independent implementations of published methods from adaptations of copyrighted code. After approval: root license, package metadata, distribution notices. A release prerequisite that does not block other work; no compliance framework. | #121 | planned |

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

## Known limitations found while planning

- **thai-sand in the atmospheric model.** The coupled radiative model has a
  slab surface (a heat capacity per unit area), not a conductive substrate.
  A `thai-sand` definition (volumetric heat capacity 2×10⁶ J m⁻³ K⁻¹,
  thermal inertia 2×10³ J m⁻² K⁻¹ s⁻½, so k = I²/(ρc) = 2 W m⁻¹ K⁻¹, depth
  3 m) can be used by the airless columns. Under an atmosphere it will be
  reported as unsupported until the substrate is coupled. It is not
  silently collapsed into a slab.
- **Hardcoded days.** About 90 references to day-based bookkeeping
  (`DAY_SECONDS`, `_whole_days`, `_until_day`, `DAY`) remain in the runners.
  W4 removes them, and until then definitions are respelled in `h` or `s`.

## Status log

- 2026-12-09: milestone recorded; branch `feature/unified-experiment` from
  `main` (2537a5a); W1 started.
- 2026-12-09, W1 first slice (PR from `feature/unified-experiment`):
  - Done:
    - `tropoi.inputs` with planets (8 planets, 8 moons, TRAPPIST-1e as THAI),
      stars, surfaces (VPW99 TWO/TOP/BOT, Hayne 2017, thai-sand) and the
      J2000 system catalogue;
    - one search path for built-in and user definitions;
    - `tropoi list <collection>` and `tropoi inspect <kind> <name>`;
    - component references in documents (`definition = "..."`);
    - obliquity and the solar longitude of perihelion derived from the IAU
      pole and the J2000 orbit;
    - the Mercury factories and `tropoi run airless --preset` removed, with
      the definitions checked to give the factories' six VPW99
      configurations exactly.
  - Open in W1: atmospheres as definitions; planets' default orbits feeding
    experiments (with W2); `physics.planets.PLANETS` onto the definitions.
  - W2 note: Earth's J2000 inclination is slightly negative (-1.5e-5 deg);
    normalise it (i >= 0, node + 180) where orbits are composed.
- 2026-12-09: W11 (#120) and W12 (#121) added to the milestone at the
  owner's request (twelve work items).
- 2026-12-09, end of session. Draft PR #119 is open for review; do not merge
  without the owner's approval. Head ef2fde8, after the checker rewrite that
  answered CodeQL; CI on that head was pending at hand-off. On 3e9491f, cpu
  and current-snapshot passed and CodeQL failed with one false positive in
  `tools/inputs/check_jpl_tables.py` (printed public orbital elements).
  Verified:
  - semantic equality with the seven retired factory configurations
    (fixture test);
  - the data checked against NAIF and JPL;
  - the CPU suite compared with `main`;
  - the MX110 GPU tests (328 passed; the 1 failure, a test-decoding
    issue, is fixed);
  - three MX110 Mercury runs;
  - an installed wheel.
  Evidence kinds stay distinct:
  - existing scientific evidence (recorded runs) is unchanged;
  - the definitions are checked for configuration equivalence only;
  - the preset-free end-to-end evidence through the installed `tropoi`
    (W9) does not exist yet.
- Sources read for the data, 2026-12-09:
  - JPL SSD "Approximate Positions of the Planets" (Table 1);
  - JPL SSD "Planetary Satellite Mean Elements" and "Physical Parameters";
  - NAIF `pck00011.tpc` (sha256 3dff7b1d…) and `gm_de440.tpc`
    (sha256 924ddf4f…).
