"""tropoi — the public command-line interface for Palintropos.

Command tree::

    tropoi run EXPERIMENT       run an experiment: a definition name or a document
    tropoi run bve [...]        the barotropic vorticity solver, configured by flags
    tropoi run swe [...]        the rotating shallow-water solver, configured by flags
    tropoi run pe  [...]        the dry primitive-equation solver, configured by flags
    tropoi run airless [...]    airless conductive columns, configured by flags
    tropoi list experiments     the experiments 'tropoi run' resolves, built-in and user
    tropoi list models          the equations an experiment document can name
    tropoi list scenarios       initial-condition scenarios
    tropoi inspect EXPERIMENT   the resolved experiment, before running it
    tropoi inspect RUN_PATH     summarize a finished run from its manifest
    tropoi view RUN [RUN ...]   explore saved runs in a browser (Viewer 3.1)
    tropoi viewer [RUN ...]     explore saved runs on the GPU, in a window
    tropoi plot RUN_PATH        draw a saved run (maps, overlays, diagnostics)
    tropoi import-gcm FILE...   import another climate model's output, to view and compare
    tropoi compact RUN.trop     write a run as a few functions of time, to explore it
    tropoi finalize RUN_DIR     make the .trop capsule of a completed run directory
                                (RUN_DIR FORK_DIR ... --out FILE.trop: one of a run and its forks)
    tropoi gen [...]            demo planet + summary plot
    tropoi recompile [...]      clear/verify the CuPy kernel cache

``tropoi validate`` and ``tropoi list planets`` are reserved: there is no
automated validation scorer and no planet catalog yet, so they are neither
implemented nor advertised. Experiments (``tropoi run EXPERIMENT``) are
resolved by ``tropoi.run.experiment`` and dispatched by ``cli.experiment``.

Design rules for this module:

- Import-light: parsing, ``--help``, ``list``, ``inspect`` and
  ``plot --list-quantities`` must never
  import CuPy, matplotlib, Planet, the runner, or visualization modules.
  Heavy imports happen inside command handlers, after validation.
- Every run-bve option parses with a ``None`` default so that explicit
  values are distinguishable from defaults; the documented defaults live in
  ``run.bve.config.BASE_DEFAULTS`` and are applied during resolution, which
  enforces the precedence: explicit flag > ordinary default.
- Resolution, cross-field validation, snapshot schedules, and plot
  selection live in ``tropoi.run.bve.config`` (BVERunConfig);
  this module owns parsing, option aliases, and command dispatch.
  Named configurations are experiment definitions (tropoi.run.experiment).
"""
from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from tropoi.cli import clear_cache, generate_planet
from tropoi.cli import terrain as terrain_cli
from tropoi.cli import capsule as capsule_cli
from tropoi.cli.experiment import add_retention_argument
from tropoi.run.bve.config import (  # import-light (stdlib only)
    BASE_DEFAULTS, PLOT_TYPES, BVERunConfig)

# ---------------------------------------------------------------------------
# Choices and presets
# ---------------------------------------------------------------------------

#: Initial-condition scenarios. Must match INITIAL_CONDITIONS in
#: spatial/initialization/bve.py (kept as a plain mapping here because that
#: module imports CuPy at import time; parity is enforced by a test).
SCENARIOS = {
    "two_vortices": "Two opposite-signed Gaussian vortices at +/-33 deg latitude.",
    "inverted_vortices": "Sign-flipped variant of two_vortices.",
    "polar_vortices": "Opposite-signed Gaussian vortices at the poles.",
    "inverted_polar_vortices": "Sign-flipped variant of polar_vortices.",
    "equatorial_vortices": "Opposite-signed Gaussian vortices on the equator.",
    "inverted_equatorial_vortices": "Sign-flipped variant of equatorial_vortices.",
    "random_low_l": "Random low-degree (l <= 10) spectral vorticity field.",
    "rh4": "Rossby-Haurwitz wavenumber-4 traveling wave (validation case).",
}

#: User-facing backend spellings; 'gauss-latlon' normalizes to 'latlon'.
BACKEND_CHOICES = ("geodesic", "latlon", "gauss-latlon")

# ---------------------------------------------------------------------------
# run bve: arguments and dispatch
# ---------------------------------------------------------------------------

_BVE_EXAMPLES = """\
examples:
  tropoi run bve                          Gauss lat-lon 32x64, two_vortices, 1 day, 5 snapshots
  tropoi run rh4                          documented RH4 validation experiment
  tropoi run bve --days 1 --n-snapshots 9
  tropoi run bve --n-snapshots 20 --no-plots
  tropoi run bve --n-snapshots 2 --plot summary
  tropoi run bve --l-max 8 --days 0.02    lat-lon dimensions follow --l-max (14x28)
  tropoi run bve --backend geodesic --resolution 4   deprecated geodesic grid
  tropoi run bve --initial-state states/rh4_small --days 2 --n-snapshots 9
"""


def _add_initial_state_argument(parser: argparse.ArgumentParser,
                                solver: str) -> None:
    prescribed = ("planet and initial vorticity" if solver == "bve" else
                  "planet, fluid layer, terrain and initial fields")
    parser.add_argument(
        "--initial-state", dest="initial_state", metavar="PATH",
        default=None,
        help=f"Run a saved {solver.upper()} initial state (a directory "
             "written by tropoi.run.custom; src/tropoi/run/custom/INITIAL_STATES.md). "
             f"The state prescribes the {prescribed}, so the options that "
             "would redefine them are refused. The grid options may "
             "override the state's recorded grid; --l-max must equal the "
             "state's truncation.")


def add_bve_arguments(parser: argparse.ArgumentParser) -> None:
    """All `run bve` options. Every default is None (see module docstring)."""
    _add_initial_state_argument(parser, "bve")
    parser.add_argument(
        "--backend", "--grid", dest="grid", choices=list(BACKEND_CHOICES),
        default=None,
        help="Numerical backend / grid family [default: latlon]. "
             "'gauss-latlon' is an alias for 'latlon' (Gauss-Legendre "
             "latitudes, uniform longitudes). 'latlon' uses --nlat/--nlon, "
             "which default to the sizing for --l-max; 'geodesic' is "
             "deprecated and uses --resolution.")
    parser.add_argument(
        "--l-max", "--lmax", dest="lmax", type=int, default=None,
        help="Maximum spherical harmonic degree [default: 21].")
    parser.add_argument(
        "--resolution", type=int, default=None,
        help="Geodesic grid subdivision level [default: 4]. "
             "The (resolution=4, l_max=21) default keeps ~10 grid points per "
             "SH basis function (src/tropoi/spatial/CONVENTIONS.md, geodesic sampling).")
    parser.add_argument(
        "--nlat", type=int, default=None,
        help="Lat-lon backend: number of Gauss-Legendre latitudes "
             "[default: sized from --l-max by the 3/2 quadratic rule].")
    parser.add_argument(
        "--nlon", type=int, default=None,
        help="Lat-lon backend: number of uniform longitudes "
             "[default: 2 x nlat, sized from --l-max].")
    parser.add_argument(
        "--day-hours", type=float, default=None,
        help="Sidereal day length in hours; 'inf' = non-rotating [default: inf].")
    parser.add_argument(
        "--radius-earth-units", type=float, default=None,
        help="Planet radius in Earth radii [default: 1.0].")
    parser.add_argument(
        "--days", "--duration-days", dest="duration_days", type=float,
        default=None,
        help="Simulated duration in days [default: 1.0].")

    snapshots = parser.add_mutually_exclusive_group()
    snapshots.add_argument(
        "--n-snapshots", type=int, metavar="N", default=None,
        help="Store N field states evenly spaced over the duration "
             "[default: 5], t=0 and t_end included (N>=2). Mutually "
             "exclusive with --snapshot-interval-seconds.")
    snapshots.add_argument(
        "--snapshot-interval-seconds", "--dt-snapshots",
        dest="dt_snapshots", type=float, metavar="SECONDS", default=None,
        help="Store a state every SECONDS of simulated time instead of a "
             "count. The initial and final states are always stored. "
             "--dt-snapshots is a compatibility alias (and the legacy "
             "psx-bve default: 21600 s).")

    parser.add_argument(
        "--scenario", choices=sorted(SCENARIOS), default=None,
        help="Initial-condition scenario (see 'tropoi list scenarios') "
             "[default: two_vortices].")
    parser.add_argument(
        "--viscosity", type=float, default=None,
        help="Kinematic viscosity in m^2/s [default: 0.0].")
    parser.add_argument(
        "--product-quadrature", choices=["fine", "coarse"], default=None,
        help="Where nonlinear (pseudospectral) products are evaluated. "
             "'fine' [default]: on a reusable resolution-(r+1) product grid "
             "('overresolved product quadrature', docs/validation/r3_characterization.md). "
             "'coarse': the historical state-grid path, kept for A/B "
             "comparisons. An unsupported combination raises at startup.")

    plot_group = parser.add_mutually_exclusive_group()
    plot_group.add_argument(
        "--plot", dest="plots", action="append", metavar="TYPE",
        choices=list(PLOT_TYPES) + ["all"], default=None,
        help="Generate only the named image product; repeatable "
             f"({', '.join(PLOT_TYPES)}, or 'all'). Duplicates are ignored "
             "and execution order is fixed. Without any plot option no "
             "image is rendered: a run writes only its evidence (states, "
             "times, numerical diagnostics, manifest). Draw figures later "
             "with 'tropoi plot RUN'.")
    plot_group.add_argument(
        "--no-plots", action="store_true", default=None,
        help="Generate no image files (field snapshots and numerical "
             "diagnostics are still written).")

    parser.add_argument(
        "--out", type=str, default=None,
        help="Base directory for run outputs [default: runs]. Each run "
             "creates a unique subdirectory under this (or under "
             "<out>/<experiment>/ if --experiment is given).")
    parser.add_argument(
        "--experiment", type=str, default=None,
        help="Optional grouping name; runs go to <out>/<experiment>/<run_id>/.")
    add_retention_argument(parser)
    parser.add_argument(
        "--overwrite", action="store_true", default=None,
        help="Reuse an existing run directory if the auto-generated run ID "
             "collides (same command in the same second). Off by default to "
             "keep runs immutable.")


#: Parsed-namespace keys forwarded into configuration resolution.
_EXPLICIT_KEYS = tuple(BASE_DEFAULTS) + (
    "n_snapshots", "dt_snapshots", "plots", "no_plots")


def run_bve_command(args: argparse.Namespace,
                    parser: argparse.ArgumentParser) -> int:
    """Resolve, print the resolved configuration, and dispatch the run."""
    if getattr(args, "initial_state", None) is not None:
        return run_initial_state_command("bve", args, parser)
    explicit = {k: getattr(args, k, None) for k in _EXPLICIT_KEYS}
    try:
        cfg = BVERunConfig.resolve(explicit=explicit)
    except ValueError as err:
        parser.error(str(err))
    print("\n".join(cfg.summary_lines()))
    # Heavy imports (CuPy, matplotlib) happen inside execute_run.
    from tropoi.run.bve import execution as bve_module
    return bve_module.execute_run(cfg, keep_intermediates=args.keep_intermediates)


#: Options a saved initial state makes meaningless: it already prescribes
#: them. ``dest -> flag`` per solver.
_INITIAL_STATE_CONFLICTS = {
    "bve": {"scenario": "--scenario",
            "day_hours": "--day-hours",
            "radius_earth_units": "--radius-earth-units"},
    "swe": {"scenario": "--scenario", "day_hours": "--day-hours",
            "radius_earth_units": "--radius-earth-units",
            "gravity": "--gravity", "mean_depth_m": "--mean-depth",
            "topography": "--topography",
            "mountain_height_m": "--mountain-height-m",
            "mountain_lat_deg": "--mountain-lat-deg",
            "mountain_lon_deg": "--mountain-lon-deg",
            "mountain_width_deg": "--mountain-width-deg"},
}
#: Grid options that may override the state's recorded discretization.
_DISCRETIZATION_OVERRIDES = ("lmax", "grid", "resolution", "nlat", "nlon",
                             "product_quadrature")


def run_initial_state_command(solver: str, args: argparse.Namespace,
                              parser: argparse.ArgumentParser) -> int:
    """``tropoi run bve|swe --initial-state PATH``: run a saved state.

    Loading, verification and configuration resolution all happen on the
    CPU (``tropoi.run.custom``); any user error becomes a parser error
    before CUDA is touched. The run itself is ``execute_custom_run``, the
    same path as the Python ``run_initial_state``.
    """
    import dataclasses

    conflicts = [flag for dest, flag in _INITIAL_STATE_CONFLICTS[solver].items()
                 if getattr(args, dest, None) is not None]
    if conflicts:
        parser.error(
            f"{', '.join(conflicts)} cannot be combined with --initial-state: "
            "the saved state already prescribes "
            + ("its planet and initial vorticity" if solver == "bve" else
               "its planet, fluid layer, terrain and initial fields"))
    from tropoi.run.custom import (CustomRunConfig, InitialStateError,
                                   load_initial_state)  # CPU only
    try:
        state = load_initial_state(args.initial_state)
    except (InitialStateError, OSError) as err:
        parser.error(f"--initial-state: {err}")
    if state.solver != solver:
        parser.error(
            f"--initial-state {args.initial_state} holds a "
            f"{state.solver.upper()} state; run it with "
            f"'tropoi run {state.solver} --initial-state ...'")

    overrides = {k: getattr(args, k) for k in _DISCRETIZATION_OVERRIDES
                 if getattr(args, k, None) is not None}
    n_snapshots = args.n_snapshots
    interval = args.dt_snapshots
    try:
        cfg = CustomRunConfig.resolve(
            state,
            duration_days=(BASE_DEFAULTS["duration_days"]
                           if args.duration_days is None
                           else args.duration_days),
            n_snapshots=n_snapshots, snapshot_interval_s=interval,
            discretization=(dataclasses.replace(state.discretization,
                                                **overrides)
                            if overrides else None),
            viscosity=getattr(args, "viscosity", None),
            plots=[] if args.no_plots else args.plots,
            out=args.out or BASE_DEFAULTS["out"],
            experiment=args.experiment, overwrite=bool(args.overwrite))
    except (ValueError, TypeError) as err:
        parser.error(str(err))
    print("\n".join(cfg.summary_lines()))
    # Heavy imports (CuPy, matplotlib) happen inside the execution.
    from tropoi.run.custom import execute_custom_run
    execute_custom_run(cfg, keep_intermediates=args.keep_intermediates)
    return 0


def _cmd_run_bve(args: argparse.Namespace) -> int:
    return run_bve_command(args, args._parser)


# ---------------------------------------------------------------------------
# run swe: arguments and dispatch
# ---------------------------------------------------------------------------

_SWE_EXAMPLES = """\
examples:
  tropoi run swe                          Williamson-2 steady flow, 1 day, Gauss lat-lon 32x64
  tropoi run swe --backend gauss-latlon --nlat 32 --nlon 64 --l-max 15
  tropoi run swe --scenario gravity_wave --day-hours inf --mean-depth 1000
  tropoi run swe --days 5 --n-snapshots 11 --no-plots
  tropoi run swe --topography mountain --mountain-height-m 2000 --days 2
  tropoi run swe --scenario williamson5 --backend gauss-latlon --nlat 64 \
                 --nlon 128 --l-max 42 --days 15 --n-snapshots 4
  tropoi run swe --initial-state states/mars_jet --days 2
"""


def add_swe_arguments(parser: argparse.ArgumentParser) -> None:
    """All `run swe` options. Every default is None (resolution applies them)."""
    from tropoi.run.swe.config import (  # import-light
        SWE_PLOT_TYPES, SWE_SCENARIOS, SWE_TOPOGRAPHIES)

    _add_initial_state_argument(parser, "swe")
    parser.add_argument(
        "--backend", "--grid", dest="grid", choices=list(BACKEND_CHOICES),
        default=None,
        help="Numerical backend / grid family [default: latlon]. "
             "'gauss-latlon' is an alias for 'latlon'; 'geodesic' is "
             "deprecated.")
    parser.add_argument(
        "--l-max", "--lmax", dest="lmax", type=int, default=None,
        help="Maximum spherical harmonic degree [default: 21].")
    parser.add_argument(
        "--resolution", type=int, default=None,
        help="Geodesic grid subdivision level [default: 4].")
    parser.add_argument(
        "--nlat", type=int, default=None,
        help="Lat-lon backend: number of Gauss-Legendre latitudes "
             "[default: sized from --l-max by the 3/2 quadratic rule].")
    parser.add_argument(
        "--nlon", type=int, default=None,
        help="Lat-lon backend: number of uniform longitudes "
             "[default: 2 x nlat, sized from --l-max].")
    parser.add_argument(
        "--day-hours", type=float, default=None,
        help="Sidereal day length in hours; 'inf' = non-rotating "
             "[default: 23.9345, i.e. Earth's rotation rate].")
    parser.add_argument(
        "--radius-earth-units", type=float, default=None,
        help="Planet radius in Earth radii [default: 1.0].")
    parser.add_argument(
        "--gravity", type=float, default=None,
        help="Surface gravity in m/s^2 [default: 9.80616].")
    parser.add_argument(
        "--mean-depth", dest="mean_depth_m", type=float, default=None,
        help="Mean (resting) fluid depth H in meters [default: 3000]. "
             "The resting geopotential is Phi0 = gravity * H.")
    parser.add_argument(
        "--days", "--duration-days", dest="duration_days", type=float,
        default=None,
        help="Simulated duration in days [default: 1.0].")

    snapshots = parser.add_mutually_exclusive_group()
    snapshots.add_argument(
        "--n-snapshots", type=int, metavar="N", default=None,
        help="Store N spectral states evenly spaced over the duration "
             "[default: 5]. Same semantics as run bve.")
    snapshots.add_argument(
        "--snapshot-interval-seconds", "--dt-snapshots",
        dest="dt_snapshots", type=float, metavar="SECONDS", default=None,
        help="Store a state every SECONDS of simulated time instead of a count.")

    parser.add_argument(
        "--scenario", choices=sorted(SWE_SCENARIOS), default=None,
        help="Initial-condition scenario [default: williamson2].")
    parser.add_argument(
        "--topography", choices=sorted(SWE_TOPOGRAPHIES), default=None,
        help="Fixed bottom topography [default: flat]. 'mountain' is one "
             "smooth Gaussian mountain, band-limited at the model "
             "truncation; its resolved parameters participate in the "
             "scientific run identity.")
    parser.add_argument(
        "--mountain-height-m", dest="mountain_height_m", type=float,
        metavar="METERS", default=None,
        help="Mountain peak elevation in meters [default: 2000]. "
             "Requires --topography mountain.")
    parser.add_argument(
        "--mountain-lat-deg", dest="mountain_lat_deg", type=float,
        metavar="DEG", default=None,
        help="Mountain center latitude in degrees [-90, 90] [default: 30]. "
             "Requires --topography mountain.")
    parser.add_argument(
        "--mountain-lon-deg", dest="mountain_lon_deg", type=float,
        metavar="DEG", default=None,
        help="Mountain center longitude in degrees [default: 90]. "
             "Requires --topography mountain.")
    parser.add_argument(
        "--mountain-width-deg", dest="mountain_width_deg", type=float,
        metavar="DEG", default=None,
        help="Mountain Gaussian e-folding half-width in degrees (0, 90] "
             "[default: 20]. Requires --topography mountain.")
    plot_group = parser.add_mutually_exclusive_group()
    plot_group.add_argument(
        "--plot", dest="plots", action="append", metavar="TYPE",
        choices=list(SWE_PLOT_TYPES) + ["all"], default=None,
        help="Generate only the named image product; repeatable "
             f"({', '.join(SWE_PLOT_TYPES)}, or 'all'). Duplicates are "
             "ignored and execution order is fixed. Default: no images; "
             "draw figures later with 'tropoi plot RUN'.")
    plot_group.add_argument(
        "--no-plots", action="store_true", default=None,
        help="Generate no image files (spectral snapshots and numerical "
             "diagnostics are still written).")
    parser.add_argument(
        "--out", type=str, default=None,
        help="Base directory for run outputs [default: runs].")
    parser.add_argument(
        "--experiment", type=str, default=None,
        help="Optional grouping name; runs go to <out>/<experiment>/<run_id>/.")
    add_retention_argument(parser)
    parser.add_argument(
        "--overwrite", action="store_true", default=None,
        help="Reuse an existing run directory on a run-id collision.")


_SWE_EXPLICIT_KEYS = (
    "lmax", "grid", "resolution", "nlat", "nlon", "day_hours",
    "radius_earth_units", "duration_days", "gravity", "mean_depth_m",
    "scenario", "topography", "mountain_height_m", "mountain_lat_deg",
    "mountain_lon_deg", "mountain_width_deg", "n_snapshots", "dt_snapshots",
    "plots", "no_plots", "out", "experiment", "overwrite")


def _cmd_run_swe(args: argparse.Namespace) -> int:
    from tropoi.run.swe.config import SWERunConfig  # import-light

    if getattr(args, "initial_state", None) is not None:
        return run_initial_state_command("swe", args, args._parser)
    explicit = {k: getattr(args, k, None) for k in _SWE_EXPLICIT_KEYS}
    try:
        cfg = SWERunConfig.resolve(explicit)
    except ValueError as err:
        args._parser.error(str(err))
    print("\n".join(cfg.summary_lines()))
    # Heavy imports (CuPy, matplotlib) happen inside execute_run.
    from tropoi.run.swe import execution as swe_module
    return swe_module.execute_run(cfg, keep_intermediates=args.keep_intermediates)


# ---------------------------------------------------------------------------
# run pe: arguments and dispatch
# ---------------------------------------------------------------------------

_PE_EXAMPLES = """\
examples:
  tropoi run pe                          thermal_wave, tiny geodesic demo, fixed 300 s step
  tropoi run pe --scenario isothermal_rest    verify the exact-rest property
  tropoi run pe --backend gauss-latlon --nlat 32 --nlon 64 --l-max 15
  tropoi run pe --levels 12 --dt-seconds 200 --days 0.05 --n-snapshots 4
  tropoi run pe --sigma-interfaces 0,0.25,0.6,1.0 --temperature 250
  tropoi run pe --scenario orographic_isothermal_rest --topography mountain
  tropoi run pe --scenario orographic_thermal_wave --terrain DIR   evolving, over prepared terrain
"""


def _parse_sigma_interfaces(text: str) -> tuple[float, ...]:
    """Parse a comma-separated list of sigma interface coordinates."""
    try:
        values = tuple(float(part) for part in text.split(",") if part.strip())
    except ValueError as err:
        raise argparse.ArgumentTypeError(
            f"sigma interfaces must be comma-separated numbers, got {text!r}"
        ) from err
    if len(values) < 2:
        raise argparse.ArgumentTypeError(
            "need at least 2 sigma interfaces (1 layer)")
    return values


def add_pe_arguments(parser: argparse.ArgumentParser) -> None:
    """All `run pe` options. Every default is None (resolution applies them)."""
    from tropoi.run.pe.config import (  # import-light
        PE_PLOT_TYPES, PE_SCENARIOS, PE_TOPOGRAPHIES)

    parser.add_argument(
        "--backend", "--grid", dest="grid", choices=list(BACKEND_CHOICES),
        default=None,
        help="Numerical backend / grid family [default: latlon]. "
             "'gauss-latlon' is an alias for 'latlon'; 'geodesic' is "
             "deprecated.")
    parser.add_argument(
        "--l-max", "--lmax", dest="lmax", type=int, default=None,
        help="Maximum spherical harmonic degree [default: 10].")
    parser.add_argument(
        "--resolution", type=int, default=None,
        help="Geodesic grid subdivision level [default: 3].")
    parser.add_argument(
        "--nlat", type=int, default=None,
        help="Lat-lon backend: number of Gauss-Legendre latitudes "
             "[default: sized from --l-max by the 3/2 quadratic rule].")
    parser.add_argument(
        "--nlon", type=int, default=None,
        help="Lat-lon backend: number of uniform longitudes "
             "[default: 2 x nlat, sized from --l-max].")
    parser.add_argument(
        "--day-hours", type=float, default=None,
        help="Sidereal day length in hours; 'inf' = non-rotating [default: 24].")
    parser.add_argument(
        "--radius-earth-units", type=float, default=None,
        help="Planet radius in Earth radii [default: 1.0].")

    levels = parser.add_mutually_exclusive_group()
    levels.add_argument(
        "--levels", dest="nlev", type=int, metavar="K", default=None,
        help="Number of uniform sigma layers [default: 8]. Mutually "
             "exclusive with --sigma-interfaces.")
    levels.add_argument(
        "--sigma-interfaces", dest="sigma_interfaces",
        type=_parse_sigma_interfaces, metavar="S0,...,SK", default=None,
        help="Explicit sigma interface coordinates (comma-separated, from "
             "0.0 to 1.0). Overrides --levels.")

    parser.add_argument(
        "--r-dry", dest="r_dry", type=float, default=None,
        help="Dry-air gas constant R_d in J/kg/K [default: 287.04].")
    parser.add_argument(
        "--cp-dry", dest="cp_dry", type=float, default=None,
        help="Dry-air specific heat c_p in J/kg/K [default: 1004.64].")

    parser.add_argument(
        "--scenario", choices=sorted(PE_SCENARIOS), default=None,
        help="Initial-condition preset [default: thermal_wave].")
    parser.add_argument(
        "--temperature", type=float, default=None,
        help="Initial (resting) temperature in K [default: 260].")
    parser.add_argument(
        "--surface-pressure", dest="surface_pressure", type=float,
        default=None,
        help="Initial (uniform) surface pressure in Pa [default: 101325].")
    parser.add_argument(
        "--thermal-amplitude", dest="thermal_amplitude", type=float,
        default=None,
        help="thermal_wave / orographic_thermal_wave perturbation: the real "
             "(l, m) = (2, 2) temperature coefficient in K at every level "
             "[default: 1]; the pointwise peak is about 0.773 times it.")

    parser.add_argument(
        "--topography", choices=sorted(PE_TOPOGRAPHIES), default=None,
        help="Fixed surface topography [default: flat]. 'mountain' is one "
             "smooth Gaussian mountain, band-limited at the model "
             "truncation; the PE core consumes it as the surface "
             "geopotential Phi_s = gravity * elevation, and its resolved "
             "parameters participate in the scientific run identity.")
    parser.add_argument(
        "--mountain-height-m", dest="mountain_height_m", type=float,
        metavar="METERS", default=None,
        help="Mountain peak elevation in meters [default: 2000]. "
             "Requires --topography mountain.")
    parser.add_argument(
        "--mountain-lat-deg", dest="mountain_lat_deg", type=float,
        metavar="DEG", default=None,
        help="Mountain center latitude in degrees [-90, 90] [default: 30]. "
             "Requires --topography mountain.")
    parser.add_argument(
        "--mountain-lon-deg", dest="mountain_lon_deg", type=float,
        metavar="DEG", default=None,
        help="Mountain center longitude in degrees [default: 90]. "
             "Requires --topography mountain.")
    parser.add_argument(
        "--mountain-width-deg", dest="mountain_width_deg", type=float,
        metavar="DEG", default=None,
        help="Mountain Gaussian e-folding half-width in degrees (0, 90] "
             "[default: 20]. Requires --topography mountain.")
    parser.add_argument(
        "--gravity", type=float, default=None,
        help="Surface gravity in m/s^2 used to convert the terrain "
             "elevation into the surface geopotential Phi_s = g * h_s "
             "[default: 9.80616]. Requires --topography mountain or "
             "--terrain (the dry sigma core uses g nowhere else).")
    parser.add_argument(
        "--terrain", metavar="DIR", default=None,
        help="Run over a saved prepared terrain (PreparedPlanet.save; e.g. "
             "imported from an elevation file, src/tropoi/spatial/terrain/IMPORT.md), "
             "resolved with solver='pe'. Its coefficients are used exactly "
             "and copied into the capsule's terrain/. The run adopts the "
             "terrain's l_max and grid unless given; replaces --topography.")

    parser.add_argument(
        "--dt-seconds", dest="dt_seconds", type=float, metavar="SECONDS",
        default=None,
        help="FIXED integration timestep in seconds [default: 300]. This "
             "runner uses a user-supplied conservative fixed step, not an "
             "adaptive CFL controller.")
    parser.add_argument(
        "--days", "--duration-days", dest="duration_days", type=float,
        default=None,
        help="Simulated duration in days [default: ~0.0208 (30 minutes)].")

    snapshots = parser.add_mutually_exclusive_group()
    snapshots.add_argument(
        "--n-snapshots", type=int, metavar="N", default=None,
        help="Store N spectral states evenly spaced over the duration "
             "[default: 3]. Same semantics as run bve/swe.")
    snapshots.add_argument(
        "--snapshot-interval-seconds", "--dt-snapshots",
        dest="dt_snapshots", type=float, metavar="SECONDS", default=None,
        help="Store a state every SECONDS of simulated time instead of a count.")

    plot_group = parser.add_mutually_exclusive_group()
    plot_group.add_argument(
        "--plot", dest="plots", action="append", metavar="TYPE",
        choices=list(PE_PLOT_TYPES) + ["all"], default=None,
        help="Generate only the named image product; repeatable "
             f"({', '.join(PE_PLOT_TYPES)}, or 'all'). Default: no "
             "images; draw figures later with 'tropoi plot RUN'.")
    plot_group.add_argument(
        "--no-plots", action="store_true", default=None,
        help="Generate no image files (spectral snapshots and numerical "
             "diagnostics are still written).")
    parser.add_argument(
        "--out", type=str, default=None,
        help="Base directory for run outputs [default: runs].")
    parser.add_argument(
        "--experiment", type=str, default=None,
        help="Optional grouping name; runs go to <out>/<experiment>/<run_id>/.")
    add_retention_argument(parser)
    parser.add_argument(
        "--overwrite", action="store_true", default=None,
        help="Reuse an existing run directory on a run-id collision.")


_PE_EXPLICIT_KEYS = (
    "lmax", "grid", "resolution", "nlat", "nlon", "day_hours",
    "radius_earth_units", "nlev", "sigma_interfaces", "r_dry", "cp_dry",
    "duration_days", "dt_seconds", "scenario", "temperature",
    "surface_pressure", "thermal_amplitude", "topography",
    "mountain_height_m", "mountain_lat_deg", "mountain_lon_deg",
    "mountain_width_deg", "gravity", "terrain", "n_snapshots",
    "dt_snapshots", "plots", "no_plots", "out", "experiment", "overwrite")


def _cmd_run_pe(args: argparse.Namespace) -> int:
    from tropoi.run.pe.config import PERunConfig  # import-light

    explicit = {k: getattr(args, k, None) for k in _PE_EXPLICIT_KEYS}
    try:
        cfg = PERunConfig.resolve(explicit)
    except ValueError as err:
        args._parser.error(str(err))
    print("\n".join(cfg.summary_lines()))
    # Heavy imports (CuPy, matplotlib) happen inside execute_run.
    from tropoi.run.pe import execution as pe_module
    return pe_module.execute_run(cfg, keep_intermediates=args.keep_intermediates)


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------

def _cmd_list_experiments(args: argparse.Namespace) -> int:
    from tropoi.cli import experiment as experiment_cli
    return experiment_cli.list_experiments(args)


def _cmd_list_models(args: argparse.Namespace) -> int:
    from tropoi.cli import experiment as experiment_cli
    return experiment_cli.list_models(args)


def _cmd_list_scenarios(args: argparse.Namespace) -> int:
    from tropoi.run.swe.config import SWE_SCENARIOS  # import-light
    from tropoi.run.pe.config import PE_SCENARIOS  # import-light

    for title, catalog in (("bve", SCENARIOS), ("swe", SWE_SCENARIOS),
                           ("pe", PE_SCENARIOS)):
        print(f"{title} scenarios:")
        width = max(len(name) for name in catalog)
        for name in sorted(catalog):
            print(f"  {name:<{width}}  {catalog[name]}")
    return 0


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------

def _error(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def _resolve_inspect_target(target):
    """Resolve RUN_PATH into a concrete run directory.

    Accepts a .trop capsule (unpacked while the command runs), a run directory, a base directory with latest_run.txt, or an
    experiment directory (picks the newest run, which the timestamped
    run-id naming makes the lexically greatest).
    """
    import pathlib

    from tropoi.representation.archive.trop import SUFFIX, is_trop, unpacked

    target = pathlib.Path(target)
    if is_trop(target):
        return unpacked(target), None
    if (target / "manifest.json").exists() or (target / "config.json").exists():
        return target, None

    pointer_file = target / "latest_run.txt"
    if pointer_file.exists():
        pointer = pointer_file.read_text(encoding="utf-8").strip()
        pointed = pathlib.Path(pointer)
        run = pointed if pointed.is_absolute() else target / pointer
        return (unpacked(run) if is_trop(run) else run), None

    if target.is_dir():
        runs = sorted(
            child for child in target.iterdir()
            if child.suffix == SUFFIX and child.is_file()
            or child.is_dir() and ((child / "manifest.json").exists()
                                   or (child / "config.json").exists()))
        if runs:
            note = (f"(newest of {len(runs)} runs in {target})"
                    if len(runs) > 1 else None)
            run = runs[-1]
            return (unpacked(run) if is_trop(run) else run), note
    return None, None


def _describe_state_fields(manifest: dict, run_config: dict):
    """One-line field summary from the manifest/config schema (no arrays).

    Returns None when the solver or schema cannot be determined, so
    ordinary inspection of unknown or incomplete capsules is unaffected.
    """
    from tropoi.representation.archive.schema import (
        SchemaError, StateSchema, state_schema_for)

    try:
        block = manifest.get("state_schema")
        if block is not None:
            schema = StateSchema.from_manifest_dict(block)
            source = ""
        else:
            solver = run_config.get("solver")
            if solver is None:
                if "viscosity" in run_config:
                    solver = "bve"
                else:
                    return None
            schema = state_schema_for(solver, run_config)
            source = " (inferred: no state_schema block)"
    except (SchemaError, KeyError, TypeError, ValueError):
        return None
    parts = []
    for spec in schema.fields:
        extent = f"[{schema.nlev} levels]" if spec.levels else ""
        parts.append(f"{spec.name}{extent} ({spec.units})")
    return ", ".join(parts) + f"; l_max={schema.l_max}" + source


def _names_experiment(target: str, args) -> bool:
    """Whether TARGET is an experiment name or document rather than a run."""
    import pathlib
    path = pathlib.Path(target)
    if path.is_file():
        return path.suffix in (".toml", ".json")
    if path.exists():
        return False
    from tropoi.run.experiment.catalog import definitions
    from tropoi.run.experiment.document import DocumentError
    try:
        return target in definitions(getattr(args, "definitions", []) or [])
    except DocumentError:
        return True     # the experiment inspector reports the catalogue error


def _cmd_inspect(args: argparse.Namespace) -> int:
    import json

    if getattr(args, "viewer_manifest", False):
        from tropoi.representation.archive.viewer_manifest import viewer_manifest
        if args.snapshot is not None or args.field is not None:
            return _error("--viewer-manifest takes a capsule directory without a snapshot selection")
        try:
            print(json.dumps(viewer_manifest(args.run_path), allow_nan=False, indent=2))
        except (OSError, ValueError, KeyError, TypeError) as err:
            return _error(str(err))
        return 0
    if getattr(args, "field", None) is not None and \
            getattr(args, "snapshot", None) is None:
        return _error("--field requires --snapshot INDEX")
    from tropoi.representation.archive import external
    from tropoi.representation.archive.trop import source_of
    if external.is_external(args.run_path):
        try:
            print(external.summary(args.run_path))
        except (external.ExternalError, OSError) as err:
            return _error(str(err))
        return 0
    try:
        run_dir, note = _resolve_inspect_target(args.run_path)
    except ValueError as err:
        return _error(str(err))
    if run_dir is None:
        if _names_experiment(args.run_path, args):
            from tropoi.cli import experiment as experiment_cli
            if args.snapshot is not None:
                return _error("--snapshot and --field describe a finished run")
            return experiment_cli.inspect_experiment(args.run_path, args)
        return _error(
            f"no run found under: {args.run_path} (expected a run directory, "
            "an experiment directory, or a base directory with latest_run.txt)")

    manifest_path = run_dir / "manifest.json"
    config_path = run_dir / "config.json"
    if not manifest_path.exists() and not config_path.exists():
        return _error(f"no manifest.json or config.json found under: {run_dir}")

    try:
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                return _error(
                    f"malformed manifest.json under {run_dir}: "
                    f"expected an object, got {type(manifest).__name__}")
            raw_run_config = manifest.get("run_config")
            if raw_run_config is None:
                run_config = {}
            elif isinstance(raw_run_config, dict):
                run_config = raw_run_config
            else:
                return _error(
                    f"malformed manifest.json under {run_dir}: "
                    f"'run_config' is {type(raw_run_config).__name__}, "
                    "expected an object")
        else:
            manifest = {}
            run_config = json.loads(config_path.read_text(encoding="utf-8"))
            if not isinstance(run_config, dict):
                return _error(
                    f"malformed config.json under {run_dir}: "
                    f"expected an object, got {type(run_config).__name__}")
    except (json.JSONDecodeError, UnicodeDecodeError) as err:
        return _error(f"malformed run metadata under {run_dir}: {err}")
    except OSError as err:
        return _error(f"could not read run metadata under {run_dir}: {err}")

    print(f"Run: {source_of(run_dir)}")
    if note:
        print(f"  {note}")

    def show(label: str, value) -> None:
        if value not in (None, "", {}):
            print(f"  {label:<18}{value}")

    show("run id", manifest.get("run_id") or run_config.get("run_id"))
    show("status", manifest.get("status"))
    show("created (UTC)", manifest.get("created_utc"))
    if manifest.get("updated_utc"):
        show("updated (UTC)", manifest.get("updated_utc"))
    show("experiment", manifest.get("experiment") or run_config.get("experiment"))
    err = manifest.get("error") or {}
    if isinstance(err, dict) and err.get("type"):
        show("failure", f"{err['type']}: {err.get('message', '')}".rstrip(": "))

    git = manifest.get("git") or {}
    if git.get("commit"):
        commit = git["commit"][:8]
        if git.get("dirty"):
            commit += " (dirty)"
        if git.get("branch"):
            commit += f" on {git['branch']}"
        show("commit", commit)

    grid = run_config.get("grid")
    if grid == "latlon":
        show("grid", f"latlon {run_config.get('nlat')} x {run_config.get('nlon')}")
    elif grid:
        show("grid", f"{grid} r{run_config.get('resolution')}")
    show("l_max", run_config.get("lmax"))
    show("scenario", run_config.get("scenario"))
    if run_config.get("initial_state_digest"):
        # Runs started from a saved initial state (tropoi.run.custom).
        label = run_config.get("initial_state_label") or "(unlabelled)"
        show("initial state",
             f"{label} [{run_config['initial_state_digest']}]")
        planet = run_config.get("planet")
        if isinstance(planet, dict):
            derived = planet.get("derived") or {}
            show("planet",
                 f"{planet.get('construction')}, dynamical radius "
                 f"{derived.get('dynamical_radius_m')} m")
    if run_config.get("solver") in ("swe", "pe"):
        # Additive schema: manifests without a topography key are flat runs.
        topo_kind = run_config.get("topography", "flat")
        if "terrain_digest" in run_config:
            params = run_config.get("topography_parameters") or {}
            source = params.get("source_name")
            show("topography",
                 f"prepared terrain ({topo_kind}"
                 + (f" from {source}" if source else "")
                 + f", band-limited at l = {run_config.get('terrain_l_cut')}"
                 f", g = {run_config.get('gravity')}), resolved coefficients "
                 "in the capsule's terrain/")
        elif topo_kind == "mountain":
            show("topography",
                 f"mountain (h={run_config.get('mountain_height_m')} m at "
                 f"lat {run_config.get('mountain_lat_deg')} deg, "
                 f"lon {run_config.get('mountain_lon_deg')} deg, "
                 f"width {run_config.get('mountain_width_deg')} deg)")
        elif topo_kind == "williamson5_cone":
            canonical = run_config.get("w5_canonical")
            tag = ("canonical" if canonical
                   else "NONCANONICAL (W5-derived)" if canonical is False
                   else "")
            if "w5_cone_height_m" in run_config:
                show("topography",
                     f"Williamson-5 cone (hs0={run_config.get('w5_cone_height_m')}"
                     f" m, R0=pi/9 at lat {run_config.get('w5_cone_lat_deg')} deg,"
                     f" lon {run_config.get('w5_cone_lon_deg')} deg)")
                show("Williamson 5", tag)
            else:  # a saved initial state's resolved cone (custom run)
                params = run_config.get("topography_parameters") or {}
                show("topography",
                     f"Williamson-5 cone (hs0={params.get('height_m')} m), "
                     "resolved coefficients from the initial state")
        elif topo_kind == "imported":
            params = run_config.get("topography_parameters") or {}
            sha = str(params.get("source_sha256") or "")[:12]
            show("topography",
                 f"imported from {params.get('source_name')} (sha256 "
                 f"{sha}...), resolved coefficients from the initial state")
        else:
            show("topography", "flat")
    day_hours = run_config.get("day_hours")
    if day_hours is not None:
        show("day length", "non-rotating" if day_hours in (float("inf"), "Infinity")
             else f"{day_hours} h")
    if run_config.get("duration_days") is not None:
        show("duration", f"{run_config['duration_days']} days")

    mode = run_config.get("snapshot_mode")
    times = run_config.get("snapshot_times")
    if mode == "count":
        show("snapshots", f"count mode, N={run_config.get('n_snapshots')}")
    elif mode == "interval" or run_config.get("dt_snapshots") is not None:
        show("snapshots", f"interval mode, every {run_config.get('dt_snapshots')} s")
    if isinstance(times, list) and times:
        hours = ", ".join(f"{s/3600.0:g}" for s in times[:8])
        if len(times) > 8:
            hours += f", ... ({len(times)} total)"
        show("snapshot times", f"{hours} h")
    plots = run_config.get("plots")
    if plots is not None:
        show("plots", ", ".join(plots) if plots else "none")

    show("viscosity", run_config.get("viscosity"))
    show("state fields", _describe_state_fields(manifest, run_config))
    numerics = manifest.get("numerics") or {}
    show("backend", numerics.get("backend"))
    show("product sampling", numerics.get("product_sampling"))
    show("gpu", manifest.get("gpu"))
    versions = manifest.get("versions") or {}
    if versions:
        show("versions", ", ".join(f"{k} {v}" for k, v in versions.items() if v))

    files = sorted(p.name + ("/" if p.is_dir() else "")
                   for p in run_dir.iterdir())
    if files:
        show("output files", ", ".join(files))

    if getattr(args, "snapshot", None) is not None:
        return _inspect_snapshot(run_dir, args.snapshot,
                                 getattr(args, "field", None))
    return 0


def _inspect_snapshot(run_dir, index: int, field_name) -> int:
    """Describe one stored snapshot (and optionally one field) on the host.

    Uses the saved-run interface (import-light: NumPy memory maps, no
    CUDA, no visualization). Ordinary metadata inspection above has
    already succeeded; only this optional section needs the stored arrays.
    """
    from tropoi.representation.archive import (CapsuleError, SchemaError,
                                               open_simulation)
    from tropoi.spatial.modes import SpectralConventionError

    try:
        sim = open_simulation(run_dir)
    except (CapsuleError, SchemaError) as err:
        return _error(f"cannot open the saved run under {run_dir}: {err}")
    try:
        snapshot = sim[index]
        state = snapshot.state
    except IndexError as err:
        return _error(str(err))
    except SchemaError as err:
        return _error(f"cannot interpret the stored state: {err}")
    if field_name is not None and field_name not in state:
        return _error(
            f"unknown field {field_name!r} for solver {sim.solver!r}; "
            f"this run stores: {', '.join(state)}")

    provenance = sim.metadata["provenance"]
    time_axis = provenance["time_axis"]
    schema_prov = provenance["schema"]
    storage_kind = ("memory-mapped read-only" if provenance["memory_mapped"]
                    else "loaded read-only")
    print(f"Snapshot {snapshot.index} of {len(sim)} (solver {sim.solver}):")
    time_note = ""
    if time_axis.get("source") == "inferred":
        time_note = f"  [time axis inferred: {time_axis.get('rule')}]"
    print(f"  time              {snapshot.time:g} s "
          f"({snapshot.time / 3600.0:g} h){time_note}")
    schema_note = ""
    if schema_prov.get("reason"):
        schema_note = f" ({schema_prov['reason']})"
    print(f"  schema            {schema_prov.get('source')}{schema_note}")
    print(f"  stored array      {provenance['coefficient_file']} "
          f"{storage_kind}")
    names = [field_name] if field_name is not None else list(state)
    for name in names:
        view = state[name]
        summary = view.summary()
        try:
            view.validate()
            convention = "conventions ok"
        except SpectralConventionError as err:
            convention = f"INVALID: {err}"
        shape = "x".join(str(n) for n in view.shape)
        dims = ",".join(view.dimensions)
        levels = ""
        if view.level_values is not None:
            sigma = ", ".join(f"{v:.4g}" for v in view.level_values)
            levels = f"; {view.nlev} level(s), sigma={sigma}"
        monopoles = ", ".join(f"{v:.6g}" for v in summary["monopole_real"])
        print(f"  field {name}")
        print(f"    meaning         {view.description}")
        print(f"    units           {view.units}")
        print(f"    shape           {shape} ({dims}); l_max={view.l_max}"
              f"{levels}")
        print(f"    monopole rule   {view.spec.monopole}; Re a_00 = "
              f"{monopoles}")
        print(f"    coefficients    max|a| = {summary['max_abs']:.6g}, "
              f"nonzero = {summary['nonzero']}, {convention}")
    return 0


# ---------------------------------------------------------------------------
# gen / recompile
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------

_PLOT_EXAMPLES = """\
examples:
  tropoi plot runs                                   default overview of the latest run
  tropoi plot RUN --list-quantities                  what this run can draw (no GPU)
  tropoi plot RUN --map vorticity                    vorticity + the default wind overlay
  tropoi plot RUN --at -1 --map none                 wind overlay alone, last saved state
  tropoi plot RUN --vectors streamfunction           streamlines as evenly spaced psi contours
  tropoi plot RUN --vectors streamlines              full-wind streamlines, even if psi would do
  tropoi plot RUN --at 5d --map wind_speed --vectors arrows
  tropoi plot RUN --map free_surface_height --contours terrain:500,1000,1500
  tropoi plot RUN --map temperature_anomaly --sigma 0.75 --snapshots 0,-1
"""


def _parse_selection(text: str) -> tuple:
    items = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            items.append(int(part))
        except ValueError:
            items.append(part)
    return tuple(items)


def _parse_contours(texts) -> tuple:
    from tropoi.representation.visual.views import Contours
    contours = []
    for text in texts or ():
        name, _, levels = text.partition(":")
        if not levels:
            raise ValueError(
                f"--contours {text!r}: give explicit levels, e.g. "
                "terrain:500,1000,1500")
        contours.append(Contours(name.strip(), tuple(
            float(level) for level in levels.split(","))))
    return tuple(contours)


def _plot_view(args, storage):
    """The view the options describe (host only; evaluates nothing)."""
    from dataclasses import replace

    from tropoi.representation.visual.compose import default_view
    from tropoi.representation.visual.evaluate import RunFields
    from tropoi.representation.visual.views import (
        Arrows, AutoVectors, Map, Overview, Sigma, StreamfunctionContours,
        Streamlines)

    customised = any(value is not None for value in (
        args.map, args.contours, args.vectors, args.level, args.sigma,
        args.limits, args.cmap))
    default = default_view(RunFields(storage))
    if customised:
        base = default.map
        background = base.background if args.map is None else (
            None if args.map == "none" else args.map)
        vectors = {"auto": AutoVectors(),
                   "streamfunction": StreamfunctionContours(),
                   "streamlines": Streamlines(), "arrows": Arrows(),
                   "none": None, None: base.vectors}[args.vectors]
        level = base.level
        if args.level is not None:
            level = args.level
        elif args.sigma is not None:
            level = Sigma(args.sigma)
        contours = (base.contours if args.contours is None
                    else _parse_contours(args.contours))
        if args.map is not None and args.contours is None:
            # A different background keeps terrain outlines only.
            contours = tuple(c for c in base.contours
                             if c.quantity == "terrain")
        limits = None
        if args.limits is not None:
            low, high = (float(v) for v in args.limits.split(","))
            limits = (low, high)
        map_view = Map(background, level=level, contours=contours,
                       vectors=vectors, color_policy=args.cmap,
                       limits=limits)
    else:
        map_view = default.map
    if args.at is not None:
        return map_view, _parse_selection(args.at)[0]
    overview = Overview(map=map_view)
    if args.snapshots is not None:
        overview = replace(overview, snapshots=_parse_selection(
            args.snapshots))
    if args.max_maps is not None:
        overview = replace(overview, max_maps=args.max_maps)
    if args.no_static:
        overview = replace(overview, static=None)
    if args.no_diagnostics:
        overview = replace(overview, diagnostics=())
    return overview, None


def _print_quantities(rows) -> None:
    derived = [row for row in rows if row["kind"] != "recorded"]
    recorded = [row for row in rows if row["kind"] == "recorded"]
    print(f"  {'quantity':<26}{'units':<11}{'kind':<12}{'needs':<6}"
          f"{'levels':<8}available")
    for row in derived:
        mark = "yes" if row["available"] else f"no ({row['note']})"
        print(f"  {row['id']:<26}{row['units']:<11}{row['kind']:<12}"
              f"{row['needs']:<6}{'per σ' if row['levels'] else '':<8}{mark}")
    if recorded:
        state = ("recorded every step in diagnostics/timeseries.csv"
                 if recorded[0]["available"] else recorded[0]["note"])
        print(f"\n  per-step columns ({state}):")
        for row in recorded:
            print(f"  {row['id']:<26}{row['long_name']}")


def _asset_name(args, at) -> str:
    """Deterministic ``RUN/assets`` file name for the chosen options.

    The default overview is ``overview.png``; every option that changes
    the figure is spelled into the name, so variants never overwrite it.
    """
    import re
    parts = ["overview" if at is None else f"snapshot-{args.at}"]
    for flag, value in (("map", args.map),
                        ("contours", "+".join(args.contours or ()) or None),
                        ("vectors", args.vectors), ("level", args.level),
                        ("sigma", args.sigma), ("limits", args.limits),
                        ("cmap", args.cmap), ("snapshots", args.snapshots),
                        ("max-maps", args.max_maps)):
        if value is not None:
            parts.append(f"{flag}-{value}")
    if args.no_static:
        parts.append("no-static")
    if args.no_diagnostics:
        parts.append("no-diagnostics")
    return re.sub(r"[^A-Za-z0-9_.,+=-]", "-", "_".join(parts)) + ".png"


def _cmd_plot(args: argparse.Namespace) -> int:
    import pathlib

    if args.at is not None and args.snapshots is not None:
        return _error("--at draws one saved state; --snapshots selects the "
                      "times of an overview. Use one of them.")
    if args.level is not None and args.sigma is not None:
        return _error("use --level or --sigma, not both")
    from tropoi.representation.archive.trop import source_of
    try:
        run_dir, note = _resolve_inspect_target(args.run_path)
    except ValueError as err:
        return _error(str(err))
    if run_dir is None:
        return _error(
            f"no run found under: {args.run_path} (expected a run directory, "
            "an experiment directory, or a base directory with latest_run.txt)")
    from tropoi.representation.archive import open_simulation
    from tropoi.representation.archive.capsule import CapsuleError
    try:
        sim = open_simulation(run_dir)
    except (CapsuleError, ValueError) as err:
        return _error(f"cannot open {run_dir}: {err}")
    if note:
        print(note)
    if args.list_quantities:
        print(f"Run: {source_of(run_dir)}  ({sim.solver.upper()}, "
              f"{len(sim)} saved states)")
        _print_quantities(sim.quantities())
        return 0

    from tropoi.representation.visual.quantities import (
        QuantityUnavailableError)
    from tropoi.representation.visual.snapshot import PlotUnavailableError
    try:
        view, at = _plot_view(args, sim.storage)
        output = args.output
        if output is None:
            from tropoi.representation.visual.compose import (
                default_output_path)
            output = default_output_path(sim.storage, _asset_name(args, at))
        if at is None:
            written = sim.plot(output, view, sidecar=args.sidecar)
        else:
            index = at
            if isinstance(at, str):
                from tropoi.representation.visual.compose import (
                    resolve_snapshots)
                from tropoi.representation.visual.evaluate import RunFields
                (index,) = resolve_snapshots(RunFields(sim.storage), (at,), 1)
            written = sim[index].plot(output, view, sidecar=args.sidecar)
    except (QuantityUnavailableError, PlotUnavailableError, IndexError,
            ValueError) as err:
        return _error(str(err))
    print(f"Wrote {written}")
    if args.sidecar:
        print(f"Wrote {pathlib.Path(written).with_suffix('.json')}")
    if args.open is True or (args.open is None and _can_open_viewer()):
        _open_in_viewer(pathlib.Path(written))
    return 0


def _can_open_viewer() -> bool:
    """Whether to show the image automatically (a conservative policy).

    Only in an interactive terminal (stdout is a TTY) outside CI, and not
    over SSH. On Windows and macOS a local session always has a desktop;
    elsewhere a DISPLAY or WAYLAND_DISPLAY must be set.
    """
    import os
    import sys
    if not sys.stdout.isatty():
        return False
    env = os.environ
    if env.get("CI") or env.get("SSH_CONNECTION") or env.get("SSH_TTY"):
        return False
    if sys.platform in ("win32", "darwin"):
        return True
    return bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"))


def _open_in_viewer(path) -> None:
    """Open ``path`` with the OS default viewer; never raises."""
    import os
    import subprocess
    import sys
    try:
        if sys.platform == "win32":
            os.startfile(str(path))          # noqa: S606 - user's own file
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
    except Exception as err:  # noqa: BLE001 - viewing is best effort
        print(f"(could not open an image viewer: {err})")


def _cmd_gen(args: argparse.Namespace) -> int:
    return generate_planet.run(args)


def _cmd_view(args: argparse.Namespace) -> int:
    from tropoi.representation.visual.viewer_server import serve
    try:
        serve(args.capsules, port=args.port, open_browser=not args.no_browser, backend=args.backend)
    except (KeyError, ValueError, OSError, OverflowError) as err:
        return _error(str(err))
    return 0


def _cmd_viewer(args: argparse.Namespace) -> int:
    try:
        from tropoi.representation.visual.gpu_viewer.launch import launch
        from tropoi.representation.visual.gpu_viewer.opening import ROLES, Opening
        opening = Opening.of(args.quantity, value=args.value, window=args.window, point=args.point,
                             detrend=args.detrend, anomaly=args.anomaly, sides=args.sides, frequencies=args.frequencies,
                             **{role: getattr(args, "role_" + role) for role in ROLES})
        lines = dict(lines=True, line_of=args.lines) if args.lines else {}
        return launch(args.runs, dict(out=args.out, size=args.size, theme=args.theme, sigma_scale="log" if args.log_vertical else "linear", **lines), opening)
    except (KeyError, ValueError, OSError, RuntimeError, MemoryError) as err:
        return _error(str(err))


def _window_size(text: str) -> str:
    from tropoi.representation.visual.gpu_viewer.layout import SMALLEST
    w, _, h = text.lower().partition("x")
    if not (w.isdigit() and h.isdigit() and int(w) >= SMALLEST[0] and int(h) >= SMALLEST[1]):
        raise argparse.ArgumentTypeError("expected WIDTHxHEIGHT of at least {}x{}".format(*SMALLEST))
    return text


def _cmd_import_gcm(args: argparse.Namespace) -> int:
    from tropoi.representation.archive import external
    try:
        external.import_netcdf(args.netcdf, args.out, title=args.title, layout=args.layout, urls=args.url,
                               licence=args.licence, citation=args.citation, log=print)
        print(external.summary(args.out))
    except (external.ExternalError, OSError) as err:
        return _error(str(err))
    return 0


def _count(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("a number from 0 on")
    return value


def _cmd_compact(args: argparse.Namespace) -> int:
    import pathlib

    from tropoi.representation.archive.compact import compact, summary
    from tropoi.representation.archive.trop import SUFFIX, TropError, is_trop
    from tropoi.representation.visual.gpu_viewer.archive import describe, triangle
    from tropoi.representation.visual.gpu_viewer.fewer import weights
    from tropoi.representation.visual.gpu_viewer.periods import step
    source = pathlib.Path(args.run)
    try:
        if not is_trop(source):
            return _error(f"{source} is not a .trop capsule: 'tropoi finalize' makes one of the directory of a completed run")
        info = describe(source)
        if info.basis is not None:
            return _error(f"{source} is already a compact file")
        out = pathlib.Path(args.out) if args.out else source.with_name(f"{source.stem}-compact{SUFFIX}")
        if out.suffix != SUFFIX:
            return _error(f"--out {out}: a compact file is named *{SUFFIX}")
        clocks = info.sky.clocks(info.times, step(info.times), {"solar day": args.day_harmonics, "orbit": args.orbit_harmonics})
        _, degree, order = triangle(info.l_max)
        meta = compact(source, out, clocks=clocks, variance=weights(info, degree, order), modes=args.modes,
                       invocation=["tropoi", "compact", str(args.run), "--out", str(out), "--modes", str(args.modes),
                                   "--day-harmonics", str(args.day_harmonics), "--orbit-harmonics", str(args.orbit_harmonics)])
    except (TropError, OSError, ValueError) as err:
        return _error(str(err))
    print(summary(meta, out.stat().st_size, source))
    return 0


def _cmd_finalize(args: argparse.Namespace) -> int:
    from tropoi.representation.archive.writer import retarget_latest_pointers
    from tropoi.run.finalize import FinalizeError, finalize_run
    try:
        if args.continued_by or args.out:
            if not (args.continued_by and args.out):
                return _error("a run and its continuations need both the FORK_DIRs and --out")
            from tropoi.run.consolidate import consolidate_runs
            consolidate_runs([args.run_dir, *args.continued_by], args.out)
            return 0
        finalize_run(args.run_dir, keep_intermediates=args.keep_intermediates,
                     published=lambda capsule: retarget_latest_pointers(args.run_dir, capsule))
    except (FinalizeError, OSError) as err:
        return _error(str(err))
    return 0


def _cmd_recompile(args: argparse.Namespace) -> int:
    return clear_cache.run(args)


# ---------------------------------------------------------------------------
# Parser tree and entry point
# ---------------------------------------------------------------------------

_VIEWER_EXAMPLES = """\
examples:
  tropoi viewer RUN --quantity geopotential --slice time=5T_sid
  tropoi viewer RUN --quantity u --x latitude --y vertical --mean longitude
  tropoi viewer RUN --quantity eddy_heat_flux --x latitude --y vertical --mean longitude --mean time=21:120
  tropoi viewer RUN --quantity mass_streamfunction --mean time
  tropoi viewer RUN --quantity u --x latitude --y vertical --mean longitude --mean time --lines overturning
  tropoi viewer RUN --quantity vertical_velocity --x longitude=-180:-90 --y height --slice latitude=18.65 --lines flow
  tropoi viewer RUN --quantity temperature --anomaly --slice vertical=0.85
  tropoi viewer RUN --quantity temperature --x time --y vertical --slice latitude=30 --slice longitude=-90
  tropoi viewer RUN --quantity kinetic_energy --x degree --sum order
  tropoi viewer RUN --quantity zeta --slice frequency=2.4T_sid --mean time=400:600
  tropoi viewer RUN --quantity zeta --x time --y frequency --window 10T_sid --slice latitude=60
  tropoi viewer RUN --quantity zeta --value signal --sum frequency=1.6T_sid:3.3T_sid
"""

_TOP_EXAMPLES = """\
examples:
  tropoi list experiments
  tropoi inspect held-suarez-smoke
  tropoi run rh4
  tropoi run rh4 --set planet.rotation_period="12 h" --duration "2 d"
  tropoi run bve --backend gauss-latlon --scenario two_vortices --days 10
  tropoi inspect runs
  tropoi terrain prepare --expression "1000*cos(radians(lat))**2" --solver pe --out terrain/hills
"""


def _cmd_run_airless(args) -> int:
    from tropoi.run.airless.__main__ import execute
    args.command = "show-config" if args.show_config else "run"
    return execute(args, args._parser)


#: The flag-configured solver subcommands of ``tropoi run``; any other first
#: word names an experiment.
_SOLVERS = ("bve", "swe", "pe", "airless")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tropoi",
        description="Palintropos - a planetary physics laboratory: run, inspect and "
                    "compose experiments ('tropoi list experiments').",
        epilog=_TOP_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    capsule_parser = commands.add_parser("capsule", help="Fetch and verify published evidence capsules")
    capsule_cli.add_arguments(capsule_parser)

    # tropoi run <solver>
    run_parser = commands.add_parser(
        "run", help="Run an experiment (or a solver configured by flags).",
        usage="tropoi run EXPERIMENT [--set SECTION.KEY=VALUE ...] [options]\n"
              "       tropoi run {bve,swe,pe,airless} [flags]",
        description="Run an experiment: 'tropoi run EXPERIMENT' with a name from "
                    "'tropoi list experiments' or a document path "
                    "('tropoi run EXPERIMENT --help'). The solver subcommands below "
                    "configure the barotropic vorticity equation (bve), the rotating "
                    "shallow-water equations (swe), the dry primitive equations (pe) "
                    "or airless conductive columns (airless) by flags.")
    solvers = run_parser.add_subparsers(dest="solver", metavar="SOLVER",
                                        required=True)
    bve_parser = solvers.add_parser(
        "bve", help="Barotropic vorticity equation.",
        description="Run the barotropic vorticity equation on a planet.",
        epilog=_BVE_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    add_bve_arguments(bve_parser)
    bve_parser.set_defaults(_handler=_cmd_run_bve, _parser=bve_parser)

    swe_parser = solvers.add_parser(
        "swe", help="Rotating shallow-water equations.",
        description="Run the rotating shallow-water equations on a planet "
                    "(inviscid, with optional fixed bottom topography; "
                    "prognostics: vorticity, divergence, perturbation "
                    "thickness geopotential).",
        epilog=_SWE_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    add_swe_arguments(swe_parser)
    swe_parser.set_defaults(_handler=_cmd_run_swe, _parser=swe_parser)

    pe_parser = solvers.add_parser(
        "pe", help="Dry primitive equations (hydrostatic, sigma coordinate).",
        description="Run the dry hydrostatic primitive equations on a planet "
                    "(vorticity/divergence/temperature/ln p_s prognostics, "
                    "fixed-step RK4; no forcing, diffusion, or semi-implicit "
                    "terms).",
        epilog=_PE_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    add_pe_arguments(pe_parser)
    pe_parser.set_defaults(_handler=_cmd_run_pe, _parser=pe_parser)

    airless_parser = solvers.add_parser(
        "airless", help="Airless body: independent conductive substrate columns.",
        description="Run an airless-body thermal experiment: independent conductive "
                    "columns under orbital illumination, until periodic or for a finite "
                    "transient (--steps or --duration). The same as "
                    "`python -m tropoi.run.airless run`.")
    from tropoi.run.airless.__main__ import add_arguments as add_airless_arguments
    add_airless_arguments(airless_parser)
    airless_parser.add_argument("--show-config", action="store_true",
                                help="print the configuration and run plan, and run nothing")
    airless_parser.set_defaults(_handler=_cmd_run_airless, _parser=airless_parser)

    # tropoi list <topic>
    list_parser = commands.add_parser(
        "list", help="List experiments, models or scenarios.",
        description="List what 'tropoi run' can resolve.")
    topics = list_parser.add_subparsers(dest="topic", metavar="TOPIC",
                                        required=True)
    experiments_parser = topics.add_parser(
        "experiments", help="Experiments for 'tropoi run EXPERIMENT', built-in and user.")
    experiments_parser.add_argument("--model", default=None,
                                    help="Only experiments of this model.")
    experiments_parser.add_argument("--long", action="store_true",
                                    help="Full descriptions.")
    experiments_parser.add_argument(
        "--definitions", action="append", default=[], metavar="DIR",
        help="Also list the documents in DIR (as 'tropoi run --definitions').")
    experiments_parser.set_defaults(_handler=_cmd_list_experiments)
    models_parser = topics.add_parser(
        "models", help="The equations an experiment document can name.")
    models_parser.set_defaults(_handler=_cmd_list_models)
    scenarios_parser = topics.add_parser(
        "scenarios", help="Initial-condition scenarios for 'tropoi run bve --scenario'.")
    scenarios_parser.set_defaults(_handler=_cmd_list_scenarios)

    view_parser = commands.add_parser("view", help="Explore local simulation capsules in a browser.")
    view_parser.add_argument("capsules", nargs="+", metavar="CAPSULE", help="Allowed capsule directories")
    view_parser.add_argument("--port", type=int, default=0, help="Loopback port (default: automatically assigned)")
    view_parser.add_argument("--no-browser", action="store_true", help="Print the private URL without opening a tab")
    view_parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu",
                             help="Spectral evaluation backend (default: CPU)")
    view_parser.set_defaults(_handler=_cmd_view)

    viewer_parser = commands.add_parser(
        "viewer", help="Explore saved runs on the GPU, in a desktop window.",
        description="Open the GPU viewer on BVE, SWE or PE runs with saved spectral states.\n"
                    "Given runs, it opens the first and A steps through the others. Given a\n"
                    "directory of runs, or nothing (runs/ and docs/runs/ here), it lists\n"
                    "what it finds in a window to choose from. Needs a CUDA GPU and pyglet\n"
                    "(the 'viewer' extra); 'tropoi view' needs neither and has quantities\n"
                    "this viewer does not.",
        epilog=_VIEWER_EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    viewer_parser.add_argument("runs", nargs="*", metavar="RUN",
                               help=".trop capsules, .gcm files, run directories, or directories holding them")
    viewer_parser.add_argument("--out", default=".", metavar="DIR",
                               help="Where the S key saves the plot as a PNG [default: the current directory]")
    viewer_parser.add_argument("--size", type=_window_size, default="1360x760", metavar="WxH",
                               help="Window size [default: 1360x760]")
    viewer_parser.add_argument("--theme", choices=("night", "instrument"), default="night",
                               help="Colours of the window: on a dark page where strong values glow, or\n"
                                    "the greys with pale zeros it had before; saved images are on white\n"
                                    "paper in either [default: night]")
    opening = viewer_parser.add_argument_group(
        "opening selection", "What the window shows first: the roles of its coordinate buttons. C is\n"
                             "time, vertical, latitude or longitude, degree or order for a spectrum, order\n"
                             "with latitude for the waves round each parallel, or\n"
                             "frequency for oscillations in time, written as a period (2.4T_sid, 6h).\n"
                             "Times are in sidereal days of the planet (T_sid), its solar days\n"
                             "(T_sol), orbits (T_orb), days of 86 400 s (earthd), hours (h) or\n"
                             "seconds (s); a bare d is refused.\n"
                             "With --x or --y, every coordinate not named is a slice; with frequency,\n"
                             "time not named is the whole range.")
    opening.add_argument("--quantity", default=None, metavar="Q",
                         help="e.g. temperature, zeta, wind_speed (an unknown name lists the run's)")
    opening.add_argument("--anomaly", action="store_true",
                         help="Show the quantity less its mean round each parallel at the same time and level")
    for role, value, text in (
            ("x", "C[=FIRST:LAST]", "Horizontal axis, or part of it; a longitude range runs eastward"),
            ("y", "C[=FIRST:LAST]", "Vertical axis, or part of it"),
            ("slice", "C[=VALUE]", "Hold C at a value: a saved state (24, -1) or its time (2.5T_sid, 12h); sigma, or metres "
                                   "for the ground; degrees; a wavenumber (repeatable)"),
            ("mean", "C[=FIRST:LAST]", "Average over C, or over part of it; a longitude range runs eastward "
                                       "(repeatable)"),
            ("min", "C[=FIRST:LAST]", "Minimum over C (repeatable)"),
            ("max", "C[=FIRST:LAST]", "Maximum over C (repeatable)"),
            ("sum", "C[=FIRST:LAST]", "Sum the power, or the signal, over degree, order or frequency; the last takes a "
                                      "range of periods (repeatable)")):
        opening.add_argument("--" + role, dest="role_" + role, metavar=value, help=text,
                             action="append", default=None)
    opening.add_argument("--value", choices=("power", "magnitude", "coherence", "signal"), default=None,
                         help="What a spectrum or an oscillation shows; coherence is with a point, over the windows "
                              "of a range of time; signal is the quantity itself with only the periods of --sum frequency in it")
    opening.add_argument("--window", default=None, metavar="T",
                         help="Length of the window frequencies are found in: 10T_sid, 12h or a number of saved states")
    opening.add_argument("--detrend", action="store_true",
                         help="Remove the mean and the straight-line trend of each window before frequencies are found")
    opening.add_argument("--frequencies", default=None, metavar="N|P%",
                         help="Rebuild the whole run from its N strongest frequencies in time, or P per cent of them, and its mean")
    opening.add_argument("--point", default=None, metavar="LAT,LON", help="The point coherence is with")
    opening.add_argument("--lines", nargs="?", const="own", default=None, choices=("own", "flow", "mass", "wind", "overturning"),
                         help="Draw lines over the plot: the quantity's own (alone), streamlines of the wind in its plane (flow), contours of "
                              "the streamfunction of the solenoidal mass flux (mass) or wind (wind) in it, or of the meridional "
                              "mass streamfunction (overturning)")
    opening.add_argument("--sides", action="append", default=None, metavar="C=FIRST,LAST",
                         help="How the solenoidal flow in a plane meets the sides of C, each open or closed, e.g. latitude=closed,open "
                              "[default: closed at the ends of the column, open where a range cuts] (repeatable)")
    opening.add_argument("--log-vertical", action="store_true", help="A logarithmic axis of sigma or pressure")
    viewer_parser.set_defaults(_handler=_cmd_viewer)

    # tropoi import-gcm FILE... --out NAME.gcm
    import_parser = commands.add_parser(
        "import-gcm", help="Import another climate model's NetCDF output, to view and compare.",
        description="Copy the published output of another climate model, every variable and\n"
                    "attribute as it is, into one .gcm file that 'tropoi viewer' opens beside\n"
                    "runs. It is not a run: nothing can be continued, forked or finalized from\n"
                    "it. The files of ExoCAM, LMD-G, ROCKE-3D and the UM as published by the\n"
                    "THAI project are understood. Needs the netCDF4 package.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    import_parser.add_argument("netcdf", nargs="+", metavar="FILE",
                               help="All NetCDF files of one simulation (ROCKE-3D: aij, rij and aijl at least)")
    import_parser.add_argument("--out", required=True, metavar="NAME.gcm", help="The file to write; never replaced")
    import_parser.add_argument("--title", default=None, help="Its name in the viewer [default: the file's]")
    import_parser.add_argument("--layout", default=None, metavar="MODEL",
                               help="exocam, lmdg, rocke3d or um [default: recognized by the variables]")
    import_parser.add_argument("--url", action="append", default=[], help="Where each file came from, in order (repeatable)")
    import_parser.add_argument("--licence", default=None, help="The licence of the data")
    import_parser.add_argument("--citation", default=None, help="What to cite")
    import_parser.set_defaults(_handler=_cmd_import_gcm)

    # tropoi compact RUN.trop
    compact_parser = commands.add_parser(
        "compact", help="Write a run as a few functions of time, to explore it without its stack of states.",
        description="Write beside a .trop capsule a much smaller file that 'tropoi viewer' opens\n"
                    "like the run: its solar day and its orbit as clocks, its trend, its strongest\n"
                    "patterns of weather and their series, and its first and last state exactly.\n"
                    "What this leaves out of the run is measured, printed and recorded in the\n"
                    "file. The capsule itself is only read: it stays the record of the run, and\n"
                    "nothing can be continued, forked or plotted from the compact file.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    compact_parser.add_argument("run", metavar="RUN.trop", help="The capsule to read")
    compact_parser.add_argument("--out", default=None, metavar="FILE.trop", help="The file to write; never replaced [default: RUN-compact.trop beside it]")
    compact_parser.add_argument("--modes", type=_count, default=200, metavar="N",
                                help="Patterns of weather to keep, the strongest first; 0 keeps the clocks and the trend alone [default: 200]")
    compact_parser.add_argument("--day-harmonics", type=_count, default=3, metavar="N",
                                help="Harmonics of the solar day, at most: as many as the saved states resolve; 0 for no such clock [default: 3]")
    compact_parser.add_argument("--orbit-harmonics", type=_count, default=3, metavar="N",
                                help="Harmonics of the orbit, at most; 0 for no such clock [default: 3]")
    compact_parser.set_defaults(_handler=_cmd_compact)

    # tropoi finalize RUN_DIR
    finalize_parser = commands.add_parser(
        "finalize", help="Turn the directory of a completed run into its .trop capsule.",
        description="What 'tropoi run' does by itself when a run completes, for a "
                    "completed run whose capsule could not be written then (a full disk, "
                    "for example) or whose directory was kept. The directory is deleted "
                    "once the capsule has been verified against it. With FORK_DIRs, the "
                    "completed forks that carried the run on, in order, and --out: one capsule "
                    "of the whole trajectory; no directory is deleted then.")
    finalize_parser.add_argument("run_dir", metavar="RUN_DIR")
    finalize_parser.add_argument("continued_by", metavar="FORK_DIR", nargs="*",
                                 help="Completed forks of RUN_DIR's last checkpoint, in order")
    finalize_parser.add_argument("--out", metavar="FILE.trop",
                                 help="The capsule of RUN_DIR and its FORK_DIRs")
    add_retention_argument(finalize_parser)
    finalize_parser.set_defaults(_handler=_cmd_finalize)

    # tropoi inspect RUN_PATH
    inspect_parser = commands.add_parser(
        "inspect", help="Summarize an experiment before it runs, or a finished run.",
        description="Print the resolved configuration of an experiment (a name from "
                    "'tropoi list experiments' or a document path, with any --set "
                    "overrides), or a summary of a finished run from its "
                    "manifest.json / config.json. Never initializes CUDA.")
    inspect_parser.add_argument(
        "run_path", metavar="TARGET",
        help="An experiment name or document; or a run directory, an experiment "
             "output directory, or a base directory containing latest_run.txt "
             "(e.g. 'runs').")
    from tropoi.cli.experiment import add_source_arguments
    add_source_arguments(inspect_parser)
    inspect_parser.add_argument("--json", action="store_true",
                                help="Experiments: the resolved document and "
                                     "configuration as JSON.")
    inspect_parser.add_argument(
        "--snapshot", type=int, default=None, metavar="INDEX",
        help="Also describe one stored snapshot by saved output index "
             "(negative indices count from the end): its time and the "
             "stored fields' interpretation, shapes, and coefficient "
             "summaries. Read from the saved arrays on the host; never "
             "initializes CUDA.")
    inspect_parser.add_argument(
        "--field", default=None, metavar="NAME",
        help="With --snapshot: restrict the snapshot description to one "
             "stored field (e.g. zeta, delta, phi, temperature, ln_ps). "
             "The field must belong to the run's solver.")
    inspect_parser.add_argument("--viewer-manifest", action="store_true",
                                help="Print Viewer 2 capability manifest JSON for this directory.")
    inspect_parser.set_defaults(_handler=_cmd_inspect)

    # tropoi plot RUN_PATH
    plot_parser = commands.add_parser(
        "plot", help="Draw a saved run: maps, overlays and diagnostics.",
        description="Draw a saved run into RUN/assets/ without touching its "
                    "primary files. Without map "
                    "options this is the solver's default overview: one map "
                    "at up to four saved times with shared scales, static "
                    "terrain when present, and conservation and "
                    "spectral-complexity panels. Maps need CUDA (the run's "
                    "model is rebuilt once); --list-quantities does not.",
        epilog=_PLOT_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    plot_parser.add_argument(
        "run_path",
        help="A run directory, an experiment directory, or a base directory "
             "containing latest_run.txt (e.g. 'runs').")
    plot_parser.add_argument(
        "-o", "--output", default=None, metavar="PATH",
        help="Image to write (PNG) [default: RUN/assets/overview.png, or a "
             "name spelling out the chosen options]. Inside the run only "
             "assets/ is ever written; it is derived output, not run "
             "evidence.")
    plot_parser.add_argument(
        "--list-quantities", action="store_true",
        help="List what this run can draw (meaning, units, cadence, whether "
             "CUDA is needed) and exit. Never initializes CUDA.")
    plot_parser.add_argument(
        "--map", default=None, metavar="QUANTITY",
        help="Filled quantity of every map, or 'none' for vectors alone "
             "(e.g. vorticity, free_surface_perturbation, temperature_anomaly).")
    plot_parser.add_argument(
        "--contours", action="append", default=None, metavar="Q:LEVELS",
        help="Contour lines at explicit levels, e.g. terrain:500,1000,1500 "
             "(repeatable).")
    plot_parser.add_argument(
        "--vectors", choices=("auto", "streamfunction", "streamlines",
                              "arrows", "none"), default=None,
        help="Wind overlay [default: streamfunction for BVE, auto for SWE "
             "and PE]. 'streamfunction': contours of psi at one fixed step, "
             "the exact streamlines of non-divergent flow, spaced inversely "
             "to speed (in SWE and PE the rotational wind only). "
             "'streamlines': lines integrated through the full wind from "
             "fixed seeds, width by speed. 'auto': streamfunction when the "
             "divergent wind holds at most 1%% of the kinetic energy in "
             "every map shown, else streamlines; the key and the sidecar "
             "record the choice. All are instantaneous, not particle "
             "trajectories.")
    level = plot_parser.add_mutually_exclusive_group()
    level.add_argument(
        "--level", type=int, default=None, metavar="K",
        help="PE full level, 0-based from the top.")
    level.add_argument(
        "--sigma", type=float, default=None, metavar="S",
        help="PE: the full level with sigma nearest S (sigma = p/p_s; not "
             "pressure or height).")
    plot_parser.add_argument(
        "--limits", default=None, metavar="LOW,HIGH",
        help="Fixed colour range for the filled quantity.")
    plot_parser.add_argument(
        "--cmap", default=None, metavar="NAME",
        help="Matplotlib colour map (optionally NAME:LOW:HIGH to use part "
             "of it).")
    when = plot_parser.add_mutually_exclusive_group()
    when.add_argument(
        "--snapshots", default=None, metavar="LIST",
        help="Overview times: saved indices or exact saved times, e.g. "
             "0,-1 or 0d,5d,10d. Runs are never interpolated in time.")
    when.add_argument(
        "--at", default=None, metavar="SNAPSHOT",
        help="Draw one map at this saved index or exact time (e.g. -1, 5d).")
    plot_parser.add_argument(
        "--max-maps", type=int, default=None, metavar="N",
        help="Overview: at most N maps spread evenly in time [default: 4].")
    plot_parser.add_argument(
        "--no-static", action="store_true",
        help="Overview: omit the static terrain map.")
    plot_parser.add_argument(
        "--no-diagnostics", action="store_true",
        help="Overview: omit the conservation and complexity panels.")
    plot_parser.add_argument(
        "--sidecar", action="store_true",
        help="Also write every number the figure shows to <output>.json.")
    viewer = plot_parser.add_mutually_exclusive_group()
    viewer.add_argument(
        "--open", dest="open", action="store_const", const=True,
        default=None,
        help="Open the image in the default viewer even where it would not "
             "be opened automatically.")
    viewer.add_argument(
        "--no-open", dest="open", action="store_const", const=False,
        help="Do not open the image. By default it opens in an interactive "
             "local desktop session, never under CI or SSH or without a "
             "display; a viewer failure never fails the command.")
    plot_parser.set_defaults(_handler=_cmd_plot)

    # tropoi terrain prepare
    terrain_parser = commands.add_parser(
        "terrain", help="Prepare terrain from an expression or a Python "
                        "height function.",
        description="Terrain preparation. 'tropoi terrain prepare --help' "
                    "lists the options.")
    terrain_cli.add_arguments(terrain_parser)

    # tropoi gen
    gen_parser = commands.add_parser(
        "gen", help="Generate a demo planet and save a summary plot.",
        description="Generate a demo planet and save a summary plot.")
    generate_planet.add_arguments(gen_parser)
    gen_parser.set_defaults(_handler=_cmd_gen)

    # tropoi recompile
    recompile_parser = commands.add_parser(
        "recompile",
        help="Clear the CuPy kernel cache and verify kernel compilation.",
        description="Clear CuPy's kernel cache and verify that the "
                    "spherical-harmonics kernel recompiles.")
    clear_cache.add_arguments(recompile_parser)
    recompile_parser.set_defaults(_handler=_cmd_recompile)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    # Python shows DeprecationWarning only from __main__, which would hide
    # the deprecated geodesic grid and dense evaluator from exactly the
    # people running them. "default" prints each distinct one once.
    import warnings
    warnings.simplefilter("default", DeprecationWarning)
    argv = list(sys.argv[1:] if argv is None else argv)
    from tropoi.run.invocation import command_line
    with command_line(["tropoi", *argv]):
        return _dispatch(argv)


def _dispatch(argv: list) -> int:
    if len(argv) >= 2 and argv[0] == "run" and argv[1] not in _SOLVERS \
            and not argv[1].startswith("-"):
        from tropoi.cli import experiment as experiment_cli
        return experiment_cli.run_command(argv[1:])
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "_handler", None)
    if handler is None:
        parser.print_help()
        return 0
    return int(handler(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
