"""Resolved shallow-water (swe) run configuration.

Deliberately minimal: gravity, planetary radius, rotation rate, mean fluid
depth, spectral resolution, duration, the snapshot schedule, and fixed
analytic bottom topography (flat by default, or one Gaussian mountain). No
presets, no forcing, no expression-based initial conditions, no terrain
files. Import-light (stdlib only) so ``--help`` and validation never touch
CuPy.

Snapshot semantics are shared with the BVE (count mode canonical, interval
mode supported); the schedule machinery lives in ``temporal.integration``.

Topography config schema (additive)
-----------------------------------
``to_run_config_dict()`` emits the topography keys (``topography`` plus the
four ``mountain_*`` parameters) ONLY when the resolved topography is not
``flat``. A flat-bottom run therefore produces exactly the historical
config dict — and thus exactly the historical scientific hash and run id —
while any non-flat terrain participates fully in the scientific identity.
Old manifests without a ``topography`` key are unambiguously flat.

The other optional inputs follow the same rule: ``planet``,
``initial_parameters``, ``axis_angle_deg``, ``wind``, ``forcing``,
``hyperdiffusion_m4_s`` and ``cfl_number`` appear only when they are used.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Optional

from tropoi.temporal.integration import (CFL_NUMBER, SECONDS_PER_DAY, _require_finite_nonneg, _require_finite_number,
                      _require_finite_positive, count_snapshot_times,
                      interval_snapshot_times, require_both_ends)
from tropoi.run.bve.config import (GRID_TYPES, MIN_NLAT, MIN_NLON,
                          scientific_config_subset)
from tropoi.spatial.truncation import (  # noqa: F401  (re-exports)
    SWE_SCENARIO_SUPPORT, _min_lmax_retaining, gauss_grid_for_truncation,
    product_truncation_cut, require_scenario_support)
# The Williamson (1992) case-5 constants are the benchmark's prescribed
# world; they live (verbatim, stdlib-only) in tropoi.spatial.williamson5.
from tropoi.spatial.williamson5 import (  # noqa: F401  (re-exports)
    W5_C, W5_CONE_HEIGHT_M, W5_CONE_LAT_DEG, W5_CONE_LON_DEG,
    W5_CONE_MEAN_HEIGHT_M, W5_CONE_RADIUS_RAD, W5_DAY_HOURS, W5_GRAVITY,
    W5_H0_M, W5_MEAN_DEPTH_M, W5_OMEGA, W5_PROJECTION_POLICY, W5_RADIUS_M,
    W5_TOPOGRAPHY, W5_U0_MS, _w5_cone_mean_height_m)

#: Image products in deterministic execution order.  The summary requires at
#: least one persisted state; diagnostics remain available for N=0 runs.
SWE_PLOT_TYPES = ("diagnostics", "snapshots", "summary")
_SWE_PLOTS_REQUIRING_SNAPSHOTS = ("snapshots", "summary")
#: Products rendered when no plot option is given: none. A run writes its
#: evidence (config, manifest, states, times, numerical diagnostics); every
#: image product is postprocessing, rendered only on request (``--plot
#: diagnostics|snapshots|summary|all``) or later from the saved run with
#: ``tropoi plot`` / ``Simulation.plot``.
SWE_DEFAULT_PLOTS: tuple[str, ...] = ()

#: Default sidereal day (hours): 2*pi / 7.292e-5 s^-1, i.e. Earth's rotation
#: rate. Unlike the BVE (whose historical default is non-rotating), the
#: shallow-water core defaults to a rotating planet.
DEFAULT_DAY_HOURS = 23.9345

#: Default mean fluid depth (m); a typical barotropic test-suite depth.
#: The canonical Williamson-2 configuration (g*h0 = 2.94e4 m^2/s^2) is
#: obtained by passing the mean depth explicitly (see tests/test_williamson2).
DEFAULT_MEAN_DEPTH_M = 3000.0

#: Standard gravity of the Williamson et al. (1992) suite (m/s^2).
DEFAULT_GRAVITY = 9.80616

DEFAULT_N_SNAPSHOTS = 5

#: Available initial-condition scenarios (must match run/swe/
#: initial_conditions.SWE_INITIAL_CONDITIONS; kept as a plain mapping here
#: because that module imports CuPy at import time).
SWE_SCENARIOS = {
    "rest": "Resting atmosphere: zero velocity, constant free surface "
            "(exact lake-at-rest over topography; all tendencies zero).",
    "gravity_wave": "Small-amplitude Y_4^2 free-surface perturbation "
                    "(linear gravity-wave test).",
    "williamson2": "Williamson et al. (1992) case 2: steady nonlinear "
                   "zonal geostrophic flow (over a mountain: a smooth "
                   "mountain-flow experiment, not steady).",
    "williamson5": "Williamson et al. (1992) case 5: zonal flow (u0=20 m/s) "
                   "impinging on the canonical isolated conical mountain "
                   "(hs0=2000 m, R0=pi/9 at 30N,-90E). Resolves the "
                   "canonical planet/fluid constants automatically; "
                   "explicit overrides are honored but labeled "
                   "noncanonical.",
}



#: Scenarios whose flow is a parameterized analytic family
#: (tropoi.spatial.williamson_flows, which holds each one's parameters).
SWE_FLOW_SCENARIOS = {
    "cosine_bell": "Cosine bell carried by solid-body rotation (Williamson "
                   "case 1 with --wind prescribed).",
    "solid_body": "Zonal flow in nonlinear geostrophic balance about an axis "
                  "of any tilt (Williamson case 2).",
    "compact_jet": "Balanced zonal jet confined to a latitude band "
                   "(Williamson case 3).",
    "translating_low": "Low carried along a mid-latitude jet (Williamson "
                       "case 4 with --forcing translating_low).",
    "rossby_haurwitz": "Rossby-Haurwitz wave with a balanced height "
                       "(Williamson case 6).",
}
SWE_SCENARIOS.update(SWE_FLOW_SCENARIOS)

#: Whether the wind evolves, or keeps its initial value and only carries the
#: thickness (tropoi.temporal.tendencies.shallow_water.WINDS).
SWE_WINDS = ("evolving", "prescribed")
#: Explicit functions of time added to the equations.
SWE_FORCINGS = ("none", "translating_low")

#: Available bottom-topography presets (must match
#: spatial/terrain/topography.TOPOGRAPHY_PRESETS; duplicated here because that
#: module imports CuPy at import time).
SWE_TOPOGRAPHIES = {
    "flat": "Flat bottom (canonical default; identical to the historical "
            "flat-bottom solver).",
    "mountain": "One smooth isolated Gaussian mountain, band-limited at "
                "the model truncation.",
    "cone": "One cone with a sharp summit and base, at the full model "
            "truncation: Williamson case 5's mountain, with any height, "
            "place and radius (--mountain-width-deg).",
}
_MOUNTAINS = ("mountain", "cone")

#: Default Gaussian-mountain parameters, applied when --topography mountain
#: is selected and a parameter is not given explicitly.
DEFAULT_MOUNTAIN_HEIGHT_M = 2000.0
DEFAULT_MOUNTAIN_LAT_DEG = 30.0
DEFAULT_MOUNTAIN_LON_DEG = 90.0
DEFAULT_MOUNTAIN_WIDTH_DEG = 20.0

#: Physical sanity cap shared with spatial/terrain/topography.py. This module stays
#: import-light so CLI validation and --help never import CuPy; keep the plain
#: numeric constant synchronized with spatial.terrain.topography.MAX_MOUNTAIN_HEIGHT_M.
MAX_MOUNTAIN_HEIGHT_M = 1.0e5

_MOUNTAIN_PARAM_FIELDS = ("mountain_height_m", "mountain_lat_deg",
                          "mountain_lon_deg", "mountain_width_deg")

_MAX_T_END_SECONDS = 1e12

#: ``nlat``/``nlon`` are ``None`` = "size from ``lmax``" via
#: :func:`~tropoi.spatial.truncation.gauss_grid_for_truncation`; a value
#: from the user or a preset overrides it.
SWE_BASE_DEFAULTS: dict = {
    "lmax": 21,
    "grid": "latlon",
    "resolution": 4,
    "nlat": None,
    "nlon": None,
    "day_hours": DEFAULT_DAY_HOURS,
    "radius_earth_units": 1.0,
    "duration_days": 1.0,
    "gravity": DEFAULT_GRAVITY,
    "mean_depth_m": DEFAULT_MEAN_DEPTH_M,
    "scenario": "williamson2",
    "topography": "flat",
    "mountain_height_m": None,
    "mountain_lat_deg": None,
    "mountain_lon_deg": None,
    "mountain_width_deg": None,
    "radius_m": None,
    "axis_angle_deg": 0.0,
    "initial_parameters": None,
    "wind": "evolving",
    "forcing": "none",
    "hyperdiffusion_m4_s": 0.0,
    "cfl_number": CFL_NUMBER,
    "out": "runs",
    "experiment": None,
    "overwrite": False,
}


def flow_sphere(settings: Mapping):
    """The :class:`~tropoi.spatial.williamson_flows.Sphere` of resolved settings,
    with the radius and rotation the model itself will use."""
    from tropoi.spatial.specification import PlanetSpec
    from tropoi.spatial.williamson_flows import Sphere

    if settings.get("planet") is not None:
        spec = PlanetSpec.from_dict(settings["planet"])
    elif settings.get("radius_m") is not None:
        spec = PlanetSpec.ideal_sphere(settings["radius_m"], settings["day_hours"] * 3600.0)
    else:
        spec = PlanetSpec.earth_like(settings["day_hours"], settings["radius_earth_units"])
    return Sphere(spec.dynamical_radius_m, spec.angular_velocity_rad_s,
                  float(settings["gravity"]),
                  math.radians(settings.get("axis_angle_deg", 0.0)))


@dataclass(frozen=True)
class SWERunConfig:
    """Fully resolved configuration for one shallow-water run."""

    lmax: int = 21
    grid: str = "latlon"
    resolution: int = 4
    nlat: Optional[int] = None
    nlon: Optional[int] = None
    day_hours: float = DEFAULT_DAY_HOURS
    radius_earth_units: float = 1.0
    duration_days: float = 1.0
    gravity: float = DEFAULT_GRAVITY
    mean_depth_m: float = DEFAULT_MEAN_DEPTH_M
    scenario: str = "williamson2"
    topography: str = "flat"
    mountain_height_m: Optional[float] = None
    mountain_lat_deg: Optional[float] = None
    mountain_lon_deg: Optional[float] = None
    mountain_width_deg: Optional[float] = None
    #: Radius (m) of an exactly spherical planet; None = radius_earth_units.
    radius_m: Optional[float] = None
    axis_angle_deg: float = 0.0
    #: Resolved ``(name, value)`` pairs of a flow scenario; None for the others.
    initial_parameters: Optional[tuple] = None
    wind: str = "evolving"
    forcing: str = "none"
    hyperdiffusion_m4_s: float = 0.0
    cfl_number: float = CFL_NUMBER
    dt_snapshots: Optional[float] = None
    snapshot_mode: str = "count"
    n_snapshots: Optional[int] = DEFAULT_N_SNAPSHOTS
    plots: tuple[str, ...] = SWE_DEFAULT_PLOTS
    out: str = "runs"
    experiment: Optional[str] = None
    overwrite: bool = False

    def __post_init__(self) -> None:
        if self.grid not in GRID_TYPES:
            raise ValueError(f"grid must be one of {GRID_TYPES}, got {self.grid!r}")
        if self.lmax < 1:
            raise ValueError(f"lmax must be >= 1, got {self.lmax}")
        if self.resolution < 0:
            raise ValueError(f"resolution must be >= 0, got {self.resolution}")

        # Grid dimensions come from the truncation unless the caller named
        # them (see BVERunConfig.__post_init__ for the full rationale).
        if self.nlat is None or self.nlon is None:
            derived_nlat, derived_nlon = gauss_grid_for_truncation(self.lmax)
            if self.nlat is None:
                object.__setattr__(self, "nlat", derived_nlat)
            if self.nlon is None:
                object.__setattr__(self, "nlon", derived_nlon)

        if self.grid == "latlon":
            if self.nlat < MIN_NLAT:
                raise ValueError(
                    f"lat-lon backend requires nlat >= {MIN_NLAT}, got {self.nlat}")
            if self.nlon < MIN_NLON:
                raise ValueError(
                    f"lat-lon backend requires nlon >= {MIN_NLON}, got {self.nlon}")
        elif self.nlat < 1 or self.nlon < 1:
            raise ValueError(f"nlat/nlon must be positive, got {self.nlat}x{self.nlon}")

        if self.scenario not in SWE_SCENARIOS:
            raise ValueError(
                f"unknown swe scenario {self.scenario!r}; choose from "
                f"{', '.join(sorted(SWE_SCENARIOS))}")
        require_scenario_support(self.scenario, self.lmax)

        if self.topography == W5_TOPOGRAPHY:
            # Benchmark-owned terrain: only the williamson5 scenario may
            # carry the canonical cone (resolve() wires the pairing).
            if self.scenario != "williamson5":
                raise ValueError(
                    f"topography {W5_TOPOGRAPHY!r} is benchmark-owned and "
                    "requires scenario='williamson5'")
        elif self.topography not in SWE_TOPOGRAPHIES:
            raise ValueError(
                f"unknown topography {self.topography!r}; choose from "
                f"{', '.join(sorted(SWE_TOPOGRAPHIES))}")
        if self.scenario == "williamson5" and self.topography != W5_TOPOGRAPHY:
            raise ValueError(
                "scenario 'williamson5' owns its terrain (the canonical "
                f"cone {W5_TOPOGRAPHY!r}); SWERunConfig.resolve wires it "
                "automatically")
        if self.topography not in _MOUNTAINS:
            given = [name for name in _MOUNTAIN_PARAM_FIELDS
                     if getattr(self, name) is not None]
            if given:
                raise ValueError(
                    f"mountain parameter(s) {given} require "
                    "topography='mountain' (the default topography is flat)")
        else:  # mountain: every parameter must be resolved and valid
            missing = [name for name in _MOUNTAIN_PARAM_FIELDS
                       if getattr(self, name) is None]
            if missing:
                raise ValueError(
                    f"topography='mountain' requires resolved parameter(s) "
                    f"{missing} (SWERunConfig.resolve applies the defaults)")
            height = _require_finite_positive("mountain_height_m",
                                              self.mountain_height_m)
            if height > MAX_MOUNTAIN_HEIGHT_M:
                raise ValueError(
                    f"mountain_height_m must be <= {MAX_MOUNTAIN_HEIGHT_M:g}, "
                    f"got {height}")
            _require_finite_positive("mountain_width_deg",
                                     self.mountain_width_deg)
            if self.mountain_width_deg > 90.0:
                raise ValueError(
                    f"mountain_width_deg must be <= 90, got "
                    f"{self.mountain_width_deg}")
            lat = _require_finite_number("mountain_lat_deg",
                                         self.mountain_lat_deg)
            if not -90.0 <= lat <= 90.0:
                raise ValueError(
                    f"mountain_lat_deg must be in [-90, 90], got {lat}")
            lon = _require_finite_number("mountain_lon_deg",
                                         self.mountain_lon_deg)
            if not -360.0 <= lon <= 360.0:
                raise ValueError(
                    f"mountain_lon_deg must be in [-360, 360], got {lon}")
            if self.topography == "cone" and abs(lat) + self.mountain_width_deg > 90.0:
                raise ValueError("a cone must not reach a pole: |mountain_lat_deg| + "
                                 "mountain_width_deg must be <= 90")

        duration = _require_finite_positive("duration_days", self.duration_days)
        t_end = duration * SECONDS_PER_DAY
        if not math.isfinite(t_end) or t_end <= 0 or t_end > _MAX_T_END_SECONDS:
            raise ValueError(
                f"duration_days = {self.duration_days} overflows t_end "
                f"(got {t_end} s, cap {_MAX_T_END_SECONDS} s)")
        _require_finite_positive("radius_earth_units", self.radius_earth_units)
        _require_finite_positive("gravity", self.gravity)
        _require_finite_positive("mean_depth_m", self.mean_depth_m)
        if self.day_hours != math.inf:
            _require_finite_positive("day_hours", self.day_hours)

        self._check_physics()

        if self.snapshot_mode == "interval":
            if self.dt_snapshots is None:
                raise ValueError("snapshot interval must be provided in interval mode")
            _require_finite_positive("snapshot interval", self.dt_snapshots)
            if self.n_snapshots is not None:
                raise ValueError("n_snapshots must be None in interval mode")
        elif self.snapshot_mode == "count":
            if not isinstance(self.n_snapshots, int) or isinstance(self.n_snapshots, bool):
                raise ValueError(
                    f"snapshot count must be an integer, got {self.n_snapshots!r}")
            require_both_ends(self.n_snapshots)
            expected = t_end / (self.n_snapshots - 1)
            if self.dt_snapshots is None or not math.isclose(
                    self.dt_snapshots, expected, rel_tol=1e-12):
                raise ValueError(
                    "dt_snapshots must equal duration/(N-1) in count mode")
        else:
            raise ValueError(f"unknown snapshot_mode: {self.snapshot_mode!r}")

        unknown_plots = set(self.plots) - set(SWE_PLOT_TYPES)
        if unknown_plots:
            raise ValueError(f"unknown plot types: {sorted(unknown_plots)}")
        if list(self.plots) != [p for p in SWE_PLOT_TYPES if p in self.plots]:
            raise ValueError("plots must be deduplicated and in canonical order")

    def _check_physics(self) -> None:
        if self.radius_m is not None:
            _require_finite_positive("radius_m", self.radius_m)
        _require_finite_number("axis_angle_deg", self.axis_angle_deg)
        _require_finite_nonneg("hyperdiffusion_m4_s", self.hyperdiffusion_m4_s)
        _require_finite_positive("cfl_number", self.cfl_number)
        if self.wind not in SWE_WINDS:
            raise ValueError(f"wind must be one of {SWE_WINDS}, got {self.wind!r}")
        if self.forcing not in SWE_FORCINGS:
            raise ValueError(
                f"forcing must be one of {SWE_FORCINGS}, got {self.forcing!r}")
        if (self.scenario in SWE_FLOW_SCENARIOS) != (self.initial_parameters is not None):
            raise ValueError(
                f"initial parameters belong to the scenarios {sorted(SWE_FLOW_SCENARIOS)}; "
                "SWERunConfig.resolve fills them in")
        if self.forcing == "translating_low" and self.scenario != "translating_low":
            raise ValueError("forcing 'translating_low' maintains the scenario of the same "
                             "name and takes its parameters")
        if self.forcing != "none" and self.wind == "prescribed":
            raise ValueError("a forcing needs an evolving wind")
        if self.scenario == "williamson5" and (self.radius_m is not None
                                               or self.axis_angle_deg != 0.0):
            raise ValueError("scenario 'williamson5' fixes its own sphere and axis; scale the "
                             "sphere with radius_earth_units")
        if self.axis_angle_deg != 0.0 and self.scenario in ("williamson2",):
            raise ValueError("scenario 'williamson2' is the alpha = 0 flow; use 'solid_body' "
                             "for a tilted axis")

    # ------------------------------------------------------------------

    @classmethod
    def resolve(cls, explicit: Mapping) -> "SWERunConfig":
        """Layer explicit (user-supplied) values over the ordinary defaults."""
        explicit = {k: v for k, v in dict(explicit).items() if v is not None}

        allowed = set(SWE_BASE_DEFAULTS) | {
            "n_snapshots", "dt_snapshots", "plots", "no_plots"}
        unknown = set(explicit) - allowed
        if unknown:
            raise ValueError(f"unknown explicit settings: {sorted(unknown)}")

        settings = dict(SWE_BASE_DEFAULTS)
        settings.update({k: v for k, v in explicit.items()
                         if k in SWE_BASE_DEFAULTS})
        if settings["grid"] == "gauss-latlon":  # user-facing alias
            settings["grid"] = "latlon"

        # Williamson 5 resolves the canonical benchmark values automatically
        # (policy: canonical-by-default). Explicitly supplied physical
        # values are honored — and the run is then labeled noncanonical in
        # provenance (w5_canonical) — but the terrain is benchmark-owned:
        # pairing williamson5 with any user topography is rejected loudly.
        if settings["scenario"] == "williamson5":
            conflicts = [name for name in ("topography",
                                           *_MOUNTAIN_PARAM_FIELDS)
                         if explicit.get(name) is not None]
            if conflicts:
                raise ValueError(
                    "scenario 'williamson5' owns its terrain (the canonical "
                    f"conical mountain); remove {conflicts}")
            settings["topography"] = W5_TOPOGRAPHY
            if "day_hours" not in explicit:
                settings["day_hours"] = W5_DAY_HOURS
            if "mean_depth_m" not in explicit:
                settings["mean_depth_m"] = W5_MEAN_DEPTH_M

        if settings["radius_m"] is not None and "radius_earth_units" in explicit:
            raise ValueError("give the radius as radius_m (an exact sphere) or as "
                             "radius_earth_units, not both")

        # Resolve the mountain parameters: defaults apply only when the
        # mountain preset is selected; supplying them with a flat bottom is
        # an error (caught by __post_init__, with an early clear message
        # here for the common CLI path).
        if settings["topography"] in _MOUNTAINS:
            mountain_defaults = {
                "mountain_height_m": DEFAULT_MOUNTAIN_HEIGHT_M,
                "mountain_lat_deg": DEFAULT_MOUNTAIN_LAT_DEG,
                "mountain_lon_deg": DEFAULT_MOUNTAIN_LON_DEG,
                "mountain_width_deg": DEFAULT_MOUNTAIN_WIDTH_DEG,
            }
            for name, default in mountain_defaults.items():
                if settings[name] is None:
                    settings[name] = default
        else:
            given = [name for name in _MOUNTAIN_PARAM_FIELDS
                     if settings[name] is not None]
            if given:
                raise ValueError(
                    f"mountain parameter(s) {given} require "
                    "--topography mountain or cone")

        if settings["scenario"] in SWE_FLOW_SCENARIOS:
            cls._resolve_flow(settings, explicit)
        elif settings["initial_parameters"]:
            raise ValueError(
                f"scenario {settings['scenario']!r} takes no --initial parameters; "
                f"{sorted(SWE_FLOW_SCENARIOS)} do")

        duration_days = _require_finite_positive(
            "duration_days", settings["duration_days"])
        t_end = duration_days * SECONDS_PER_DAY
        if not math.isfinite(t_end) or t_end > _MAX_T_END_SECONDS:
            raise ValueError(
                f"duration_days = {duration_days} overflows t_end (got {t_end} s)")

        n = explicit.get("n_snapshots")
        interval = explicit.get("dt_snapshots")
        if n is not None and interval is not None:
            raise ValueError(
                "snapshot count and snapshot interval are mutually exclusive; "
                "provide at most one")
        if n is None and interval is None:
            n = DEFAULT_N_SNAPSHOTS
        if n is not None:
            if isinstance(n, bool) or not isinstance(n, int):
                raise ValueError(f"snapshot count must be an integer, got {n!r}")
            require_both_ends(n)
            snapshot_mode = "count"
            dt = t_end / (n - 1)
        else:
            interval = _require_finite_positive("snapshot interval", interval)
            snapshot_mode = "interval"
            dt = interval

        has_snapshots = not (snapshot_mode == "count" and n == 0)
        plots = cls._resolve_plots(
            explicit.get("plots"), explicit.get("no_plots"),
            has_snapshots=has_snapshots)

        return cls(dt_snapshots=dt, snapshot_mode=snapshot_mode,
                   n_snapshots=n, plots=plots, **settings)

    @staticmethod
    def _resolve_flow(settings: dict, explicit: Mapping) -> None:
        """Fill in a flow scenario's parameters and the mean depth they imply."""
        from tropoi.spatial.williamson_flows import mean_height, resolve_parameters

        name = settings["scenario"]
        if "mean_depth_m" in explicit:
            raise ValueError(
                f"scenario {name!r} prescribes the height itself, so the mean depth "
                "follows from it; set the scenario's gh0 or h0 instead of --mean-depth")
        if settings["topography"] not in ("flat", "cone") or (
                settings["topography"] == "cone" and name != "solid_body"):
            raise ValueError(f"scenario {name!r} needs a flat bottom"
                             + (" or a cone" if name == "solid_body" else ""))
        _require_finite_positive("gravity", settings["gravity"])
        sphere = flow_sphere(settings)
        p = resolve_parameters(name, dict(settings["initial_parameters"] or {}), sphere)
        settings["initial_parameters"] = tuple(sorted(p.items()))
        depth = mean_height(name, p, sphere)
        if settings["topography"] == "cone":        # the flow's height is the free surface
            depth -= _w5_cone_mean_height_m(
                float(settings["mountain_height_m"]), float(settings["mountain_lat_deg"]),
                math.radians(settings["mountain_width_deg"]))
        settings["mean_depth_m"] = _require_finite_positive(
            f"mean depth of scenario {name!r}", depth)

    @staticmethod
    def _resolve_plots(requested, no_plots, *,
                       has_snapshots: bool) -> tuple[str, ...]:
        """Resolve SWE plot selection in canonical execution order."""
        if no_plots and requested:
            raise ValueError("--no-plots and --plot are mutually exclusive")
        if no_plots:
            return ()
        if requested is None:
            return tuple(
                plot for plot in SWE_DEFAULT_PLOTS if has_snapshots
                or plot not in _SWE_PLOTS_REQUIRING_SNAPSHOTS)
        selected = set()
        for name in requested:
            if name == "all":
                selected.update(SWE_PLOT_TYPES)
            elif name in SWE_PLOT_TYPES:
                selected.add(name)
            else:
                raise ValueError(
                    f"unknown SWE plot type {name!r}; choose from "
                    f"{', '.join(SWE_PLOT_TYPES)} or 'all'")
        return tuple(plot for plot in SWE_PLOT_TYPES if plot in selected)

    # ------------------------------------------------------------------

    def w5_canonical(self) -> bool:
        """True iff this is the exact canonical Williamson-5 configuration.

        Canonicality is about the PHYSICAL configuration (planet radius,
        rotation, gravity, mean fluid depth — the cone and u0 are fixed
        constants of the scenario); duration, resolution, backend, and
        snapshot schedule are numerics recorded separately.
        """
        return (self.scenario == "williamson5"
                and self.day_hours == W5_DAY_HOURS
                and self.radius_earth_units == 1.0
                and self.gravity == W5_GRAVITY
                and self.mean_depth_m == W5_MEAN_DEPTH_M)

    def snapshot_times_seconds(self) -> list[float]:
        t_end = self.duration_days * SECONDS_PER_DAY
        if self.snapshot_mode == "count":
            return count_snapshot_times(self.n_snapshots, t_end)
        return interval_snapshot_times(self.dt_snapshots, t_end)

    def scientific_config_dict(self) -> dict:
        return scientific_config_subset(self.to_run_config_dict())

    def to_run_config_dict(self) -> dict:
        """Config dict for make_run_id, config.json, and manifest.json.

        The topography keys are ADDITIVE and emitted only for a non-flat
        bottom (module docstring): a flat run's dict — and therefore its
        scientific hash and run id — is exactly the historical one, while
        resolved terrain parameters participate fully in the scientific
        identity of every non-flat run.
        """
        config = {
            "solver": "swe",
            "lmax": self.lmax,
            "grid": self.grid,
            "resolution": self.resolution,
            "nlat": self.nlat,
            "nlon": self.nlon,
            "day_hours": self.day_hours,
            "radius_earth_units": self.radius_earth_units,
            "duration_days": self.duration_days,
            "gravity": self.gravity,
            "mean_depth_m": self.mean_depth_m,
            "dt_snapshots": self.dt_snapshots,
            "scenario": self.scenario,
            # Frozen for the shallow-water core: nonlinear products always
            # use the backend's fine (overresolved / 3/2-rule) sampling.
            "product_quadrature": "fine",
            "out": self.out,
            "experiment": self.experiment,
            "overwrite": self.overwrite,
            "snapshot_mode": self.snapshot_mode,
            "n_snapshots": self.n_snapshots,
            "snapshot_times": self.snapshot_times_seconds(),
            "plots": list(self.plots),
        }
        if self.radius_m is not None:
            from tropoi.spatial.specification import PlanetSpec
            del config["radius_earth_units"]
            config["planet"] = PlanetSpec.ideal_sphere(
                self.radius_m, self.day_hours * 3600.0).to_dict()
        if self.initial_parameters is not None:
            config["initial_parameters"] = dict(self.initial_parameters)
        for name in ("axis_angle_deg", "wind", "forcing", "hyperdiffusion_m4_s",
                     "cfl_number"):
            if getattr(self, name) != SWE_BASE_DEFAULTS[name]:
                config[name] = getattr(self, name)
        if self.topography == "cone":
            # Recorded as the format's one cone kind, which saved-run readers
            # rebuild from these parameters.
            config.update({
                "topography": W5_TOPOGRAPHY,
                "w5_cone_height_m": self.mountain_height_m,
                "w5_cone_lat_deg": self.mountain_lat_deg,
                "w5_cone_lon_deg": self.mountain_lon_deg,
                "w5_cone_radius_rad": math.radians(self.mountain_width_deg),
                "w5_projection": W5_PROJECTION_POLICY})
        if self.topography == "mountain":
            config["topography"] = self.topography
            config["mountain_height_m"] = self.mountain_height_m
            config["mountain_lat_deg"] = self.mountain_lat_deg
            config["mountain_lon_deg"] = self.mountain_lon_deg
            config["mountain_width_deg"] = self.mountain_width_deg
        elif self.topography == W5_TOPOGRAPHY:
            # Every W5-defining choice participates in the scientific
            # identity: the cone definition, u0, the projection policy, and
            # the canonical-versus-derived label.
            config["topography"] = W5_TOPOGRAPHY
            config["w5_u0_ms"] = W5_U0_MS
            config["w5_cone_height_m"] = W5_CONE_HEIGHT_M
            config["w5_cone_radius_rad"] = W5_CONE_RADIUS_RAD
            config["w5_cone_lat_deg"] = W5_CONE_LAT_DEG
            config["w5_cone_lon_deg"] = W5_CONE_LON_DEG
            config["w5_projection"] = W5_PROJECTION_POLICY
            config["w5_canonical"] = self.w5_canonical()
        return config

    def summary_lines(self) -> list[str]:
        """Concise resolved-configuration summary (no CUDA involved)."""
        times = self.snapshot_times_seconds()
        day = ("inf (non-rotating)" if self.day_hours == math.inf
               else f"{self.day_hours:g} h")
        if self.snapshot_mode == "count":
            schedule = f"{self.n_snapshots} states (count mode"
            if self.dt_snapshots is not None:
                schedule += f", every {self.dt_snapshots:g} s"
            schedule += ")"
        else:
            schedule = (f"every {self.dt_snapshots:g} s "
                        f"(interval mode, {len(times)} states)")
        out = (self.out if self.experiment is None
               else f"{self.out} (experiment: {self.experiment})")
        lines = ["Resolved run configuration:", "  solver              swe"]
        lines.append(f"  backend/grid        {self.grid}")
        if self.grid == "geodesic":
            lines.append(f"  resolution          {self.resolution} "
                         "(geodesic subdivision level)")
        else:
            lines.append(f"  nlat x nlon         {self.nlat} x {self.nlon} "
                         "(Gauss-Legendre latitudes x uniform longitudes)")
        if self.topography in _MOUNTAINS:
            topo = (f"{self.topography} (h={self.mountain_height_m:g} m at "
                    f"lat {self.mountain_lat_deg:g} deg, "
                    f"lon {self.mountain_lon_deg:g} deg, "
                    f"width {self.mountain_width_deg:g} deg)")
        elif self.topography == W5_TOPOGRAPHY:
            topo = (f"Williamson-5 cone (hs0={W5_CONE_HEIGHT_M:g} m, "
                    f"R0=pi/9 at lat {W5_CONE_LAT_DEG:g} deg, "
                    f"lon {W5_CONE_LON_DEG:g} deg)")
        else:
            topo = "flat"
        lines += [
            f"  l_max               {self.lmax}",
            f"  scenario            {self.scenario}",
            f"  topography          {topo}",
            f"  day length          {day}",
            (f"  radius              {self.radius_earth_units:g} Earth radii"
             if self.radius_m is None else
             f"  radius              {self.radius_m:.10g} m (exact sphere)"),
            f"  gravity             {self.gravity:g} m/s^2",
            f"  mean depth          {self.mean_depth_m:g} m "
            f"(Phi0 = {self.gravity * self.mean_depth_m:g} m^2/s^2)",
            f"  duration            {self.duration_days:g} days",
            f"  snapshots           {schedule}",
            f"  plots               {', '.join(self.plots) if self.plots else 'none'}",
            f"  output base         {out}",
        ]
        if self.initial_parameters is not None:
            lines.insert(lines.index(f"  topography          {topo}"),
                         "  initial parameters  " + ", ".join(
                             f"{k}={v!r}" for k, v in self.initial_parameters))
        if self.axis_angle_deg:
            lines.append(f"  axis angle          {self.axis_angle_deg!r} deg from the pole")
        if self.wind != "evolving":
            lines.append("  wind                prescribed (only the thickness evolves)")
        if self.forcing != "none":
            lines.append(f"  forcing             {self.forcing}")
        if self.hyperdiffusion_m4_s:
            lines.append(f"  hyperdiffusion      {self.hyperdiffusion_m4_s:g} m^4/s")
        if self.cfl_number != CFL_NUMBER:
            lines.append(f"  CFL number          {self.cfl_number:g}")
        if self.scenario == "williamson5":
            # Effective free-surface reference h0 = H + C/(3g) + mean(h_s)
            # with C from the RESOLVED planet (radius scaling, rotation), so
            # a derived run reports the configuration it actually
            # integrates. mean(h_s) is the cone's exact spherical mean that
            # the canonical H absorbs (constants block above).
            a = self.radius_earth_units * W5_RADIUS_M
            omega = (0.0 if self.day_hours == math.inf
                     else 2.0 * math.pi / (self.day_hours * 3600.0))
            c = a * omega * W5_U0_MS + 0.5 * W5_U0_MS * W5_U0_MS
            h0_eff = (self.mean_depth_m + c / (3.0 * self.gravity)
                      + W5_CONE_MEAN_HEIGHT_M)
            tag = ("canonical" if self.w5_canonical()
                   else "NONCANONICAL (W5-derived: physical constants "
                        "overridden)")
            lines.append(
                f"  Williamson 5        {tag}; u0={W5_U0_MS:g} m/s, "
                f"effective h0={h0_eff:g} m, a={a:g} m")
        return lines
