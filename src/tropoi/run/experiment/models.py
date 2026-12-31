"""From an experiment document to a model's resolved configuration, and its run.

Each model reads the document's shared sections in the same terms (planet,
orbit, star, atmosphere, time, output, ...).

The per-model resolvers below are temporary migration adapters. They hand
the document to the configuration class each solver still consumes
(``BVERunConfig``, ``SWERunConfig``, ``PERunConfig``, ``HeldSuarezConfig``,
``RadiativeConfig``, ``AirlessConfig``). Those classes are superseded
machinery, not a contract: they are retired as each solver comes to read
the resolved experiment itself, and nothing here preserves their hashes.
Recorded runs keep their own ``config.json`` and provenance; a migrated
definition is checked to state the same science (tests/test_experiments.py),
not to reproduce a historical hash.

What stays model-specific is what the mathematics makes specific: the BVE
and SWE cores take an adaptive CFL step, the PE cores a fixed one; the
radiative and Held–Suarez cores are semi-implicit with their own damping;
the airless columns integrate an illumination cycle. A key a model does
not use is an error (:meth:`Reader.finish`).

Resolution is CPU-only. :meth:`Resolved.execute` imports the solver.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from tropoi.run.experiment.document import Document, DocumentError, Reader
from tropoi.temporal.schedule import duration_in, duration_seconds

__all__ = ["MODELS", "Resolved", "RunControl", "resolve_document"]

#: The models a document may name, with what each one integrates.
MODELS = {
    "bve": "barotropic vorticity equation (adaptive CFL step, RK4)",
    "swe": "rotating shallow-water equations (adaptive CFL step, RK4)",
    "pe": "dry hydrostatic primitive equations, unforced (fixed step, RK4)",
    "held_suarez": "dry primitive equations with Held-Suarez (1994) forcing "
                   "(semi-implicit leapfrog, checkpointed)",
    "radiative": "dry primitive equations with column radiation, convection and "
                 "surface physics (semi-implicit leapfrog, checkpointed)",
    "airless": "independent conductive substrate columns under orbital illumination",
}

#: Equatorial radius behind the BVE/SWE/PE cores' Earth-unit planets
#: (``PlanetaryParameters.from_earth_like``).
_EARTH_RADIUS_M = 6.371e6


@dataclass
class RunControl:
    """How one invocation runs an experiment; none of it changes the science."""

    out: Optional[str] = None           # base directory (default: the document's)
    until: Any = None                   # stop early at this model time (checkpointed models)
    max_wall_hours: Optional[float] = None
    allow_dirty: bool = False
    workers: int = 1                    # airless: CPU worker processes
    continue_from: Optional[str] = None  # radiative: a parent run's checkpoint to continue
    fork_from: Optional[str] = None      # radiative: a checkpoint to start a new trajectory from
    keep_intermediates: bool = False    # keep the run directory beside the finished .trop
    no_capsule: bool = False            # radiative: the run directory is the result; no .trop


#: Configuration keys that name or place a run rather than state what it
#: computes; they are not part of the execution fingerprint.
_NOT_EXECUTION = ("experiment_id", "experiment", "out", "overwrite")


@dataclass
class Resolved:
    """A resolved experiment: the configuration its solver runs, the
    execution specification held outside that configuration, and the
    document it came from. Identity is described in
    :mod:`tropoi.run.experiment.record`."""

    model: str
    experiment_id: str
    config: Any
    plan: dict = field(default_factory=dict)
    _summary: Callable[[], list] = field(default=lambda: [], repr=False)
    _execute: Optional[Callable[["Resolved", RunControl], int]] = field(default=None,
                                                                       repr=False)
    #: What the run computes beyond its configuration (an airless run's mode
    #: and step count); empty when the configuration says it all. Part of
    #: the execution fingerprint. Stopping controls are never here.
    execution: dict = field(default_factory=dict)
    #: Base directory of checkpointed and airless runs (``output.directory``);
    #: None for models whose capsules the run lifecycle names.
    output_base: Optional[str] = None
    document: Optional[Document] = field(default=None, repr=False)

    def execution_fingerprint(self) -> str:
        """SHA-256 of the model, the configuration without its name and
        location, and :attr:`execution` (see :mod:`~tropoi.run.experiment.record`)."""
        configuration = {k: v for k, v in self.config_dict().items()
                         if k not in _NOT_EXECUTION}
        text = json.dumps({"model": self.model, "configuration": configuration,
                           "execution": self.execution},
                          sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def document_fingerprint(self) -> str:
        """SHA-256 of the merged document as written, overrides included."""
        return self.document.sha256()

    def run_directory(self, base=None) -> pathlib.Path:
        """``<base>/<name>-<first 8 hex digits of the execution fingerprint>``."""
        base = base if base is not None else (self.output_base or "runs")
        return pathlib.Path(base) / f"{self.experiment_id}-{self.execution_fingerprint()[:8]}"

    def config_dict(self) -> dict:
        cfg = self.config
        if hasattr(cfg, "to_dict"):
            return cfg.to_dict()
        if hasattr(cfg, "run_config_dict"):
            return cfg.run_config_dict()
        from dataclasses import asdict
        return asdict(cfg)

    def config_sha256(self) -> Optional[str]:
        sha = getattr(self.config, "sha256", None)
        return sha() if callable(sha) else None

    def summary_lines(self) -> list:
        return list(self._summary())

    def execute(self, control: RunControl) -> int:
        return self._execute(self, control)


# -- shared readers ---------------------------------------------------------------------

def _number(v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"expected a number, got {v!r}")
    return float(v)


def _count(v) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"expected an integer, got {v!r}")
    return v


def _switch(v) -> bool:
    if not isinstance(v, bool):
        raise ValueError(f"expected true or false, got {v!r}")
    return v


def _whole_days(v) -> int:
    """A duration a model counts in whole days of 86 400 s."""
    days = duration_in(v, "d")
    if not math.isfinite(days) or days != int(days):
        raise ValueError(f"{v!r} is not a whole number of days (86 400 s): this model still "
                         "counts its duration and reporting intervals in whole days "
                         "(issue #99, reporting intervals in physical time)")
    return int(days)


def _angular_velocity(r: Reader) -> Optional[float]:
    """The sidereal angular velocity (rad/s) from ``planet.angular_velocity_rad_s``
    or ``planet.rotation_period`` (a duration; ``inf`` = not rotating)."""
    key = r.one_of("planet.angular_velocity_rad_s", "planet.rotation_period")
    if key is None:
        return None
    if key == "planet.angular_velocity_rad_s":
        return r.get(key, convert=_number)
    period = r.get(key, convert=duration_seconds)
    return 0.0 if math.isinf(period) else 2.0 * math.pi / period


def _gas(r: Reader) -> dict:
    """``{"gas_constant", "cp"}`` from the atmosphere section: a named
    composition (``composition``, with ``cp_temperature_k`` for a constant
    c_p evaluated there), or ``gas_constant_j_kg_k``; and one of
    ``cp_j_kg_k`` / ``kappa`` (c_p = R / kappa)."""
    out: dict = {}
    if r.has("atmosphere.composition"):
        from tropoi.physics.composition import COMPOSITIONS
        from tropoi.physics.thermodynamics import heat_capacity
        name = r.get("atmosphere.composition")
        if name not in COMPOSITIONS:
            raise DocumentError(f"atmosphere.composition: unknown composition {name!r} "
                                f"(known: {', '.join(sorted(COMPOSITIONS))})")
        if r.has("atmosphere.gas_constant_j_kg_k"):
            raise DocumentError("atmosphere: the composition determines the gas constant; "
                                "do not state gas_constant_j_kg_k as well")
        comp = COMPOSITIONS[name]
        out["gas_constant"] = float(comp.gas_constant)
        if r.has("atmosphere.cp_temperature_k"):
            if r.has("atmosphere.cp_j_kg_k") or r.has("atmosphere.kappa"):
                raise DocumentError("atmosphere: give cp_temperature_k or an explicit "
                                    "cp_j_kg_k/kappa, not both")
            out["cp"] = float(heat_capacity(comp, r.get("atmosphere.cp_temperature_k",
                                                        convert=_number)))
            return out
    else:
        r.put(out, "atmosphere.gas_constant_j_kg_k", "gas_constant", _number)
    key = r.one_of("atmosphere.cp_j_kg_k", "atmosphere.kappa")
    if key == "atmosphere.cp_j_kg_k":
        out["cp"] = r.get(key, convert=_number)
    elif key is not None:
        if "gas_constant" not in out:
            raise DocumentError("atmosphere.kappa gives c_p = R / kappa: state the gas "
                                "constant (gas_constant_j_kg_k or a composition) too")
        out["cp"] = out["gas_constant"] / r.get(key, convert=_number)
    return out


def _orbital_illumination(r: Reader) -> dict:
    """The ``orbital`` insolation spec (:func:`tropoi.physics.insolation.
    insolation_from_spec`) from ``[orbit]``, ``[star]`` and the planet's spin.

    Independent inputs are preferred: the stellar constant at the
    semimajor axis follows from ``star.luminosity_w``, and the period from
    ``star.gm_m3_s2``; either may instead be stated
    (``orbit.stellar_constant_w_m2``, ``orbit.period``)."""
    from tropoi.physics.constants import AU_M
    spec: dict = {"kind": "orbital"}
    a_m = None
    if r.has("orbit.semimajor_axis_au"):
        a_m = r.get("orbit.semimajor_axis_au", convert=_number) * AU_M
    key = r.one_of("orbit.stellar_constant_w_m2", "star.luminosity_w")
    if key is None:
        raise DocumentError("orbit: state orbit.stellar_constant_w_m2, or star.luminosity_w "
                            "with orbit.semimajor_axis_au")
    if key == "star.luminosity_w":
        if a_m is None:
            raise DocumentError("star.luminosity_w needs orbit.semimajor_axis_au")
        spec["stellar_constant"] = (r.get(key, convert=_number)
                                    / (4.0 * math.pi * a_m * a_m))
    else:
        spec["stellar_constant"] = r.get(key, convert=_number)
    key = r.one_of("orbit.period", "star.gm_m3_s2")
    if key is None:
        raise DocumentError("orbit: state orbit.period, or star.gm_m3_s2 with "
                            "orbit.semimajor_axis_au")
    if key == "star.gm_m3_s2":
        if a_m is None:
            raise DocumentError("star.gm_m3_s2 needs orbit.semimajor_axis_au")
        spec["period"] = 2.0 * math.pi * math.sqrt(a_m ** 3 / r.get(key, convert=_number))
    else:
        spec["period"] = r.get(key, convert=duration_seconds)
    for name in ("eccentricity", "obliquity_deg", "perihelion_longitude_deg"):
        r.put(spec, f"orbit.{name}", name, _number)
    if r.has("orbit.epoch"):
        epoch = r.get("orbit.epoch")
        if epoch == "perihelion":
            spec["time_of_perihelion"] = 0.0
        elif epoch == "northern_spring_equinox":
            from tropoi.run.radiative.config import _time_of_perihelion_for_equinox_start
            spec["time_of_perihelion"] = _time_of_perihelion_for_equinox_start(
                spec["period"], spec.get("eccentricity", 0.0),
                spec.get("perihelion_longitude_deg", 0.0))
        else:
            raise DocumentError("orbit.epoch: 'perihelion' or 'northern_spring_equinox' "
                                "(t = 0 there)")
    spin: dict = {}
    key = r.one_of("planet.spins_per_orbit", "planet.mean_solar_day")
    if key == "planet.spins_per_orbit":
        spin["spins_per_orbit"] = r.get(key)
    elif key == "planet.mean_solar_day":
        spin["mean_solar_day"] = r.get(key, convert=duration_seconds)
    r.put(spin, "planet.subsolar_longitude_at_epoch_deg", "subsolar_longitude_at_epoch_deg",
          _number)
    if spin:
        spec["spin"] = spin
    return spec


def _output_directory(r: Reader) -> str:
    return r.get("output.directory", "runs")


def _identity(document: Document, r: Reader) -> str:
    return document.content.get("id") or document.name


_COLUMN_KEYS = {"latlon": ("nlat", "nlon"), "gauss": ("nlat", "nlon"),
                "points": ("lat_deg", "lon_deg")}


def _columns(value) -> dict:
    """An airless column set: ``{kind = "latlon"|"gauss", nlat, nlon}`` or
    ``{kind = "points", lat_deg = [...], lon_deg = [...]}``."""
    kind = value.get("kind") if isinstance(value, dict) else None
    if kind not in _COLUMN_KEYS:
        raise DocumentError(f"discretization.columns: a table with kind = one of "
                            f"{sorted(_COLUMN_KEYS)}, not {value!r}")
    need = _COLUMN_KEYS[kind]
    if set(value) != {"kind", *need}:
        raise DocumentError(f"discretization.columns: kind = {kind!r} takes exactly "
                            f"{list(need)}, not {sorted(set(value) - {'kind'})}")
    if kind == "points":
        if not (isinstance(value["lat_deg"], list) and isinstance(value["lon_deg"], list)
                and len(value["lat_deg"]) == len(value["lon_deg"]) > 0):
            raise DocumentError("discretization.columns: lat_deg and lon_deg are lists "
                                "of the same, non-zero length")
        return dict(value)
    return {"kind": kind, "nlat": _count(value["nlat"]), "nlon": _count(value["nlon"])}


# -- BVE / SWE / PE: the flag-configured cores ------------------------------------------

def _earth_unit_planet(r: Reader, explicit: dict, model: str) -> None:
    """Radius and rotation of the BVE/SWE/PE planets, which are built as
    ``from_earth_like`` oblate planets (the radius is the equatorial one)."""
    geometry = r.get("planet.geometry", "oblate_volumetric_mean")
    if geometry != "oblate_volumetric_mean":
        raise DocumentError(f"planet.geometry: the {model} model builds its planet from an "
                            "equatorial radius (oblate_volumetric_mean); a saved custom "
                            "planet (tropoi run --initial-state) can be an ideal sphere")
    r.put(explicit, "planet.radius_m", "radius_earth_units",
          lambda v: _number(v) / _EARTH_RADIUS_M)
    key = r.one_of("planet.rotation_period", "planet.angular_velocity_rad_s")
    if key == "planet.rotation_period":
        explicit["day_hours"] = r.get(key, convert=lambda v: duration_in(v, "h"))
    elif key is not None:
        omega = r.get(key, convert=_number)
        explicit["day_hours"] = math.inf if omega == 0.0 else 2.0 * math.pi / omega / 3600.0


def _spectral(r: Reader, explicit: dict) -> None:
    for doc_key, name in (("l_max", "lmax"), ("grid", "grid"), ("resolution", "resolution"),
                          ("nlat", "nlat"), ("nlon", "nlon"),
                          ("product_quadrature", "product_quadrature")):
        r.put(explicit, f"discretization.{doc_key}", name)


def _snapshots(r: Reader, explicit: dict) -> None:
    key = r.one_of("output.snapshots", "output.snapshot_interval")
    if key == "output.snapshots":
        explicit["n_snapshots"] = r.get(key, convert=_count)
    elif key is not None:
        explicit["dt_snapshots"] = r.get(key, convert=duration_seconds)
    if r.has("output.plots"):
        plots = r.get("output.plots")
        explicit["plots"] = [plots] if isinstance(plots, str) else list(plots)
        if not explicit["plots"]:
            explicit["no_plots"] = True
            del explicit["plots"]
    explicit["out"] = _output_directory(r)
    r.put(explicit, "output.group", "experiment")
    r.put(explicit, "output.overwrite", "overwrite", bool)


def _mountain(r: Reader, explicit: dict) -> None:
    if not r.has("terrain"):
        return
    kind = r.get("terrain.kind", "flat")
    if kind == "prepared":
        explicit["terrain"] = r.get("terrain.path")
        return
    explicit["topography"] = kind
    for doc_key, name in (("height_m", "mountain_height_m"), ("lat_deg", "mountain_lat_deg"),
                          ("lon_deg", "mountain_lon_deg"), ("width_deg", "mountain_width_deg")):
        r.put(explicit, f"terrain.{doc_key}", name, _number)


def _adaptive_step(r: Reader, model: str) -> None:
    step = r.get("integration.step", "adaptive")
    if step != "adaptive":
        raise DocumentError(f"integration.step: the {model} model takes an adaptive CFL step "
                            "(temporal.integration); a fixed step is not implemented for it")


def _flag_core(model: str, document: Document, r: Reader) -> Resolved:
    explicit: dict = {}
    _earth_unit_planet(r, explicit, model)
    _spectral(r, explicit)
    r.put(explicit, "time.duration", "duration_days", lambda v: duration_in(v, "d"))
    _snapshots(r, explicit)
    if model == "bve":
        from tropoi.run.bve.config import BVERunConfig
        _adaptive_step(r, model)
        r.put(explicit, "initial.scenario", "scenario")
        r.put(explicit, "physics.viscosity_m2_s", "viscosity", _number)
        r.finish()
        cfg = BVERunConfig.resolve(explicit=explicit)
        module = "tropoi.run.bve.execution"
    elif model == "swe":
        from tropoi.run.swe.config import SWERunConfig
        _adaptive_step(r, model)
        r.put(explicit, "planet.gravity_m_s2", "gravity", _number)
        r.put(explicit, "atmosphere.mean_depth_m", "mean_depth_m", _number)
        r.put(explicit, "initial.scenario", "scenario")
        _mountain(r, explicit)
        r.finish()
        cfg = SWERunConfig.resolve(explicit)
        module = "tropoi.run.swe.execution"
    else:
        from tropoi.run.pe.config import PERunConfig
        r.put(explicit, "integration.step", "dt_seconds", duration_seconds)
        r.put(explicit, "planet.gravity_m_s2", "gravity", _number)
        gas = _gas(r)
        if "gas_constant" in gas:
            explicit["r_dry"] = gas["gas_constant"]
        if "cp" in gas:
            explicit["cp_dry"] = gas["cp"]
        key = r.one_of("discretization.levels", "discretization.sigma_interfaces")
        if key == "discretization.levels":
            explicit["nlev"] = r.get(key, convert=_count)
        elif key is not None:
            explicit["sigma_interfaces"] = tuple(r.get(key))
        r.put(explicit, "initial.scenario", "scenario")
        r.put(explicit, "initial.temperature_k", "temperature", _number)
        r.put(explicit, "initial.surface_pressure_pa", "surface_pressure", _number)
        r.put(explicit, "initial.thermal_amplitude_k", "thermal_amplitude", _number)
        _mountain(r, explicit)
        r.finish()
        cfg = PERunConfig.resolve(explicit)
        module = "tropoi.run.pe.execution"

    def execute(resolved: Resolved, control: RunControl) -> int:
        import importlib
        import dataclasses
        c = resolved.config
        if control.out is not None:
            c = dataclasses.replace(c, out=control.out)
        if control.until is not None or control.max_wall_hours is not None:
            raise DocumentError(f"--until and --max-wall-hours apply to checkpointed models; "
                                f"shorten a {model} run with time.duration")
        from tropoi.run.experiment.record import (INVOCATIONS, RECORD, experiment_record,
                                                  invocation_record)
        from tropoi.run.held_suarez.experiment import code_identity
        record = {RECORD: experiment_record(resolved),
                  INVOCATIONS: [invocation_record(resolved, control, code_identity())]}
        return importlib.import_module(module).execute_run(
            c, experiment_record=record, keep_intermediates=control.keep_intermediates)

    return Resolved(model, _identity(document, r), cfg,
                    plan={"duration_s": cfg.duration_days * 86400.0},
                    _summary=cfg.summary_lines, _execute=execute)


# -- Held-Suarez -------------------------------------------------------------------------

def _held_suarez(document: Document, r: Reader) -> Resolved:
    from tropoi.run.held_suarez.config import HeldSuarezConfig
    from tropoi.temporal.tendencies.held_suarez import HeldSuarezParameters
    kw: dict = {"experiment_id": _identity(document, r)}
    r.put(kw, "planet.radius_m", "radius", _number)
    omega = _angular_velocity(r)
    if omega is not None:
        kw["omega"] = omega
    r.put(kw, "planet.gravity_m_s2", "gravity", _number)
    # The Held-Suarez core has no gas constant: c_p and kappa are both inputs,
    # and the forcing's potential temperature uses the same kappa.
    r.put(kw, "atmosphere.cp_j_kg_k", "cp_dry", _number)
    forcing: dict = {}
    if r.has("atmosphere.kappa"):
        kw["kappa"] = forcing["kappa"] = r.get("atmosphere.kappa", convert=_number)
    r.put(forcing, "atmosphere.reference_pressure_pa", "p0", _number)
    for doc_key, name in (("friction_time", "k_f"), ("radiative_time_free", "k_a"),
                          ("radiative_time_surface", "k_s")):
        r.put(forcing, f"physics.{doc_key}", name, lambda v: 1.0 / duration_seconds(v))
    for doc_key, name in (("sigma_b", "sigma_b"), ("delta_t_y_k", "delta_t_y"),
                          ("delta_theta_z_k", "delta_theta_z"), ("t_max_k", "t_max"),
                          ("t_min_k", "t_min")):
        r.put(forcing, f"physics.{doc_key}", name, _number)
    kw["forcing"] = HeldSuarezParameters(**forcing)
    for doc_key, name in (("l_max", "l_max"), ("retained_truncation", "retained_truncation"),
                          ("nlat", "nlat"), ("nlon", "nlon"), ("levels", "nlev"),
                          ("grid", "grid"), ("product_quadrature", "product_quadrature"),
                          ("batched_transforms", "batched_transforms")):
        r.put(kw, f"discretization.{doc_key}", name)
    r.put(kw, "integration.step", "dt", duration_seconds)
    for name in ("t_ref", "raw_nu", "raw_alpha", "damping_scheme", "precision", "startup_substeps",
                 "hyperdiffusion_order", "hyperdiffusion_reference_degree"):
        r.put(kw, f"integration.{name}", name)
    r.put(kw, "integration.hyperdiffusion_efold", "hyperdiffusion_efold_days",
          lambda v: duration_in(v, "d"))
    for doc_key, name in (("temperature_k", "t_init"), ("surface_pressure_pa", "ps_init"),
                          ("perturbation_amplitude", "perturbation_amplitude")):
        r.put(kw, f"initial.{doc_key}", name, _number)
    for name in ("seed", "perturbation_lmin", "perturbation_lmax"):
        r.put(kw, f"initial.{name}", name, _count)
    r.put(kw, "time.duration", "days", _whole_days)
    r.put(kw, "time.spinup", "spinup_days", _whole_days)
    r.put(kw, "output.statistics_block", "block_days", _whole_days)
    r.put(kw, "output.checkpoint_interval", "checkpoint_every_days", _whole_days)
    r.put(kw, "output.state_interval", "state_every_days", _whole_days)
    r.put(kw, "output.keep_checkpoints", "keep_checkpoints", _count)
    out = _output_directory(r)
    r.finish()
    for required in ("l_max", "nlat", "nlon", "nlev", "dt", "days"):
        if required not in kw:
            raise DocumentError(f"the held_suarez model needs {required} "
                                "(discretization.l_max/nlat/nlon/levels, integration.step, "
                                "time.duration)")
    cfg = HeldSuarezConfig(**kw)

    def execute(resolved: Resolved, control: RunControl) -> int:
        run_dir = _prepare(resolved, control)     # before the solver is imported
        if _finished(run_dir, resolved):
            return 0
        from tropoi.run.held_suarez.checkpoint import CheckpointError
        from tropoi.run.held_suarez.experiment import HeldSuarezRun, RunError
        from tropoi.spatial.states.primitive_equations import PrimitiveEquationsStateError
        try:
            run = HeldSuarezRun(resolved.config, run_dir, allow_dirty=control.allow_dirty)
        except (RunError, CheckpointError) as exc:
            print(f"REFUSED: {exc}")
            return 2
        _record(run_dir, resolved, control, run)
        try:
            res = run.run(_until_day(control), max_wall_seconds=_wall(control))
        except PrimitiveEquationsStateError as exc:
            print(f"ABORTED (validation) at day {run.day:.3f}: {exc!r}")
            return 4
        except RunError as exc:
            print(f"REFUSED: {exc}")
            return 2
        _finalize(run_dir, res, control)
        print(json.dumps(res, sort_keys=True))
        return 0

    return Resolved("held_suarez", cfg.experiment_id, cfg,
                    plan={"total_steps": cfg.total_steps, "duration_s": cfg.days * 86400.0,
                          "effective_truncation": cfg.retained_cut},
                    _summary=lambda: _checkpointed_summary(cfg), _execute=execute,
                    output_base=out)


def _prepare(resolved: Resolved, control: RunControl):
    """The run directory, checked against the record it holds (CPU only)."""
    from tropoi.run.experiment.record import prepare_run_directory
    return prepare_run_directory(resolved, resolved.output_base, control)[0]


def _record(run_dir, resolved: Resolved, control: RunControl, run) -> None:
    from tropoi.run.experiment.record import write_record
    write_record(run_dir, resolved, control, code=getattr(run, "code", None))


def _finished(run_dir, resolved: Resolved) -> bool:
    """Whether this experiment already left its capsule; says where."""
    from tropoi.run.finalize import completed_capsule
    capsule = completed_capsule(run_dir, "execution_sha256", resolved.execution_fingerprint())
    if capsule is not None:
        print(f"already completed: {capsule}")
    return capsule is not None


def _finalize(run_dir, res: dict, control: RunControl) -> None:
    if res["status"] == "completed" and not control.no_capsule:
        from tropoi.run.finalize import finalize_run
        res["capsule"] = str(finalize_run(run_dir,
                                          keep_intermediates=control.keep_intermediates))


def _until_day(control: RunControl) -> Optional[int]:
    return None if control.until is None else _whole_days(control.until)


def _wall(control: RunControl) -> Optional[float]:
    return None if control.max_wall_hours is None else control.max_wall_hours * 3600.0


def _checkpointed_summary(cfg) -> list:
    return [f"experiment: {cfg.experiment_id}",
            f"config sha256: {cfg.sha256()}",
            f"duration: {cfg.days} d at dt = {cfg.dt:g} s ({cfg.total_steps} steps)",
            f"resolution: l_max {cfg.l_max}, {cfg.nlat}x{cfg.nlon}",
            *([] if cfg.precision == "double" else
              [f"precision of the leapfrog steps: {cfg.precision} (experimental)"])]


# -- Radiative ---------------------------------------------------------------------------

_RADIATIVE_PROCESSES = ("longwave", "shortwave", "convection", "sensible", "drag", "sponge",
                        "boundary_layer")

#: Document names of the slab surface and initial-state keys, and the
#: radiative configuration's names for them.
_SLAB_KEYS = {"heat_capacity_j_m2_k": "heat_capacity", "albedo": "albedo",
              "emissivity": "emissivity", "initial_temperature_k": "initial_temperature"}
_INITIAL_KEYS = {"kind": "kind", "temperature_k": "temperature"}
_STOP_KEYS = {"kind": "kind", "limit_w_m2": "limit", "hold_orbits": "hold_orbits",
              "block_orbits": "block_orbits", "blocks": "blocks", "confidence": "confidence",
              "orbits": "orbits", "window_orbits": "window_orbits"}


#: Document names of a conductive surface's keys (``[surface]`` with
#: ``kind = "conductive"``) and the radiative configuration's names for them.
_CONDUCTIVE_KEYS = {"kind": "kind", "albedo": "albedo", "emissivity": "emissivity",
                    "geothermal_flux_w_m2": "geothermal_flux",
                    "initial_temperature_k": "initial_temperature", "mesh": "mesh",
                    "strata": "strata", "newton_max_iterations": "max_iterations"}
_MESH_KEYS = {"stratified": {"kind": "kind", "top_thickness_m": "top_thickness",
                             "max_stretch": "max_stretch"},
              "interfaces": {"kind": "kind", "interfaces_m": "interfaces"}}


def _conductive_surface(table: dict) -> dict:
    """A conductive substrate under the atmosphere: ``[surface]`` with
    ``kind = "conductive"``, its ``[[surface.strata]]`` (top to bottom, as
    for the airless model) and its cell faces ``surface.mesh``. Every key
    is required except ``newton_max_iterations`` (the substrate's Newton
    iteration limit, 50 unless given); nothing physical has a default."""
    out = _renamed(table, _CONDUCTIVE_KEYS, "surface")
    missing = sorted(set(_CONDUCTIVE_KEYS.values()) - set(out) - {"max_iterations"})
    if missing:
        names = {v: k for k, v in _CONDUCTIVE_KEYS.items()}
        raise DocumentError(f"surface (conductive): missing {[names[m] for m in missing]}")
    mesh = out["mesh"]
    if not isinstance(mesh, dict) or mesh.get("kind") not in _MESH_KEYS:
        raise DocumentError(f"surface.mesh: a table with kind one of {sorted(_MESH_KEYS)}")
    out["mesh"] = _renamed(mesh, _MESH_KEYS[mesh["kind"]], "surface.mesh")
    strata = out["strata"]
    if not isinstance(strata, list) or not strata:
        raise DocumentError("surface.strata: at least one [[surface.strata]] table")
    out["strata"] = [_stratum(d) for d in strata]
    for key in ("albedo", "emissivity", "geothermal_flux"):
        out[key] = _number(out[key])
    t0 = out["initial_temperature"]
    out["initial_temperature"] = ([_number(x) for x in t0] if isinstance(t0, list)
                                  else _number(t0))
    # numerical, not physical: stated in the configuration so that the
    # record shows it
    out["max_iterations"] = _count(out.get("max_iterations", 50))
    return out


def _renamed(table: dict, names: dict, section: str) -> dict:
    unknown = sorted(set(table) - set(names))
    if unknown:
        raise DocumentError(f"{section}: unknown keys {unknown} (known: {sorted(names)})")
    return {names[k]: v for k, v in table.items()}


def _process(r: Reader, path: str):
    """A process table, or None when the document switches it off
    (``physics.drag = false``) or leaves it out."""
    value = r.get(path)
    if value is False:
        return None
    if value is not None and not isinstance(value, dict):
        raise DocumentError(f"{path}: a table of the process's parameters, or false")
    return value


def _prepared_terrain(document: Document, r: Reader, kw: dict) -> Optional[pathlib.Path]:
    """The saved terrain ``[terrain]`` names (``kind = "prepared"``, ``path``),
    checked against the grid and truncation in ``kw``, whose
    ``terrain_digest`` it sets; None for a flat surface. A relative path is
    looked for from the current directory, then beside the documents the
    experiment is made of."""
    if not r.has("terrain") or r.get("terrain.kind", "flat") == "flat":
        return None
    if r.get("terrain.kind") != "prepared":
        raise DocumentError("terrain.kind: the radiative model takes 'flat' or 'prepared' "
                            "(a directory written by 'tropoi terrain prepare')")
    from tropoi.representation.archive.prepared_terrain import (
        PreparedTerrainError, is_prepared_terrain, load_prepared_terrain)
    path = r.get("terrain.path")
    if not isinstance(path, str):
        raise DocumentError("terrain.path: the directory of the prepared terrain")
    places = [pathlib.Path(path)] + [pathlib.Path(s["path"]).parent / path
                                     for s in reversed(document.sources)]
    found = next((p for p in places if is_prepared_terrain(p)), places[0])
    try:
        terrain = load_prepared_terrain(found)
    except PreparedTerrainError as exc:
        raise DocumentError(f"terrain.path: {exc}") from None
    if terrain.discretization.lmax != kw.get("l_max"):
        raise DocumentError(f"terrain.path: {found} was prepared for l_max "
                            f"{terrain.discretization.lmax}, the run has {kw.get('l_max')}")
    from tropoi.spatial.truncation import product_truncation_cut
    cut = kw.get("retained_truncation") or product_truncation_cut(kw["l_max"])
    if terrain.l_cut is None or terrain.l_cut > cut:
        raise DocumentError(f"terrain.path: {found} has band limit {terrain.l_cut}; the run "
                            f"retains degree {cut}, and what lies above it cannot be "
                            "balanced (tropoi terrain prepare --l-cut)")
    kw["terrain_digest"] = terrain.digest
    return found


def _radiative(document: Document, r: Reader) -> Resolved:
    from tropoi.run.radiative.config import RadiativeConfig
    kw: dict = {"experiment_id": _identity(document, r)}
    r.put(kw, "planet.radius_m", "radius", _number)
    omega = _angular_velocity(r)
    if omega is not None:
        kw["omega"] = omega
    r.put(kw, "planet.gravity_m_s2", "gravity", _number)
    gas = _gas(r)
    for name in ("gas_constant", "cp"):
        if name in gas:
            kw[name] = gas[name]
    r.put(kw, "atmosphere.reference_pressure_pa", "reference_pressure", _number)
    for name in ("l_max", "retained_truncation", "nlat", "nlon", "vertical"):
        r.put(kw, f"discretization.{name}", name)
    r.put(kw, "integration.step", "dt", duration_seconds)
    for name in ("t_ref", "raw_nu", "raw_alpha", "damping_scheme", "precision",
                 "hyperdiffusion_order"):
        r.put(kw, f"integration.{name}", name)
    r.put(kw, "integration.hyperdiffusion_efold", "hyperdiffusion_efold_days",
          lambda v: duration_in(v, "d"))
    for name in _RADIATIVE_PROCESSES:
        if r.has(f"physics.{name}"):
            kw[name] = _process(r, f"physics.{name}")
    if r.has("orbit"):
        if r.has("physics.insolation"):
            raise DocumentError("physics.insolation: the [orbit] section already states the "
                                "illumination; give one or the other")
        kw["insolation"] = _orbital_illumination(r)
    elif r.has("physics.insolation"):
        kw["insolation"] = _process(r, "physics.insolation")
    r.put(kw, "physics.internal_heat_flux_w_m2", "internal_heat_flux", _number)
    r.put(kw, "physics.frictional_heating", "frictional_heating", bool)
    r.put(kw, "physics.radiation_interval_steps", "radiation_interval", _count)
    r.put(kw, "physics.thermal_source", "thermal_source")
    if r.has("surface"):
        surface = r.get("surface")
        if isinstance(surface, dict) and surface.get("kind") == "conductive":
            kw["surface"] = _conductive_surface(surface)
        else:
            kw["surface"] = _renamed(surface, _SLAB_KEYS, "surface")
    terrain = _prepared_terrain(document, r, kw)
    initial = dict(r.get("initial", {}))
    for doc_key, name, conv in (("perturbation_wind_m_s", "perturbation_wind", _number),
                                ("perturbation_lmax", "perturbation_lmax", _count),
                                ("seed", "seed", _count)):
        if doc_key in initial:
            kw[name] = conv(initial.pop(doc_key))
    if initial:
        kw["initial"] = _renamed(initial, _INITIAL_KEYS, "initial")
    r.put(kw, "time.duration", "days", _whole_days)
    r.put(kw, "output.checkpoint_interval", "checkpoint_every_days", _whole_days)
    r.put(kw, "output.state_interval", "state_every_days", _whole_days)
    r.put(kw, "output.statistics_window", "mean_last_days", _whole_days)
    r.put(kw, "output.state_interval_steps", "state_every_steps", _count)
    r.put(kw, "output.radiation_interval_steps", "radiation_every_steps", _count)
    r.put(kw, "output.keep_checkpoints", "keep_checkpoints", _count)
    r.put(kw, "output.keep_final_checkpoint", "keep_final_checkpoint", _switch)
    r.put(kw, "output.radiation_steps", "radiation_steps", lambda v: [_count(s) for s in v])
    r.put(kw, "output.precision", "output_precision")
    r.put(kw, "output.ground", "save_ground", _switch)
    if r.has("time.stop"):
        stop = r.get("time.stop")
        kw["stop"] = None if stop is False else _renamed(stop, _STOP_KEYS, "time.stop")
    out = _output_directory(r)
    r.finish()
    try:
        cfg = RadiativeConfig(**kw)
    except TypeError as exc:
        raise DocumentError(f"radiative: {exc}") from None

    def execute(resolved: Resolved, control: RunControl) -> int:
        run_dir = _prepare(resolved, control)     # before the solver is imported
        if _finished(run_dir, resolved):
            return 0
        from tropoi.numerics.native.build import NativeLibraryUnavailable
        from tropoi.run.radiative.experiment import CheckpointError, RadiativeRun, RunError
        from tropoi.spatial.states.primitive_equations import PrimitiveEquationsStateError
        try:
            run = RadiativeRun(resolved.config, run_dir, allow_dirty=control.allow_dirty,
                               continue_from=control.continue_from,
                               fork_from=control.fork_from, terrain=terrain)
        except (RunError, CheckpointError, NativeLibraryUnavailable) as exc:
            print(f"REFUSED: {exc}")
            return 2
        _record(run_dir, resolved, control, run)
        from tropoi.run.continuation import ContinuationError
        try:
            res = run.run(_until_day(control), max_wall_seconds=_wall(control))
        except RunError as exc:
            print(f"REFUSED: {exc}")
            return 2
        except ContinuationError as exc:
            print(f"DIVERGED at day {run.day:.3f}: {exc}")
            return 5
        except PrimitiveEquationsStateError as exc:
            print(f"ABORTED (validation) at day {run.day:.3f}: {exc!r}")
            return 4
        _finalize(run_dir, res, control)
        print(json.dumps(res, sort_keys=True))
        return 0

    return Resolved("radiative", cfg.experiment_id, cfg,
                    plan={"total_steps": cfg.total_steps, "duration_s": cfg.days * 86400.0},
                    _summary=lambda: _checkpointed_summary(cfg) + (
                        [] if cfg.boundary_layer is None else
                        [f"boundary layer: {cfg.boundary_layer.get('scheme', 'fhz06')} "
                         "(experimental, derived for Earth)"]),
                    _execute=execute, output_base=out)


# -- Airless -----------------------------------------------------------------------------

#: A constant-property stratum stated by its volumetric heat capacity and
#: either its thermal inertia or its conductivity (``Stratum.volumetric``).
_VOLUMETRIC_KEYS = {"name", "bottom", "volumetric_heat_capacity_j_m3_k",
                    "thermal_inertia_si", "conductivity_w_m_k", "source"}


def _stratum(d: dict) -> dict:
    """A ``[[surface.strata]]`` entry in ``Stratum.to_dict`` form. TOML has
    no null, so an open heat-capacity validity bound is written
    ``heat_capacity_range = {min = ...}``.

    A constant-property stratum may instead be stated as a material table
    states it: ``volumetric_heat_capacity_j_m3_k`` C and one of
    ``thermal_inertia_si`` I (J m^-2 K^-1 s^-1/2) or ``conductivity_w_m_k``
    k, with k = I^2 / C derived from the inertia (only rho c_p = C enters
    conduction; ``Stratum.volumetric``)."""
    d = dict(d)
    if "volumetric_heat_capacity_j_m3_k" in d:
        from tropoi.physics.materials import Stratum
        unknown = sorted(set(d) - _VOLUMETRIC_KEYS)
        if unknown:
            raise DocumentError(f"surface.strata: unknown keys {unknown} for a stratum given "
                                f"by its volumetric heat capacity (known: "
                                f"{sorted(_VOLUMETRIC_KEYS)})")
        given = [k for k in ("thermal_inertia_si", "conductivity_w_m_k") if k in d]
        if len(given) != 1 or "bottom" not in d:
            raise DocumentError("surface.strata: give bottom and exactly one of "
                                "thermal_inertia_si or conductivity_w_m_k")
        cap = _number(d["volumetric_heat_capacity_j_m3_k"])
        k = (_number(d["thermal_inertia_si"]) ** 2 / cap if given[0] == "thermal_inertia_si"
             else _number(d["conductivity_w_m_k"]))
        try:
            return Stratum.volumetric(_number(d["bottom"]), cap, k,
                                      name=d.get("name", "constant"),
                                      source=d.get("source", "")).to_dict()
        except ValueError as exc:
            raise DocumentError(f"surface.strata: {exc}") from None
    rng = d.get("heat_capacity_range")
    if isinstance(rng, dict):
        unknown = set(rng) - {"min", "max"}
        if unknown:
            raise DocumentError(f"heat_capacity_range: unknown keys {sorted(unknown)}")
        d["heat_capacity_range"] = [rng.get("min"), rng.get("max")]
    return d


def _airless(document: Document, r: Reader) -> Resolved:
    from tropoi.run.airless.config import AirlessConfig
    kw: dict = {"experiment_id": _identity(document, r)}
    r.put(kw, "planet.radius_m", "radius_m", _number)
    kw["illumination"] = _orbital_illumination(r)
    kw["strata"] = tuple(_stratum(s) for s in r.get("surface.strata", []))
    r.put(kw, "surface.albedo", "albedo", _number)
    r.put(kw, "surface.emissivity", "emissivity", _number)
    r.put(kw, "surface.geothermal_flux_w_m2", "geothermal_flux", _number)
    r.put(kw, "initial.temperature_k", "initial_temperature", _number)
    if r.has("discretization.columns"):
        kw["columns"] = _columns(r.get("discretization.columns"))
    vertical: dict = {}
    r.put(vertical, "discretization.top_thickness_m", "top_thickness", _number)
    r.put(vertical, "discretization.max_stretch", "max_stretch", _number)
    kw["vertical"] = vertical
    orbits = r.get("time.cycle_orbits", convert=_number)
    if orbits is None:
        raise DocumentError("time.cycle_orbits: the illumination cycle, in orbits (an exact "
                            "recurrence period of the geometry for a periodic run)")
    kw["cycle_s"] = orbits * kw["illumination"]["period"]
    r.put(kw, "integration.steps_per_cycle", "cycle_steps", _count)
    kw["spinup_cycle_steps"] = r.get("integration.spinup_steps_per_cycle", convert=_count)
    kw["periodicity"] = dict(r.get("termination.periodicity", {}))
    output: dict = {}
    for name in ("surface_samples", "profile_samples", "every_step_profiles"):
        r.put(output, f"output.{name}", name)
    kw["output"] = output
    kw["provenance"] = dict(r.get("provenance", {}))
    transient = r.get("time.duration", convert=duration_seconds)
    out = _output_directory(r)
    r.finish()
    try:
        cfg = AirlessConfig(**kw)
    except TypeError as exc:
        raise DocumentError(f"airless: {exc}") from None
    # The execution specification: periodic, or a transient of a whole number
    # of steps. A requested duration is met by the first step reaching it
    # (transient_steps), so durations that give the same step count are the
    # same execution; what was asked for is provenance (the record, and the
    # transient's own events), not identity.
    execution: dict = {"mode": "periodic"}
    request = None
    if transient is not None:
        from tropoi.run.airless.experiment import transient_steps
        steps, request = transient_steps(cfg, duration_s=transient)
        execution = {"mode": "transient", "steps": steps}
    plan: dict = {**execution, "dt_s": cfg.dt}
    if request is not None:
        plan["transient_request"] = request

    def execute(resolved: Resolved, control: RunControl) -> int:
        if control.until is not None:
            raise DocumentError("--until does not apply to airless runs: a transient stops "
                                "at time.duration, a periodic run when it is periodic")
        run_dir = _prepare(resolved, control)     # before the solver is imported
        from tropoi.run.airless.experiment import AirlessRun
        from tropoi.run.execution import ExecutionError, resolve_backend
        try:
            backend = resolve_backend()
        except ExecutionError as exc:
            print(f"error: {exc}")
            return 2
        run = AirlessRun(resolved.config, run_dir, workers=control.workers, backend=backend,
                         allow_dirty=control.allow_dirty)
        _record(run_dir, resolved, control, run)
        if resolved.execution["mode"] == "transient":
            result = run.run_transient(resolved.execution["steps"], request=request)
        else:
            result = run.run(max_wall_s=_wall(control))
        print(json.dumps(result, indent=1))
        return 0

    return Resolved("airless", cfg.experiment_id, cfg, plan=plan, execution=execution,
                    output_base=out,
                    _summary=lambda: [f"experiment: {cfg.experiment_id}",
                                      f"config sha256: {cfg.sha256()}",
                                      f"cycle: {cfg.cycle_s:.6g} s in {cfg.cycle_steps} steps "
                                      f"(dt = {cfg.dt:.6g} s)",
                                      f"run: {plan['mode']}"
                                      + (f", {plan['steps']} steps" if "steps" in plan else "")],
                    _execute=execute)


_RESOLVERS = {"bve": lambda d, r: _flag_core("bve", d, r),
              "swe": lambda d, r: _flag_core("swe", d, r),
              "pe": lambda d, r: _flag_core("pe", d, r),
              "held_suarez": _held_suarez, "radiative": _radiative, "airless": _airless}


def resolve_document(document: Document) -> Resolved:
    """The model's resolved experiment for a merged document (CPU only)."""
    model = document.content.get("model")
    if model not in _RESOLVERS:
        raise DocumentError(f"unknown model {model!r} (known: {', '.join(MODELS)})")
    reader = Reader(document.content, model)
    try:
        resolved = _RESOLVERS[model](document, reader)
    except DocumentError:
        raise
    except ValueError as exc:   # the configuration classes' own validation
        raise DocumentError(f"{document.name}: {exc}") from None
    resolved.document = document
    if resolved.output_base is not None:
        resolved.plan["run_directory"] = str(resolved.run_directory())
    return resolved
