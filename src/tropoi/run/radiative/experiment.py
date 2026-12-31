"""Radiative–dynamical experiment driver: fixed-dt semi-implicit run with
column physics, hash-verified checkpoints, exact resume and an energy budget.

Run directory layout::

    config.json        frozen configuration (+ config_sha256), code identity,
                       the initial-state record
    events.jsonl       created / resumed / continued / forked / checkpoint / completed /
                       aborted / diverged
    checkpoints/       stepper levels + surface temperature + held radiative
                       fluxes and their schedule + accumulators
    states/            the initial state and the scheduled ones:
                       state-d<day>.npy (and surface-d<day>.npy; with a
                       conductive surface also substrate-d<day>.npy, the
                       (L, npts) cell temperatures in K)
    samples/           what the capsule keeps beside the states: the substrate
                       and skin anomalies as the model holds them
                       (substrate_anomaly-*, surface_anomaly-*), and the
                       interface fluxes (radiation-s<step>.npy, one plane per
                       name in radiation.json)
    terrain/           the prepared terrain, for a run over one
    series.json        daily scalars: energy, budget, fluxes, extrema
    means.npz          time-mean zonal means over the averaging window
    parent.json        a continuation only: the parent checkpoint and the
                       basis on which it was admitted (tropoi.run.continuation)
    fork.json          a fork only: the checkpoint this new trajectory
                       started from (tropoi.run.fork)
    verification.json  a continuation only: which of the parent's outputs
                       were reproduced bit for bit, or the first difference

A completed run becomes one ``.trop`` file (:mod:`tropoi.run.finalize`) when
it was started from a command line; this class leaves the directory.

Day d's records belong to step ``cfg.step_at(d * 86400 s)``, the first step
that reaches the end of the day, at model time ``step_at(d * 86400 s) * dt``
(:mod:`tropoi.temporal.schedule`); ``series.json`` carries it as
``seconds``. It exceeds d * 86400 s by less than one step when ``dt`` does
not divide a day. A step longer than a day is recorded once, as the last
day it completes, so the recorded days need not be consecutive. Checkpoints hold everything the step needs,
the radiation schedule included, so a resumed run continues the
uninterrupted one exactly whatever ``dt`` and ``radiation_interval`` are.

The daily energy record is what makes the coupling checkable. For each day

    residual = d(total energy)/dt - column_energy_tendency

where the first term is the change of :func:`tropoi.temporal.column_coupling.
global_energy` over the day and the second the time-mean flux-implied
tendency accumulated by the coupling. The residual is the energy the
numerics add or remove (hyperdiffusion, drag, time filter, spectral
truncation of the heating); it is reported, never corrected.

With a conductive surface the substrate is checked the same way, every
day: ``substrate_energy_residual`` is the change of its stored enthalpy
over the day minus the time-mean fluxes it absorbed, from the air above
(``surface_net``) and the geothermal flux through its base
(``substrate_geothermal``), and ``system_energy_residual`` that of
atmosphere plus substrate minus what crossed the top of the atmosphere, the
interior flux and the geothermal flux
(``column_energy_tendency + surface_net + substrate_geothermal``). The substrate's Newton
statistics and temperature extremes over the day are recorded beside them.
"""
from __future__ import annotations

import io
import json
import pathlib
import time
from typing import Any, Callable, Optional

import numpy as np

from tropoi.run.held_suarez.checkpoint import (CheckpointError, atomic_write_bytes,
                                               list_checkpoints, prune_checkpoints,
                                               read_checkpoint, write_checkpoint)
from tropoi.run.held_suarez.experiment import (RunError, _now, code_identity,
                                               transform_identity,
                                               stored_transform_identity,
                                               daily_sample, environment_identity)
from tropoi.run.invocation import invocation
from tropoi.run.radiative.config import DAY_SECONDS, RadiativeConfig
from tropoi.run.radiative.equilibrium import SUPERSEDED
from tropoi.run.continuation import (PARENT_RECORD, ContinuationError, ParentCheckpoint,
                                     ReferenceComparison)
from tropoi.run.fork import FORK_RECORD, ForkCheckpoint, checkpoint_sha256, load_fork

__all__ = ["RadiativeRun", "RunError", "CheckpointError", "coupling_state",
           "ground_energy_residuals"]

#: Averaged over each orbit while a stopping rule is set.
_ORBIT_FIELDS = ("toa_net_down", "olr", "absorbed_stellar", "surface_net")
_MEAN_FIELDS = ("u", "v", "T", "usvs", "vsTs")
_BUDGET_FIELDS = ("toa_net_down", "olr", "absorbed_stellar", "bottom_net_down", "sensible",
                  "interior", "column_energy_tendency", "surface_net")
#: Rates and residuals of the interval that ends at a sample: a run's first
#: sample has none, so these series start at the second.
_INTERVAL_FIELDS = ("energy_rate", "energy_residual", "substrate_energy_rate",
                    "substrate_energy_residual", "system_energy_residual")


def ground_energy_residuals(atmosphere_rate: float, substrate_rate: float,
                            budget: dict) -> tuple[float, float]:
    """(substrate, system) energy residuals in W m^-2 over a sample interval.

    ``atmosphere_rate`` and ``substrate_rate`` are the area-mean rates of
    change of the stored energies over the interval; ``budget`` holds the
    coupling's time means over it. The ground gains what it took from the
    air (``surface_net``) and the geothermal flux through its base
    (``substrate_geothermal``); atmosphere and ground together gain what
    crossed the top and the interior flux (``column_energy_tendency +
    surface_net``) plus that geothermal flux."""
    geothermal = budget["substrate_geothermal"]
    substrate = substrate_rate - budget["surface_net"] - geothermal
    system = (atmosphere_rate + substrate_rate - budget["column_energy_tendency"]
              - budget["surface_net"] - geothermal)
    return substrate, system


def coupling_state(meta: dict, arrays: dict) -> dict:
    """The ``ColumnPhysicsCoupling.load_state_dict`` argument stored in a
    checkpoint's metadata and arrays. A checkpoint written before the
    radiation schedule was saved yields none, and the coupling restarts
    the schedule as it always did."""
    c = dict(meta["coupling"] or {})
    c["surface_temperature"] = arrays.get("surface_temperature")
    for name in ("substrate_anomaly", "substrate_surface_anomaly"):
        if name in arrays:
            c[name] = arrays[name]
    if "radiation_calls" in c:
        held = c.pop("radiation_held")
        c["radiation"] = {"calls": c.pop("radiation_calls"),
                          "fluxes": None if held is None else
                          {name: arrays.get(f"radiation_{name}") for name in held}}
    return c


def single_precision(array: np.ndarray) -> np.ndarray:
    """A 64-bit floating-point array as 32-bit; any other array as it is."""
    narrower = {"f": np.float32, "c": np.complex64}.get(array.dtype.kind)
    return array if narrower is None else array.astype(narrower, copy=False)


class RadiativeRun:
    """One experiment directory. Construction creates or resumes; ``run``
    advances. ``physics=False`` runs the same numerics adiabatically (the
    control that measures the dynamical core's own energy error)."""

    def __init__(self, cfg: RadiativeConfig, run_dir, *, physics: bool = True,
                 allow_dirty: bool = False, log: Callable[[str], None] = print,
                 continue_from=None, fork_from=None, terrain=None):
        import cupy as cp
        from tropoi.run.radiative.model import (build_boundary_layer, build_model,
                                                build_physics, build_stepper, initial_state)
        from tropoi.spatial.states.primitive_equations import PrimitiveEquationsState
        from tropoi.temporal.column_coupling import ColumnPhysicsCoupling

        self.cfg = cfg
        self.run_dir = pathlib.Path(run_dir)
        self.log = log
        self.with_physics = bool(physics)
        self.code = code_identity()
        self.config_sha256 = cfg.sha256()
        if not allow_dirty and (self.code.get("git_commit") is None or self.code.get("git_dirty")):
            raise RunError("refusing to run from an unidentified or modified source tree "
                           "(pass allow_dirty for development runs)")
        if (cfg.stop or {}).get("kind") == SUPERSEDED:
            raise RunError(f"time.stop: {SUPERSEDED!r} is only read in the records of finished "
                           "runs; use 'toa_balance'")
        rd = self.run_dir
        rd.mkdir(parents=True, exist_ok=True)
        cfg_file = rd / "config.json"
        if cfg_file.exists():
            stored = json.loads(cfg_file.read_text(encoding="utf-8"))
            if (stored.get("config_sha256") != self.config_sha256
                    or stored.get("physics") != self.with_physics):
                raise RunError(f"{rd} holds a different experiment "
                               f"({stored.get('config_sha256')}); refusing to mix")

        topography_lm = self._keep_terrain(terrain)
        self.model = build_model(cfg, topography_lm)
        model = self.model

        def validator(y):
            model.validate_state(PrimitiveEquationsState(y), context="(RK4 startup stage)")

        found = list_checkpoints(rd / "checkpoints")
        # A continuation (tropoi.run.continuation): a new directory that
        # starts from another run's checkpoint and compares what it writes
        # with that run's outputs.
        self.parent: Optional[ParentCheckpoint] = None
        if fork_from is not None and continue_from is not None:
            raise RunError("a run either continues a checkpoint or forks from it")
        try:
            self._admit_fork(fork_from, resuming=bool(cfg_file.exists() and found),
                             allow_dirty=allow_dirty)
            self.reference = ReferenceComparison.load(rd)
            if self.reference is not None and cfg_file.exists() and found:
                # resuming a continuation: a verified replay is held to its
                # parent's environment again, not only when it was admitted,
                # and a same-commit one to that commit and a clean tree
                self.reference.check_environment(environment_identity())
                self.reference.check_code(self.code)
            if continue_from is not None:
                given = pathlib.Path(continue_from).resolve()
                if cfg_file.exists() and found:
                    if self.reference is None or \
                            pathlib.Path(self.reference.parent["checkpoint"]) != given:
                        raise RunError(f"{rd} already holds a run that was not continued "
                                       f"from {continue_from}; choose another --out")
                else:
                    self.parent = ParentCheckpoint(given, cfg.to_dict(),
                                                   physics=self.with_physics, code=self.code,
                                                   environment=environment_identity(),
                                                   allow_dirty=allow_dirty)
                    if self.parent.run_dir == rd.resolve():
                        raise RunError("a run cannot continue from its own checkpoint into "
                                       "its own directory; rerun without --continue-from "
                                       "to resume it, or choose another --out")
        except ContinuationError as exc:
            raise RunError(str(exc)) from None
        x0, surface_t, info = (None, None, None)
        if not (cfg_file.exists() and found) and self.parent is None:
            x0, surface_t, info = initial_state(cfg, topography_lm)
        self.coupling = None
        if self.with_physics:
            physics_obj = build_physics(cfg)
            ts0 = None
            from tropoi.physics.surface import ConductiveSurface
            if physics_obj.surface is not None and not isinstance(physics_obj.surface,
                                                                  ConductiveSurface):
                npts = int(model.grid.n_points)
                ts0 = cp.full(npts, 280.0 if surface_t is None else float(surface_t))
            self.coupling = ColumnPhysicsCoupling(model, physics_obj, cfg.dt,
                                                  surface_temperature=ts0)
        self.boundary_layer = build_boundary_layer(cfg, model, self.coupling)
        self.stepper = build_stepper(cfg, model, self.coupling,
                                     boundary_layer=self.boundary_layer,
                                     stage_validator=validator)
        self.series: dict[str, list] = {}
        self._sums = None
        self._count = 0
        self._energy_prev: Optional[dict] = None
        self._substrate_prev: Optional[float] = None
        self._sample_step = 0                   # step of the previous sample
        self._radiation_first_state = 0         # ParentCheckpoint.radiation_first_state
        # the orbit means the stopping rule reads: complete orbits, the flux
        # integrals (J m^-2) and time (s) of the current one, and the decision
        self._orbits: list[dict] = []
        self._orbit_sums = {k: 0.0 for k in _ORBIT_FIELDS}
        self._orbit_time = 0.0
        self._stopped: Optional[dict] = None
        if cfg_file.exists() and found:
            self._resume(found[-1][1])
        elif isinstance(self.parent, ForkCheckpoint):
            self._start_fork(cfg_file)
        elif self.parent is not None:
            record = self.parent.record()
            atomic_write_bytes(rd / PARENT_RECORD,
                               json.dumps(record, indent=1, sort_keys=True).encode())
            self._write_config(cfg_file, {"kind": "continued", "parent": record})
            self.reference = ReferenceComparison(
                rd, record, required=self.parent.basis == "verified-replay")
            self._resume(self.parent.path, parent=self.parent)
            self._write_start_state()
            # the run's own first checkpoint: the parent's, rewritten under
            # this configuration and code, and compared with it
            self._write_checkpoint()
        else:
            self.stepper.initialize(x0, 0.0)
            self._write_config(cfg_file, info)
            self._event("created", day=0, step=0, environment=environment_identity())
            self._sample(0)
            # before the first checkpoint, so that no resumable directory
            # lacks the initial state
            self._write_states("d00000")
            if cfg.radiation_steps and 0 in cfg.radiation_steps and self.coupling is not None:
                self._write_radiation()
            self._write_checkpoint()

    def _keep_terrain(self, source) -> Optional[np.ndarray]:
        """The elevation coefficients of the configured terrain, or None.
        The run directory's own copy (``terrain/``) is the one used; it is
        made from ``source`` when the directory does not hold it yet."""
        digest = self.cfg.terrain_digest
        if digest is None:
            return None
        from tropoi.representation.archive.prepared_terrain import (
            PreparedTerrainError, is_prepared_terrain, load_prepared_terrain,
            save_prepared_terrain)
        kept = self.run_dir / "terrain"
        try:
            if not is_prepared_terrain(kept):
                if source is None:
                    raise RunError(f"the terrain {digest} of this configuration was not given")
                save_prepared_terrain(load_prepared_terrain(source), kept)
            terrain = load_prepared_terrain(kept)
        except PreparedTerrainError as exc:
            raise RunError(f"terrain: {exc}") from None
        if terrain.digest != digest:
            raise RunError(f"{kept} holds {terrain.digest}, the configuration names {digest}")
        return terrain.topography_lm

    def _write_start_state(self) -> None:
        """The state a continuation or a fork starts from, named as the
        parent names the same step."""
        day = self._days_reached(self.step)
        self._write_states(f"d{day:05d}" if self.cfg.step_at(day * DAY_SECONDS) == self.step
                           else f"s{self.step:07d}")

    def _admit_fork(self, fork_from, *, resuming: bool, allow_dirty: bool) -> None:
        """Verify the checkpoint a new fork starts from (``self.parent``), or
        that the fork being resumed is the one asked for."""
        record = load_fork(self.run_dir)
        if resuming:
            if record is None:
                initial = json.loads((self.run_dir / "config.json").read_text(
                    encoding="utf-8")).get("initial_state") or {}
                if fork_from is not None or initial.get("kind") == "forked":
                    raise RunError(f"{self.run_dir} holds no complete fork; choose another --out")
            elif fork_from is not None and \
                    checkpoint_sha256(fork_from) != record["checkpoint_sha256"]:
                raise RunError(f"{self.run_dir} was forked from another checkpoint "
                               f"({record['checkpoint_sha256']}); choose another --out")
        elif fork_from is not None:
            self.parent = ForkCheckpoint(fork_from, self.cfg.to_dict(),
                                         physics=self.with_physics, code=self.code,
                                         environment=environment_identity(),
                                         allow_dirty=allow_dirty)
            if self.parent.step >= self.cfg.total_steps:
                raise RunError(f"{fork_from} is at step {self.parent.step} and this run ends at "
                               f"step {self.cfg.total_steps}, so there is nothing to run; set "
                               "a longer time.duration")
            if self.parent.run_dir == self.run_dir.resolve():
                raise RunError("a run cannot fork into its own directory; choose another --out")

    def _start_fork(self, cfg_file: pathlib.Path) -> None:
        """Start a new trajectory from ``self.parent``. ``fork.json`` is
        written last: its presence says that the whole restart state of the
        parent was found again in the fork's first checkpoint."""
        record = self.parent.record()
        mine = transform_identity(self.model)
        record["transform"] = mine
        record["parent_transform"] = stored_transform_identity(self.parent.meta, mine)
        self._write_config(cfg_file, {"kind": "forked", "parent": record})
        self._resume(self.parent.path, parent=self.parent)
        self._write_start_state()
        try:
            # verified before retention, which may keep no checkpoint
            record["not_in_parent"] = self.parent.check_start(
                *read_checkpoint(self._write_checkpoint(prune=False)))
        except ContinuationError as exc:
            raise RunError(str(exc)) from None
        prune_checkpoints(self.run_dir / "checkpoints", self.cfg.keep_checkpoints)
        atomic_write_bytes(self.run_dir / FORK_RECORD,
                           json.dumps(record, indent=1, sort_keys=True).encode())

    def _write_config(self, cfg_file: pathlib.Path, initial: Any) -> None:
        from tropoi.physics.species import dataset_identities
        doc = {"config": self.cfg.to_dict(), "config_sha256": self.config_sha256,
               "physics": self.with_physics, "code": self.code, "created": _now(),
               "initial_state": initial, "invocation": invocation(),
               # Which packaged physics datasets produced this run
               # (descriptive provenance; never part of config_sha256).
               "physics_datasets": dataset_identities()}
        radiation = getattr(getattr(self.coupling, "physics", None), "radiation", None)
        if radiation is not None:
            # which implementation and build solves the radiative transfer
            # (descriptive provenance; never part of config_sha256)
            doc["radiation_implementation"] = radiation.describe("cupy")
        atomic_write_bytes(cfg_file, json.dumps(doc, indent=2, sort_keys=True).encode())

    # -- bookkeeping ----------------------------------------------------
    def _event(self, event: str, **fields) -> None:
        with open(self.run_dir / "events.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"event": event, "time": _now(), **fields}, sort_keys=True) + "\n")

    @property
    def step(self) -> int:
        return self.stepper.step_count

    @property
    def day(self) -> float:
        """Model time in days of 86400 s."""
        return self.step * self.cfg.dt / DAY_SECONDS

    def _days_reached(self, step: int, start: int = 0) -> int:
        """The last day whose report is due by ``step`` (searching up from
        ``start``, a day already known to be reached)."""
        from tropoi.temporal.schedule import last_report
        return last_report(step, self.cfg.dt, DAY_SECONDS, start)

    def _mean_window_start(self) -> int:
        last = self.cfg.mean_last_days
        return self.cfg.days - last if last > 0 else self.cfg.days // 2

    def _sample(self, day: int) -> None:
        from tropoi.temporal.column_coupling import global_energy
        cfg = self.cfg
        s = daily_sample(self.model, self.stepper.state, self.stepper.x_prev)
        energy = global_energy(self.model, self.stepper.state, cfg.gravity)
        row: dict[str, Any] = {"day": day, "seconds": self.step * cfg.dt,
                               "max_abs_u": s["max_abs_u"], "t_min": s["t_min"],
                               "t_max": s["t_max"], "mean_ps": s["mean_ps"],
                               "comp_mode": s["comp_mode"],
                               **{f"energy_{k}": v for k, v in energy.items()}}
        budget = None
        if self.coupling is not None:
            budget = self.coupling.budget_means(reset=True)
            for k in _BUDGET_FIELDS:
                row[k] = budget[k]
            ts = self.coupling.surface_temperature
            if ts is not None:
                row["mean_surface_temperature"] = float((self.coupling.weights * ts).sum())
            if self.coupling.substrate_state is not None:
                e_sub = self.coupling.substrate_energy()
                row["substrate_energy"] = e_sub
                row.update({f"substrate_{k}": v for k, v in
                            self.coupling.substrate_extremes_since_reset(reset=True).items()})
                row["substrate_energy_tendency"] = budget["substrate_energy_tendency"]
                row["substrate_geothermal"] = budget["substrate_geothermal"]
                row["substrate_newton_residual"] = budget["substrate_residual"]
            # lowest-full-level wind speed: an upper bound on |u| there
            row["max_wind_bottom"] = float(
                self.coupling._lowest_wind_speed(self.stepper.state).max())
        if self.boundary_layer is not None:
            bl = self.boundary_layer.budget_means(reset=True)
            row["bl_kinetic_sink"] = bl["kinetic_sink"]
            row["bl_max_depth"] = bl["max_depth"]
        if self._energy_prev is not None:
            elapsed = (self.step - self._sample_step) * cfg.dt
            rate = (energy["total"] - self._energy_prev["total"]) / elapsed
            row["energy_rate"] = rate
            row["energy_residual"] = rate - (budget["column_energy_tendency"] if budget else 0.0)
            if "substrate_energy" in row and self._substrate_prev is not None:
                sub_rate = (row["substrate_energy"] - self._substrate_prev) / elapsed
                row["substrate_energy_rate"] = sub_rate
                (row["substrate_energy_residual"],
                 row["system_energy_residual"]) = ground_energy_residuals(rate, sub_rate, budget)
        self._energy_prev = energy
        if "substrate_energy" in row:
            self._substrate_prev = row["substrate_energy"]
        self._sample_step = self.step
        earlier = len(self.series.get("day", ()))
        for k, v in row.items():
            if k not in self.series:
                # a quantity the forked parent's code did not record is
                # null there; the first interval ends at the second sample
                first = earlier == 1 and k in _INTERVAL_FIELDS
                self.series[k] = [] if first else [None] * earlier
            self.series[k].append(v)
        for k in set(self.series) - set(row):
            self.series[k].append(None)         # only a forked parent recorded it
        if day > self._mean_window_start():
            if self._sums is None:
                self._sums = {k: np.zeros_like(s[k]) for k in _MEAN_FIELDS}
            for k in _MEAN_FIELDS:
                self._sums[k] += s[k]
            self._count += 1

    def _arrays(self, c: Optional[dict]) -> dict[str, np.ndarray]:
        """``c``: the coupling's ``state_dict()``, None without a coupling."""
        import cupy as cp
        sd = self.stepper.state_dict()
        arrays = {"x_curr": cp.asnumpy(sd["x_curr"])}
        if sd["x_prev"] is not None:
            arrays["x_prev"] = cp.asnumpy(sd["x_prev"])
        if c is not None:
            if c["surface_temperature"] is not None:
                arrays["surface_temperature"] = c["surface_temperature"]
            for name in ("substrate_anomaly", "substrate_surface_anomaly"):
                if c.get(name) is not None:
                    arrays[name] = c[name]
            for name, v in (c["radiation"]["fluxes"] or {}).items():
                if v is not None:
                    arrays[f"radiation_{name}"] = v
        if self._sums is not None:
            for k, v in self._sums.items():
                arrays[f"sum_{k}"] = v
        return arrays

    def _write_checkpoint(self, *, prune: bool = True) -> pathlib.Path:
        sd = self.stepper.state_dict()
        sd.pop("x_curr")
        sd.pop("x_prev")
        coupling = None
        c = None if self.coupling is None else self.coupling.state_dict()
        if c is not None:
            fluxes = c["radiation"]["fluxes"]
            coupling = {"budget_time": c["budget_time"], "budget": c["budget"],
                        "radiation_calls": c["radiation"]["calls"],
                        "radiation_held": None if fluxes is None else sorted(fluxes)}
            if "substrate_extremes" in c:
                coupling["substrate_extremes"] = c["substrate_extremes"]
        bl_state = None if self.boundary_layer is None else self.boundary_layer.state_dict()
        meta = {"day": self.day, "stepper": sd, "coupling": coupling,
                "sample_step": self._sample_step,
                "boundary_layer": bl_state, "count": self._count,
                "series": self.series, "energy_prev": self._energy_prev,
                "substrate_prev": self._substrate_prev,
                "radiation_first_state": self._radiation_first_state,
                "config_sha256": self.config_sha256, "code": self.code,
                "environment": environment_identity(),
                "transform": transform_identity(self.model)}
        arrays = self._arrays(c)
        if self.cfg.stop is not None:
            meta["orbits"] = {"complete": self._orbits, "sums": self._orbit_sums,
                              "time": self._orbit_time, "stopped": self._stopped}
        # the records a restart needs, so that this one file is enough for it
        records = ((n, self.run_dir / n) for n in ("config.json", "experiment.json"))
        meta["run"] = {n: json.loads(p.read_text(encoding="utf-8"))
                       for n, p in records if p.is_file()}
        path = write_checkpoint(self.run_dir / "checkpoints", self.step, arrays, meta)
        if prune:
            prune_checkpoints(self.run_dir / "checkpoints", self.cfg.keep_checkpoints)
        series = json.dumps(self.series, sort_keys=True).encode()
        atomic_write_bytes(self.run_dir / "series.json", series)
        means = self._write_means()
        self._event("checkpoint", day=self.day, step=self.step, file=path.name)
        if self.reference is not None:
            self.reference.checkpoint(self.step, arrays, meta)
            if self.step == self.reference.last:
                self.reference.final("series.json", series)
                self.reference.final("means.npz", means)
        return path

    def _write_means(self) -> bytes:
        grid, sigma = self.model.grid, self.model.sigma
        doc = {"lat": np.degrees(np.asarray(grid._latitudes_np)),
               "sigma": sigma.full_levels_array(), "sigma_interfaces": sigma.interfaces_array(),
               "gauss_weights": np.asarray(grid._gl_weights) / 2.0, "count": self._count,
               "reference_pressure": self.cfg.reference_pressure}
        if self._sums is not None and self._count:
            doc.update({k: v / self._count for k, v in self._sums.items()})
        if self.cfg.output_precision == "single":
            doc = {k: single_precision(np.asarray(v)) for k, v in doc.items()}
        buf = io.BytesIO()
        np.savez(buf, **doc)
        atomic_write_bytes(self.run_dir / "means.npz", buf.getvalue())
        return buf.getvalue()

    def _resume(self, path: pathlib.Path, *, parent: Optional[ParentCheckpoint] = None) -> None:
        """Load a checkpoint: this run's own, or with ``parent`` the verified
        checkpoint of the run being continued or forked (its configuration and code
        were checked by :class:`ParentCheckpoint`). A fork takes the state and
        its time from the parent and the numerics from this run."""
        import cupy as cp
        fork = parent if isinstance(parent, ForkCheckpoint) else None
        if parent is not None:
            arrays, meta = (parent.arrays if fork is None else fork.start_arrays()), parent.meta
        else:
            arrays, meta = read_checkpoint(path)
            if meta.get("config_sha256") != self.config_sha256:
                raise RunError(f"{path}: checkpoint belongs to another configuration")
            if meta["code"].get("git_commit") != self.code.get("git_commit"):
                raise RunError(f"{path}: written by commit {meta['code'].get('git_commit')}, "
                               f"this code is {self.code.get('git_commit')}; start a new "
                               "experiment")
        transform = transform_identity(self.model)
        stored_transform = stored_transform_identity(meta, transform)
        if fork is None and stored_transform is not None and stored_transform != transform:
            raise RunError(
                f"{path}: written with transform {stored_transform}, this run resolves "
                f"{transform}. The two evaluators of the basis agree only to round-off, so "
                "resuming across them would mix numerics mid-experiment. Start a new "
                "experiment, or set TROPOI_SH_BACKEND back to "
                f"{stored_transform.get('transform_backend')!r}.")
        sd = dict(meta["stepper"])
        if fork is not None:
            sd = {**self.stepper.state_dict(),
                  **{k: sd[k] for k in ("scheme", "dt", "t", "step")}}
        sd["x_curr"] = cp.asarray(arrays["x_curr"])
        sd["x_prev"] = cp.asarray(arrays["x_prev"]) if "x_prev" in arrays else None
        try:
            self.stepper.load_state_dict(sd)
        except ValueError as exc:
            raise RunError(f"{path}: incompatible stepper state: {exc}") from exc
        if self.coupling is not None:
            c = coupling_state(meta, arrays)
            if fork is not None and fork.modified:
                # the schedule goes on, and the first step computes the fluxes
                c.update(budget_time=0.0, budget={}, substrate_extremes=None,
                         radiation={"calls": meta["coupling"].get("radiation_calls", sd["step"]),
                                    "fluxes": None})
            self.coupling.load_state_dict(c)
        if self.boundary_layer is not None and not (fork is not None and fork.modified):
            self.boundary_layer.load_state_dict(meta.get("boundary_layer") or {})
        self.series = {k: list(v) for k, v in meta["series"].items()}
        if "day" in self.series and "seconds" not in self.series:
            # begun before samples recorded their time: its dt divided a
            # day, so each sample was taken at exactly day * 86400 s
            self.series["seconds"] = [d * DAY_SECONDS for d in self.series["day"]]
        self._energy_prev = meta["energy_prev"]
        self._substrate_prev = meta.get("substrate_prev")
        self._count = int(meta["count"])
        self._radiation_first_state = (parent.radiation_first_state if parent is not None
                                       else int(meta.get("radiation_first_state", 0)))
        # checkpoints before "sample_step" were written only at samples
        self._sample_step = int(meta.get("sample_step", sd["step"]))
        orbits = meta.get("orbits")
        if self.cfg.stop is not None and orbits and not (fork is not None and fork.modified):
            self._orbits = [dict(o) for o in orbits["complete"]]
            self._orbit_sums = {k: float(orbits["sums"][k]) for k in _ORBIT_FIELDS}
            self._orbit_time = float(orbits["time"])
            self._stopped = None if fork is not None else orbits["stopped"]
        sums = {k[4:]: v for k, v in arrays.items() if k.startswith("sum_")}
        self._sums = sums or None
        if fork is not None and fork.new_means:
            self._count = 0
        if fork is not None and fork.modified:
            # the first interval is measured from here, with this run's physics
            from tropoi.temporal.column_coupling import global_energy
            self._energy_prev = global_energy(self.model, self.stepper.state, self.cfg.gravity)
            self._substrate_prev = (None if self.coupling is None
                                    else self.coupling.substrate_energy())
            self._sample_step = self.step
        if parent is not None:
            self._event("forked" if parent.basis == "fork" else "continued", day=meta["day"], step=sd["step"], checkpoint=str(path),
                        basis=parent.basis, environment=environment_identity())
            self.log(f"{'forked' if parent.basis == 'fork' else 'continued'} {self.cfg.experiment_id} at day {meta['day']} from {path} "
                     f"({parent.basis})")
        else:
            self._event("resumed", day=meta["day"], step=sd["step"], checkpoint=path.name)
            self.log(f"resumed {self.cfg.experiment_id} at day {meta['day']} from {path.name}")

    def _write_states(self, tag: str) -> None:
        """The full state, the skin and the substrate as
        states/<name>-<tag>.npy (tag d<day> or s<step>)."""
        import cupy as cp
        sdir = self.run_dir / "states"
        sdir.mkdir(exist_ok=True)
        substrate = None
        if self.cfg.save_ground and self.coupling is not None \
                and self.coupling.substrate_state is not None:
            substrate = self.coupling.physics.surface.substrate.temperature(
                self.coupling.substrate_state)
        for name, arr in (("state", self.stepper.state),
                          ("surface", None if self.coupling is None
                           else self.coupling.surface_temperature),
                          ("substrate", substrate)):
            if arr is not None:
                host = self._output(cp.asnumpy(arr))
                b = io.BytesIO()
                np.save(b, host)
                atomic_write_bytes(sdir / f"{name}-{tag}.npy", b.getvalue())
                if self.reference is not None:
                    self.reference.file(f"states/{name}-{tag}.npy", host)
        if substrate is not None:
            # as the model integrates them: subtracting the 300 K reference
            # from the temperatures above would not give the same bits
            ground = self.coupling.substrate_state
            self._save_sample(f"substrate_anomaly-{tag}", cp.asnumpy(ground.anomaly))
            self._save_sample(f"surface_anomaly-{tag}", cp.asnumpy(ground.surface_anomaly))

    def _output(self, array: np.ndarray) -> np.ndarray:
        """``array`` in the precision results are written in."""
        return single_precision(array) if self.cfg.output_precision == "single" else array

    def _save_sample(self, name: str, array: np.ndarray) -> None:
        array = self._output(array)
        folder = self.run_dir / "samples"
        folder.mkdir(exist_ok=True)
        b = io.BytesIO()
        np.save(b, array)
        atomic_write_bytes(folder / f"{name}.npy", b.getvalue())
        if self.reference is not None:
            self.reference.file(f"samples/{name}.npy", array)

    def _write_radiation(self) -> None:
        """The interface fluxes, (variable, K+1, npts): those the last step
        used or, with ``radiation_steps``, those of the current state,
        evaluated for this file alone (the run's own schedule is untouched)."""
        import cupy as cp
        of_state = self.cfg.radiation_steps is not None
        names = ["lw_up", "lw_down", "sw_up", "sw_down"]
        if of_state:
            computed = self.coupling.fluxes_of(self.stepper.state, self.step * self.cfg.dt)
            fluxes = {n: getattr(computed, n) for n in names}
        else:
            fluxes = self.coupling.physics.held_state()["fluxes"]
            names.append("sw_down_direct")
        names = [n for n in names if fluxes[n] is not None]
        self._save_sample(f"radiation-s{self.step:07d}",
                          np.stack([cp.asnumpy(fluxes[n]) for n in names]))
        atomic_write_bytes(self.run_dir / "samples" / "radiation.json",
                           json.dumps({"variables": names, "of_state": of_state}
                                      if of_state else {"variables": names}).encode())

    # -- the stopping rule ------------------------------------------------
    def _advance_orbit(self, before: dict, budget_time: float) -> bool:
        """Add the last step to the current orbit; at the orbit's end record
        its means and evaluate ``cfg.stop``. True once the rule holds."""
        from tropoi.run.radiative.equilibrium import ORBITS, balance, settled
        from tropoi.temporal.schedule import step_at
        c, stop = self.coupling, self.cfg.stop
        for k in _ORBIT_FIELDS:
            self._orbit_sums[k] += c.budget[k] - before[k]
        self._orbit_time += c.budget_time - budget_time
        period = float(self.cfg.insolation["period"])
        orbit = round(self.step * self.cfg.dt / period)
        if orbit < 1 or self.step != step_at(orbit * period, self.cfg.dt):
            return False
        row = {"orbit": orbit, "step": self.step,
               **{k: v / self._orbit_time for k, v in self._orbit_sums.items()}}
        if c.surface_temperature is not None:
            row["mean_surface_temperature"] = float((c.weights * c.surface_temperature).sum())
        self._orbits.append(row)
        self._orbit_sums = {k: 0.0 for k in _ORBIT_FIELDS}
        self._orbit_time = 0.0
        if stop["kind"] == ORBITS:
            found, holds = {}, orbit >= stop["orbits"]
            self._event("orbit", **row)
        else:
            found = {"balance": balance([o["toa_net_down"] for o in self._orbits], stop)}
            holds = settled(found["balance"], stop)
            self._event("orbit", **row, **found, settled=holds)
        if holds:
            self._stopped = {"reason": stop["kind"], "orbit": orbit, "step": self.step, **found}
            self.log(f"stopped at orbit {orbit} (day {self.day:g}/{self.cfg.days}): {stop['kind']}"
                     + "".join(f", {k} {v['window_mean']:+.2f} +- {v['window_margin']:.2f}, next "
                               f"{stop['hold_orbits']} orbits {v['next_mean']:+.2f} +- "
                               f"{v['next_margin']:.2f} W/m^2" for k, v in found.items()))
        return holds

    # -- the loop -------------------------------------------------------
    def run(self, until_day: Optional[int] = None, *,
            max_wall_seconds: Optional[float] = None) -> dict[str, Any]:
        import cupy as cp
        from tropoi.spatial.states.primitive_equations import (PrimitiveEquationsState,
                                                               PrimitiveEquationsStateError)
        cfg = self.cfg
        target = cfg.days if until_day is None else min(int(until_day), cfg.days)
        end_step = cfg.step_at(target * DAY_SECONDS)
        if self._stopped is not None:
            end_step = self.step                # the rule already ended this run
        elif (cfg.stop or {}).get("kind") == "orbits" and self.step >= cfg.step_at(
                cfg.stop["orbits"] * float(cfg.insolation["period"])):
            raise RunError(f"time.stop: this run is already past orbit {cfg.stop['orbits']} "
                           f"(step {self.step})")
        if self.reference is not None:
            try:
                self.reference.check_end(end_step)
            except ContinuationError as exc:
                raise RunError(str(exc)) from None
        t_start = time.perf_counter()
        first = last_ckpt = self.step
        reached = self._days_reached(self.step)
        radiation_steps = cfg.radiation_sample_steps() if self.coupling is not None else ()
        status = "reached"
        watch = cfg.stop is not None and self.coupling is not None
        try:
            while self.step < end_step:
                if watch:
                    before = dict(self.coupling.budget), self.coupling.budget_time
                self.stepper.step()
                if watch and self._advance_orbit(*before):
                    end_step = self.step
                last = self.step == cfg.total_steps or self._stopped is not None
                if cfg.state_every_steps and self.step % cfg.state_every_steps == 0:
                    self._write_states(f"s{self.step:07d}")
                elif self._stopped is not None:
                    self._write_states(f"s{self.step:07d}")
                if self.step in radiation_steps or (last and radiation_steps):
                    self._write_radiation()
                day = self._days_reached(self.step, reached)
                if day > reached:
                    # A step longer than a day can complete several days.
                    # They describe one state at one model time, so the step
                    # is recorded once, as the last of them (sample, state
                    # file, checkpoint; tropoi.temporal.schedule); it is
                    # written if any of those days is scheduled.
                    passed = range(reached + 1, day + 1)
                    reached = day
                    if not bool(cp.isfinite(self.stepper.state).all()):
                        raise PrimitiveEquationsStateError(f"non-finite state at day {day}")
                    self.model.validate_state(PrimitiveEquationsState(self.stepper.state),
                                              context=f"(day {day})")
                    self._sample(day)
                    if any(d % cfg.state_every_days == 0 for d in passed) \
                            or self.step == cfg.total_steps:
                        self._write_states(f"d{day:05d}")
                    # a verified replay also writes each checkpoint its
                    # parent wrote, to compare it (tropoi.run.continuation)
                    if any(d % cfg.checkpoint_every_days == 0 for d in passed) \
                            or self.step == end_step \
                            or (self.reference is not None
                                and self.reference.requires_checkpoint(self.step)):
                        self._write_checkpoint(prune=not (last and cfg.keep_final_checkpoint))
                        last_ckpt = self.step
                        rate = (time.perf_counter() - t_start) / max(self.step - first, 1)
                        self.log(f"day {day}/{cfg.days}  {rate:.3f} s/step  "
                                 f"max|u| {self.series['max_abs_u'][-1]:.1f} m/s")
                    if max_wall_seconds is not None and self.step < end_step \
                            and time.perf_counter() - t_start > max_wall_seconds:
                        status = "wall_limit"
                        break
        except PrimitiveEquationsStateError as exc:
            self._event("aborted", day=self.day, step=self.step, error=repr(exc))
            raise
        except ContinuationError as exc:
            self._event("diverged", day=self.day, step=self.step, error=str(exc))
            raise
        except ArithmeticError as exc:
            # the substrate's Newton solve did not converge
            # (SubstrateSolveError): recorded, then raised like a state error
            self._event("aborted", day=self.day, step=self.step, error=repr(exc))
            raise PrimitiveEquationsStateError(f"aborted: {exc!r}") from exc
        ended = self.step >= cfg.total_steps or self._stopped is not None
        if self.step != last_ckpt:
            self._write_checkpoint(prune=not (ended and cfg.keep_final_checkpoint))
        wall = time.perf_counter() - t_start
        result = {}
        if ended:
            if cfg.stop is not None:
                result["stop"] = self._stopped or {"reason": "duration", "step": self.step}
            self._event("completed", day=self.day, step=self.step, **result)
            status = "completed"
        return {"status": status, "day": self.day, "step": self.step, "wall_seconds": wall,
                "seconds_per_step": wall / max(self.step - first, 1), **result}
