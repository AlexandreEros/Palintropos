"""From the directory a run works in to the ``.trop`` capsule it leaves.

While a run advances it owns a directory: checkpoints it can resume from,
one file per saved sample, its records. When it completes,
:func:`finalize_run` stacks the samples into the four arrays of a capsule
(:mod:`tropoi.representation.archive.trop`) beside the directory and then
removes the directory. The order is what makes this safe:

1. the capsule is written as ``<run>.trop.partial`` and flushed to disk;
2. it is read back, every sample and record compared with its source;
3. it is renamed to ``<run>.trop``;
4. only then is the directory renamed to ``<run>.removing`` and deleted.

Interrupted before 3, the directory is untouched and the same command
finalizes it again; after 3, :func:`completed_capsule` finishes the removal.
A run that stopped early, failed or was interrupted is never finalized: its
directory stays, resumable. ``--keep-intermediates`` skips step 4, which
also keeps the checkpoints ``--continue-from`` needs.

A file in the directory that is neither a checkpoint nor a sample now in
the arrays goes into the capsule as a record, whoever put it there.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np

from tropoi.representation.archive.external import refuse
from tropoi.representation.archive.trop import SUFFIX, Trop, TropError, TropWriter

__all__ = ["FinalizeError", "capsule_path", "completed_capsule", "finalize_run"]

#: Checkpoints are recovery state, not results.
_INTERMEDIATE_DIRECTORIES = ("checkpoints",)
_REMOVING = ".removing"


class FinalizeError(RuntimeError):
    """The capsule could not be made; the run directory is as it was."""


def capsule_path(run_dir) -> Path:
    run_dir = Path(run_dir)
    return run_dir.with_name(run_dir.name + SUFFIX)


@dataclass
class _Array:
    """One capsule array to be written: its shape, its samples (a fresh
    iterator per call, so that they can be compared after writing)."""
    frame_shape: tuple
    dtype: np.dtype
    frames: Callable[[], Iterable]
    times: list
    variables: list
    steps: Optional[list] = None
    extra: dict = field(default_factory=dict)

    def description(self) -> dict:
        return dict(self.extra, times_s=[float(t) for t in self.times], steps=self.steps,
                    variables=self.variables)


def _variable(name, units, description, *, representation="grid", extent=None, offset=0.0):
    return dict(name=name, units=units, description=description,
                representation=representation, extent=extent, offset=offset)


def _nothing(axes=(0, 0, 0, 0)) -> _Array:
    return _Array(tuple(axes), np.dtype("<f4"), lambda: (), [], [])


# ---------------------------------------------------------------------------
# What each kind of run directory holds
# ---------------------------------------------------------------------------

_FIELDS = {
    "zeta": ("s^-1", "relative vorticity"),
    "delta": ("s^-1", "horizontal divergence"),
    "temperature": ("K", "temperature"),
    "phi": ("m^2 s^-2", "perturbation thickness geopotential"),
}
#: The interface fluxes of a radiation call (RadiativeFluxes), W m^-2.
RADIATION_VARIABLES = {
    "lw_up": "upward longwave flux",
    "lw_down": "downward longwave flux",
    "sw_up": "upward shortwave flux",
    "sw_down": "downward shortwave flux, direct beam included",
    "sw_down_direct": "direct beam of the downward shortwave flux",
}


def _spectral(names, n):
    return [_variable(name, *_FIELDS[name], representation="spectral", extent=[n, n])
            for name in names]


@dataclass
class _Plan:
    arrays: dict
    model: str
    directory: dict             # how the file readers lay the samples out
    consumed: set               # files whose content is in the arrays


def _read(path: Path) -> np.ndarray:
    return np.load(path, allow_pickle=False)


def _sample_files(folder: Path, prefix: str, step_of_day) -> dict:
    """``{step: path}`` of ``<prefix>-d<day>.npy`` and ``<prefix>-s<step>.npy``."""
    out = {}
    for path in sorted(folder.glob(f"{prefix}-*.npy")) if folder.is_dir() else ():
        m = re.fullmatch(fr"{prefix}-([ds])(\d+)\.npy", path.name)
        if m is None:
            raise FinalizeError(f"unexpected sample file {path}")
        value = int(m[2])
        out.setdefault(value if m[1] == "s" else step_of_day(value), path)
    return out


def _require(what: str, expected, found) -> None:
    missing = sorted(set(expected) - set(found))
    if missing:
        raise FinalizeError(f"{len(missing)} scheduled {what} sample(s) are missing, the first "
                            f"at step {missing[0]}")


def _state_plan(run_dir: Path, cfg, model: str, scheduled, *, first_computed: int = 0) -> _Plan:
    """Held–Suarez and radiative runs: one packed state file per sample, and
    for the radiative ones the surface, the ground and the fluxes."""
    states, samples = run_dir / "states", run_dir / "samples"
    dt, n, K = float(cfg.dt), cfg.l_max + 1, _levels(cfg)

    def step_of_day(day):
        from tropoi.temporal.schedule import step_at
        return step_at(day * 86400.0, dt)

    def files(folder, prefix):
        return _sample_files(folder, prefix, step_of_day)

    state = files(states, "state")
    start = min(scheduled["atmosphere"])
    if start not in state:
        raise FinalizeError(f"the initial state (step {start}) was not saved. Runs made before "
                            "it was cannot become a capsule; the directory opens as it is")
    _require("atmosphere", scheduled["atmosphere"], state)
    steps = sorted(state)
    times = [s * dt for s in steps]
    first = _read(state[steps[0]]) if steps else np.empty((3 * K + 1, n, n), complex)
    if first.shape != (3 * K + 1, n, n):
        raise FinalizeError(f"{state[steps[0]]} has shape {first.shape}")

    slab = files(states, "surface")
    skin = files(samples, "surface_anomaly")
    ground = files(samples, "substrate_anomaly")
    offset = 0.0
    if skin or ground:
        from tropoi.physics.substrate import ENERGY_REFERENCE_TEMPERATURE as offset
    surface_files = skin or slab
    if surface_files:
        _require("surface", steps, surface_files)
    ny, nx = (max(n, cfg.nlat), max(n, cfg.nlon)) if surface_files else (n, n)

    def atmosphere_frames():
        for s in steps:
            yield _read(state[s])[:3 * K].reshape(3, K, n, n)

    def surface_frames():
        for s in steps:
            out = np.zeros((1 + bool(surface_files), 1, ny, nx), first.dtype)
            out[0, 0, :n, :n] = _read(state[s])[3 * K]
            if surface_files:
                out[1, 0, :cfg.nlat, :cfg.nlon] = _read(surface_files[s]).reshape(cfg.nlat, -1)
            yield out

    variables = [_variable("ln_ps", "ln(Pa)", "natural logarithm of surface pressure",
                           representation="spectral", extent=[n, n])]
    if surface_files:
        variables.append(_variable("surface_temperature", "K", "surface (skin) temperature",
                                   extent=[cfg.nlat, cfg.nlon], offset=offset))
    arrays = {
        "atmosphere": _Array((3, K, n, n), first.dtype, atmosphere_frames, times,
                             _spectral(("zeta", "delta", "temperature"), n), steps),
        "surface": _Array((len(variables), 1, ny, nx), first.dtype, surface_frames, times,
                          variables, steps),
        "substrate": _nothing(), "radiation": _nothing()}
    layout = {"states": [f"states/{state[s].name}" for s in steps]}
    if surface_files:
        layout["surfaces"] = [f"states/{state[s].name.replace('state', 'surface')}"
                              for s in steps]
    consumed = set(state.values()) | set(slab.values()) | set(skin.values())
    consumed |= set(states.glob("*-[ds]*.npy")) | set(ground.values())

    if ground or files(states, "substrate"):
        _require("substrate", steps, ground)
        L = _read(ground[steps[0]]).shape[0]
        arrays["substrate"] = _Array(
            (1, L, cfg.nlat, cfg.nlon), _read(ground[steps[0]]).dtype,
            lambda: (_read(ground[s]).reshape(1, L, cfg.nlat, cfg.nlon) for s in steps), times,
            [_variable("temperature", "K", "ground temperature at the layer centres",
                       extent=[cfg.nlat, cfg.nlon], offset=offset)], steps)
        layout["substrates"] = [f"states/{state[s].name.replace('state', 'substrate')}"
                                for s in steps]

    fluxes = files(samples, "radiation")
    if fluxes or scheduled["radiation"]:
        _require("radiation", scheduled["radiation"], fluxes)
        names = json.loads((samples / "radiation.json").read_text(encoding="utf-8"))["variables"]
        rsteps = sorted(fluxes)
        # The scheme runs every radiation_interval steps and its fluxes are
        # held in between; step n evaluates it on the state of step n - 2
        # (the semi-implicit leapfrog's lagged term; the first step, on the
        # initial state). temporal/semi_implicit.py
        interval = cfg.radiation_interval
        # A run started without held fluxes computes them at its first step
        # whatever the interval: first_computed.
        about = json.loads((samples / "radiation.json").read_text(encoding="utf-8"))
        computed = rsteps if about.get("of_state") else \
            [max((s - 1) // interval * interval - 1, first_computed) for s in rsteps]
        arrays["radiation"] = _Array(
            (len(names), K + 1, cfg.nlat, cfg.nlon), _read(fluxes[rsteps[0]]).dtype,
            lambda: (_read(fluxes[s]).reshape(len(names), K + 1, cfg.nlat, cfg.nlon)
                     for s in rsteps), [s * dt for s in rsteps],
            [_variable(v, "W m^-2", RADIATION_VARIABLES[v], extent=[cfg.nlat, cfg.nlon])
             for v in names], rsteps,
            {"state_steps": computed, "state_times_s": [s * dt for s in computed],
             "sampling": "the fluxes of the state at times_s" if about.get("of_state") else
                         "the fluxes in use at times_s; radiation holds them between calls, and "
                         "state_times_s are the times of the states they were computed from"})
        consumed |= set(fluxes.values()) | {samples / "radiation.json"}
    return _Plan(arrays, model, layout, consumed)


def _levels(cfg) -> int:
    if hasattr(cfg, "nlev"):
        return int(cfg.nlev)
    v = cfg.vertical
    return len(v["sigma"]) - 1 if v["kind"] == "interfaces" else int(v["nlev"])


def _radiative_plan(run_dir: Path, document: dict) -> _Plan:
    from tropoi.run.radiative.config import DAY_SECONDS, RadiativeConfig
    cfg = RadiativeConfig.from_dict(document["config"])
    # a continuation or a fork starts at its parent's checkpoint
    origin = next((run_dir / n for n in ("parent.json", "fork.json")
                   if (run_dir / n).is_file()), None)
    record = {} if origin is None else json.loads(origin.read_text(encoding="utf-8"))
    start = record.get("step", 0)
    # the run's last step: cfg.total_steps, or where cfg.stop ended it
    total = next((e["step"] for e in _events(run_dir)
                  if e["event"] == "completed" and "step" in e), cfg.total_steps)
    atmosphere = {cfg.step_at(d * DAY_SECONDS)
                  for d in range(cfg.state_every_days, cfg.days + 1, cfg.state_every_days)}
    if cfg.state_every_steps:
        atmosphere |= set(range(cfg.state_every_steps, total + 1, cfg.state_every_steps))
    atmosphere |= {start, total}
    radiation = cfg.radiation_sample_steps() | {total} if document.get("physics") else ()
    return _state_plan(run_dir, cfg, "radiative", {
        "atmosphere": {s for s in atmosphere if start <= s <= total},
        "radiation": {s for s in radiation if start < s <= total}},
        first_computed=record.get("radiation_first_state", 0))


def _held_suarez_plan(run_dir: Path, document: dict) -> _Plan:
    from tropoi.run.held_suarez.config import HeldSuarezConfig
    cfg = HeldSuarezConfig.from_dict(document["config"])
    days = {0, *range(cfg.state_every_days, cfg.days + 1, cfg.state_every_days), cfg.days}
    return _state_plan(run_dir, cfg, "held_suarez", {
        "atmosphere": {d * cfg.steps_per_day for d in days}, "radiation": ()})


def _events(run_dir: Path) -> list:
    path = run_dir / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line] if path.is_file() else []


def _is_completed(run_dir: Path) -> bool:
    manifest, events = run_dir / "manifest.json", run_dir / "events.jsonl"
    if manifest.is_file():
        return json.loads(manifest.read_text(encoding="utf-8")).get("status") == "completed"
    return events.is_file() and any(
        json.loads(line)["event"] == "completed"
        for line in events.read_text(encoding="utf-8").splitlines() if line)


def _require_both_ends(times: list, config) -> None:
    end = float(config["duration_days"]) * 86400.0
    # interval mode stops within 1e-6 of an interval of the end
    slack = 1e-6 * float(config.get("dt_snapshots") or end)
    for what, t, found in (("initial", 0.0, times[:1]), ("final", end, times[-1:])):
        if not found or abs(found[0] - t) > slack:
            raise FinalizeError(f"the {what} state (t = {t:g} s) was not saved; a capsule holds "
                                "both ends of a run. The directory opens as it is")


def _stack_plan(run_dir: Path) -> _Plan:
    """BVE, SWE and PE runs: the runner already wrote one stacked array."""
    from tropoi.representation.archive.capsule import CapsuleStorage
    storage = CapsuleStorage(run_dir)
    schema, stack = storage.schema, storage.coefficients
    n, times = schema.l_max + 1, storage.times.tolist()
    _require_both_ends(times, storage.run_config)
    K = schema.nlev or 1
    names = [f.name for f in schema.fields if f.name != "ln_ps"]
    shape = (len(names), K, n, n)
    rows = len(names) * K
    has_ps = "ln_ps" in schema.field_names
    if schema.field_names != ("zeta",):          # the row order the reader checked
        names = sorted(names, key=lambda f: next(s.rows[0] for s in schema.fields if s.name == f))
    arrays = {
        "atmosphere": _Array(shape, stack.dtype,
                             lambda: (stack[i].reshape(-1, n, n)[:rows].reshape(shape)
                                      for i in range(len(times))), times, _spectral(names, n)),
        "surface": _nothing(), "substrate": _nothing(), "radiation": _nothing()}
    if has_ps:
        arrays["surface"] = _Array(
            (1, 1, n, n), stack.dtype,
            lambda: (stack[i][rows:].reshape(1, 1, n, n) for i in range(len(times))), times,
            [_variable("ln_ps", "ln(Pa)", "natural logarithm of surface pressure",
                       representation="spectral", extent=[n, n])])
    layout = {"coefficients": schema.coefficient_file, "times": schema.time_file,
              "frame_shape": list(schema.frame_shape)}
    return _Plan(arrays, storage.solver, layout,
                 {run_dir / schema.coefficient_file, run_dir / schema.time_file})


def _plan(run_dir: Path) -> tuple[_Plan, dict]:
    if not (run_dir / "config.json").is_file():
        raise FinalizeError(f"{run_dir} is not a run directory")
    if not _is_completed(run_dir):
        raise FinalizeError(f"{run_dir} is not a completed run")
    document = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if (run_dir / "manifest.json").is_file():
        return _stack_plan(run_dir), document
    schema = document.get("config", {}).get("schema", "")
    if schema.startswith("palintropos.radiative."):
        return _radiative_plan(run_dir, document), document
    if schema.startswith("palintropos.held_suarez."):
        return _held_suarez_plan(run_dir, document), document
    raise FinalizeError(f"{run_dir}: no capsule layout for {schema!r}")


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def _invocations(run_dir: Path, document: dict) -> tuple[dict, list]:
    """The command that created the run, and those that resumed it."""
    manifest = run_dir / "manifest.json"
    lines = run_dir / "invocations.jsonl"
    later = [json.loads(x) for x in lines.read_text(encoding="utf-8").splitlines() if x] \
        if lines.is_file() else []
    original = document.get("invocation")
    if original is None and manifest.is_file():
        original = json.loads(manifest.read_text(encoding="utf-8")).get("invocation")
    if original is None:
        original = {"argv": None, "command": None, "reason": "not recorded by this run"}
    return original, [{k: x.get(k) for k in ("time", "argv", "command")} for x in later[1:]]


def _metadata(run_dir: Path, plan: _Plan, document: dict, kept: bool) -> dict:
    from tropoi.representation.archive.viewer_manifest import viewer_manifest
    from tropoi.run.fork import load_fork
    view = viewer_manifest(run_dir)
    geometry, physics = view["geometry"], view["physics"]
    original, later = _invocations(run_dir, document)
    record = run_dir / "experiment.json"
    experiment = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
    horizontal = dict(l_max=view["axes"]["support"]["l_max"],
                      retained_truncation=view["axes"]["support"].get("retained_truncation"),
                      normalization=view["axes"]["normalization"],
                      layout="unpacked-l-m-nonnegative", grid=geometry.get("grid"),
                      nlat=geometry.get("nlat"), nlon=geometry.get("nlon"))
    if horizontal["grid"] == "latlon" and horizontal["nlat"]:
        from tropoi.spatial.grids.quadrature import gauss_latitude_nodes
        x, _ = gauss_latitude_nodes(int(horizontal["nlat"]))
        horizontal.update(
            latitudes_deg=np.degrees(np.arcsin(x)).tolist(),
            longitudes_deg=(360.0 * np.arange(horizontal["nlon"]) / horizontal["nlon"]).tolist())
    constants = dict(radius_m=geometry.get("dynamical_radius_m") or geometry.get("reference_radius_m"),
                     gravity_m_s2=physics.get("gravity"),
                     gas_constant_j_kg_k=physics.get("r_dry", physics.get("gas_constant")),
                     mean_depth_m=physics.get("mean_depth_m"))
    source = view["source"]
    config = document.get("config") if isinstance(document.get("config"), dict) else document
    return dict(
        name=run_dir.name, run_id=source["run_id"], model=plan.model, solver=source["solver"],
        created=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        intermediates_kept=kept, time_units="s",
        execution_sha256=experiment.get("execution_sha256"),
        config_sha256=source.get("config_sha256"),
        invocation=original, later_invocations=later, configuration=config,
        precision=experiment.get("precision")
        or {"requested": None, "resolved": config.get("precision", "double")},
        fork=load_fork(run_dir), code=source.get("git"), horizontal=horizontal,
        vertical=view["axes"].get("vertical"), substrate=view["axes"].get("substrate"),
        constants=constants, physics_datasets=source.get("physics_datasets"),
        directory=plan.directory)


# ---------------------------------------------------------------------------
# Write, verify, publish, remove
# ---------------------------------------------------------------------------

def _records(run_dir: Path, consumed: set) -> dict:
    out = {}
    for path in sorted(run_dir.rglob("*")):
        rel = path.relative_to(run_dir)
        if path.is_symlink():
            raise FinalizeError(f"{path} is a link; a capsule holds files only")
        if path.is_file() and rel.parts[0] not in _INTERMEDIATE_DIRECTORIES \
                and path not in consumed and path.suffix != ".tmp":
            out[rel.as_posix()] = path
    return out


def _compare(partial: Path, plan: _Plan, records: dict) -> None:
    """Every sample and record of the written file against its source."""
    with Trop(partial) as trop:
        for name, array in plan.arrays.items():
            count = 0
            for stored, source in zip(trop.frames(name), array.frames(), strict=True):
                if stored.tobytes() != np.ascontiguousarray(source).tobytes():
                    raise FinalizeError(f"{name}.npy differs from its source at sample {count}")
                count += 1
        for name, path in records.items():
            with trop.open_record(name) as a, open(path, "rb") as b:
                while True:
                    x, y = a.read(1 << 20), b.read(1 << 20)
                    if x != y:
                        raise FinalizeError(f"run/{name} differs from {path}")
                    if not x:
                        break


def _remove(run_dir: Path) -> None:
    """Rename, then delete: a deletion cut short cannot pass for a run."""
    if run_dir.is_symlink():
        raise FinalizeError(f"{run_dir} is a link; its directory was not removed")
    doomed = run_dir.with_name(run_dir.name + _REMOVING)
    if doomed.exists():
        shutil.rmtree(doomed)
    os.replace(run_dir, doomed)
    shutil.rmtree(doomed)


def finalize_run(run_dir, *, keep_intermediates: bool = False,
                 published: Optional[Callable[[Path], None]] = None,
                 log: Callable[[str], None] = print) -> Path:
    """Make the capsule of a *completed* run and return its path.

    ``published`` is called with the capsule once it is in place and before
    the directory goes (the run lifecycle moves its pointer there)."""
    if external := refuse(run_dir, "finalize"):
        raise FinalizeError(external)
    run_dir = Path(run_dir).absolute()
    target = capsule_path(run_dir)
    plan, document = _plan(run_dir)
    records = _records(run_dir, plan.consumed)
    writer = TropWriter(target)
    try:
        for name, array in plan.arrays.items():
            writer.array(name, array.frame_shape, array.dtype, array.frames(), len(array.times),
                         array.description())
        for name, path in records.items():
            writer.record(name, path)
        writer.close(_metadata(run_dir, plan, document, keep_intermediates))
        _compare(writer.partial, plan, records)
    except BaseException as err:
        writer.discard()
        if isinstance(err, (OSError, ValueError, KeyError)):
            raise FinalizeError(f"no capsule was made from {run_dir}, which is unchanged: "
                                f"{err if isinstance(err, OSError) else repr(err)}") from err
        raise
    writer.publish()
    if published is not None:
        published(target)
    if not keep_intermediates:
        plan = None                               # releases the memory maps (Windows)
        _remove(run_dir)
    log(f"capsule: {target} ({target.stat().st_size / 2**20:.1f} MiB)"
        + (f"; intermediate files kept in {run_dir}" if keep_intermediates else ""))
    return target


def completed_capsule(run_dir, key: str, fingerprint: str, *,
                      physics: Optional[bool] = None) -> Optional[Path]:
    """The capsule this run already left, or None if it still has to run.

    Finishes a removal that was interrupted: the capsule is checked against
    its own digests first, and the directory goes only if the capsule was
    made to replace it. Refuses a capsule of another experiment: ``key`` is
    the metadata entry (``execution_sha256`` or ``config_sha256``) that has
    to equal ``fingerprint``. ``physics``, when given, has to equal the mode
    in the capsule's ``config.json``, which ``config_sha256`` does not cover."""
    run_dir = Path(run_dir).absolute()
    target = capsule_path(run_dir)
    if not target.exists():
        return None
    with Trop(target) as trop:
        recorded = trop.metadata.get(key)
        if recorded != fingerprint:
            raise FinalizeError(f"{target} holds another experiment: its {key} is {recorded}, "
                                f"this one is {fingerprint}. Choose another output directory, "
                                "or move it aside.")
        if physics is not None:
            mode = json.loads(trop.record("config.json")).get("physics")
            if mode != physics:
                raise FinalizeError(f"{target} holds a run with physics={mode}, this one has "
                                    f"physics={physics}. Choose another output directory, or "
                                    "move it aside.")
        doomed = run_dir.with_name(run_dir.name + _REMOVING)
        if not trop.metadata["intermediates_kept"] and (run_dir.exists() or doomed.exists()):
            try:
                trop.verify()
            except TropError as err:
                raise FinalizeError(f"{err}; {run_dir} was kept") from err
            if run_dir.exists():
                _remove(run_dir)
            else:
                shutil.rmtree(doomed)
    return target
