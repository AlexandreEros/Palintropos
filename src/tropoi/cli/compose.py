"""``tropoi run --equations ...``: an experiment composed entirely from arguments.

This is the canonical reproduction interface of the reproducibility policy
(docs/REPRODUCIBILITY.md, sections 2, 3 and 7). Every independent scientific
and numerical input is an argument; nothing has a default; a disabled process
is written as disabled (``none`` / ``off``). The parser is strict: every
option exactly once, every key of a component exactly once, nothing unknown.
Removing any argument from a canonical invocation makes it fail.

Execution proceeds from the expansion: the given arguments are parsed,
written out in canonical order and spelling (:func:`canonical_argv`), the
canonical list is parsed again, and only that second parse is run. The
canonical list is what the run archives (``invocation.json``), so the record
is exactly what executed.

Options that place or control a run without changing what it computes (the
output directory, the run's name, stopping early, the wall-clock limit, a
backup directory, --allow-dirty, --show-config) are *run controls*: optional,
recorded per invocation, and not part of the canonical invocation.

Supported today: the dry hydrostatic primitive equations on the semi-implicit
driver (``run/radiative``), with Newtonian relaxation, sigma-ramp Rayleigh
drag and hyperdiffusion. Radiation, convection, surface and boundary layer
can only be stated as ``none`` here; they remain reachable through experiment
documents until their arguments exist.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from tropoi.run.invocation import command_line

__all__ = ["CompositionError", "Composition", "parse", "canonical_argv", "expand",
           "to_config", "command_line", "run_command", "is_composed"]

#: The reporting unit of the semi-implicit driver: durations it counts in whole
#: days must be whole multiples of this. A limitation of today's driver
#: (issue #99), stated in every error that hits it.
_DRIVER_DAY_S = 86400.0


class CompositionError(ValueError):
    """The arguments do not state a complete, valid experiment."""


# -- value types ------------------------------------------------------------

def _real(text: str) -> float:
    try:
        v = float(text)
    except ValueError:
        raise CompositionError(f"not a number: {text!r}") from None
    if not math.isfinite(v):
        raise CompositionError(f"not a finite number: {text!r}")
    return v


def _count(text: str) -> int:
    try:
        v = int(text)
    except ValueError:
        raise CompositionError(f"not an integer: {text!r}") from None
    return v


_UNITS = {"s": 1.0, "min": 60.0, "h": 3600.0}


def _duration(text: str) -> float:
    """``<number><unit>`` with unit s, min or h (no day unit: a day is not a
    unit of the architecture). Returns seconds."""
    for unit in sorted(_UNITS, key=len, reverse=True):
        if text.endswith(unit):
            number = text[: -len(unit)]
            v = _real(number) * _UNITS[unit]
            if v < 0:
                raise CompositionError(f"negative duration {text!r}")
            return v
    raise CompositionError(f"a duration needs a unit (s, min or h): {text!r}")


def _flag(text: str) -> bool:
    if text in ("true", "false"):
        return text == "true"
    raise CompositionError(f"expected true or false, got {text!r}")


def _choice(*values: str) -> Callable[[str], str]:
    def convert(text: str) -> str:
        if text not in values:
            raise CompositionError(f"expected one of {', '.join(values)}, got {text!r}")
        return text
    return convert


def _auto_or_count(text: str):
    return "auto" if text == "auto" else _count(text)


# canonical spellings
def _fmt_real(v: float) -> str:
    return repr(float(v))


def _fmt_duration(v: float) -> str:
    return f"{float(v)!r}s"


def _fmt_value(convert, v) -> str:
    if convert is _real:
        return _fmt_real(v)
    if convert is _duration:
        return _fmt_duration(v)
    if convert is _flag:
        return "true" if v else "false"
    return str(v)


# -- the grammar --------------------------------------------------------------

@dataclass(frozen=True)
class Option:
    """``--name KIND key=value ...`` (kinds) or ``--name VALUE`` (value)."""
    name: str
    help: str
    kinds: Optional[dict[str, dict[str, Callable]]] = None   # kind -> {key: convert}
    value: Optional[Callable] = None                          # a single value


_SPEC: tuple[Option, ...] = (
    Option("equations", "governing equations",
           kinds={"primitive-dry": {}}),
    Option("planet", "sphere: radius m, rotation rate rad s^-1, gravity m s^-2",
           kinds={"sphere": {"radius": _real, "rotation_rate": _real, "gravity": _real}}),
    Option("atmosphere", "ideal gas: R and c_p J kg^-1 K^-1, reference pressure Pa",
           kinds={"ideal-gas": {"gas_constant": _real, "cp": _real,
                                "reference_pressure": _real}}),
    Option("grid", "Gauss grid and spectral truncation",
           kinds={"gauss-latlon": {"nlat": _count, "nlon": _count, "l_max": _count,
                                   "retained_truncation": _count,
                                   "product_quadrature": _choice("fine", "coarse"),
                                   "transform": _choice("dense", "separable"),
                                   "batched": _flag}}),
    Option("vertical", "sigma levels",
           kinds={"uniform": {"nlev": _count}, "frierson": {"nlev": _count}}),
    Option("integrator", "time integration",
           kinds={"semi-implicit-leapfrog": {"dt": _duration, "t_ref": _real,
                                             "raw_nu": _real, "raw_alpha": _real,
                                             "damping": _choice("lagged", "centred"),
                                             "startup_substeps": _auto_or_count}}),
    Option("hyperdiffusion", "del^(2 order) on vorticity, divergence, temperature",
           kinds={"del2n": {"order": _count, "efold": _duration,
                            "reference_degree": _count}}),
    Option("relaxation", "Newtonian temperature relaxation",
           kinds={"none": {},
                  "hs94": {"free_timescale": _duration, "surface_timescale": _duration,
                           "sigma_b": _real, "t_max": _real, "t_min": _real,
                           "delta_t_y": _real, "delta_theta_z": _real, "p0": _real,
                           "kappa": _real}}),
    Option("drag", "Rayleigh drag on vorticity and divergence",
           kinds={"none": {},
                  "sigma-ramp": {"timescale": _duration, "sigma_b": _real}}),
    Option("sponge", "upper Rayleigh sponge", kinds={"none": {}}),
    Option("frictional-heating", "return dissipated kinetic energy as heat",
           kinds={"off": {}}),
    Option("radiation", "column radiation", kinds={"none": {}}),
    Option("convection", "convective adjustment", kinds={"none": {}}),
    Option("surface", "surface energy balance and exchange", kinds={"none": {}}),
    Option("boundary-layer", "boundary-layer diffusion", kinds={"none": {}}),
    Option("terrain", "surface geopotential", kinds={"flat": {}}),
    Option("initial", "initial state",
           kinds={"isothermal": {"temperature": _real, "surface_pressure": _real}}),
    Option("perturbation", "initial vorticity perturbation",
           kinds={"vorticity-per-level": {"rms": _real, "lmin": _count, "lmax": _count,
                                          "seed": _count}}),
    Option("duration", "simulated time", value=_duration),
    Option("statistics", "zonal block statistics of the samples",
           kinds={"none": {},
                  "zonal-blocks": {"sample_interval": _duration, "spinup": _duration,
                                   "block": _duration}}),
    Option("time-mean", "time-mean zonal means (means.npz) over the last interval",
           kinds={"none": {}, "last": {"interval": _duration}}),
    Option("checkpoints", "resumable checkpoints",
           kinds={"every": {"interval": _duration, "keep": _count}}),
    Option("states", "saved full states", kinds={"every": {"interval": _duration}}),
)
_BY_NAME = {o.name: o for o in _SPEC}

#: Run controls: (name, takes a value)
_CONTROLS = {"out": True, "name": True, "until": True, "max-wall-hours": True,
             "backup-dir": True, "allow-dirty": False, "show-config": False}


@dataclass
class Composition:
    """A parsed invocation: the scientific options and the run controls."""
    options: dict[str, Any]                       # name -> value or (kind, {key: value})
    controls: dict[str, Any] = field(default_factory=dict)
    given: list[str] = field(default_factory=list)


def is_composed(argv: list[str]) -> bool:
    """Whether ``tropoi run ARGS`` is a composed invocation."""
    return bool(argv) and argv[0] == "--equations"


def parse(argv: list[str]) -> Composition:
    """Parse ``argv`` (the arguments after ``tropoi run``) strictly."""
    options: dict[str, Any] = {}
    controls: dict[str, Any] = {}
    i = 0
    while i < len(argv):
        token = argv[i]
        if not token.startswith("--"):
            raise CompositionError(f"expected an option, got {token!r}")
        name = token[2:]
        i += 1
        if name in _CONTROLS:
            if name in controls:
                raise CompositionError(f"--{name} given twice")
            if _CONTROLS[name]:
                if i >= len(argv):
                    raise CompositionError(f"--{name} needs a value")
                controls[name] = argv[i]
                i += 1
            else:
                controls[name] = True
            continue
        opt = _BY_NAME.get(name)
        if opt is None:
            raise CompositionError(f"unknown option --{name} ('tropoi run --equations "
                                   f"primitive-dry --help' lists them)")
        if name in options:
            raise CompositionError(f"--{name} given twice")
        j = i
        while j < len(argv) and not argv[j].startswith("--"):
            j += 1
        words = argv[i:j]
        i = j
        if opt.value is not None:
            if len(words) != 1:
                raise CompositionError(f"--{name} takes one value")
            options[name] = opt.value(words[0])
            continue
        if not words:
            raise CompositionError(f"--{name} needs a kind: {', '.join(opt.kinds)}")
        kind, pairs = words[0], words[1:]
        if kind not in opt.kinds:
            raise CompositionError(f"--{name}: unknown kind {kind!r} (supported here: "
                                   f"{', '.join(opt.kinds)})")
        keys = opt.kinds[kind]
        values: dict[str, Any] = {}
        for pair in pairs:
            key, sep, text = pair.partition("=")
            if not sep:
                raise CompositionError(f"--{name} {kind}: expected key=value, got {pair!r}")
            if key not in keys:
                raise CompositionError(f"--{name} {kind}: unknown key {key!r} "
                                       f"(keys: {', '.join(keys) or 'none'})")
            if key in values:
                raise CompositionError(f"--{name} {kind}: {key} given twice")
            try:
                values[key] = keys[key](text)
            except CompositionError as exc:
                raise CompositionError(f"--{name} {kind} {key}: {exc}") from None
        missing = [k for k in keys if k not in values]
        if missing:
            raise CompositionError(f"--{name} {kind}: missing {', '.join(missing)} "
                                   "(nothing has a default)")
        options[name] = (kind, values)
    missing = [f"--{o.name}" for o in _SPEC if o.name not in options]
    if missing:
        raise CompositionError(f"missing {', '.join(missing)} (every input is stated; "
                               "nothing has a default)")
    return Composition(options, controls, list(argv))


def canonical_argv(comp: Composition) -> list[str]:
    """The scientific arguments in canonical order and spelling."""
    out: list[str] = []
    for opt in _SPEC:
        v = comp.options[opt.name]
        out.append(f"--{opt.name}")
        if opt.value is not None:
            out.append(_fmt_value(opt.value, v))
            continue
        kind, values = v
        out.append(kind)
        keys = opt.kinds[kind]
        out.extend(f"{k}={_fmt_value(keys[k], values[k])}" for k in keys)
    return out


def expand(argv: list[str]) -> tuple[Composition, list[str]]:
    """Parse, write out canonically, parse that again; return the second
    parse (with the first's controls) and the canonical list."""
    first = parse(argv)
    canon = canonical_argv(first)
    second = parse(canon)
    if canonical_argv(second) != canon:                 # pragma: no cover (a grammar bug)
        raise CompositionError("internal error: the canonical form does not re-parse to itself")
    second.controls = first.controls
    second.given = first.given
    return second, canon


def _whole_days(seconds: float, what: str) -> int:
    days = seconds / _DRIVER_DAY_S
    if days != int(days) or days < 0:
        raise CompositionError(
            f"{what} = {seconds!r} s: the semi-implicit PE driver still counts this in "
            f"whole reporting days of {_DRIVER_DAY_S:g} s (issue #99)")
    return int(days)


def run_name(canon: list[str]) -> str:
    return "pe-" + hashlib.sha256("\0".join(canon).encode()).hexdigest()[:12]


def to_config(comp: Composition, canon: list[str]):
    """The driver configuration of a canonical composition."""
    from tropoi.run.radiative.config import RadiativeConfig
    o = comp.options
    _, planet = o["planet"]
    _, gas = o["atmosphere"]
    _, grid = o["grid"]
    vkind, vertical = o["vertical"]
    _, integ = o["integrator"]
    _, hyper = o["hyperdiffusion"]
    rkind, relax = o["relaxation"]
    dkind, drag = o["drag"]
    _, initial = o["initial"]
    _, pert = o["perturbation"]
    skind, stats = o["statistics"]
    tkind, tmean = o["time-mean"]
    mean_last_days = None
    if tkind == "last":
        mean_last_days = _whole_days(tmean["interval"], "--time-mean interval")
        if mean_last_days < 1:
            raise CompositionError("--time-mean last: the interval must be at least one "
                                   "reporting day (86400 s)")
    _, ckpt = o["checkpoints"]
    _, states = o["states"]
    duration = o["duration"]
    days = _whole_days(duration, "--duration")
    if days < 1:
        raise CompositionError("--duration must be at least one reporting day (86400 s)")
    statistics = None
    if skind == "zonal-blocks":
        if stats["sample_interval"] != _DRIVER_DAY_S:
            raise CompositionError(
                f"--statistics sample_interval: the semi-implicit PE driver samples every "
                f"{_DRIVER_DAY_S!r} s (issue #99); state sample_interval={_DRIVER_DAY_S!r}s")
        statistics = {"spinup_days": _whole_days(stats["spinup"], "--statistics spinup"),
                      "block_days": _whole_days(stats["block"], "--statistics block")}
    relaxation = None
    if rkind == "hs94":
        relaxation = {"kind": "hs94", **relax}
    drag_spec = None
    if dkind == "sigma-ramp":
        drag_spec = {"kind": "held_suarez", "k_f_per_day": _DRIVER_DAY_S / drag["timescale"],
                     "sigma_b": drag["sigma_b"]}
    name = comp.controls.get("name") or run_name(canon)
    try:
        return RadiativeConfig(
            experiment_id=name, radius=planet["radius"], omega=planet["rotation_rate"],
            gravity=planet["gravity"], gas_constant=gas["gas_constant"], cp=gas["cp"],
            reference_pressure=gas["reference_pressure"],
            l_max=grid["l_max"], retained_truncation=grid["retained_truncation"],
            nlat=grid["nlat"], nlon=grid["nlon"], product_quadrature=grid["product_quadrature"],
            transform_backend=grid["transform"], batched_transforms=grid["batched"],
            vertical={"kind": vkind, **vertical},
            dt=integ["dt"], days=days, t_ref=integ["t_ref"], raw_nu=integ["raw_nu"],
            raw_alpha=integ["raw_alpha"], damping_scheme=integ["damping"],
            startup_substeps=(None if integ["startup_substeps"] == "auto"
                              else integ["startup_substeps"]),
            hyperdiffusion_order=hyper["order"],
            hyperdiffusion_efold_days=hyper["efold"] / _DRIVER_DAY_S,
            hyperdiffusion_reference_degree=hyper["reference_degree"],
            longwave={"kind": "none"}, relaxation=relaxation, drag=drag_spec,
            initial={"kind": "isothermal", **initial},
            perturbation={"kind": "vorticity_per_level", **pert},
            statistics=statistics, mean_last_days=mean_last_days,
            sponge=None, frictional_heating=False,
            # column physics 'none': RadiativeConfig refuses any other value of
            # these without it, so they are stated here and inert
            shortwave=None, insolation=None, convection=None, surface=None, sensible=None,
            boundary_layer=None, internal_heat_flux=0.0, radiation_interval=1,
            thermal_source="linear",
            # the default perturbation family: refused alongside `perturbation`
            perturbation_wind=0.1, perturbation_lmax=8, seed=20261110,
            checkpoint_every_days=_whole_days(ckpt["interval"], "--checkpoints interval"),
            keep_checkpoints=ckpt["keep"],
            state_every_days=_whole_days(states["interval"], "--states interval"))
    except ValueError as exc:
        raise CompositionError(str(exc)) from None


_HELP = """\
usage: tropoi run --equations primitive-dry OPTION KIND key=value ... [run controls]

Every option below is required, exactly once, with every key of its kind;
nothing has a default. Disabled processes are written as disabled.
Durations take a unit: s, min or h. The archived canonical form of a run is
in its invocation.json, as a command line and as an argument list.

options (in canonical order):
{options}

run controls (not part of the experiment; recorded per invocation):
  --out DIR             base directory [runs]
  --name NAME           run directory name [pe-<hash of the canonical invocation>]
  --until DURATION      stop at this model time, resumable
  --max-wall-hours H    stop after this wall time, resumable
  --backup-dir DIR      copy every checkpoint and the run files here as well
  --allow-dirty         run from a modified source tree (development)
  --show-config         print the canonical invocation and configuration; run nothing
"""


def _help() -> str:
    lines = []
    for o in _SPEC:
        if o.value is not None:
            lines.append(f"  --{o.name} VALUE\n      {o.help}")
            continue
        lines.append(f"  --{o.name}   {o.help}")
        for kind, keys in o.kinds.items():
            lines.append(f"      {kind}" + ("" if not keys else " " + " ".join(f"{k}=" for k in keys)))
    return _HELP.format(options="\n".join(lines))


def run_command(argv: list[str]) -> int:
    """``tropoi run --equations ...``."""
    import json
    import pathlib
    import sys
    if "--help" in argv or "-h" in argv:
        print(_help())
        return 0
    try:
        comp, canon = expand(argv)
        cfg = to_config(comp, canon)
    except CompositionError as exc:
        print(f"tropoi run: {exc}", file=sys.stderr)
        return 2
    controls = comp.controls
    if controls.get("show-config"):
        print(command_line(canon))
        print(json.dumps(cfg.to_dict(), indent=1, sort_keys=True))
        return 0
    from tropoi.run.invocation import (InvocationError, check_invocation,
                                       record_invocation)
    from tropoi.run.provenance import RunError
    from tropoi.run.checkpoint import CheckpointError
    run_dir = pathlib.Path(controls.get("out", "runs")) / cfg.experiment_id
    until = controls.get("until")
    until_day = None
    if until is not None:
        try:
            until_day = _whole_days(_duration(until), "--until")
        except CompositionError as exc:
            print(f"tropoi run: {exc}", file=sys.stderr)
            return 2
    max_wall = controls.get("max-wall-hours")
    try:
        new = check_invocation(run_dir, canon)
        from tropoi.run.radiative.experiment import RadiativeRun
        run = RadiativeRun(cfg, run_dir, allow_dirty=bool(controls.get("allow-dirty")),
                           backup_dir=controls.get("backup-dir"))
        record_invocation(run_dir, canon, comp.given, controls, new=new)
        result = run.run(until_day, max_wall_seconds=None if max_wall is None
                         else float(max_wall) * 3600.0)
    except (InvocationError, RunError, CheckpointError) as exc:
        print(f"tropoi run: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0
