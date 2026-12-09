"""Configuration of an airless-body thermal experiment: independent
conductive columns under geometric stellar illumination.

An experiment is fully described by a frozen :class:`AirlessConfig`. Its
canonical JSON is hashed (``sha256``). Every material coefficient and
orbital constant carries a source in ``provenance``. Bodies and materials
come from definitions (``tropoi/inputs``) through experiment documents
(:mod:`tropoi.run.experiment`); nothing body-specific lives here or in the
solver.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Optional

from tropoi.physics.materials import DepthProfile, Stratum

__all__ = ["AirlessConfig", "config_from_document", "load_config_document",
           "strata_from_dicts"]


def _value(v):
    if isinstance(v, dict):
        if v.get("profile") != "exponential":
            raise ValueError(f"unknown profile {v!r}")
        return DepthProfile(float(v["surface"]), float(v["deep"]), float(v["scale"]))
    return float(v)


def strata_from_dicts(items) -> list:
    """Strata from their configuration (``Stratum.to_dict``) form."""
    out = []
    for d in items:
        rng = d.get("heat_capacity_range")
        out.append(Stratum(float(d["bottom"]), _value(d["density"]),
                           _value(d["contact_conductivity"]),
                           d["heat_capacity"],
                           radiative_coefficient=_value(d.get("radiative_coefficient", 0.0)),
                           # never filled in: a radiative term must state its T_r
                           radiative_reference_temperature=(
                               None if d.get("radiative_reference_temperature") is None
                               else float(d["radiative_reference_temperature"])),
                           heat_capacity_range=None if rng is None else tuple(rng),
                           name=d.get("name", "stratum"), source=d.get("source", "")))
    return out


def _is_real(v) -> bool:
    """A finite int or float, not a bool or a string (an int too large for a
    float is not finite)."""
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def _is_count(v) -> bool:
    """A positive int, not a bool."""
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


@dataclass(frozen=True)
class AirlessConfig:
    """One experiment.

    * ``illumination``: an ``orbital`` insolation spec
      (:func:`tropoi.physics.insolation.insolation_from_spec`).
    * ``strata``: material strata in :meth:`Stratum.to_dict` form, top to
      bottom. The last ``bottom`` is the column depth.
    * ``columns``: ``{"kind": "latlon", "nlat", "nlon"}`` (regular,
      cell-centred, latitudes south to north, east longitudes from 0),
      ``{"kind": "gauss", "nlat", "nlon"}`` (the spectral models' Gauss grid:
      the same nodes, ordering and weights, no spectral transform), or
      ``{"kind": "points", "lat_deg": [...], "lon_deg": [...]}`` (diagnostic).
    * ``vertical``: ``{"top_thickness", "max_stretch"}``.
    * ``cycle_steps``: steps per illumination cycle at the production
      timestep. ``spinup_cycle_steps`` is the coarse spin-up count, or None
      for no coarse stage.
    * ``cycle_s``: length of the illumination cycle. A periodic run
      compares successive cycles, so there it must be an exact recurrence
      period of the geometry (Mercury: two orbits). A transient run
      (:meth:`AirlessRun.run_transient`) asserts no recurrence: it uses
      ``cycle_s / cycle_steps`` as the timestep and ``cycle_steps`` as the
      length of its output segments.
    * ``periodicity``: the frozen G-P2 thresholds and cycle limits.
    * ``output``: tier-2 sampling per cycle (``surface_samples``,
      ``profile_samples``) and ``every_step_profiles`` for point runs.
    """

    experiment_id: str
    illumination: dict
    strata: tuple
    albedo: float
    emissivity: float
    geothermal_flux: float
    columns: dict
    vertical: dict
    cycle_s: float
    cycle_steps: int
    spinup_cycle_steps: Optional[int]
    initial_temperature: float
    periodicity: dict
    output: dict
    radius_m: float
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "strata", tuple(dict(s) for s in self.strata))
        # Values are checked, never coerced: the configuration is hashed as given.
        for key in ("albedo", "emissivity", "geothermal_flux", "cycle_s",
                    "initial_temperature", "radius_m"):
            if not _is_real(getattr(self, key)):
                raise ValueError(f"{key} must be a finite number, got "
                                 f"{getattr(self, key)!r}")
        if not (self.cycle_s > 0.0 and self.radius_m > 0.0
                and self.initial_temperature > 0.0):
            raise ValueError("cycle_s, radius_m and initial_temperature must be > 0")
        if not _is_count(self.cycle_steps) or not (
                self.spinup_cycle_steps is None or _is_count(self.spinup_cycle_steps)):
            raise ValueError("cycle step counts must be positive integers, got "
                             f"cycle_steps={self.cycle_steps!r}, "
                             f"spinup_cycle_steps={self.spinup_cycle_steps!r}")
        if not isinstance(self.output, dict):
            raise ValueError(f"output must be an object, got {self.output!r}")
        for key in ("surface_samples", "profile_samples"):
            n = self.output.get(key)
            if not _is_count(n):
                raise ValueError(f"output {key} must be a positive integer, got {n!r}")
            if self.cycle_steps % n:
                raise ValueError(f"{key}={n} must divide the production cycle steps "
                                 f"{self.cycle_steps}")

    @property
    def dt(self) -> float:
        return self.cycle_s / self.cycle_steps

    def to_dict(self) -> dict:
        return asdict(self)

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()

    @classmethod
    def from_dict(cls, d: dict) -> "AirlessConfig":
        return cls(**{**d, "strata": tuple(d["strata"])})

    def with_(self, **changes) -> "AirlessConfig":
        return replace(self, **changes)


_CONFIG_FIELDS = tuple(f.name for f in fields(AirlessConfig))
_REQUIRED_FIELDS = tuple(f.name for f in fields(AirlessConfig) if f.name != "provenance")


def config_from_document(doc) -> AirlessConfig:
    """The configuration held by a saved document.

    The document is either the configuration itself (the
    :meth:`AirlessConfig.to_dict` form) or an envelope holding it under
    ``"config"``, as a run's ``config.json`` does. Other envelope keys are
    ignored, except ``config_sha256``: when present it must equal the
    loaded configuration's hash. The configuration is taken as saved:
    nothing is filled in or recomputed."""
    if not isinstance(doc, dict):
        raise ValueError(f"an airless configuration document is a JSON object, not "
                         f"{type(doc).__name__}")
    if isinstance(doc.get("config"), dict):
        body, stated = doc["config"], doc.get("config_sha256")
    else:
        body, stated = doc, None
    missing = [k for k in _REQUIRED_FIELDS if k not in body]
    unknown = sorted(set(body) - set(_CONFIG_FIELDS))
    if missing or unknown:
        raise ValueError("not an airless configuration: "
                         + "; ".join(p for p in (f"missing {missing}" if missing else "",
                                                 f"unknown {unknown}" if unknown else "") if p))
    try:
        cfg = AirlessConfig.from_dict(body)
    except (TypeError, KeyError, AttributeError, ValueError) as exc:  # wrongly typed fields
        raise ValueError(f"not an airless configuration: {type(exc).__name__}: {exc}") from exc
    if stated is not None and stated != cfg.sha256():
        raise ValueError(f"the document states config_sha256 {stated}, but its configuration "
                         f"hashes to {cfg.sha256()}")
    return cfg


def load_config_document(path) -> tuple:
    """``(config, source)`` from a saved JSON document
    (:func:`config_from_document`). ``source`` records the path, the
    file's SHA-256 and whether the configuration came from an envelope."""
    import pathlib
    p = pathlib.Path(path)
    raw = p.read_bytes()
    doc = json.loads(raw)
    cfg = config_from_document(doc)
    return cfg, {"path": str(p), "file_sha256": hashlib.sha256(raw).hexdigest(),
                 "envelope": isinstance(doc.get("config"), dict)}
