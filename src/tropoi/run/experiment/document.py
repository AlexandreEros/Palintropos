"""The experiment document: one data description of an experiment.

An experiment document is a TOML (or JSON) file. It names the equations
(``model``) and describes the experiment by responsibility, in sections that
mean the same thing whatever the model:

``[planet]``         geometry, gravity and rotation
``[orbit]``, ``[star]``  orbital geometry and the illuminating star
``[atmosphere]``     composition and thermodynamic properties
``[surface]``, ``[terrain]``  materials, surface structure and topography
``[initial]``        the initial condition
``[physics]``        the enabled physical processes and their parameters
``[discretization]`` spatial resolution and grids
``[integration]``    the time step and the numerical dissipation
``[time]``           duration (and spin-up)
``[termination]``    a stopping condition other than the duration
``[output]``         snapshots, statistics, checkpoints, where results go

A section holds only what the experiment states; anything left out takes
the model's ordinary default. Each model reads the keys it understands
(:mod:`tropoi.run.experiment.models`) and every key it does not read is an
error, so a misspelt or inapplicable setting is never silently ignored.

A document may start from another (``extends = "<name or path>"``): its
tables are merged key by key over the base, and a value replaces the
base's value. Command-line overrides (``--set section.key=value``) are
applied last, the same way.

Import-light: stdlib only.
"""
from __future__ import annotations

import copy
import hashlib
import json
import pathlib
import tomllib
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

__all__ = ["DOCUMENT_SCHEMA", "SECTIONS", "DocumentError", "Document", "Reader",
           "read_document", "merge", "parse_override", "apply_overrides"]

DOCUMENT_SCHEMA = "palintropos.experiment/1"

#: Top-level keys of a document other than its sections.
HEADER_KEYS = ("schema", "model", "description", "id", "extends", "reference")

SECTIONS = ("planet", "orbit", "star", "atmosphere", "surface", "terrain", "initial",
            "physics", "discretization", "integration", "time", "termination", "output",
            "provenance")

SUFFIXES = (".toml", ".json")

#: Spellings of one quantity. A document states at most one of each group;
#: an override or an extending document that states one replaces the others
#: (restating the rotation as a period replaces an angular velocity).
ALTERNATIVES = (
    ("planet.rotation_period", "planet.angular_velocity_rad_s"),
    ("planet.spins_per_orbit", "planet.mean_solar_day"),
    ("atmosphere.cp_j_kg_k", "atmosphere.kappa", "atmosphere.cp_temperature_k"),
    ("atmosphere.composition", "atmosphere.gas_constant_j_kg_k"),
    ("orbit.stellar_constant_w_m2", "star.luminosity_w"),
    ("orbit.period", "star.gm_m3_s2"),
    ("discretization.levels", "discretization.sigma_interfaces"),
    ("output.snapshots", "output.snapshot_interval"),
)

#: ``(first, second)``: restating a quantity of ``first`` also replaces
#: ``second``, but not the reverse. A planet has one rotation, its sidereal
#: rotation; a spin stated as a ratio to the orbit or as a mean solar day
#: only re-expresses it for the illumination. Restating the rotation must
#: not leave the old one in the sky.
SUPERSEDES = (
    (("planet.rotation_period", "planet.angular_velocity_rad_s"),
     ("planet.spins_per_orbit", "planet.mean_solar_day")),
)


class DocumentError(ValueError):
    """An experiment document that cannot be read or resolved."""


def read_document(path) -> tuple[dict, bytes]:
    """The parsed document and its raw bytes."""
    p = pathlib.Path(path)
    raw = p.read_bytes()
    try:
        if p.suffix == ".json":
            doc = json.loads(raw)
        else:
            doc = tomllib.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise DocumentError(f"{p}: {exc}") from None
    if not isinstance(doc, dict):
        raise DocumentError(f"{p}: an experiment document is a table, not "
                            f"{type(doc).__name__}")
    return doc, raw


def _paths(node: dict, prefix: str = "") -> set:
    out = set()
    for key, value in node.items():
        out.add(prefix + key)
        if isinstance(value, dict):
            out |= _paths(value, prefix + key + ".")
    return out


def _drop(node: dict, path: str) -> None:
    *parents, last = path.split(".")
    for key in parents:
        node = node.get(key)
        if not isinstance(node, dict):
            return
    node.pop(last, None)


def restate(base: dict, stated) -> dict:
    """A copy of ``base`` without the alternative spellings of every
    quantity in ``stated`` (key paths) (:data:`ALTERNATIVES`)."""
    out = copy.deepcopy(base)
    stated = set(stated)
    for group in ALTERNATIVES:
        given = stated.intersection(group)
        for path in group:
            if given and path not in given:
                _drop(out, path)
    for first, second in SUPERSEDES:
        if stated.intersection(first) and not stated.intersection(second):
            for path in second:
                _drop(out, path)
    return out


def _mergeable(base, over) -> bool:
    """Two tables merge key by key, unless they are of different kinds
    (``kind = "latlon"`` over ``kind = "points"``): a table of another kind
    replaces the old one whole."""
    return (isinstance(over, dict) and isinstance(base, dict)
            and ("kind" not in over or over.get("kind") == base.get("kind")))


def merge(base: dict, over: dict) -> dict:
    """``over`` merged into a copy of ``base``: tables key by key (unless
    their ``kind`` differs), every other value replaced, and a quantity
    ``over`` restates in another spelling replaced too (:func:`restate`)."""
    out = restate(base, _paths(over))
    for key, value in over.items():
        if _mergeable(out.get(key), value):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def parse_override(text: str) -> tuple[list[str], Any]:
    """``section.key=value`` as a key path and a value. The value is read
    as TOML (``3.4e6``, ``true``, ``"10 d"``, ``[1, 2]``, ``{kind = "x"}``);
    anything that is not valid TOML is taken as a string, so ``--set
    time.duration=10 d`` needs no quotes."""
    if "=" not in text:
        raise DocumentError(f"--set {text!r}: expected section.key=value")
    path, raw = text.split("=", 1)
    keys = [k.strip() for k in path.strip().split(".")]
    if not all(keys):
        raise DocumentError(f"--set {text!r}: empty key")
    raw = raw.strip()
    try:
        value = tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        value = raw
    return keys, value


def apply_overrides(doc: dict, overrides) -> dict:
    """The document with every ``section.key=value`` override applied."""
    out = copy.deepcopy(doc)
    for text in overrides or ():
        keys, value = parse_override(text)
        out = restate(out, [".".join(keys)])
        node = out
        for key in keys[:-1]:
            child = node.setdefault(key, {})
            if not isinstance(child, dict):
                raise DocumentError(f"--set {text!r}: {key!r} is not a table")
            node = child
        if _mergeable(node.get(keys[-1]), value):
            node[keys[-1]] = merge(node[keys[-1]], value)
        else:
            node[keys[-1]] = value
    return out


@dataclass
class Document:
    """A resolved document: the merged content and where it came from."""

    name: str
    content: dict
    sources: list = field(default_factory=list)   # [{"path", "sha256"}], base first
    overrides: tuple = ()

    @property
    def model(self) -> str:
        return self.content["model"]

    def canonical_json(self) -> str:
        return json.dumps(self.content, sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


_MISSING = object()


class Reader:
    """Reads a document's keys and remembers which were read, so that
    :meth:`finish` can refuse every key no model consumed."""

    def __init__(self, content: dict, model: str):
        self.content = content
        self.model = model
        self.used: set = set()

    def _lookup(self, path: str):
        node: Any = self.content
        for key in path.split("."):
            if not isinstance(node, dict) or key not in node:
                return _MISSING
            node = node[key]
        return node

    def has(self, path: str) -> bool:
        return self._lookup(path) is not _MISSING

    def get(self, path: str, default: Any = None,
            convert: Optional[Callable[[Any], Any]] = None) -> Any:
        """The value at ``section.key`` (``default`` when absent), marked as
        read; ``convert`` is applied to a present value and its errors name
        the key."""
        value = self._lookup(path)
        if value is _MISSING:
            return default
        self.used.add(path)
        if convert is None:
            return value
        try:
            return convert(value)
        except (TypeError, ValueError) as exc:
            raise DocumentError(f"{path}: {exc}") from None

    def put(self, target: dict, path: str, name: str,
            convert: Optional[Callable[[Any], Any]] = None) -> None:
        """Set ``target[name]`` from ``section.key`` when the document has it."""
        if self.has(path):
            target[name] = self.get(path, convert=convert)

    def one_of(self, *paths: str) -> Optional[str]:
        """The one of ``paths`` the document states, or None; refuses two."""
        given = [p for p in paths if self.has(p)]
        if len(given) > 1:
            raise DocumentError(f"give one of {', '.join(given)}, not several: they state "
                                "the same quantity")
        return given[0] if given else None

    def finish(self) -> None:
        unread = []

        def walk(node, prefix):
            for key, value in node.items():
                path = f"{prefix}{key}"
                if path in self.used:
                    continue
                if isinstance(value, dict) and value:
                    walk(value, path + ".")
                else:
                    unread.append(path)
        for key, value in self.content.items():
            if key in HEADER_KEYS or key in self.used:
                continue
            if key not in SECTIONS:
                unread.append(key)
            elif isinstance(value, dict):
                walk(value, key + ".")
            elif key not in self.used:
                unread.append(key)
        if unread:
            raise DocumentError(
                f"the {self.model} model does not use: {', '.join(sorted(unread))}")
