"""How a name becomes an experiment.

Experiment definitions form the ``experiments`` collection of
:mod:`tropoi.inputs`: built-in ones ship in ``tropoi/inputs/experiments``,
and user ones are found by the same code in the ``experiments``
subdirectory of each definition root (``--definitions DIR``,
``TROPOI_PATH``, the user data directory). A path to a document always
works and is never looked up by name.

``tropoi list experiments``, ``tropoi inspect experiment NAME`` and
``tropoi run NAME`` all go through :func:`resolve`, so what is listed is
what runs.

Import-light: stdlib (and the CPU-only configuration modules the models
resolve into).
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

from tropoi import inputs
from tropoi.run.experiment.document import (DOCUMENT_SCHEMA, SUFFIXES, Document,
                                            DocumentError, apply_overrides, merge,
                                            read_document)

__all__ = ["Definition", "definitions", "find", "load", "resolve"]


@dataclass(frozen=True)
class Definition:
    name: str
    path: pathlib.Path
    builtin: bool


def definitions(extra: Iterable = ()) -> dict[str, Definition]:
    """Every named experiment on the search path."""
    try:
        found = inputs.entries("experiments", extra)
    except inputs.InputError as exc:
        raise DocumentError(str(exc)) from None
    return {k: Definition(e.name, e.path, e.builtin) for k, e in found.items()}


def _is_path(target: str) -> bool:
    return inputs.is_path(target)


def find(target: str, extra: Iterable = ()) -> Definition:
    """The definition a command-line target names: a document path, or a
    name on the search path."""
    try:
        e = inputs.find("experiments", target, extra)
    except inputs.InputError as exc:
        raise DocumentError(str(exc)) from None
    return Definition(e.name, e.path, e.builtin)


def load(target: str, extra: Iterable = (), _seen: Optional[list] = None) -> Document:
    """The document ``target`` names, with its ``extends`` chain merged."""
    definition = find(target, extra)
    seen = list(_seen or [])
    key = str(definition.path.resolve())
    if key in seen:
        raise DocumentError(f"{definition.path}: 'extends' forms a cycle")
    seen.append(key)
    content, raw = read_document(definition.path)
    import hashlib
    source = {"path": str(definition.path), "sha256": hashlib.sha256(raw).hexdigest(),
              "builtin": definition.builtin}
    base_name = content.get("extends")
    if base_name is not None:
        if not isinstance(base_name, str):
            raise DocumentError(f"{definition.path}: 'extends' names one experiment")
        if _is_path(base_name) and not pathlib.Path(base_name).is_absolute():
            base_name = str(definition.path.parent / base_name)
        base = load(base_name, extra, seen)
        body = {k: v for k, v in content.items() if k != "extends"}
        # a description belongs to the document that states it
        merged = merge({k: v for k, v in base.content.items() if k != "description"}, body)
        return Document(definition.name, merged, base.sources + [source])
    schema = content.get("schema", DOCUMENT_SCHEMA)
    if schema != DOCUMENT_SCHEMA:
        raise DocumentError(f"{definition.path}: unknown schema {schema!r} "
                            f"(expected {DOCUMENT_SCHEMA!r})")
    if "model" not in content:
        raise DocumentError(f"{definition.path}: a document names its 'model'")
    return Document(definition.name, dict(content), [source])


def resolve(target: str, overrides: Sequence[str] = (), extra: Iterable = ()):
    """``(document, resolved)``: the merged document with ``overrides``
    applied, and the model's resolved experiment
    (:class:`tropoi.run.experiment.models.Resolved`). CPU only."""
    from tropoi.run.experiment.models import resolve_document
    document = load(target, extra)
    if overrides:
        document = Document(document.name, apply_overrides(document.content, overrides),
                            document.sources, tuple(overrides))
    resolved = resolve_document(document, extra)
    return resolved.document, resolved
