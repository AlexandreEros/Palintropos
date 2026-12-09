"""Where experiment definitions are found, and how a name becomes an experiment.

Built-in definitions ship in ``tropoi/run/experiment/definitions``. A user
adds their own by putting documents in a directory and naming it in
``TROPOI_EXPERIMENT_PATH`` (directories separated by ``os.pathsep``) or
with ``--definitions DIR``. Built-in and user definitions are read by the
same code: a definition is a file whose stem is its name. A name defined in
two places is an error (there is no silent shadowing); a path to a document
always works and is never looked up by name.

``tropoi list experiments``, ``tropoi inspect NAME`` and ``tropoi run NAME``
all go through :func:`resolve`, so what is listed is what runs.

Import-light: stdlib (and the CPU-only configuration modules the models
resolve into).
"""
from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass
from importlib import resources
from typing import Iterable, Optional, Sequence

from tropoi.run.experiment.document import (DOCUMENT_SCHEMA, SUFFIXES, Document,
                                            DocumentError, apply_overrides, merge,
                                            read_document)

__all__ = ["PATH_VARIABLE", "Definition", "builtin_directory", "search_directories",
           "definitions", "find", "load", "resolve"]

PATH_VARIABLE = "TROPOI_EXPERIMENT_PATH"


@dataclass(frozen=True)
class Definition:
    name: str
    path: pathlib.Path
    builtin: bool


def builtin_directory() -> pathlib.Path:
    return pathlib.Path(str(resources.files("tropoi.run.experiment") / "definitions"))


def search_directories(extra: Iterable = ()) -> list[tuple[pathlib.Path, bool]]:
    """``(directory, builtin)`` in search order: ``extra``, then
    ``TROPOI_EXPERIMENT_PATH``, then the built-in definitions."""
    dirs = [pathlib.Path(d) for d in extra]
    dirs += [pathlib.Path(d) for d in os.environ.get(PATH_VARIABLE, "").split(os.pathsep) if d]
    out = [(d, False) for d in dirs]
    out.append((builtin_directory(), True))
    return out


def definitions(extra: Iterable = ()) -> dict[str, Definition]:
    """Every named definition on the search path. A name found twice is an
    error that names both files."""
    found: dict[str, Definition] = {}
    for directory, builtin in search_directories(extra):
        if not directory.is_dir():
            if not builtin:
                raise DocumentError(f"definition directory {directory} does not exist")
            continue
        for path in sorted(directory.iterdir()):
            if path.suffix not in SUFFIXES or path.name.startswith((".", "_")):
                continue
            name = path.stem
            if name in found and found[name].path.resolve() != path.resolve():
                raise DocumentError(f"experiment {name!r} is defined twice: "
                                    f"{found[name].path} and {path}")
            found.setdefault(name, Definition(name, path, builtin))
    return found


def _is_path(target: str) -> bool:
    return target.endswith(SUFFIXES) or os.sep in target or "/" in target


def find(target: str, extra: Iterable = ()) -> Definition:
    """The definition a command-line target names: a document path, or a
    name on the search path."""
    if _is_path(target):
        path = pathlib.Path(target)
        if not path.is_file():
            raise DocumentError(f"no experiment document at {path}")
        return Definition(path.stem, path, False)
    known = definitions(extra)
    if target not in known:
        names = ", ".join(sorted(known)) or "none"
        raise DocumentError(f"unknown experiment {target!r} (known: {names}; "
                            "'tropoi list experiments' describes them)")
    return known[target]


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
    return document, resolve_document(document)
