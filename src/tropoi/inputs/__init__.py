"""Reusable input definitions: what an experiment is built from.

A definition is one file (TOML or JSON) whose stem is its name, in a
collection directory:

==============  =====================================================
``planets``     bodies: figure, gravity, rotation and pole, primary
``stars``       radiation sources and gravitational primaries
``surfaces``    substrate materials and surface boundary properties
``systems``     orbital initial conditions of bodies at an epoch
``experiments`` complete experiment documents (presets: conveniences)
==============  =====================================================

Built-in definitions ship in this package (``tropoi/inputs/<collection>/``).
User definitions are read by the same code from *roots*, directories that
hold the same collection subdirectories. The roots are searched in this
order:

1. directories passed explicitly (``--definitions DIR``);
2. ``TROPOI_PATH`` (directories separated by ``os.pathsep``);
3. the user data directory, ``$XDG_DATA_HOME/tropoi`` (default
   ``~/.local/share/tropoi``; ``%APPDATA%\\tropoi`` on Windows), when it
   exists;
4. the built-in definitions.

A name defined twice in one collection is an error that names both files;
nothing is silently shadowed. ``tropoi list``, ``tropoi inspect`` and
experiment resolution all use :func:`find`, so what is listed is what is
used.

Import-light: stdlib only; imports nothing from tropoi.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
import tomllib
from dataclasses import dataclass
from importlib import resources
from typing import Iterable

__all__ = ["COLLECTIONS", "PATH_VARIABLE", "SUFFIXES", "Entry", "InputError", "builtin_root",
           "user_root", "roots", "entries", "find", "load", "read"]

#: Collection directory -> the singular noun used in messages and ``inspect``.
COLLECTIONS = {"planets": "planet", "stars": "star", "surfaces": "surface",
               "systems": "system", "experiments": "experiment"}

PATH_VARIABLE = "TROPOI_PATH"
SUFFIXES = (".toml", ".json")


class InputError(ValueError):
    """A definition that cannot be found or read."""


@dataclass(frozen=True)
class Entry:
    collection: str
    name: str
    path: pathlib.Path
    builtin: bool


def builtin_root() -> pathlib.Path:
    return pathlib.Path(str(resources.files("tropoi.inputs")))


def user_root() -> pathlib.Path:
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return pathlib.Path(os.environ["APPDATA"]) / "tropoi"
    base = os.environ.get("XDG_DATA_HOME") or str(pathlib.Path.home() / ".local" / "share")
    return pathlib.Path(base) / "tropoi"


def roots(extra: Iterable = ()) -> list[tuple[pathlib.Path, bool]]:
    """``(root, builtin)`` in search order (module docstring). Explicit and
    ``TROPOI_PATH`` roots must exist; the user data directory need not."""
    out = []
    for d in list(extra) + [d for d in os.environ.get(PATH_VARIABLE, "").split(os.pathsep) if d]:
        path = pathlib.Path(d)
        if not path.is_dir():
            raise InputError(f"definition directory {path} does not exist")
        out.append((path, False))
    user = user_root()
    if user.is_dir():
        out.append((user, False))
    out.append((builtin_root(), True))
    return out


def _collection(collection: str) -> str:
    if collection not in COLLECTIONS:
        raise InputError(f"unknown collection {collection!r} "
                         f"(known: {', '.join(COLLECTIONS)})")
    return collection


def entries(collection: str, extra: Iterable = ()) -> dict[str, Entry]:
    """Every named definition of ``collection`` on the search path."""
    _collection(collection)
    found: dict[str, Entry] = {}
    for root, builtin in roots(extra):
        directory = root / collection
        if not directory.is_dir():
            continue
        try:
            listing = sorted(directory.iterdir())
        except OSError as exc:
            raise InputError(f"{directory}: cannot be listed ({exc.strerror or exc})") from None
        for path in listing:
            if path.suffix not in SUFFIXES or path.name.startswith((".", "_")):
                continue
            name = path.stem
            if name in found and found[name].path.resolve() != path.resolve():
                raise InputError(f"{COLLECTIONS[collection]} {name!r} is defined twice: "
                                 f"{found[name].path} and {path}")
            found.setdefault(name, Entry(collection, name, path, builtin))
    return found


def is_path(target: str) -> bool:
    return target.endswith(SUFFIXES) or os.sep in target or "/" in target


def find(collection: str, target: str, extra: Iterable = ()) -> Entry:
    """The definition ``target`` names: a file path, or a name on the
    search path."""
    if is_path(target):
        path = pathlib.Path(target)
        if not path.is_file():
            raise InputError(f"no {COLLECTIONS[_collection(collection)]} definition at {path}")
        return Entry(collection, path.stem, path, False)
    known = entries(collection, extra)
    if target not in known:
        names = ", ".join(sorted(known)) or "none"
        raise InputError(f"unknown {COLLECTIONS[collection]} {target!r} (known: {names}; "
                         f"'tropoi list {collection}' describes them)")
    return known[target]


def read(path: pathlib.Path) -> tuple[dict, bytes]:
    """``(content, raw bytes)`` of a TOML or JSON file."""
    try:
        raw = pathlib.Path(path).read_bytes()
    except OSError as exc:
        raise InputError(f"{path}: cannot be read ({exc.strerror or exc})") from None
    try:
        if str(path).endswith(".json"):
            content = json.loads(raw.decode("utf-8"))
        else:
            content = tomllib.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise InputError(f"{path}: {exc}") from None
    if not isinstance(content, dict):
        raise InputError(f"{path}: a definition is a table")
    return content, raw


def load(collection: str, target: str, extra: Iterable = ()) -> tuple[dict, dict]:
    """``(content, source)`` of a definition; ``source`` records its
    collection, name, path, SHA-256 and whether it is built in."""
    entry = find(collection, target, extra)
    content, raw = read(entry.path)
    return content, {"collection": collection, "name": entry.name, "path": str(entry.path),
                     "sha256": hashlib.sha256(raw).hexdigest(), "builtin": entry.builtin}
