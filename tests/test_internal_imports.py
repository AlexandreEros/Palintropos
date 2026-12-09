"""Every ``from tropoi... import name`` in the package, its tools, tests and
examples names something that exists, function-scope imports included.

A removed public name (#119 retired the airless Mercury factories) must not
survive in a research tool that is only run by hand. Modules that cannot be
imported here for a missing third-party package (CuPy on CPU CI) are
skipped; the scan is complete where they import.
"""
from __future__ import annotations

import ast
import importlib
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TREES = ("src", "tools", "tests", "examples")


def _imports():
    for tree in TREES:
        for path in sorted((ROOT / tree).rglob("*.py")):
            module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(module):
                if (isinstance(node, ast.ImportFrom) and node.level == 0 and node.module
                        and node.module.split(".")[0] == "tropoi"):
                    yield path.relative_to(ROOT), node


def test_tropoi_imports_name_what_exists():
    missing = []
    for path, node in _imports():
        try:
            module = importlib.import_module(node.module)
        except ModuleNotFoundError as exc:
            if (exc.name or "").split(".")[0] == "tropoi":
                missing.append(f"{path}:{node.lineno}: no module {node.module}")
            continue                      # a third-party package absent here
        for alias in node.names:
            if alias.name == "*" or hasattr(module, alias.name):
                continue
            try:
                importlib.import_module(f"{node.module}.{alias.name}")
            except ModuleNotFoundError:
                missing.append(f"{path}:{node.lineno}: {node.module}.{alias.name}")
    assert missing == []
