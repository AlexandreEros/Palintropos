"""Finding the CUDA libraries pip installed, without LD_LIBRARY_PATH (CPU)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tropoi.numerics import cuda_libraries

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only")


def _python(code: str, path) -> str:
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                          env={"PYTHONPATH": path, "PATH": "/usr/bin:/bin"})
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_the_libraries_are_loaded_once_and_only_when_cupy_is_imported(tmp_path):
    (tmp_path / "cupy.py").write_text("")
    code = ("import sys, tropoi\nfrom tropoi.numerics import cuda_libraries as c\n"
            "calls = []\nc.preload = lambda: calls.append(1)\n"
            "import json; before = list(calls)\nimport cupy, cupy as again\n"
            "print(before, calls, any(type(f).__name__ == '_BeforeCuPy' for f in sys.meta_path))")
    assert _python(code, f"{tmp_path}:{ROOT / 'src'}") == "[] [1] False"


def test_absent_or_broken_libraries_are_left_for_cupy_to_report(tmp_path, monkeypatch):
    folder = tmp_path / "nvidia" / "cufft" / "lib"
    folder.mkdir(parents=True)
    (folder / "libcufft.so.10").write_bytes(b"not a library")
    monkeypatch.syspath_prepend(tmp_path)
    assert not [p for p in cuda_libraries.preload() if p.startswith(str(tmp_path))]


def test_the_extra_installs_every_library_that_is_looked_for():
    import tomllib
    with open(ROOT / "pyproject.toml", "rb") as f:
        extras = tomllib.load(f)["project"]["optional-dependencies"]
    packages = {r.split("==")[0] for r in extras["cuda"]}
    assert packages == {f"nvidia-{name.replace('_', '-')}-cu11" for name in cuda_libraries.LIBRARIES}
    assert "palintropos[cuda]" in extras["viewer"]
