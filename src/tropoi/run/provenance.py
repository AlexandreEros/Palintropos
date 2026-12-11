"""Provenance shared by the checkpointed PE runs and the airless runs: the
source tree, the environment and the spherical-harmonic evaluator a run's
arithmetic comes from. No CuPy at import.
"""
from __future__ import annotations

import datetime as _dt
import pathlib
import platform
import subprocess
from typing import Any, Mapping, Optional

import numpy as np

__all__ = ["RunError", "code_identity", "source_identity", "environment_identity",
           "transform_identity", "stored_transform_identity", "now"]

REPO = pathlib.Path(__file__).resolve().parents[3]


class RunError(RuntimeError):
    """The run cannot start, resume, or continue (details in the message)."""


def code_identity() -> dict[str, Any]:
    """git commit of the source tree this module runs from, and dirtiness."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(REPO), *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    try:
        commit = git("rev-parse", "HEAD")
        # tracked or untracked changes to the source tree
        dirty = bool(git("status", "--porcelain", "--untracked-files=normal", "--", "src"))
    except Exception:
        commit, dirty = None, None
    return {"git_commit": commit, "git_dirty": dirty}


#: What a source-tree digest covers: the package's own source and data,
#: never compiled or cached files.
_SOURCE_SUFFIXES = (".py", ".cu", ".cuh", ".cpp", ".h", ".hpp", ".json", ".toml", ".txt",
                    ".csv", ".npz", ".npy")


def source_identity() -> dict[str, Any]:
    """SHA-256 over the installed ``tropoi`` package's source files (sorted
    relative path, NUL, file SHA-256, newline), so an install without a git
    checkout is still identified."""
    import hashlib
    root = pathlib.Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    count = 0
    for path in sorted(p for p in root.rglob("*") if p.is_file()
                       and p.suffix in _SOURCE_SUFFIXES and "__pycache__" not in p.parts):
        rel = path.relative_to(root).as_posix()
        h.update(rel.encode() + b"\0" + hashlib.sha256(path.read_bytes()).hexdigest().encode()
                 + b"\n")
        count += 1
    return {"package_sha256": h.hexdigest(), "package_files": count}


def environment_identity() -> dict[str, Any]:
    env = {"python": platform.python_version(), "numpy": np.__version__,
           "platform": platform.platform()}
    try:
        import cupy as cp
        env["cupy"] = cp.__version__
        env["cuda_runtime"] = int(cp.cuda.runtime.runtimeGetVersion())
        env["cuda_driver"] = int(cp.cuda.runtime.driverGetVersion())
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        name = props["name"]
        env["device"] = name.decode() if isinstance(name, bytes) else str(name)
    except Exception as exc:                           # pragma: no cover (CPU-only)
        env["cupy"] = None
        env["cupy_error"] = str(exc)
    return env


def transform_identity(model: Any) -> dict[str, Any]:
    """Which evaluator of the spherical-harmonic basis a run's arithmetic
    comes from.

    The Gauss lat-lon transform has two interchangeable evaluators of the
    *same* basis -- the dense basis matrix and the separable FFT+Legendre
    path -- chosen per run or by ``TROPOI_SH_BACKEND``. They agree only to
    round-off (~1e-14), so swapping evaluator part-way through an
    experiment mixes two numerics in one run exactly as swapping commit
    would. Recorded in every checkpoint and compared on resume.

    Checkpoints written before this was recorded carry no such key, but
    they are not unknown: see :func:`stored_transform_identity`.
    """
    sh = getattr(model, "sh", None)
    inner = getattr(sh, "sh", sh)
    return {"transform_backend": getattr(sh, "transform_backend", None),
            "transform_evaluator": None if inner is None else type(inner).__name__}


#: What a checkpoint written before the evaluator was recorded must have
#: used: the dense basis matrix was the only evaluator, and the default.
_LEGACY_TRANSFORM = {"transform_backend": "dense",
                     "transform_evaluator": "PointSetSphericalHarmonics"}


def stored_transform_identity(meta: Mapping[str, Any],
                              resolved: dict[str, Any]) -> Optional[dict]:
    """The evaluator a checkpoint was written with, inferring the legacy one.

    A checkpoint from before ``transform_identity`` existed carries no
    ``"transform"`` key, but it is not unknown: the dense basis matrix was
    then the only evaluator of a Gauss lat-lon basis and the default, so
    that is what it used. Inferring it rather than waiving the check is
    what keeps the default moving to the separable evaluator from quietly
    continuing an old experiment on different numerics -- the same
    legacy-inference rule as the missing ``grid`` key in
    :mod:`tropoi.temporal.models`.

    ``resolved`` is this process's :func:`transform_identity`. On a grid
    with no selectable evaluator (geodesic, whose ``transform_backend`` is
    None) there is nothing to infer and nothing to mix, so the check is
    waived as before.
    """
    stored = meta.get("transform")
    if stored is not None:
        return dict(stored)
    if resolved.get("transform_backend") is None:
        return None
    return dict(_LEGACY_TRANSFORM)


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


