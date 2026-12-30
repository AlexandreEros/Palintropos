"""``tropoi viewer``: find the archives, choose one, open the window.

Imports CuPy and pyglet only once there is something to open, so a wrong path
or a missing dependency is reported before any window or CUDA context exists.
"""
from __future__ import annotations

import os
import platform
import sys
from importlib import import_module
from pathlib import Path

from tropoi.representation.archive.external import is_external
from tropoi.representation.archive.trop import is_trop

from .archive import Search, candidates, describe, is_run

#: In a checkout; both install the window library and, on Linux, the CUDA libraries.
INSTALL = 'uv sync --extra viewer   (or: pip install -e ".[viewer]")'


def search_roots(runs) -> list[Path]:
    """``runs`` as given (capsules or directories), or the current directory's ``runs`` and ``docs/runs``."""
    roots = [Path(r) for r in runs] or [p for p in (Path("runs"), Path("docs/runs")) if p.is_dir()]
    if not roots:
        raise ValueError("no runs/ directory here: change to the directory holding it, or name a run "
                         "(tropoi viewer RUN)")
    for r in roots:
        if not (r.is_dir() or is_trop(r) or is_external(r)):
            raise ValueError(f"no such run: {r} (a .trop capsule, a .gcm file or a directory)")
    return roots


def require():
    """Check everything the window needs before any data is loaded; raises
    RuntimeError listing all that is missing, not only the first."""
    if "microsoft" in platform.release().lower():
        os.environ.setdefault("GALLIUM_DRIVER", "d3d12")    # WSLg otherwise draws on the CPU
    packages, system = [], []

    def check(missing: list, what: str, probe) -> bool:
        try:
            probe()
        except Exception as err:   # CuPy and pyglet raise their own classes, different on each platform
            missing.append(f"{what} ({type(err).__name__}: {str(err).strip()})")
            return False
        return True

    if check(packages, "pyglet, which draws the window", lambda: import_module("pyglet")):
        # finds the display, then loads OpenGL and the window system
        check(system, "a desktop session with OpenGL", lambda: (
            import_module("pyglet.display").get_display(), import_module("pyglet.window")))
    if check(packages, "CuPy", lambda: import_module("cupy")):
        import cupy as cp
        check(system, "an NVIDIA GPU and its driver", cp.cuda.runtime.memGetInfo)
        # CuPy opens these only when first used, which would be mid-drawing
        libs = "cupy_backends.cuda.libs."
        check(packages, "the CUDA run-time compiler, NVRTC",
              lambda: import_module(libs + "nvrtc").getVersion())
        check(packages, "the CUDA linear algebra library, cuBLAS",
              lambda: import_module(libs + "cublas"))
    if not (packages or system):
        return
    lines = ["the GPU viewer cannot start; missing:", *(f"  - {m}" for m in packages + system)]
    if packages:
        lines.append(f"Install what it needs with: {INSTALL}")
        if platform.system() == "Windows":
            lines.append("On Windows the CUDA libraries come from the CUDA Toolkit 11.8.")
    lines.append("Details: the Install section of README.md. 'tropoi view RUN' opens a run in the "
                 "browser without a GPU.")
    raise RuntimeError("\n".join(lines))


def launch(runs, options=None, opening=None) -> int:
    """Open the window on ``runs``. ``opening`` (opening.Opening) is tried on the first run's metadata
    before any data is loaded, so a selection the run cannot show is refused at once."""
    roots = search_roots(runs)
    named = [describe(r) for r in roots] if runs and all(map(is_run, roots)) else None
    paths = None if named else candidates(roots)
    if paths == []:
        raise ValueError("no saved runs under " + ", ".join(map(str, roots)))
    if named and opening is not None:
        opening.check(named[0])
    require()
    from . import picker, window
    if named:
        infos, start = named, 0
    else:
        search = Search(paths)
        try:
            start = picker.choose(search)
        finally:
            search.stop()
        infos = search.infos
        if not infos and search.done:
            raise ValueError("no BVE, SWE or PE run with saved spectral states under "
                             + ", ".join(map(str, roots)))
    if start is not None:
        if opening is not None and not named:
            opening.check(infos[start])
        note = opening.note(infos[start]) if opening is not None else ""
        if note:
            print(f"warning: {note}", file=sys.stderr, flush=True)
        window.run(infos, window.Options(**(options or {})), start=start, opening=opening)
    return 0


__all__ = ["launch", "search_roots", "require"]
