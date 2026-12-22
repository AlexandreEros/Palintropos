"""``tropoi viewer``: find the archives, choose one, open the window.

Imports CuPy and pyglet only once there is something to open, so a wrong path
or a missing dependency is reported before any window or CUDA context exists.
"""
from __future__ import annotations

import os
import platform
from pathlib import Path

from tropoi.representation.archive.trop import is_trop

from .archive import Search, candidates, describe, is_run

INSTALL = 'pip install "pyglet==2.1.19"   (or, from a checkout: pip install -e ".[viewer]")'


def search_roots(runs) -> list[Path]:
    """``runs`` as given (capsules or directories), or the current directory's ``runs`` and ``docs/runs``."""
    roots = [Path(r) for r in runs] or [p for p in (Path("runs"), Path("docs/runs")) if p.is_dir()]
    if not roots:
        raise ValueError("no runs/ directory here: change to the directory holding it, or name a run "
                         "(tropoi viewer RUN)")
    for r in roots:
        if not (r.is_dir() or is_trop(r)):
            raise ValueError(f"no such run: {r} (a .trop capsule or a directory)")
    return roots


def require():
    """Import what the window needs; raises RuntimeError saying what is missing."""
    if "microsoft" in platform.release().lower():
        os.environ.setdefault("GALLIUM_DRIVER", "d3d12")    # WSLg otherwise draws on the CPU
    try:
        import pyglet
    except ImportError as err:
        raise RuntimeError(f"the GPU viewer needs pyglet: {INSTALL}") from err
    try:
        import cupy as cp
        cp.cuda.runtime.memGetInfo()
    except Exception as err:   # CuPy raises its own classes for a missing driver or library
        raise RuntimeError(f"the GPU viewer needs CuPy and a CUDA GPU ({err}); "
                           "'tropoi view RUN' works without one") from err
    try:
        pyglet.display.get_display()
    except Exception as err:   # pyglet's own class, different on each platform
        raise RuntimeError(f"the GPU viewer needs a desktop session ({type(err).__name__})") from err


def launch(runs, options=None) -> int:
    roots = search_roots(runs)
    named = [describe(r) for r in roots] if runs and all(map(is_run, roots)) else None
    paths = None if named else candidates(roots)
    if paths == []:
        raise ValueError("no saved runs under " + ", ".join(map(str, roots)))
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
        window.run(infos, window.Options(**(options or {})), start=start)
    return 0


__all__ = ["launch", "search_roots", "require"]
