"""Let CuPy find the CUDA libraries installed by pip (the ``cuda`` extra).

CuPy opens the CUDA libraries by name, and the dynamic loader does not look
inside ``site-packages/nvidia/``. A library that is already loaded is found by
name wherever it lies, so loading them just before CuPy is imported replaces
an ``LD_LIBRARY_PATH`` that would have to be exported in every shell.

Linux only. With none of the packages installed (a CUDA toolkit supplies the
libraries) this does nothing. Standard library only: ``setup.py`` imports it.
"""
from __future__ import annotations

import ctypes
import importlib.util
import sys
from pathlib import Path

__all__ = ["LIBRARIES", "install", "preload"]

#: ``site-packages/nvidia/<folder>/lib``: files, each after those it needs.
LIBRARIES = {
    "cuda_nvrtc": ("libnvrtc-builtins.so.11.8", "libnvrtc.so.11.2"),
    "cublas": ("libcublasLt.so.11", "libcublas.so.11"),
    "cufft": ("libcufft.so.10",),
    "curand": ("libcurand.so.10",),
}


def preload() -> list[str]:
    """Load the installed libraries and return their paths. One that is
    absent or does not load is left for CuPy to report when it needs it."""
    spec = importlib.util.find_spec("nvidia")
    loaded = []
    for root in (spec.submodule_search_locations or ()) if spec else ():
        for folder, names in LIBRARIES.items():
            for name in names:
                path = Path(root, folder, "lib", name)
                if path.is_file():
                    try:
                        ctypes.CDLL(str(path))
                    except OSError:
                        continue
                    loaded.append(str(path))
    return loaded


class _BeforeCuPy:
    """An import hook that finds nothing: it preloads when CuPy is first
    looked for, so commands that never use the GPU do not pay for it."""

    def find_spec(self, name, path=None, target=None):
        if name == "cupy":
            sys.meta_path.remove(self)
            preload()
        return None


def install() -> None:
    if not sys.platform.startswith("linux"):
        return
    if "cupy" in sys.modules:
        preload()
    elif not any(isinstance(f, _BeforeCuPy) for f in sys.meta_path):
        sys.meta_path.insert(0, _BeforeCuPy())
