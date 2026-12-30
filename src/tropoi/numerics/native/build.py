"""Build identity and loading of the native (C++) libraries.

The canonical native implementation is a set of headers under
``tropoi/<layer>/native/pt`` (portable CPU/GPU C++, ``pt/portable.h``) and,
per owning layer, drivers under ``tropoi/<layer>/native/drivers``. Each owner
declares one :class:`Library` in its own ``native/library.py``:

* a CPU extension ``tropoi.<layer>._<name>`` built at installation
  (``setup.py``) from its host driver, called through a plain C ABI with
  ``ctypes``;
* optionally a CUDA driver compiled at run time by NVRTC through CuPy.

A library's identity is its sources and flags: the ``#include "..."`` closure
of its driver, hashed with the compile flags. The CPU library carries the
digest it was built from and :meth:`Library.load` refuses one whose digest or
ABI differs from the installed sources, so a stale or foreign build is never
used. Because the closure is per library, a change to one owner's headers
re-identifies only the libraries that include them.

This module is loaded by ``setup.py`` before ``tropoi`` is installed, so it
uses only the standard library, and it imports nothing above
``tropoi.numerics``.
"""
from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import importlib.util
import pathlib
import re

__all__ = ["DEVICE_OPTIONS", "HOST_FLAGS", "INCLUDE_DIRS", "Library", "NativeLibraryError", "NativeLibraryUnavailable",
           "REBUILD", "TROPOI", "includes"]

#: Host compile flags. -ffp-contract=off is part of the arithmetic contract
#: (pt/portable.h): no product is fused into an FMA.
HOST_FLAGS = ("-O2", "-std=c++14", "-ffp-contract=off", "-fno-fast-math")
#: NVRTC options for device drivers: CuPy's defaults plus C++14 (the include
#: paths are added at run time and are not part of the identity).
DEVICE_OPTIONS = ("--std=c++14",)

TROPOI = pathlib.Path(__file__).resolve().parents[2]
#: The include roots, in layer order (an include resolves against the
#: including file's directory first, then these).
INCLUDE_DIRS = (TROPOI / "numerics" / "native", TROPOI / "physics" / "native",
                TROPOI / "spatial" / "native", TROPOI / "temporal" / "native")
REBUILD = ("build it with a C++ compiler (GCC or Clang): `pip install -e .` from the "
           "repository, or `python setup.py build_ext --inplace` for a source tree used "
           "through PYTHONPATH")

_INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)


class NativeLibraryError(RuntimeError):
    """A native CPU library is missing, stale or incompatible."""


class NativeLibraryUnavailable(NativeLibraryError):
    """The native CPU library cannot be loaded as built from these sources
    (missing, stale or another library): rebuilding it is the remedy, and
    the message says how."""


def includes(path: pathlib.Path, include_dirs=INCLUDE_DIRS) -> list:
    """The quoted-include closure of ``path`` (itself included), sorted by
    path relative to the tropoi package. System includes (<...>) are not
    sources. An include that resolves nowhere is an error."""
    seen, todo = set(), [pathlib.Path(path).resolve()]
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        for inc in _INCLUDE.findall(p.read_text(encoding="utf-8")):
            for root in (p.parent, *include_dirs):
                q = (root / inc).resolve()
                if q.is_file():
                    todo.append(q)
                    break
            else:
                raise FileNotFoundError(f'{p}: #include "{inc}" not found')
    return sorted(seen, key=lambda q: q.relative_to(TROPOI).as_posix())


@dataclasses.dataclass(frozen=True)
class Library:
    """One owner's native library.

    ``module``: the CPU extension (``tropoi.<layer>._<name>``); ``host``: its
    driver (.cpp, which defines ``PyInit_<name>``), or None for a library that
    runs on the GPU only; ``device``: the CUDA driver (.cu) or None;
    ``prefix``: the C symbol prefix of the identity exports
    ``<prefix>_abi_version``, ``<prefix>_build_digest`` and
    ``<prefix>_build_flags``; ``abi``: the ABI version the Python side
    expects (bumped whenever an exported signature changes)."""

    module: str
    host: pathlib.Path | None
    prefix: str
    abi: int
    device: pathlib.Path | None = None

    # -- identity ------------------------------------------------------------------
    def sources(self, driver: pathlib.Path) -> list:
        return includes(driver)

    def digest(self, device: bool = False) -> str:
        """SHA-256 over the sources (path relative to tropoi and content) of
        the host or device driver, and the host flags or device options."""
        driver, flags = (self.device, DEVICE_OPTIONS) if device else (self.host, HOST_FLAGS)
        if driver is None:
            raise ValueError(f"{self.module} has no {'device' if device else 'host'} driver")
        h = hashlib.sha256()
        for p in self.sources(driver):
            h.update(p.relative_to(TROPOI).as_posix().encode() + b"\0")
            h.update(p.read_bytes() + b"\0")
        h.update(("\0".join(flags)).encode())
        return h.hexdigest()

    def extension(self, root: pathlib.Path) -> dict:
        """setuptools.Extension arguments, paths relative to ``root`` (the
        repository)."""
        rel = lambda p: p.relative_to(root).as_posix()                    # noqa: E731
        return dict(name=self.module, sources=[rel(self.host)],
                    include_dirs=[str(d) for d in INCLUDE_DIRS] + [str(self.host.parent)],
                    depends=[str(p) for p in self.sources(self.host)],
                    define_macros=[("PT_BUILD_DIGEST", '"%s"' % self.digest())],
                    extra_compile_args=list(HOST_FLAGS), language="c++", optional=True)

    def device_options(self) -> tuple:
        """NVRTC options of the device driver: include paths, then the
        identity options."""
        return (tuple(f"-I{d}" for d in (*INCLUDE_DIRS, self.device.parent))
                + DEVICE_OPTIONS)

    # -- the CPU library -----------------------------------------------------------
    def load(self, exports=()) -> ctypes.CDLL:
        """The verified CPU library. ``exports``: (name, restype) pairs to
        declare once identity is established (a library from other sources
        may lack later exports). Raises NativeLibraryUnavailable."""
        spec = importlib.util.find_spec(self.module)
        if spec is None or not spec.origin:
            raise NativeLibraryUnavailable(f"the native CPU library {self.module} is not built; "
                                     f"{REBUILD}")
        lib = ctypes.CDLL(spec.origin)
        try:
            abi_fn = getattr(lib, f"{self.prefix}_abi_version")
            digest_fn = getattr(lib, f"{self.prefix}_build_digest")
            abi_fn.restype = ctypes.c_int
            digest_fn.restype = ctypes.c_char_p
            abi, built = abi_fn(), digest_fn().decode()
        except AttributeError as exc:
            raise NativeLibraryUnavailable(f"the library at {spec.origin} is not the native CPU "
                                     f"library {self.module} ({exc}); rebuild it: "
                                     f"{REBUILD}") from exc
        expected = self.digest()
        if abi != self.abi or built != expected:
            raise NativeLibraryUnavailable(
                f"the native CPU library at {spec.origin} was built from other sources "
                f"(ABI {abi}, digest {built[:16]}...; these sources: ABI {self.abi}, "
                f"{expected[:16]}...); rebuild it: {REBUILD}")
        flags = getattr(lib, f"{self.prefix}_build_flags")
        flags.restype = ctypes.c_char_p
        for name, restype in exports:
            getattr(lib, name).restype = restype
        lib.origin = spec.origin
        lib.digest = built
        lib.flags = flags().decode()
        return lib
