"""Build of the native CPU libraries (the rest of the configuration is in
pyproject.toml).

Each owning layer declares its library in ``tropoi/<layer>/native/
library.py`` (tropoi.numerics.native.build.Library): an ordinary setuptools
extension with a plain C ABI, compiled with the host flags of
tropoi/numerics/native/build.py, which also supplies the build digest
compiled into it (checked at load time). The libraries are optional: without
a C++ compiler the package installs and GPU execution works; CPU execution
then fails with instructions to build them. Linux and macOS (GCC or Clang)
only for now: MSVC does not accept the flags.
"""
import importlib
import pathlib
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

HERE = pathlib.Path(__file__).resolve().parent
# The declarations import only the standard library and tropoi.numerics.native.
# build, and the package initializers on the way import nothing, so they load
# from the source tree before tropoi is installed.
sys.path.insert(0, str(HERE / "src"))
# A layer that owns several libraries lists them as LIBRARIES. One without a
# host driver runs on the GPU only and has nothing to build here.
_DECLARATIONS = [importlib.import_module(f"tropoi.{layer}.native.library")
                 for layer in ("numerics", "physics", "spatial", "temporal")]
LIBRARIES = [lib for mod in _DECLARATIONS
             for lib in getattr(mod, "LIBRARIES", (mod.LIBRARY,)) if lib.host is not None]
HOST_FLAGS = importlib.import_module("tropoi.numerics.native.build").HOST_FLAGS
del sys.path[0]


class BuildNative(build_ext):
    """Record the compiler identity next to the flags in the library."""

    def build_extensions(self):
        if self.compiler.compiler_type == "msvc":
            # MSVC would ignore the GCC/Clang flags (no -ffp-contract=off) while
            # the library would still carry a digest claiming them: skip it.
            self.warn("the native CPU libraries need GCC or Clang; not built "
                      "(GPU execution is unaffected, CPU execution will report it)")
            self.extensions = []
            return
        cxx = self.compiler.compiler_so[0] if getattr(self.compiler, "compiler_so", None) else "?"
        try:
            version = subprocess.run([cxx, "--version"], capture_output=True, text=True,
                                     timeout=60).stdout.splitlines()[0]
        except Exception:                                       # noqa: BLE001
            version = "unknown"
        for ext in self.extensions:
            ext.define_macros.append(
                ("PT_BUILD_FLAGS", '"%s"' % (f"{version}; " + " ".join(HOST_FLAGS))
                 .replace('"', "'")))
        super().build_extensions()


setup(
    ext_modules=[Extension(**lib.extension(HERE)) for lib in LIBRARIES],
    cmdclass={"build_ext": BuildNative},
)
