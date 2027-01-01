"""The ``.trop`` capsule: one finished run in one portable ZIP file.

Members::

    atmosphere.npy   (time, variable, layer, degree l, order m)     complex
    surface.npy      (time, variable, 1, latitude | l, longitude | m)
    substrate.npy    (time, variable, layer, latitude, longitude)
    radiation.npy    (time, variable, interface, latitude, longitude)
    trop.json        what the arrays hold, and what made them
    run/...          the run's own records, byte for byte (configuration,
                     manifest, events, series, statistics, figures, ...)

Every array has five axes, singleton where a model has nothing to put
there, and its own time axis; an array the model has no use for has zero
samples. ``trop.json`` states, per array, the variables (name, units,
representation, stored offset), the sample times in seconds and the steps
they belong to; and, for the run, the grids, the vertical coordinates, the
physical constants, the original command line and the resolved
configuration. Nothing in it refers to a file outside the capsule.

``surface.npy`` holds fields of both representations. A spectral variable
(ln p_s) fills the ``[0:l_max+1, 0:l_max+1]`` corner of the horizontal
axes; a gridded one (the surface temperature) fills ``[0:nlat, 0:nlon]``
and has a zero imaginary part. Each variable's ``extent`` says which part
is its own; the rest is zero.

A value is ``stored + offset``: temperatures of a conductive ground are
kept as the anomaly the model integrates, with ``offset`` 300 K.

The arrays are ordinary compressed ``.npy`` members, so NumPy alone reads
a capsule: ``numpy.load("run.trop")["atmosphere"]``. :class:`Trop` reads
one sample at a time instead. NumPy and the standard library only.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import math
import os
import shutil
import tempfile
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from tropoi.representation.archive.local_resource import resource

__all__ = ["ARRAYS", "AXES", "FORMAT", "METADATA", "RECORDS", "SUFFIX", "Trop", "TropError",
           "TropWriter", "assets_directory", "is_trop", "source_of", "unpacked"]

SUFFIX = ".trop"
FORMAT = "palintropos.trop/1"
METADATA = "trop.json"
RECORDS = "run/"
ARRAYS = ("atmosphere", "surface", "substrate", "radiation")
AXES = {"atmosphere": ("time", "variable", "layer", "degree", "order"),
        "surface": ("time", "variable", "layer", "latitude or degree", "longitude or order"),
        "substrate": ("time", "variable", "layer", "latitude", "longitude"),
        "radiation": ("time", "variable", "interface", "latitude", "longitude")}


class TropError(ValueError):
    """A capsule that is damaged, incomplete or of an unknown format."""


def is_trop(path) -> bool:
    path = Path(path)
    return path.suffix == SUFFIX and path.is_file()


def _strict(value):
    """``value`` for standard JSON, which has no infinity or NaN (a planet that
    does not rotate has an infinite day): those become the strings ``"inf"``,
    ``"-inf"`` and ``"nan"``, which ``float`` reads back."""
    if isinstance(value, dict):
        return {k: _strict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _fsync_directory(path: Path) -> None:
    if os.name == "posix":                       # Windows cannot open a directory for this
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class TropWriter:
    """Writes ``<path>.partial``; :meth:`publish` makes it ``path`` atomically.

    Samples are streamed: no array is ever held whole."""

    def __init__(self, path) -> None:
        self.path = Path(path)
        self.partial = self.path.with_name(self.path.name + ".partial")
        self._zip = zipfile.ZipFile(self.partial, "w", zipfile.ZIP_DEFLATED, allowZip64=True)
        self.arrays: dict[str, dict] = {}
        self.records: dict[str, str] = {}

    def array(self, name: str, frame_shape, dtype, frames: Iterable, count: int,
              description: dict) -> None:
        """Write ``count`` samples of ``frame_shape`` (four axes) as ``name``.npy."""
        dtype, shape = np.dtype(dtype), (int(count), *map(int, frame_shape))
        if name not in ARRAYS or len(shape) != 5:
            raise TropError(f"{name}: a capsule array has five axes, not {shape}")
        digest, written = hashlib.sha256(), 0
        with self._zip.open(f"{name}.npy", "w", force_zip64=True) as fh:
            np.lib.format.write_array_header_1_0(
                fh, {"descr": np.lib.format.dtype_to_descr(dtype), "fortran_order": False,
                     "shape": shape})
            for frame in frames:
                frame = np.asarray(frame)
                if frame.shape != shape[1:] or frame.dtype != dtype:
                    raise TropError(f"{name}: sample {written} is {frame.dtype}{frame.shape}, "
                                    f"expected {dtype}{shape[1:]}")
                data = np.ascontiguousarray(frame).tobytes()
                digest.update(data)
                fh.write(data)
                written += 1
        if written != count:
            raise TropError(f"{name}: {written} samples written, {count} expected")
        self.arrays[name] = dict(description, file=f"{name}.npy", axes=list(AXES[name]),
                                 shape=list(shape), dtype=dtype.str,
                                 data_sha256=digest.hexdigest())

    def record(self, name: str, source: Path) -> None:
        """Copy one of the run's own files to ``run/<name>``."""
        digest = hashlib.sha256()
        with open(source, "rb") as src, \
                self._zip.open(RECORDS + name, "w", force_zip64=True) as dst:
            for block in iter(lambda: src.read(1 << 20), b""):
                digest.update(block)
                dst.write(block)
        self.records[name] = digest.hexdigest()

    def close(self, metadata: dict) -> None:
        """Write the metadata and flush the partial file to the disk."""
        missing = [n for n in ARRAYS if n not in self.arrays]
        if missing:
            raise TropError(f"arrays not written: {missing}")
        doc = dict(metadata, format=FORMAT, arrays=self.arrays, records=self.records)
        self._zip.writestr(METADATA, json.dumps(_strict(doc), indent=1, allow_nan=False))
        self._zip.close()
        with open(self.partial, "rb+") as fh:
            os.fsync(fh.fileno())

    def publish(self) -> Path:
        os.replace(self.partial, self.path)
        _fsync_directory(self.path.parent)
        return self.path

    def discard(self) -> None:
        self._zip.close()
        self.partial.unlink(missing_ok=True)


class Trop:
    """One capsule, read-only. Opening reads the metadata, not the arrays."""
    FORMAT = FORMAT

    def __init__(self, path) -> None:
        self.path = Path(path).resolve()
        try:
            self._zip = zipfile.ZipFile(self.path)
            self.metadata = json.loads(self._zip.read(METADATA))
        except (OSError, KeyError, ValueError, zipfile.BadZipFile) as err:
            raise TropError(f"{path} is not a readable {SUFFIX} capsule: {err}") from err
        if not isinstance(self.metadata, dict) or self.metadata.get("format") != self.FORMAT:
            found = self.metadata.get("format") if isinstance(self.metadata, dict) else None
            self.close()
            if str(found).startswith("palintropos.compact/"):
                parent = self.metadata.get("parent")
                name = parent.get("file") if isinstance(parent, dict) else None
                raise TropError(f"{path} is a compact file, which holds functions of time and no saved states: 'tropoi viewer' shows it; "
                                f"for anything else give the run it was made from{f', {name}' if name else ''}")
            raise TropError(f"{path}: format {found!r} is not {self.FORMAT!r}, the one this "
                            "version reads")
        self.arrays = self.metadata["arrays"]

    def close(self) -> None:
        self._zip.close()

    def __enter__(self) -> "Trop":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def times(self, name: str) -> np.ndarray:
        return np.asarray(self.arrays[name]["times_s"], dtype=np.float64)

    def variable(self, array: str, name: str):
        """``(index, description)`` of a variable, or None where it is absent."""
        for i, v in enumerate(self.arrays[array]["variables"]):
            if v["name"] == name:
                return i, v
        return None

    def frames(self, name: str) -> Iterator[np.ndarray]:
        """The samples of one array in time order, each ``shape[1:]``."""
        spec = self.arrays[name]
        shape, dtype = tuple(spec["shape"]), np.dtype(spec["dtype"])
        try:
            with self._zip.open(spec["file"]) as fh:
                version = np.lib.format.read_magic(fh)
                if version != (1, 0):
                    raise TropError(f"{self.path}: {name}.npy has .npy version {version}")
                header = np.lib.format.read_array_header_1_0(fh)
                if header != (shape, False, dtype) or dtype.hasobject:
                    raise TropError(f"{self.path}: {name}.npy is {header}, {METADATA} says "
                                    f"{(shape, False, dtype)}")
                size = math.prod(shape[1:]) * dtype.itemsize
                for i in range(shape[0]):
                    data = fh.read(size)
                    if len(data) != size:
                        raise TropError(f"{self.path}: {name}.npy ends inside sample {i}")
                    yield np.frombuffer(data, dtype).reshape(shape[1:])
                if fh.read(1):             # also reaches the end, where the CRC is checked
                    raise TropError(f"{self.path}: {name}.npy is longer than its header says")
        except (zipfile.BadZipFile, KeyError, OSError, EOFError) as err:
            raise TropError(f"{self.path}: {name}.npy is damaged: {err}") from err
        except Exception as err:
            if type(err).__module__ == "zlib":
                raise TropError(f"{self.path}: {name}.npy is damaged: {err}") from err
            raise

    def states(self, degree, order) -> Iterator[np.ndarray]:
        """The saved states in time order, each (row, coefficient): the prognostics, and the ln p_s of the surface sample at the same
        time, at the packed ``degree`` and ``order``. A value above the highest degree asked for is refused: it would be lost."""
        n = self.arrays["atmosphere"]["shape"][-1]
        top, ln_ps = int(np.max(degree)) + 1, self.variable("surface", "ln_ps")
        surface = zip(self.times("surface"), self.frames("surface"))
        for t, frame in zip(self.times("atmosphere"), self.frames("atmosphere")):
            frame = frame.reshape(-1, n, n)
            if frame[:, top:].any():
                raise TropError(f"{self.path}: a state has values above degree {top - 1}, the retained truncation its run recorded")
            rows = frame[:, degree, order]
            if ln_ps is not None:
                s = next((f for when, f in surface if when == t), None)
                if s is None:
                    raise TropError(f"{self.path}: no surface sample at t = {t:g} s")
                rows = np.concatenate([rows, s[ln_ps[0], :, degree, order].T])
            yield rows

    def open_record(self, name: str):
        return self._zip.open(RECORDS + name)

    def record(self, name: str):
        """One of the run's own files as bytes, or None when it has none such."""
        return self._zip.read(RECORDS + name) if name in self.metadata["records"] else None

    def verify(self) -> None:
        """Read everything and compare it with the recorded SHA-256 digests."""
        for name in ARRAYS:
            digest = hashlib.sha256()
            for frame in self.frames(name):
                digest.update(frame.tobytes())
            if digest.hexdigest() != self.arrays[name]["data_sha256"]:
                raise TropError(f"{self.path}: {name}.npy does not match its digest")
        for name, expected in self.metadata["records"].items():
            digest = hashlib.sha256()
            try:
                with self.open_record(name) as fh:
                    for block in iter(lambda: fh.read(1 << 20), b""):
                        digest.update(block)
            except (zipfile.BadZipFile, KeyError, OSError) as err:
                raise TropError(f"{self.path}: {RECORDS}{name} is damaged: {err}") from err
            if digest.hexdigest() != expected:
                raise TropError(f"{self.path}: {RECORDS}{name} does not match its digest")


# ---------------------------------------------------------------------------
# The run directory, for the readers that work on files
# ---------------------------------------------------------------------------

def _save(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)


def _expand_records(trop: Trop, root: Path) -> None:
    for name in trop.metadata["records"]:
        target = resource(root, name)            # refuses names that leave ``root``
        target.parent.mkdir(parents=True, exist_ok=True)
        with trop.open_record(name) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)


def _expand_states(trop: Trop, root: Path) -> None:
    """The packed prognostic rows (three fields, then ln p_s) the file readers take."""
    layout = trop.metadata["directory"]
    atmosphere, surface = trop.arrays["atmosphere"], trop.arrays["surface"]
    n = atmosphere["shape"][-1]
    at = {t: i for i, t in enumerate(atmosphere["times_s"])}
    ln_ps = trop.variable("surface", "ln_ps")
    skin = trop.variable("surface", "surface_temperature")
    stack = None
    count = atmosphere["shape"][0]
    if "coefficients" in layout:
        path = resource(root, layout["coefficients"])
        shape = (count, *layout["frame_shape"])
        if count:
            stack = np.lib.format.open_memmap(path, mode="w+", dtype=atmosphere["dtype"],
                                              shape=shape)
        else:
            np.save(path, np.empty(shape, dtype=atmosphere["dtype"]))
        np.save(resource(root, layout["times"]), trop.times("atmosphere"))
    levels = trop.frames("atmosphere")
    for t, s in zip(surface["times_s"], trop.frames("surface")) if surface["shape"][0] else ():
        i = at.get(t)
        if i is None:
            continue
        rows = next(levels).reshape(-1, n, n)
        if ln_ps is not None:
            rows = np.concatenate([rows, s[ln_ps[0], :, :n, :n]])
        if stack is not None:
            stack[i] = rows.reshape(layout["frame_shape"])
        else:
            _save(resource(root, layout["states"][i]), rows)
        if skin is not None:
            (ny, nx), offset = skin[1]["extent"], skin[1]["offset"]
            _save(resource(root, layout["surfaces"][i]),
                  offset + s[skin[0], 0, :ny, :nx].real.ravel() if offset
                  else s[skin[0], 0, :ny, :nx].real.ravel())
    if surface["shape"][0] == 0 and count:       # no surface variables (BVE, SWE)
        for i, frame in enumerate(levels):
            stack[i] = frame.reshape(layout["frame_shape"])
    if stack is not None:
        stack.flush()
    ground = trop.arrays["substrate"]
    for name, frame in zip(layout.get("substrates", ()), trop.frames("substrate")):
        k = frame.shape[1]
        _save(resource(root, name),
              ground["variables"][0]["offset"] + frame[0].reshape(k, -1))


_UNPACKED: dict[tuple, Path] = {}
_SOURCES: dict[Path, Path] = {}


def _cache_directory() -> Path:
    """On disk rather than in the system's temporary directory, which is often memory."""
    named = os.environ.get("TROPOI_CACHE_DIR")
    if named:
        base = Path(named)
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "tropoi"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "tropoi"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _remove_copy(holder, in_use):
    in_use.close()
    shutil.rmtree(holder, ignore_errors=True)


def _remove_abandoned(cache):
    """Copies whose process was killed before it could remove them. Windows refuses to rename
    a directory with an open file (``in-use``); elsewhere the process id decides."""
    for holder in cache.glob("trop-*-*"):
        try:
            if os.name == "nt":
                holder = holder.rename(holder.with_name("removing-" + holder.name))
            else:
                os.kill(int(holder.name.split("-")[1]), 0)
                continue                                # still running
        except ProcessLookupError:
            pass
        except (OSError, ValueError):
            continue
        shutil.rmtree(holder, ignore_errors=True)


def unpacked(path) -> Path:
    """The capsule as a run directory, for the readers that open files by name
    (``tropoi view``, ``tropoi plot``). It lives in the user's cache for as
    long as the process runs; the GPU viewer reads the capsule itself."""
    path = Path(path).resolve()
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _UNPACKED:
        cache = _cache_directory()
        _remove_abandoned(cache)
        holder = Path(tempfile.mkdtemp(prefix=f"trop-{os.getpid()}-", dir=cache))
        atexit.register(_remove_copy, holder, open(holder / "in-use", "w"))
        root = holder / path.stem
        root.mkdir()
        with Trop(path) as trop:
            _expand_records(trop, root)
            _expand_states(trop, root)
        _UNPACKED[key] = root = root.resolve()
        _SOURCES[root] = path
    return _UNPACKED[key]


def source_of(run_dir) -> Path:
    """The capsule ``run_dir`` was unpacked from, or ``run_dir`` itself."""
    return _SOURCES.get(Path(run_dir).resolve(), Path(run_dir))


def assets_directory(run_dir) -> Path:
    """Where figures derived from a run go: ``RUN/assets``, or for a capsule,
    which is never modified, ``<name>-assets`` beside it."""
    source = source_of(run_dir)
    if source.suffix == SUFFIX:
        return source.with_name(source.stem + "-assets")
    return source / "assets"
