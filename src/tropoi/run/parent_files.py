"""The outputs of a finished run, by the names its run directory gives them.

A run that continues or forks another one reads the parent's checkpoint,
records and saved samples. The parent is a run directory, or the ``.trop``
capsule that replaced it: :func:`parent_files` hides which. A capsule holds
the checkpoints and records byte for byte; the sample files are rebuilt from
its arrays, one sample at a time and with the bits the run wrote.

A checkpoint inside a capsule is named as if the capsule were the directory:
``runs/<run>.trop/checkpoints/checkpoint-s<step>.npz``.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Optional

import numpy as np

from tropoi.representation.archive.trop import SUFFIX, Trop, TropError, is_trop
from tropoi.run.held_suarez.checkpoint import checkpoint_step, list_checkpoints

__all__ = ["CapsuleFiles", "DirectoryFiles", "ParentFilesError", "parent_files", "run_of"]

_SAMPLE = re.compile(r"(states|samples)/([a-z_]+)-([ds])(\d+)\.npy")
_CHECKPOINTS = "checkpoints"


class ParentFilesError(ValueError):
    """A parent's output that is absent or damaged."""


def run_of(checkpoint) -> Path:
    """The run directory or capsule that ``<run>/checkpoints/<file>`` is in."""
    return Path(checkpoint).resolve().parent.parent


class DirectoryFiles:
    """The files of a run directory."""

    def __init__(self, root) -> None:
        self.root = Path(root)

    def has(self, name: str) -> bool:
        return (self.root / name).is_file()

    def read(self, name: str) -> bytes:
        return (self.root / name).read_bytes()

    def array(self, name: str) -> np.ndarray:
        return np.load(self.root / name, allow_pickle=False)

    def samples(self, folder: str) -> list[str]:
        return sorted(f"{folder}/{p.name}" for p in (self.root / folder).glob("*.npy"))

    def checkpoints(self) -> list[tuple[int, str]]:
        """(step, name) of every checkpoint, ascending."""
        return [(s, f"{_CHECKPOINTS}/{p.name}")
                for s, p in list_checkpoints(self.root / _CHECKPOINTS)]


class _Frames:
    """Samples of one capsule array by index. A compressed member is read in
    order, and so are a run's outputs: only a step back starts over."""

    def __init__(self, trop: Trop, name: str) -> None:
        self._trop, self._name = trop, name
        self._at, self._frame, self._rest = -1, None, None

    def __getitem__(self, index: int) -> np.ndarray:
        if self._rest is None or index < self._at:
            self._at, self._rest = -1, self._trop.frames(self._name)
        while self._at < index:
            self._frame = next(self._rest)
            self._at += 1
        return self._frame


class CapsuleFiles:
    """The same files, from the ``.trop`` capsule of a completed run."""

    def __init__(self, root) -> None:
        self.root = Path(root)
        try:
            self.trop = Trop(self.root)
        except TropError as err:
            raise ParentFilesError(str(err)) from None
        self._records = self.trop.metadata["records"]
        self._frames = {name: _Frames(self.trop, name) for name in self.trop.arrays}
        self._index = {name: {s: i for i, s in enumerate(spec.get("steps") or ())}
                       for name, spec in self.trop.arrays.items()}
        self._skin = self.trop.variable("surface", "surface_temperature")

    def _source(self, name: str) -> Optional[tuple[str, str, int]]:
        """(kind, array, index) of a sample file, None if it is not one. The
        file of a day and the file of its step are the same sample."""
        m = _SAMPLE.fullmatch(name)
        if m is None:
            return None
        folder, kind, tag, value = m[1], m[2], m[3], int(m[4])
        offset = self._skin[1]["offset"] if self._skin else 0.0
        array = {("states", "state"): "atmosphere",
                 ("states", "surface"): "surface" if self._skin else None,
                 ("states", "substrate"): "substrate",
                 ("samples", "surface_anomaly"): "surface" if offset else None,
                 ("samples", "substrate_anomaly"): "substrate",
                 ("samples", "radiation"): "radiation"}.get((folder, kind))
        if tag == "d":
            from tropoi.temporal.schedule import step_at
            value = step_at(value * 86400.0, float(self.trop.metadata["configuration"]["dt"]))
        index = self._index.get(array, {}).get(value)
        return None if index is None else (kind, array, index)

    def has(self, name: str) -> bool:
        return name in self._records or self._source(name) is not None

    def read(self, name: str) -> bytes:
        try:
            data = self.trop.record(name)
        except Exception as err:             # zipfile, zlib: a damaged member
            raise ParentFilesError(f"{self.root}: {name} is damaged: {err}") from err
        if data is None:
            raise ParentFilesError(f"{self.root} has no {name}")
        if hashlib.sha256(data).hexdigest() != self._records[name]:
            raise ParentFilesError(f"{self.root}: {name} does not match its digest")
        return data

    def array(self, name: str) -> np.ndarray:
        source = self._source(name)
        if source is None:
            raise ParentFilesError(f"{self.root} has no {name}")
        kind, array, index = source
        try:
            frame = self._frames[array][index]
            if kind == "state":
                n = frame.shape[-1]
                i, _ = self.trop.variable("surface", "ln_ps")
                ln_ps = self._frames["surface"][self._index["surface"]
                                                [self.trop.arrays[array]["steps"][index]]]
                return np.concatenate([frame.reshape(-1, n, n), ln_ps[i, :, :n, :n]])
        except TropError as err:
            raise ParentFilesError(str(err)) from None
        if array == "surface":
            i, about = self._skin
            ny, nx = about["extent"]
            values = frame[i, 0, :ny, :nx].real.ravel()
        else:
            values = frame.reshape(*frame.shape[:2], -1)
            if array == "substrate":
                values = values[0]
            about = self.trop.arrays[array]["variables"][0]
        stored = kind.endswith("_anomaly") or kind == "radiation" or not about["offset"]
        return values if stored else about["offset"] + values

    def samples(self, folder: str) -> list[str]:
        layout, out = self.trop.metadata["directory"], []
        if folder == "states":
            return sorted(n for key in ("states", "surfaces", "substrates")
                          for n in layout.get(key, ()))
        for state in layout.get("states", ()):
            tag = state.rsplit("-", 1)[1]
            out += [f"samples/{kind}-{tag}" for kind in ("surface_anomaly", "substrate_anomaly")]
        out += [f"samples/radiation-s{s:07d}.npy" for s in self._index["radiation"]]
        return sorted(n for n in out if self.has(n))

    def checkpoints(self) -> list[tuple[int, str]]:
        found = ((checkpoint_step(n.rsplit("/", 1)[1]), n) for n in self._records
                 if n.startswith(_CHECKPOINTS + "/"))
        return sorted((s, n) for s, n in found if s is not None)


def parent_files(run):
    """The outputs of ``run``, a run directory or a capsule."""
    run = Path(run)
    if is_trop(run):
        return CapsuleFiles(run)
    if run.suffix == SUFFIX and not run.exists():
        raise ParentFilesError(f"{run}: no such capsule")
    return DirectoryFiles(run)
