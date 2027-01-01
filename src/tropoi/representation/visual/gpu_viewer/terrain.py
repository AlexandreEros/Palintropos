"""The lower boundary of a saved run: its surface elevation as spherical-harmonic coefficients.

An archive never stores elevation as a frame, because it does not change. What it does hold is
the recipe or the prepared terrain, and this module turns that into coefficients on the host, by
the same rules as Viewer 3.1 (``viewer_fields``) and ``pe_context``:

* no terrain in the configuration of a primitive-equation run, or ``topography: flat``: zero;
* ``williamson5_cone``: the cone analysed on the run's own Gaussian state grid;
* a prepared terrain: its saved coefficients, checked against the digest the run recorded;
* anything else (a preset whose coefficients were never saved): refused, with the reason.

Host only (NumPy); nothing is written into the archive.
"""
from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tropoi.representation.archive.prepared_terrain import (
    TERRAIN_METADATA_FILE, TOPOGRAPHY_FILE, load_prepared_terrain)
from tropoi.spatial.sigma_coordinate import SigmaGrid, hydrostatic_geopotential


@dataclass(frozen=True)
class Terrain:
    """``read()`` gives the elevation coefficients (m; [l, m], m >= 0), None for a flat surface.
    ``known`` is False when the archive does not determine the elevation; ``text`` says why."""
    text: str
    read: Callable[[], np.ndarray] | None = None
    known: bool = True

    @property
    def flat(self) -> bool:
        return self.known and self.read is None

    def coefficients(self, l_max: int) -> np.ndarray:
        """Elevation coefficients to degree ``l_max``; zeros for a flat surface. Stored ones may go on
        above it only as zeros."""
        if self.read is None:
            return np.zeros((l_max + 1, l_max + 1), dtype=np.complex128)
        lm = np.asarray(self.read())
        n = l_max + 1
        if (lm.ndim != 2 or lm.shape[0] != lm.shape[1] or lm.shape[0] < n or lm[n:].any()
                or not np.isfinite(lm).all()):
            raise ValueError(f"terrain coefficients {lm.shape} do not match l_max {l_max}")
        return lm[:n, :n]


def _prepared(load, digest):
    def read():
        terrain = load()
        if terrain.digest != digest:
            raise ValueError("the prepared terrain disagrees with the digest the run recorded")
        return terrain.topography_lm
    return read


def terrain_of(solver: str, physics: dict, geometry: dict, l_max: int, load=None) -> Terrain:
    """``physics``: the run's topography keys; ``geometry``: grid, nlat, nlon; ``load`` returns
    the run's prepared terrain (a ``SavedTerrain``), or is None when the archive holds none."""
    if solver == "bve":
        return Terrain("the barotropic vorticity equation has no lower boundary", known=False)
    kind, digest = physics.get("topography"), physics.get("terrain_digest")
    if digest:
        if load is None:
            return Terrain("the run's prepared terrain is not in this archive", known=False)
        return Terrain("prepared terrain saved with the run", _prepared(load, digest))
    if kind == "williamson5_cone":
        from tropoi.representation.visual.viewer_fields import cone_coefficients
        return Terrain("Williamson 5 cone, projected onto the run's own grid and truncation",
                       lambda: cone_coefficients(physics, geometry, l_max))
    if kind == "flat" or (kind is None and solver == "pe"):
        return Terrain("flat: the run has no terrain")
    if kind is None:
        return Terrain("this archive does not say what its lower boundary is", known=False)
    return Terrain(f"the coefficients of its {kind!r} terrain were never saved, and are not guessed",
                   known=False)


def capsule_terrain(trop, solver, configuration, horizontal) -> Terrain:
    """The terrain of an open ``.trop`` capsule (read later, by path: the capsule may be closed)."""
    load, path = None, trop.path
    names = [f"terrain/{n}" for n in (TERRAIN_METADATA_FILE, TOPOGRAPHY_FILE)]
    if all(n in trop.metadata["records"] for n in names):
        def load():
            from tropoi.representation.archive.compact import opened
            with opened(path) as t, tempfile.TemporaryDirectory() as d:
                for n in names:
                    (Path(d) / Path(n).name).write_bytes(t.record(n))
                return load_prepared_terrain(d)
    return terrain_of(solver, configuration, horizontal, int(horizontal["l_max"]), load)


def manifest_terrain(root, manifest) -> Terrain:
    """The terrain of a run directory, from its viewer manifest."""
    from tropoi.representation.archive.local_resource import resource
    saved, load = manifest["resources"].get("terrain"), None
    if saved:
        def load():
            resource(root, "terrain/" + TERRAIN_METADATA_FILE)
            return load_prepared_terrain(resource(root, "terrain/" + TOPOGRAPHY_FILE).parent)
    physics = dict(manifest["physics"])
    if saved:
        physics["terrain_digest"] = saved["digest"]
    return terrain_of(manifest["source"]["solver"], physics, manifest["geometry"],
                      int(manifest["axes"]["support"]["l_max"]), load)


def hydrostatic_weights(interfaces) -> np.ndarray:
    """``H`` (K, K) with ``Phi_k = Phi_s + R sum_j H[k, j] T_j``: the model's own hydrostatic sum
    (``hydrostatic_geopotential``), which is linear in temperature, applied to unit layers."""
    grid = SigmaGrid(tuple(float(s) for s in interfaces))
    full, _ = hydrostatic_geopotential(grid, np.eye(grid.nlev), 0.0, 1.0)
    return full


__all__ = ["Terrain", "terrain_of", "capsule_terrain", "manifest_terrain", "hydrostatic_weights"]
