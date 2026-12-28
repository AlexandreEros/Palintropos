"""Output of other climate models in the viewer (``.gcm`` files, representation/archive/external.py).

It is shown where the model has it: the native columns, rows and levels of each quantity, nearest
sample, no spectrum, no blending. A model level has no one pressure or height, so the levels are
placed at their mean pressure (over the area and the saved times), which only orders and spaces them.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from tropoi.representation.archive.external import External

from .catalog import QUANTITIES, TWINS
from .terrain import Terrain

SOLVER = "external"
LEVEL = "level"


def describe_external(path):
    """The viewer's description of a ``.gcm`` file (no array is read)."""
    from .archive import ArchiveInfo, GridField, label_of
    path = Path(path)
    with External(path) as x:
        meta = x.meta
    d, grids, without = meta["display"], {}, {}
    places = {}
    for name, g in d["grids"].items():
        lat, w, lon = (np.asarray(g[k], dtype=np.float64) for k in ("latitudes", "row_weights", "longitudes"))
        places[name] = (lat, w, lon), np.asarray(g["mean_pressure_pa"]) / 100.0 if "levels" in g else None
    for own, twin in TWINS.items():
        rule = d["quantities"].get(own)
        if rule is None:
            without[twin] = d["without"].get(own, "these files do not hold it")
            continue
        nodes, levels = places[rule["grid"]]
        if (levels is not None) != QUANTITIES[twin].levels:
            raise ValueError(f"{path}: {own} should{'' if QUANTITIES[twin].levels else ' not'} have levels")
        times = np.asarray(d["times"][rule["time"]]["elapsed_s"], dtype=np.float64)
        grids[twin] = GridField(twin, ((0, 1),), times, levels, None, LEVEL, nodes)
    first = grids[TWINS["temperature"]]
    lat, _, lon = first.nodes
    return ArchiveInfo(
        root=path, label=label_of(path), solver=SOLVER, fmt=meta["format"], l_max=0, rows=0, fields={},
        times=first.times, full_levels=first.levels, interfaces=None, radius=float("nan"), gravity=None,
        gas_constant=None, mean_depth=None, grid="latlon", nlat=lat.size, nlon=lon.size, run_id=meta["title"],
        state={}, manifest=dict(external=meta["model"]), grids=grids, without=without, vertical=LEVEL,
        terrain=Terrain("these files do not describe the ground", known=False), nodes=first.nodes)


class ExternalGrids:
    """Quantities on the device, each read when it is first shown: a dictionary of arrays by name.

    One field can take half a gigabyte, so those shown longest ago make room for the next."""

    def __init__(self, info, log=print):
        self.info, self.log, self.held = info, log, {}

    def get(self, name):
        import cupy as cp
        if name in self.held:
            self.held[name] = self.held.pop(name)          # the last shown goes last
            return self.held[name]
        g = self.info.grids[name]
        lat, _, lon = g.nodes
        shape = (g.times.size, 1, 1 if g.levels is None else g.levels.size, lat.size, lon.size)
        nbytes, pool = int(np.prod(shape)) * 4, cp.get_default_memory_pool()
        while True:
            free = cp.cuda.runtime.memGetInfo()[0] + pool.free_bytes()
            if nbytes <= 0.7 * free:
                break
            if not self.held:
                self.log(f"{name}: {nbytes / 2**20:.0f} MiB do not fit ({free / 2**20:.0f} MiB free)")
                return None
            self.held.pop(next(iter(self.held)))
            pool.free_all_blocks()
        t0, own = time.perf_counter(), next(q for q, twin in TWINS.items() if twin == name)
        pool.free_all_blocks()
        out, at = cp.empty(shape, dtype=cp.float32), 0
        with External(self.info.root) as x:
            for part in x.quantity(own):
                out[at:at + len(part), 0] = cp.asarray(np.ascontiguousarray(part, dtype=np.float32))
                at += len(part)
        if at != shape[0]:
            raise ValueError(f"{self.info.root}: {own} has {at} states, its time axis {shape[0]}")
        cp.cuda.Device().synchronize()
        self.log(f"{name}: {nbytes / 2**20:.0f} MiB in {time.perf_counter() - t0:.1f} s")
        self.held[name] = (out, {0: 0})
        return self.held[name]

    def values(self):
        return self.held.values()


__all__ = ["ExternalGrids", "LEVEL", "SOLVER", "describe_external"]
