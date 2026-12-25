"""Compare the GPU engine with the existing Viewer on the same selections.

The Viewer side is ``ViewerSession.select`` (the code path the browser uses,
CPU, float64), called unchanged. Its payload gives the sample points it used
(axis values, snapped fixed points); the GPU engine evaluates the same
selection at those points, and the arrays are compared. The differences are
diagnostics, not a pass/fail gate.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import cupy as cp
import numpy as np

from tropoi.representation.visual.gpu_viewer.archive import GpuArchive, describe
from tropoi.representation.visual.gpu_viewer.catalog import SelectionError, available, has_vertical
from tropoi.representation.visual.gpu_viewer.engine import Engine

ROLES = dict(time="time", vertical="vertical", latitude="latitude", longitude="longitude")

#: what Viewer 3.1 calls surface pressure is stored as its logarithm under this name; the stored
#: logarithm itself has no counterpart there (check_fields compares it with the host synthesis)
VIEWER_ID = {"surface_pressure": "ln_ps", "ln_ps": None}

REPO = Path(__file__).resolve().parents[2]


def perspectives(info, q, t_last, window):
    """Role assignments in the Viewer's selection language (its PRESETS and more)."""
    vert = has_vertical(info, q)
    first = max(0, t_last - window + 1)
    fixed_t = {"role": "fixed", "index": t_last}
    span = lambda role, op=None: dict(role=role, first=first, last=t_last, **({"op": op} if op else {}))  # noqa: E731
    sig = {"role": "fixed", "representation": "sigma", "value": 0.5} if vert else None
    out = {
        "map": dict(longitude={"role": "x"}, latitude={"role": "y"}, vertical=sig, time=fixed_t),
        "hovmoller": dict(longitude={"role": "x"}, latitude={"role": "fixed", "value": 20.0}, vertical=sig,
                          time=span("y")),
        "time_mean_map": dict(longitude={"role": "x"}, latitude={"role": "y"}, vertical=sig, time=span("reduce", "mean")),
        "time_max_map": dict(longitude={"role": "x"}, latitude={"role": "y"}, vertical=sig, time=span("reduce", "max")),
    }
    if info.quadrature:
        out.update({
            "time_x_lat_lon_mean": dict(longitude={"role": "reduce", "op": "mean"}, latitude={"role": "y"},
                                        vertical=sig, time=span("x")),
            "lat_x_lon_max_series": dict(longitude={"role": "reduce", "op": "max"}, latitude={"role": "x"},
                                         vertical=sig, time=fixed_t),
        })
    if vert:
        nat = {"role": "fixed", "representation": "native", "value": info.nlev - 1}
        out.update({
            "map_native_bottom": dict(longitude={"role": "x"}, latitude={"role": "y"}, vertical=nat, time=fixed_t),
            "meridional_section": dict(longitude={"role": "fixed", "value": 30.0}, latitude={"role": "x"},
                                       vertical={"role": "y", "representation": "sigma"}, time=fixed_t),
            "zonal_section": dict(longitude={"role": "x"}, latitude={"role": "fixed", "value": 20.0},
                                  vertical={"role": "y", "representation": "sigma"}, time=fixed_t),
            "time_section": dict(longitude={"role": "fixed", "value": 0.0}, latitude={"role": "fixed", "value": 0.0},
                                 vertical={"role": "y", "representation": "sigma"}, time=span("x")),
            "vertical_max_map": dict(longitude={"role": "x"}, latitude={"role": "y"},
                                     vertical={"role": "reduce", "op": "max"}, time=fixed_t),
            "profile": dict(longitude={"role": "fixed", "value": 0.0}, latitude={"role": "fixed", "value": 0.0},
                            vertical={"role": "y", "representation": "sigma"}, time=fixed_t),
        })
        if info.quadrature:
            out.update({
                "zonal_mean": dict(longitude={"role": "reduce", "op": "mean"}, latitude={"role": "x"},
                                   vertical={"role": "y", "representation": "sigma"}, time=fixed_t),
                "zonal_max": dict(longitude={"role": "reduce", "op": "max"}, latitude={"role": "x"},
                                  vertical={"role": "y", "representation": "sigma"}, time=fixed_t),
                "area_mean_time_height": dict(longitude={"role": "reduce", "op": "mean"},
                                              latitude={"role": "reduce", "op": "mean"},
                                              vertical={"role": "y", "representation": "sigma"}, time=span("x")),
                "time_mean_zonal_mean": dict(longitude={"role": "reduce", "op": "mean"}, latitude={"role": "x"},
                                             vertical={"role": "y", "representation": "sigma"},
                                             time=span("reduce", "mean")),
            })
    return out


def viewer_selection(quantity, roles):
    sel = {"quantity": quantity}
    for c, part in roles.items():
        if part is not None:
            sel[c] = part
    return sel


def engine_selection(vsel, payload):
    """The same selection for the engine, with the Viewer's own sample points."""
    sel = {"quantity": vsel["quantity"]}
    points = {}
    axes = payload["axes"]
    for c in ("time", "vertical", "latitude", "longitude"):
        part = vsel.get(c) or {"role": "none"}
        role = part["role"]
        e = {"role": role}
        if role == "reduce":
            e["op"] = part.get("op", "mean")
        if c == "time" and role != "none":
            if role == "fixed":
                e["index"] = part["index"]
            else:
                e["first"], e["last"] = part["first"], part["last"]
        elif c == "vertical" and role == "fixed":
            if part.get("representation") == "native":
                e["level"] = int(part["value"])
            else:
                e["sigma"] = float(part["value"])
        elif c in ("latitude", "longitude"):
            if role == "fixed":
                e["value"] = float(payload["coordinates"][c]["value"])
            elif role in ("x", "y"):
                points[c] = np.asarray(payload[[a for a in ("x", "y") if axes[a] == c][0]]["values"])
        sel[c] = e
    return sel, points


def viewer_revision() -> str:
    """Git revision of the checkout whose Viewer (src/) is compared, with a dirty mark."""
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=REPO,
                               capture_output=True, text=True, check=True).stdout.strip()
        return rev + ("+dirty-src" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _where(payload, err):
    """Axis coordinates of the largest difference (for locating, e.g., polar residuals)."""
    idx = np.unravel_index(int(np.argmax(err)), err.shape)
    axes = payload.get("axes") or {}
    names = [a for a in ("y", "x") if axes.get(a) and payload.get(a)][-err.ndim:] if err.ndim else []
    out = {}
    for a, i in zip(names, idx):
        vals = payload[a].get("values")
        out[axes[a]] = round(float(vals[i]), 4) if vals is not None and i < len(vals) else int(i)
    return out


def run(infos, quantities=None, window=24, log=print, perspective_filter=None):
    from tropoi.representation.visual.viewer_server import ViewerSession
    rev = viewer_revision()
    rows = []
    for info in infos:
        session = ViewerSession([str(info.root)])
        arch = GpuArchive(info, log=log)
        eng = Engine(arch)
        t_last = info.times.size - 1
        for q in available(info):
            if quantities and q.id not in quantities:
                continue
            viewer_id = VIEWER_ID.get(q.id, q.id)
            if viewer_id not in session.manifests[0]["explorer"]["quantities"]:
                continue
            for name, roles in perspectives(info, q, t_last, window).items():
                if perspective_filter and name not in perspective_filter:
                    continue
                vsel = viewer_selection(viewer_id, roles)
                row = dict(archive=info.label, solver=info.solver, quantity=q.id, perspective=name,
                           viewer_revision=rev)
                try:
                    session.cache.clear()
                    t0 = time.perf_counter()
                    data, _ = session.select(0, json.dumps(vsel))
                    row["viewer_seconds"] = time.perf_counter() - t0
                    payload = json.loads(data)
                except Exception as err:          # the Viewer refuses it: record why
                    row["viewer_refused"] = f"{type(err).__name__}: {err}"
                    rows.append(row)
                    log(json.dumps(row))
                    continue
                ref = np.array(payload["values"], dtype=float) if payload["values"] is not None else np.nan
                sel, points = engine_selection(vsel, payload)
                sel["quantity"] = q.id
                try:
                    vals, plan = eng.evaluate(sel, points)      # warm-up (kernels, tables)
                    eng.fetch(vals)
                    eng.memo.clear()                            # time it cold: no reused stages
                    t0 = time.perf_counter()
                    vals, plan = eng.evaluate(sel, points)
                    got = eng.fetch(vals).astype(float)
                    row["gpu_seconds"] = time.perf_counter() - t0
                except SelectionError as err:
                    row["gpu_refused"] = str(err)
                    rows.append(row)
                    log(json.dumps(row))
                    continue
                ref = np.asarray(ref, dtype=float)
                row["shape"] = list(ref.shape)
                if got.shape != ref.shape:
                    row["shape_mismatch"] = [list(got.shape), list(ref.shape)]
                    rows.append(row)
                    log(json.dumps(row))
                    continue
                mask_ref, mask_got = np.isnan(ref), np.isnan(got)
                row["masked_viewer"] = int(mask_ref.sum())
                row["mask_disagree"] = int((mask_ref != mask_got).sum())
                ok = ~(mask_ref | mask_got)
                diff = np.abs(got[ok] - ref[ok])
                scale = float(np.nanmax(np.abs(ref))) if ok.any() else float("nan")
                rng = float(np.nanmax(ref) - np.nanmin(ref)) if ok.any() else float("nan")
                row.update(max_abs_diff=float(diff.max()) if diff.size else None,
                           rms_diff=float(np.sqrt((diff ** 2).mean())) if diff.size else None,
                           max_abs_value=scale, value_range=rng,
                           max_rel_to_max_abs=float(diff.max() / scale) if diff.size and scale > 0 else None,
                           folded=[c for c, p in plan.coords.items() if p.fold],
                           worst_at=_where(payload, np.where(ok, np.abs(got - ref), -1.0)) if diff.size else None,
                           units=q.units)
                rows.append(row)
                log(json.dumps(row))
        arch.free()
        del eng
        cp.get_default_memory_pool().free_all_blocks()
    return rows


def summarize(rows):
    done = [r for r in rows if r.get("max_abs_diff") is not None]
    rel = [r["max_rel_to_max_abs"] for r in done if r.get("max_rel_to_max_abs") is not None]
    speed = [r["viewer_seconds"] / r["gpu_seconds"] for r in done if r.get("gpu_seconds")]
    return dict(compared=len(done),
                viewer_refused=sum("viewer_refused" in r for r in rows),
                gpu_refused=sum("gpu_refused" in r for r in rows),
                shape_mismatch=sum("shape_mismatch" in r for r in rows),
                mask_disagreements=sum(r.get("mask_disagree", 0) for r in done),
                max_rel_diff=max(rel) if rel else None,
                median_rel_diff=float(np.median(rel)) if rel else None,
                viewer_over_gpu_time_median=float(np.median(speed)) if speed else None,
                viewer_over_gpu_time_min=float(np.min(speed)) if speed else None)


__all__ = ["run", "summarize", "perspectives", "describe", "math"]
