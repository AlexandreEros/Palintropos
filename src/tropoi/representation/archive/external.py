"""Output of other climate models, kept as published: one ``.gcm`` file.

A ``.gcm`` file is made from the NetCDF files of one published simulation
(``tropoi import-gcm``). It holds data to look at and compare with. It is not a
Palintropos run: it has no configuration, no spectral state, no checkpoint and
no provenance of ours, and nothing here can start, continue or finalize a run
from it (:func:`refuse`).

It is a ZIP archive:

``external.json``
    the format, where the files came from (name, size, SHA-256, URL, licence),
    every dimension, every variable's type, dimensions, attributes and digest, and
    ``display``: how the viewer reads the model's own variables.
``data/<source>/<variable>.npy``
    every variable of every source file, bit for bit: the stored numbers, before
    any fill value, scale or offset is applied, in the order the file has them.
    Only the byte order becomes little-endian.

``display`` never changes the data. It names, for each quantity the viewer
knows, the native variables, the unit conversion and the grid the values are
on; the level order; and the model's own area weights. Those rules are the
``LAYOUTS`` below, one for each model's way of writing its files.
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np

FORMAT = "palintropos.external-gcm/1"
SUFFIX = ".gcm"
KIND = "external climate model output"
CHUNK = 32 << 20


class ExternalError(ValueError):
    """A file that cannot be imported or read, and why."""


def is_external(path) -> bool:
    path = Path(path)
    return path.suffix == SUFFIX and path.is_file()


def refuse(path, what: str) -> str:
    """Why ``path`` cannot be used as a Palintropos state; empty when it is not external output."""
    if Path(path).suffix != SUFFIX:
        return ""
    return (f"{path}: output of another climate model, for viewing and comparison only. It is not a "
            f"Palintropos state and holds nothing to {what}")


# ----------------------------------------------------------------------------
# How each model writes its files
# ----------------------------------------------------------------------------
# A grid is (latitude, longitude, vertical, pressure, area): variables of the source, and the rule
# for the area weight of a latitude row. A quantity is a grid and a recipe:
#   terms   sum of factor x variable, plus an offset
#   speed   two quantities on this or a staggered grid
#   hybrid  A P0 + B pₛ, the model's own hybrid pressure

def _q(grid, *terms, offset=0.0, time=None):
    return dict(grid=grid, terms=[[float(f), v] for f, v in terms], offset=offset, time=time)


LAYOUTS = {
    "exocam": dict(
        model="ExoCAM", needs=("hyam", "hybm", "P0", "PS", "FLNT", "FSNT", "FDSTOA", "gw"), time="time",
        grids=dict(level=dict(lat="lat", lon="lon", pressure="hybrid", area=["row", "gw"]),
                   flat=dict(lat="lat", lon="lon", area=["row", "gw"])),
        quantities=dict(
            temperature=_q("level", (1, "T")), u=_q("level", (1, "U")), v=_q("level", (1, "V")),
            pressure=dict(grid="level", hybrid=["hyam", "P0", "hybm", "PS"]),
            surface_temperature=_q("flat", (1, "TS")), surface_pressure=_q("flat", (1, "PS")),
            lw_up=_q("flat", (1, "FLNT")), sw_down=_q("flat", (1, "FDSTOA")),
            sw_up=_q("flat", (1, "FDSTOA"), (-1, "FSNT")), net_down=_q("flat", (1, "FSNT"), (-1, "FLNT")))),
    "lmdg": dict(
        model="LMD-G", needs=("temp", "tsurf", "ISR", "ASR", "OLR", "aire", "aps", "bps"), time="Time",
        grids=dict(level=dict(lat="latitude", lon="longitude", pressure="p", area=["cell", "aire"]),
                   flat=dict(lat="latitude", lon="longitude", area=["cell", "aire"])),
        quantities=dict(
            temperature=_q("level", (1, "temp")), u=_q("level", (1, "u")), v=_q("level", (1, "v")),
            pressure=_q("level", (1, "p")),
            surface_temperature=_q("flat", (1, "tsurf")), surface_pressure=_q("flat", (1, "ps")),
            lw_up=_q("flat", (1, "OLR")), sw_down=_q("flat", (1, "ISR")),
            sw_up=_q("flat", (1, "ISR"), (-1, "ASR")), net_down=_q("flat", (1, "ASR"), (-1, "OLR")))),
    "rocke3d": dict(
        model="ROCKE-3D", needs=("tgrnd", "p_surf", "p_3d", "olrcs", "lwcrf_toa", "swup_toa_clrsky",
                                  "incsw_toa", "axyp"),
        time="time",
        grids=dict(level=dict(lat="lat", lon="lon", pressure="p_3d", area=["cell", "axyp"]),
                   flat=dict(lat="lat", lon="lon", area=["cell", "axyp"])),
        quantities=dict(
            temperature=_q("level", (1, "t")), u=_q("level", (1, "u")), v=_q("level", (1, "v")),
            pressure=_q("level", (100, "p_3d")),
            surface_temperature=_q("flat", (1, "tgrnd"), offset=273.15),
            surface_pressure=_q("flat", (100, "p_surf")),
            # The files give clear-sky fluxes and the longwave effect of clouds. The reflected flux is the clear-sky
            # one, so it needs a cloudless case. srnf_toa is not used: it is labelled the net solar flux at the
            # top, but in THAI's Ben 1 it averages 256 W/m2 where 225 arrive.
            lw_up=_q("flat", (1, "olrcs"), (-1, "lwcrf_toa")), sw_down=_q("flat", (1, "incsw_toa")),
            sw_up=_q("flat", (1, "swup_toa_clrsky")),
            net_down=_q("flat", (1, "incsw_toa"), (-1, "swup_toa_clrsky"), (-1, "olrcs"), (1, "lwcrf_toa"))),
        cloudless=("lwcrf_toa", ("sw_up", "net_down"))),
    # a staggered grid: u between the T points in longitude, v in latitude, both on half levels
    "um": dict(
        model="UM", needs=("STASH_m01s16i004", "STASH_m01s00i002", "STASH_m01s00i003", "STASH_m01s00i407",
                           "STASH_m01s00i408", "STASH_m01s02i205"), time="hourly",
        grids=dict(level=dict(lat="latitude_t", lon="longitude_t", pressure="STASH_m01s00i408",
                              area=["bounds", "latitude_t_bounds"]),
                   wind=dict(lat="latitude_t", lon="longitude_t", pressure="STASH_m01s00i407",
                             area=["bounds", "latitude_t_bounds"]),
                   wind_u=dict(lat="latitude_cu", lon="longitude_cu", pressure="STASH_m01s00i407",
                               area=["bounds", "latitude_cu_bounds"]),
                   wind_v=dict(lat="latitude_cv", lon="longitude_cv", pressure="STASH_m01s00i407",
                               area=["bounds", "latitude_cv_bounds"]),
                   flat=dict(lat="latitude_t", lon="longitude_t", area=["bounds", "latitude_t_bounds"])),
        quantities=dict(
            temperature=_q("level", (1, "STASH_m01s16i004")), u=_q("wind_u", (1, "STASH_m01s00i002")),
            v=_q("wind_v", (1, "STASH_m01s00i003")), pressure=_q("level", (1, "STASH_m01s00i408")),
            surface_temperature=_q("flat", (1, "STASH_m01s00i024")),
            lw_up=_q("flat", (1, "STASH_m01s02i205"), time="hourly_rad"),
            sw_down=_q("flat", (1, "STASH_m01s01i207")), sw_up=_q("flat", (1, "STASH_m01s01i205")),
            net_down=_q("flat", (1, "STASH_m01s01i207"), (-1, "STASH_m01s01i205"), (-1, "STASH_m01s02i205"))),
        without=dict(surface_pressure="the UM's files give the pressure of its levels, not of the surface")),
}
#: the wind speed of every layout, on the grid of T (u and v where they are, or averaged to it)
SPEED = {"um": "wind"}

UNITS = dict(temperature="K", u="m s-1", v="m s-1", wind_speed="m s-1", pressure="Pa", surface_temperature="K",
             surface_pressure="Pa", lw_up="W m-2", sw_down="W m-2", sw_up="W m-2", net_down="W m-2")


# ----------------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------------

def _attribute(v):
    """A NetCDF attribute as JSON that gives back its value and its type."""
    if isinstance(v, str):
        return v
    a = np.asarray(v)
    if a.dtype.kind in "SU":
        return [str(x) for x in np.atleast_1d(a)]
    return dict(type=a.dtype.newbyteorder("=").name, value=a.tolist())


def attribute(v):
    """The value :func:`_attribute` wrote."""
    return np.asarray(v["value"], dtype=v["type"])[()] if isinstance(v, dict) else v


def _whole(path, ds):
    """Refuse a file cut short: a classic NetCDF file reads as zeros beyond its end."""
    held = sum(int(np.prod(v.shape, dtype=np.int64)) * v.dtype.itemsize for v in ds.variables.values()
               if not isinstance(v.dtype, type))
    if ds.data_model.startswith("NETCDF3") and Path(path).stat().st_size < held:
        raise ExternalError(f"{path}: {Path(path).stat().st_size} bytes, but its variables alone take {held}: "
                            f"the file is incomplete (an interrupted download?)")


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def detect(names) -> str:
    """The layout whose variables are all among ``names``."""
    found = [k for k, r in LAYOUTS.items() if set(r["needs"]) <= set(names)]
    if len(found) != 1:
        raise ExternalError("the variables are not those of one known layout "
                            f"({', '.join(LAYOUTS)}); a model written in several files needs all of them")
    return found[0]


def _copy_variable(zf, name, var):
    """Write one variable as .npy in chunks along its first dimension; its description."""
    if isinstance(var.dtype, type) or var.dtype.kind not in "iufS":
        raise ExternalError(f"{name}: type {var.dtype} is not one this format keeps")
    dtype = var.dtype.newbyteorder("<") if var.dtype.byteorder == ">" else var.dtype
    shape, digest = tuple(int(n) for n in var.shape), hashlib.sha256()
    with zf.open(name, "w", force_zip64=True) as out:
        np.lib.format.write_array_header_1_0(
            out, dict(descr=np.lib.format.dtype_to_descr(dtype), fortran_order=False, shape=shape))
        per = max(int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize, 1)
        step = max(CHUNK // per, 1)
        for part in ([...] if not shape else [slice(i, i + step) for i in range(0, shape[0], step)]):
            b = np.ascontiguousarray(np.asarray(var[part]).astype(dtype, copy=False)).tobytes()
            digest.update(b)
            out.write(b)
    return dict(dtype=dtype.str, dimensions=list(var.dimensions), shape=list(shape), member=name,
                attributes={k: _attribute(var.getncattr(k)) for k in var.ncattrs()}, sha256=digest.hexdigest())


def import_netcdf(sources, out, *, title=None, layout=None, urls=(), licence=None, citation=None,
                  log=lambda *_: None) -> dict:
    """Write the ``.gcm`` file ``out`` from the NetCDF files of one simulation; its metadata.

    Written beside ``out`` and renamed once complete; an existing file is never replaced."""
    try:
        import netCDF4
    except ImportError:
        raise ExternalError("reading NetCDF needs the netCDF4 package: pip install netCDF4") from None
    sources, out = [Path(s) for s in sources], Path(out)
    if out.suffix != SUFFIX:
        raise ExternalError(f"{out}: the name must end in {SUFFIX}")
    if out.exists():
        raise ExternalError(f"{out} already exists")
    if len({s.stem for s in sources}) != len(sources):
        raise ExternalError("two source files have the same name")
    if urls and len(urls) != len(sources):
        raise ExternalError("give one URL for each source file, in the same order")
    files, variables, where = [], {}, {}
    partial = out.with_name(out.name + ".partial")
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:
            for i, s in enumerate(sources):
                with netCDF4.Dataset(s) as ds:
                    ds.set_auto_maskandscale(False)
                    ds.set_auto_chartostring(False)
                    if ds.groups:
                        raise ExternalError(f"{s}: NetCDF groups are not supported")
                    _whole(s, ds)
                    if i == 0 and layout is None and len(sources) == 1:
                        layout = detect(ds.variables)
                    files.append(dict(
                        name=s.name, bytes=s.stat().st_size, sha256=_sha256(s), url=urls[i] if urls else None,
                        data_model=ds.data_model,
                        dimensions={k: dict(size=len(d), unlimited=d.isunlimited()) for k, d in ds.dimensions.items()},
                        attributes={k: _attribute(ds.getncattr(k)) for k in ds.ncattrs()}))
                    for name, var in ds.variables.items():
                        log(f"{s.name}: {name} {var.shape}")
                        key = f"{s.stem}/{name}"
                        variables[key] = _copy_variable(zf, f"data/{key}.npy", var)
                        where.setdefault(name, key)
            layout = layout or detect(where)
            if layout not in LAYOUTS:
                raise ExternalError(f"unknown layout {layout!r}: one of {', '.join(LAYOUTS)}")
            if lacking := [n for n in LAYOUTS[layout]["needs"] if n not in where]:
                raise ExternalError(f"layout {layout} needs {', '.join(lacking)}")
            meta = dict(format=FORMAT, kind=KIND, restartable=False, title=title or out.stem,
                        model=LAYOUTS[layout]["model"], layout=layout, licence=licence, citation=citation,
                        sources=files, variables=variables)
        log("checking the copy and describing its grids")
        with zipfile.ZipFile(partial, "a", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
            meta["display"] = _display(Reader(zf, meta), layout, where)
            zf.writestr("external.json", json.dumps(meta, indent=1, ensure_ascii=False))
        partial.rename(out)
    finally:
        partial.unlink(missing_ok=True)
    return meta


# -- the display section -----------------------------------------------------------

_SECONDS = dict(second=1.0, sec=1.0, s=1.0, minute=60.0, hour=3600.0, h=3600.0, day=86400.0, d=86400.0)


def seconds(values, units) -> np.ndarray:
    """Times in the unit of a NetCDF time axis ("days since ...", "seconds") in seconds."""
    word = re.match(r"\s*([a-z]+)", str(units).lower())
    unit = word and (_SECONDS.get(word[1]) or _SECONDS.get(word[1].rstrip("s")))
    if not unit:
        raise ExternalError(f"time in {units!r} is not understood")
    return np.asarray(values, dtype=np.float64) * unit


def _row_weights(r, rule, where, lat, columns):
    """Area of each latitude row, in the model's own terms, summing to one."""
    kind, name = rule
    a = r.array(where[name]).astype(np.float64)
    if kind == "bounds":                       # the area between a cell's two latitudes
        edge = np.sin(np.radians(np.clip(a, -90.0, 90.0)))
        a = np.abs(edge[:, 1] - edge[:, 0])
    elif kind == "cell":
        a = a[:, :columns]
        if np.ptp(a, axis=1).max() > 1e-6 * a.max():
            raise ExternalError(f"{name}: the cells of a latitude row differ in area")
        a = a.mean(axis=1)
    if a.shape != lat.shape or not (a >= 0).all() or a.sum() <= 0:
        raise ExternalError(f"{name} does not give a weight for each latitude")
    return a / a.sum()


def _display(r, layout, where) -> dict:
    rules = LAYOUTS[layout]
    time = {}

    def clock(name):
        if name not in time:
            v = r.meta["variables"][where[name]]
            t = seconds(r.array(where[name]), attribute(v["attributes"].get("units", "")))
            if t.size > 1 and not (np.diff(t) > 0).all():
                raise ExternalError(f"{name}: the times do not increase")
            time[name] = dict(variable=where[name], start_s=float(t[0]), elapsed_s=(t - t[0]).tolist())
        return name

    grids = {}
    for g, rule in rules["grids"].items():
        lat, lon = (r.array(where[rule[k]]).astype(np.float64) for k in ("lat", "lon"))
        columns = lon.size
        if lon.size > 1 and abs(lon[-1] - lon[0] - 360.0) < 1e-6:
            columns -= 1                       # the first meridian again, at the other end
        grids[g] = dict(latitudes=lat.tolist(), longitudes=lon[:columns].tolist(), columns=columns,
                        repeated_meridian=columns < lon.size,
                        row_weights=_row_weights(r, rule["area"], where, lat, columns).tolist(),
                        area=rule["area"][1])
    quantities, without = {}, dict(rules.get("without", {}))
    zero, clear = rules.get("cloudless", (None, ()))
    if zero and any(part.any() for part in r.chunks(where[zero])):
        without |= dict.fromkeys(clear, "these files give the reflected flux of a clear sky only, and this case has clouds")
    for q, rule in rules["quantities"].items():
        if q in without:
            continue
        rule = {**rule, "time": clock(rule.get("time") or rules["time"])}
        if "terms" in rule:
            rule["terms"] = [[f, where[v]] for f, v in rule["terms"]]
        else:
            rule["hybrid"] = [where[v] for v in rule["hybrid"]]
        quantities[q] = {**rule, "units": UNITS[q]}
    speed = SPEED.get(layout, quantities["u"]["grid"])
    quantities["wind_speed"] = dict(grid=speed, speed=["u", "v"], time=quantities["u"]["time"], units="m s-1",
                                    averaged=speed != quantities["u"]["grid"])
    display = dict(times=time, grids=grids, quantities=quantities, without=without)
    for key, v in r.meta["variables"].items():     # every column of a repeated meridian must say the same
        n = v["dimensions"][-1] if v["dimensions"] else None
        if v["shape"][-1:] and any(g["repeated_meridian"] and n == rules["grids"][k]["lon"] for k, g in grids.items()) \
                and len(v["shape"]) >= 2:
            for part in r.chunks(key):
                if not np.array_equal(part[..., 0], part[..., -1], equal_nan=part.dtype.kind == "f"):
                    raise ExternalError(f"{key}: the repeated meridian differs from the first")
    if "sw_up" in quantities:                  # a mislabelled flux shows here
        whole = Reader(r.zf, {**r.meta, "display": display})
        w = np.asarray(grids[quantities["sw_up"]["grid"]]["row_weights"])
        down, up = (np.concatenate([x.mean(axis=(1, 3)) @ w for x in whole.quantity(q)]).mean() for q in ("sw_down", "sw_up"))
        if not 0 <= up <= down:
            raise ExternalError(f"the planet would reflect {up:.1f} W/m2 of {down:.1f}: a flux is not what its label says")
    means = {}
    for g, rule in rules["grids"].items():     # levels, from the top, at their mean pressure
        if "pressure" not in rule:
            continue
        p = rule["pressure"]
        if p not in means:
            means[p] = _mean_pressure(r, quantities["pressure"] if p == "hybrid" else
                                      dict(terms=[[1.0, where[p]]]), grids[g])
        pa = means[p] * (100.0 if layout == "rocke3d" else 1.0)
        order = np.argsort(pa, kind="stable")
        if not (np.diff(order) == 1).all() and not (np.diff(order) == -1).all():
            raise ExternalError("the levels are not in order of pressure")
        grids[g].update(levels=int(pa.size), top_first=bool(order[0] == 0),
                        mean_pressure_pa=np.sort(pa).tolist())
    return display


def _mean_pressure(r, rule, grid) -> np.ndarray:
    """Area and time mean of each native level's pressure, in the variable's own unit."""
    w, n = np.asarray(grid["row_weights"]), grid["columns"]
    if "hybrid" in rule:
        a, p0, b, ps = (r.array(k).astype(np.float64) for k in rule["hybrid"])
        return a * p0 + b * float((ps[..., :n].mean(axis=(0, 2)) * w).sum())
    total, count = 0.0, 0
    for part in r.chunks(rule["terms"][0][1]):
        x = np.asarray(part[..., :n], dtype=np.float64).mean(axis=3) @ w if part.shape[2] == w.size \
            else np.asarray(part[..., :n], dtype=np.float64).mean(axis=(2, 3))
        total, count = total + x.sum(axis=0), count + x.shape[0]
    return total / count


# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------

class Reader:
    """Arrays of an open ``.gcm`` archive."""

    def __init__(self, zf, meta):
        self.zf, self.meta = zf, meta

    def _open(self, key):
        v = self.meta["variables"][key]
        f = self.zf.open(v["member"])
        version = np.lib.format.read_magic(f)
        if version != (1, 0):
            raise ExternalError(f"{key}: .npy version {version}")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        if fortran or list(shape) != v["shape"] or dtype != np.dtype(v["dtype"]):
            raise ExternalError(f"{key}: the array does not match its description")
        return f, shape, dtype

    def chunks(self, key, step=None):
        """The native values in order along the first dimension, ``step`` at a time."""
        f, shape, dtype = self._open(key)
        with f:
            if not shape:
                yield np.frombuffer(f.read(), dtype).reshape(shape)
                return
            per = max(int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize, 1)
            step = step or max(CHUNK // per, 1)
            for i in range(0, shape[0], step):
                n = min(step, shape[0] - i)
                b = f.read(n * per)
                if len(b) != n * per:
                    raise ExternalError(f"{key}: the array ends early")
                yield np.frombuffer(b, dtype).reshape(n, *shape[1:])

    def array(self, key) -> np.ndarray:
        """All native values of a variable."""
        parts = list(self.chunks(key))
        return parts[0].copy() if len(parts) == 1 else np.concatenate(parts)

    def _fill(self, key):
        a = self.meta["variables"][key]["attributes"]
        return [attribute(a[k]) for k in ("_FillValue", "missing_value") if k in a]

    def _physical(self, key, step):
        """Values with fill values as NaN and any scale and offset applied, float64."""
        a, fills = self.meta["variables"][key]["attributes"], self._fill(key)
        scale, offset = (float(attribute(a[k])) if k in a else d for k, d in (("scale_factor", 1.0), ("add_offset", 0.0)))
        for part in self.chunks(key, step):
            x = part.astype(np.float64)
            for fill in fills:
                x[part == fill] = np.nan
            yield x * scale + offset if (scale, offset) != (1.0, 0.0) else x

    def quantity(self, q, step=8):
        """Quantity ``q`` in its SI unit, float64, ``step`` states at a time (time, level, latitude, longitude): levels
        from the top (one for a quantity without), rows and columns as stored, a repeated meridian left out."""
        d = self.meta["display"]
        rule = d["quantities"][q]
        grid = d["grids"][rule["grid"]]
        if "speed" in rule:
            for u, v in zip(*(self.quantity(x, step) for x in rule["speed"])):
                if rule["averaged"]:
                    u, v = _to_centres(d["grids"], d["quantities"], grid, u, v)
                yield np.hypot(u, v)
            return
        if "hybrid" in rule:
            a, p0, b = (self.array(k).astype(np.float64) for k in rule["hybrid"][:3])
            parts = ((a * p0)[:, None, None] + b[:, None, None] * ps[:, None]
                     for ps in self._physical(rule["hybrid"][3], step))
        else:
            parts = (functools.reduce(np.add, (f * x if f != 1.0 else x for (f, _), x in zip(rule["terms"], terms)))
                     + rule["offset"]
                     for terms in zip(*(self._physical(v, step) for _, v in rule["terms"])))
        for x in parts:
            x = x[..., :grid["columns"]]
            if "levels" not in grid:
                x = x[:, None]
            yield x if grid.get("top_first", True) else x[:, ::-1]


def _to_centres(grids, quantities, grid, u, v):
    """Staggered winds at the centres of ``grid``: the mean of the two neighbours on either side."""
    lon, at = np.asarray(grid["longitudes"]), np.asarray(grids[quantities["u"]["grid"]]["longitudes"])
    west = np.searchsorted(at, lon) - 1        # the u point west of each centre
    east = (west + 1) % at.size
    lat, rows = np.asarray(grid["latitudes"]), np.asarray(grids[quantities["v"]["grid"]]["latitudes"])
    south = np.searchsorted(rows, lat) - 1
    if not (np.allclose((at[west] + at[west] + (at[east] - at[west]) % 360.0) / 2, lon)
            and np.allclose((rows[south] + rows[south + 1]) / 2, lat)):
        raise ExternalError("the winds are not halfway between the centres they are averaged to")
    return (u[..., west] + u[..., east]) / 2, (v[..., south, :] + v[..., south + 1, :]) / 2


class External(Reader):
    """An open ``.gcm`` file."""

    def __init__(self, path):
        self.path = Path(path)
        try:
            zf = zipfile.ZipFile(self.path)
            meta = json.loads(zf.read("external.json"))
        except (zipfile.BadZipFile, KeyError, ValueError) as err:
            raise ExternalError(f"{path}: not a {SUFFIX} file ({err})") from None
        if meta.get("format") != FORMAT:
            raise ExternalError(f"{path}: format {meta.get('format')!r}, this version reads {FORMAT}")
        super().__init__(zf, meta)

    def verify(self) -> int:
        """Compare every array with its recorded digest; the number checked."""
        for key, v in self.meta["variables"].items():
            h = hashlib.sha256()
            for part in self.chunks(key):
                h.update(part.tobytes())
            if h.hexdigest() != v["sha256"]:
                raise ExternalError(f"{self.path}: {key} does not match its digest")
        return len(self.meta["variables"])

    def close(self):
        self.zf.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def summary(path) -> str:
    """What ``tropoi inspect`` prints about a ``.gcm`` file."""
    with External(path) as x:
        m, d = x.meta, x.meta["display"]
        t = next(iter(d["times"].values()))
        g = d["grids"].get("level") or next(iter(d["grids"].values()))
        lines = [f"{m['title']} ({m['model']})", f"  {KIND}: for viewing and comparison, not a Palintropos state",
                 f"  {len(t['elapsed_s'])} states over {t['elapsed_s'][-1] / 86400:.4g} days, "
                 f"{len(g['latitudes'])} x {g['columns']} points" + (f", {g['levels']} levels" if "levels" in g else ""),
                 f"  {len(m['variables'])} variables kept as published; the viewer shows {', '.join(d['quantities'])}"]
        lines += [f"  from {s['name']} ({s['bytes']} bytes, sha256 {s['sha256']})" for s in m["sources"]]
        lines += [f"  {k}: {m[k]}" for k in ("licence", "citation") if m[k]]
    return "\n".join(lines)


__all__ = ["External", "ExternalError", "FORMAT", "KIND", "LAYOUTS", "Reader", "SUFFIX", "attribute", "detect",
           "import_netcdf", "is_external", "refuse", "seconds", "summary"]
