"""What the window says about the state it shows, without a window or a GPU."""
from __future__ import annotations

import math

import numpy as np

from .archive import nearest_node
from .catalog import COORDS, QUANTITIES, SPECTRA
from .figures import latitude_text, longitude_text, small, surface_text
from .surfaces import SURFACES, surface

DAY = 86400.0                  # seconds; a unit of display only, whatever the planet's day
MODELS = dict(swe="Shallow water", pe="Primitive equations", bve="Barotropic vorticity")
#: the output of another model says whose it is, and that it is not a run
EXTERNAL = "{} output, not a run"
#: names and symbols of the panel where the catalogue's are too long for it
SHORT = dict(phi="Thickness anomaly", ln_ps="Log surf. pressure", delta="Divergence")
SYMBOLS = dict(phi="φ′", ln_ps="ln pₛ", ground_temperature="Tg")


# -- places and times ----------------------------------------------------------------
def days(seconds) -> str:
    d = seconds / DAY
    return f"{d:.2f}" if abs(d) >= 0.01 or d == 0 else f"{d:.2g}"


def value_text(s, c) -> tuple:
    """(value, note) of slice ``c`` of the state ``s``."""
    info, v = s.info, s.value[c]
    if s.coord(c) != c:
        return f"{'nm'[c == 'longitude']} = {round(v)}", f"{s.coord(c)}, 0 to {info.l_max}"
    if c == "time":
        i, last = float(round(v) if info.gridded else v), info.times.size - 1      # those are not blended
        t = float(np.interp(i, np.arange(last + 1), info.times))
        return f"Day {days(t)}", (f"saved state {round(i)} of {last}" if i == round(i) else
                                  f"between states {math.floor(i)} and {math.floor(i) + 1}")
    if c == "vertical" and info.vertical in SURFACES:
        return (surface_text(info.vertical, v, info.full_levels[-1]),
                "geopotential height" if info.vertical == "height" else "pressure surface")
    if c == "vertical":
        k = int(np.argmin(np.abs(info.full_levels - v)))
        native = info.gridded or s.snap
        if native:                             # the level the engine takes
            k = s.selection()["vertical"]["level"]
            v = info.full_levels[k]
        text = (f"{v:.3g} m" if info.vertical == "depth" else f"Level near {small(v)} hPa" if info.vertical == "level" else
                f"σ = {small(v)}")
        kind = "interface" if info.gridded and info.interfaces is None and info.vertical != "level" else "level"
        n = info.full_levels.size
        return text, f"native {kind} {k + 1} of {n}" if native else f"level {k + 1} of {n} is nearest"
    if info.gridded:
        v = nearest_node(info, c, v)[1]
    text = latitude_text(v, 2) if c == "latitude" else longitude_text(v, 2)
    return text, "native node" if info.gridded else "exact synthesis"


def range_text(s, c) -> str:
    """The range an axis or a reduction covers, briefly."""
    if s.coord(c) != c:
        a, b = s.band[s.coord(c)]
        return f"{a} to {b}"
    if c == "time":
        a, b = (days(t) for t in s.info.times[s.trange])
        return f"days {a} to {b}"
    a, b = s.rng[c]
    if c == "vertical":
        return f"{small(a)} to {small(b)}" + ({"depth": " m", "level": " hPa"}.get(s.info.vertical, ""))
    if c == "latitude":
        return f"{latitude_text(a)} to {latitude_text(b)}"
    return f"{longitude_text(a)} → {longitude_text(b)}" if s.limited(c) else "whole circle"


def reduction_text(s, c) -> str:
    """What a reduction covers, with the number of native samples of a limited one."""
    text = range_text(s, c)
    if s.coord(c) != c:
        return text + ", the band"
    if c == "time":
        a, b = s.trange
        return f"{text}, {b - a + 1} states"
    if not s.limited(c):
        return dict(vertical="whole column", latitude="pole to pole", longitude="whole circle")[c]
    k, n = s.range_count(c)
    what = dict(vertical="layers" if s.op[c] == "mean" else "levels", latitude="nodes", longitude="nodes")[c]
    return f"{text}, {k} of {n} {what}"


def op_text(s, c) -> str:
    """mean, min or max; over degree or order a mean is a sum."""
    return "sum" if s.op[c] == "mean" and s.coord(c) != c else s.op[c]


# -- the plot ------------------------------------------------------------------------
def title(s) -> tuple:
    """(name, symbol) of what the plot shows."""
    of = SPECTRA[s.quantity] if s.spectral else s.q
    name, symbol = of.name, SYMBOLS.get(of.id, of.symbol)
    if s.spectral:
        name += ": energy spectrum" if of.ke else ": power" if s.spec_value == "power" else ": coefficients"
    return name, symbol


def units(s) -> str:
    """Units of the values drawn."""
    if not s.spectral:
        return s.q.units
    sp = SPECTRA[s.quantity]
    return sp.power_units if s.spec_value == "power" else sp.units


def plot_text(s) -> str:
    """What is plotted against what."""
    axes = {s.role[c]: s.name(c) for c in COORDS if s.role[c] in ("x", "y")}
    return (f"{axes['y']} × {axes['x']}" if len(axes) == 2 else
            f"profile along {axes['y']}" if "y" in axes else f"series along {axes['x']}" if axes else "single value")


def outcome(s, after) -> str:
    """What releasing a label gives, where ``after`` is the state it leads to. Roles only: values may be playing."""
    role = after.role
    if role == s.role and after.op == s.op:
        return f"Release to put {after.name(after.track)} on the track"
    slices = [after.name(c) for c in COORDS if role[c] == "slice"]
    parts = [f"Release for {plot_text(after)}"]
    if slices:
        parts.append("sliced in " + " and ".join([", ".join(slices[:-1])] * (len(slices) > 1) + slices[-1:]))
    return ", ".join(parts + [f"{after.name(c)} {op_text(after, c)}" for c in COORDS if role[c] == "reduce"])


def description(s, plan) -> str:
    """The plot's axes and what the other coordinates are held or reduced to."""
    role, head = s.role, plot_text(s)
    parts = [head[0].upper() + head[1:] if head[0].isascii() else head]
    for c in COORDS:
        if role[c] == "slice":
            text, note = value_text(s, c)
            parts.append(text[0].lower() + text[1:] if c == "time" else text)
            if c == "time" and "between" in note:
                parts[-1] += " (blend)"
            elif note == "geopotential height":
                parts[-1] += " geopotential height"
            elif c != "time" and "native" in note:
                parts[-1] += f" ({note})"
        elif role[c] == "reduce":
            weights = "pₛ-weighted " if plan is not None and plan.mass_plan is not None \
                and c in ("latitude", "longitude") else ""
            where = f" over {range_text(s, c)}" if c == "time" or s.coord(c) != c or s.limited(c) else ""
            parts.append(f"{weights}{s.name(c)} {op_text(s, c)}{where}")
    if s.info.vertical in SURFACES and role["vertical"] != "none" and "reduce" in role.values():
        parts.append("interpolated first, then " + "/".join(sorted({"averaged" if s.op[c] == "mean" else "reduced"
                                                                     for c in COORDS if role[c] == "reduce"})))
    return " · ".join(parts)


def axis_note(spec) -> str:
    """What stands beside the name of an axis; the ticks of latitude and longitude carry °N and °E."""
    c = spec["coordinate"]
    if c in ("latitude", "longitude"):
        return ""
    if c in ("degree", "order"):
        return ("total" if c == "degree" else "zonal") + " wavenumber, logarithmic"
    return spec["label"].partition("(")[2].rstrip(")")


def samples(lay, sel=None) -> str:
    """How the plot of ``sel`` was sampled along its axes."""
    specs = [lay[a] for a in ("x", "y") if lay[a] is not None]
    if not specs:
        return "One value"
    kinds = dict(time="saved states", vertical="native levels", degree="degrees", order="orders")
    of = [sp["along"] + "s" if sp.get("along") else kinds.get(sp["coordinate"], "native nodes" if sp.get("native") else "")
          for sp in specs]
    n = [str(sp["positions"].size) for sp in specs]
    if sel is not None and surface(sel):
        return f"{' × '.join(n)} samples, linear in ln σ" + (
            " · grey: outside the levels · brown: underground" if len(specs) == 2 else "")
    if not any(of):
        return f"Exact synthesis at {' × '.join(n)}"
    return " × ".join(f"{k} {what or 'samples'}" for k, what in zip(n, of))


# -- the panel -----------------------------------------------------------------------
def run_text(info) -> str:
    if info.solver == "external":
        return " · ".join((EXTERNAL.format(info.manifest["external"]), f"{info.nlat} × {info.nlon}", f"{info.nlev} levels",
                           f"{info.times.size} states"))
    out = [MODELS.get(info.solver, info.solver.upper()), f"L = {info.l_max}"]
    return " · ".join(out + ([f"{info.nlev} levels"] if info.nlev else []) + [f"{info.times.size} states"])


def quantity_text(qid) -> tuple:
    """(symbol, name) of a quantity in the panel."""
    q = QUANTITIES[qid]
    return SYMBOLS.get(qid, q.symbol), SHORT.get(qid, q.name)


def row_text(s, c) -> str:
    """The line under coordinate ``c`` of the grid."""
    role = s.role[c]
    if role == "none":
        return ("This quantity" if s.archive.nlev else "This run") + " has no vertical coordinate"
    if role == "slice":
        return value_text(s, c)[0] + ("" if s.track != c else ", playing" if s.playing == c else ", on track")
    if role == "reduce" or c == "time":
        return range_text(s, c)
    axis = "Horizontal axis" if role == "x" else "Vertical axis"
    if s.coord(c) != c:
        return f"{axis}, {int(s.quantity == 'kinetic_energy' and s.coord(c) == 'degree')} to {s.info.l_max}"
    if c == "vertical":
        lv = s.info.full_levels
        if s.info.vertical in SURFACES:
            return f"{axis}, {' to '.join(surface_text(s.info.vertical, v, lv[-1]) for v in lv[[0, -1]])}"
        return f"{axis}, {small(lv[0])} to {small(lv[-1])}" + ({"depth": " m", "level": " hPa"}.get(s.info.vertical, ""))
    return f"{axis}, " + ("90°S to 90°N" if c == "latitude" else "180°W to 180°E")


def speed_text(s, c, speed) -> str:
    """How fast the track moves (state.State.advance's rules)."""
    if c is None:
        return ""
    if c == "time":
        return f"{speed:.3g} states/s"
    if s.coord(c) != c:
        return f"{speed / 4:.3g} {s.coord(c)}s/s"
    if c == "vertical":                        # a share of the track, whatever its scale
        return f"{speed / 2:.3g} %/s"
    return f"{speed / 200 * (180 if c == 'latitude' else 360):.3g}°/s"


__all__ = ["axis_note", "plot_text", "outcome", "value_text", "range_text", "reduction_text", "op_text", "title", "units",
           "description", "samples", "run_text", "quantity_text", "row_text", "speed_text"]
