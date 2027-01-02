"""What the window says about the state it shows, without a window or a GPU."""
from __future__ import annotations

import math

import numpy as np

from . import dimensions as dim
from . import fewer, periods
from .archive import nearest_node
from .catalog import COORDS, FN_KE, QUANTITIES, SPECTRA
from .clock import Clock
from .display import cycle_power, time_power
from .figures import latitude_text, longitude_text, small, surface_text, tidy, unit_text
from .surfaces import SURFACES, surface

MODELS = dict(swe="Shallow water", pe="Primitive equations", bve="Barotropic vorticity")
#: the output of another model says whose it is, and that it is not a run
EXTERNAL = "{} output, not a run"
#: names and symbols of the panel where the catalogue's are too long for it
SHORT = dict(phi="Thickness anomaly", ln_ps="Log surf. pressure", delta="Divergence")
SYMBOLS = dict(phi="φ′", ln_ps="ln pₛ", ground_temperature="Tg", eddy_kinetic_energy="EKE", omega="ω", vertical_velocity="w")
#: names of the selector above the plot, which is narrower than the menu
BRIEF = dict(mass_streamfunction="Overturning", flux_streamfunction="Mass flux ψ", wind_streamfunction="Wind ψ", sigma_dot="σ velocity")


# -- places and times ----------------------------------------------------------------
def part_text(s, c) -> str:
    """What one of the eight coordinates does, in a word."""
    p = dim.part(s, c)
    if p == dim.REST:
        a, b = s.band.get(c, (0, 0))
        return f"{a}–{b}" if c in s.band and [a, b] != s.full_band()[c] else "all"
    return "as " + dict(longitude="m", latitude="n", vertical="j", time="f")[c] if p == dim.OVER else p


def found(qid, text) -> bool:
    """The words of ``text`` are in the name, symbol or identifier of a quantity."""
    q = QUANTITIES[qid]
    where = " ".join((q.name, q.symbol, *quantity_text(qid), q.id.replace("_", " "))).lower()
    return all(w in where for w in text.lower().split())


def value_text(s, c) -> tuple:
    """(value, note) of slice ``c`` of the state ``s``."""
    info, v = s.info, s.value[c]
    if c == "frequency":
        f = s.frequency()
        if f == 0:
            return "Mean", "of the window"
        way = "" if not s.directed else "eastward, " if f > 0 else "westward, "
        status = status_text(s, f)
        return s.clock.length(1 / abs(f), long=True), way + (status.replace("between ", "").replace(" and ", " to ") if way else status)
    if c == "time" and s.periodic:             # the place of the window
        w = periods.windows(info.times, s.selection())
        a, b = (s.clock.number(info.times[i]) for i in (w.starts[0], w.states[w.places[0] + w.n - 1]))
        return s.clock.text(w.centres[0]), f"window from {a} to {b}"
    if s.coord(c) != c:
        return f"{'nm'[c == 'longitude']} = {round(v)}", f"{s.coord(c)}, 0 to {info.l_max}"
    if c == "time":
        i, last = float(round(v) if info.gridded else v), info.times.size - 1      # those are not blended
        t = float(np.interp(i, np.arange(last + 1), info.times))
        basis = s.archive.basis
        kind = "saved state" if basis is None or round(i) in basis.exact else "rebuilt state"
        return s.clock.text(t), (f"{kind} {round(i)} of {last}" if i == round(i) else
                                  f"between states {math.floor(i)} and {math.floor(i) + 1}")
    if c == "vertical" and info.vertical in SURFACES:
        return (surface_text(info.vertical, v, info.full_levels[-1]),
                "geopotential height" if info.vertical == "height" else "pressure surface")
    if c == "vertical":
        k = int(np.argmin(np.abs(info.full_levels - v)))
        native = info.gridded or s.snap
        if native:                             # the level the engine takes
            k = s.selection()["vertical"].get("level", k)
            v = info.full_levels[k]
        text = (f"{v:.3g} m" if info.vertical == "depth" else f"Near {small(v)} hPa" if info.vertical == "level" else
                f"σ = {small(v)}")
        kind = "interface" if info.staggered or info.gridded and info.interfaces is None and info.vertical != "level" else "level"
        n = info.full_levels.size
        return text, f"native {kind} {k + 1} of {n}" if native else f"{kind} {k + 1} of {n} is nearest"
    if info.gridded:
        v = nearest_node(info, c, v)[1]
    text = latitude_text(v, 2) if c == "latitude" else longitude_text(v, 2)
    return text, "native node" if info.gridded else "exact synthesis"


def compact_note(s) -> str:
    """What a compact file lacks of the quantity shown; empty for a run with its saved states."""
    left = s.archive.left_out
    if not left:
        return ""
    q = s.q
    if q.grid is not None:
        e = left.get("grids", {}).get(q.grid, {})
        return "" if "rms" not in e or "samples" in e else f"rms error {e['rms']:.2g} {q.units}"
    of = {"temperature": "T", "zeta": "wind", "delta": "wind", "ln_ps": "ln pₛ", "phi": "φ"}
    read = {f for name in (q.id, *q.factors) for _, f in QUANTITIES[name].bases}
    names = [n for n in left["held"] if n in {of.get(f) for f in read}] or list(left["held"])
    least = min(names, key=left["held"].get)
    return f"{percent(left['held'][least])} of {least} variance"


def rest_note(s) -> str:
    """The same of a plot whose title has no room for it, for the line under the plot; else empty."""
    note = compact_note(s)
    return f" · {note}" + ": reads low" * (_energy(s.q) or s.spec_value == "power" and s.waves) if note and _shown(s, False) != ITSELF else ""


def _energy(q) -> bool:
    """Whether ``q`` is a sum of squares, from which what a compact file leaves out is missing."""
    return q.fn == FN_KE or len(set(q.factors)) == 1


def status_text(s, f) -> str:
    """Whether a frequency is one of the window's own, lies between two of them, or is fitted to part of a cycle."""
    cycles, count = abs(f) * s.states * s.dt, s.states // 2
    k = round(cycles)
    if cycles < 1 - 1e-6:
        return f"fitted: {cycles:.2g} cycle seen"
    return f"native {k} of {count}" if abs(cycles - k) < 1e-6 * k else f"between native {math.floor(cycles)} and {math.floor(cycles) + 1}"


def unseen_text(s, unseen) -> str:
    """What the range of an axis of power leaves out, from frames.Frames.unseen: up to the last period the window has."""
    out = []
    for n, end, side, share in unseen:
        way = (" W" if end < 0 else " E") if s.directed else ""
        out.append(("" if share is None else f"{percent(share)} in ") + f"{n} {'' if s.directed else side + ' '}period{'s' * (n > 1)} to "
                   + s.clock.length(1 / abs(end)) + way)
    return "power not shown: " + ", ".join(out)


def kept_text(s) -> tuple:
    """(how many frequencies are kept, which, what they hold, what they would take), of the row for them."""
    r, k = s.ranking, s.kept
    if k >= r.most:
        return f"All {r.most}", "the states as they were saved", "", ""
    sky, shown = s.archive.sky, min(k, 3)
    which = ", ".join(fewer.name(r, i, sky.solar, sky.orbit, s.clock) for i in range(shown)) + ", …" * (k > shown)
    if why := s.no_fewer():
        holds, size = f"{s.q.name}:", why
    else:
        holds = "Hold " + ", ".join(f"{percent(h[k - 1])} of {name}" for name, h in r.held.items())
        size = f"of their variance in time, in {small_size(r.nbytes(s.archive, k))} for {small_size(r.nbytes(s.archive, 0) * s.archive.times.size)}"
    return f"{k} of {r.most} ({100 * k / r.most:.2g}%)", which, holds, size


def small_size(nbytes) -> str:
    v = nbytes / 2 ** 20
    return f"{v:.0f} MiB" if v >= 9.5 else f"{v:.1f} MiB" if v >= 0.1 else f"{1024 * v:.0f} KiB"


def percent(share) -> str:
    v = 100 * share
    return f"{v:.0f}%" if 9.5 <= v <= 99 else f"{v:.2g}%" if 0.1 <= v < 9.5 else f"{v:.1f}%" if v > 99 else "under 0.1%"


def range_text(s, c) -> str:
    """The range an axis or a reduction covers, briefly."""
    if s.coord(c) != c:
        a, b = s.band[s.coord(c)]
        return f"{a} to {b}"
    if c == "time":
        kept = s.sampled(s.trange) if s.periodic else ()
        a, b = (s.clock.number(t) for t in s.info.times[[kept[0], kept[-1]] if len(kept) else s.trange])
        return f"{a} to {b} {s.clock.unit.short}"
    if c == "frequency":
        if not s.limited(c):
            return "every period"
        shown = s.has_mean and (s.role[c] in ("x", "y") or s.signal)
        a, b = (v if v or shown else s.slowest() for v in s.rng[c])
        way = [" W" if v < 0 else " E" for v in (a, b)] if s.directed else ["", ""]
        ends = [s.clock.length(1 / abs(v), bare=True) + w if v else "mean" for v, w in zip((a, b), way)]
        return " to ".join(ends) + f" {s.clock.unit.short}" * bool(a or b)
    a, b = s.rng[c]
    if c == "vertical" and s.info.vertical in SURFACES:
        first, last = (surface_text(s.info.vertical, v, s.info.full_levels[-1]) for v in (a, b))
        return f"{first.rpartition(' ')[0]} to {last}"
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
        return text if s.periodic else f"{text}, {b - a + 1} states"
    if c == "frequency":
        return text if s.limited(c) else "every period of the window" + " and its mean" * (s.signal and s.has_mean)
    if not s.limited(c):
        return dict(vertical="whole column", latitude="pole to pole", longitude="whole circle")[c]
    k, n = s.range_count(c)
    what = dict(vertical="layers" if s.op[c] == "mean" else "levels", latitude="nodes", longitude="nodes")[c]
    return f"{text}, {k} of {n} {what}"


def op_text(s, c) -> str:
    """mean, min or max; over degree, order or frequency a mean is a sum."""
    return "sum" if s.op[c] == "mean" and (s.coord(c) != c or c == "frequency") else s.op[c]


def reduction_note(s, c) -> str:
    """How a range is reduced and, of a limited one, how many native samples are in it: what range_text does not say."""
    more = reduction_text(s, c).removeprefix(range_text(s, c)).removeprefix(", ") if s.coord(c) == c and s.limited(c) else ""
    return ", ".join(filter(None, (op_text(s, c), more)))


def windows_text(s) -> str:
    """How many windows a range of time is seen through, and their length."""
    w = periods.windows(s.info.times, s.selection())
    k, length = w.starts.size, s.clock.length(w.length)
    return f"{k} windows of {length}" if k > 1 else f"one window of {length}"


def left_out_text(s) -> str:
    """Which saved states of the run are in no frequency; empty where all are."""
    times = s.info.times
    out = periods.left_out(times)
    if not out.size:
        return ""
    when = f", at {s.clock.text(times[out[0]])}" if out.size == 1 else ""
    return (f"Uses {times.size - out.size} of {times.size} saved states, {s.clock.length(s.dt)} apart. Left out, being off that interval or past a gap: "
            f"state{'s' * (out.size > 1)} {periods.states_text(out, 6)}{when}.")


def point_text(s) -> str:
    """The point coherence is with."""
    at = s.reference
    text = f"{latitude_text(at['latitude'])} {longitude_text(at['longitude'])}"
    if s.role["vertical"] == "none" or at["vertical"] is None:
        return text
    kind, v = s.info.vertical, at["vertical"]
    return text + ", " + (surface_text(kind, v, s.info.full_levels[-1]) if kind in SURFACES else
                          f"{v:.3g} m" if kind == "depth" else f"σ = {small(v)}")


# -- the plot ------------------------------------------------------------------------
def title(s) -> tuple:
    """(name, symbol) of what the plot shows."""
    of, ke = SPECTRA[s.quantity] if s.spectral else s.q, s.quantity == "kinetic_energy"
    name, symbol = of.name, SYMBOLS.get(of.id, of.symbol)
    what = " of its temporal mean" if s.role["frequency"] == "slice" and s.frequency() == 0 else " of its oscillations"
    if s.directed:
        name += ": energy spectrum" if ke else ": power" if s.spec_value == "power" else ": coefficients"
        name += what * s.periodic
        return name, symbol
    if s.departs:
        name, symbol = f"{name}, zonal anomaly", f"({symbol})′" if " " in symbol else f"{symbol}′"
    if s.signal:
        name += f", {range_text(s, 'frequency') if s.limited('frequency') else 'every period'}"
    elif s.periodic:
        name += {"power": f": power{what}", "amplitude": f": {'magnitude' if 'mean' in what else 'amplitude'}{what}",
                 "coherence": f": coherence with {point_text(s).partition(', ')[0]}"}[s.spec_value]
    return name, symbol


ITSELF = "The field itself"


def shown_text(s, phase=False) -> str:
    """Whether the values are the field, a field rebuilt from a part of it, power, or complex numbers."""
    text = _shown(s, phase)
    if text == ITSELF and (note := compact_note(s)):
        return f"Reads low: {note}" if _energy(s.q) else f"Field rebuilt, {note}"
    return f"Field rebuilt from {many(s)}" if s.fewer and text == ITSELF else text


def many(s) -> str:
    return f"{s.fewer} frequenc{'ies' if s.fewer > 1 else 'y'}"


def _shown(s, phase) -> str:
    k, total = s.band_count() if s.archive.fields else (0, 0)
    part = f" from {k} of {total} coefficients" if k != total and not s.info.gridded else ""
    whole = ITSELF if not (s.departs or s.q.eddy) else "Zonal anomaly" if s.departs else f"{s.q.symbol}, of zonal anomalies"
    if s.signal:
        return ("Rebuilt anomaly, " if s.departs else "Rebuilt field, ") + (range_text(s, "frequency") if s.limited("frequency") else "every period") + part.replace(" from", ",")
    if not s.waves:
        return ("Field rebuilt" if whole[:3] == "The" else whole) + part if part else whole
    of = "" if not s.periodic else " · temporal mean" if s.role["frequency"] == "slice" and s.frequency() == 0 else " · oscillations"
    if s.spec_value == "coherence":
        return f"Coherence with {point_text(s).partition(', ')[0]}"
    if s.spec_value == "power":
        whose = "" if not s.directed else " of its coefficients" if s.spectral else " of waves" + " round parallels" * (not s.periodic)
        return ("Energy" if s.quantity == "kinetic_energy" and whose else "Power") + whose + of
    return ("Temporal mean" if "mean" in of else "Complex coefficients" if s.spectral else "Waves round parallels" if s.directed else "Complex amplitude") + (": magnitude, phase" if phase else ": magnitude")


def units(s) -> str:
    """Units of the values drawn."""
    if not s.waves:
        return s.q.units
    if not s.spectral:
        return "1" if s.spec_value == "coherence" else s.q.units if s.spec_value == "amplitude" or s.q.units == "1" \
            or s.directed and s.quantity == "kinetic_energy" \
            else f"({s.q.units})²"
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
        return f"Release to play {after.name(after.track)} with the space bar"
    slices = [after.name(c) for c in COORDS if role[c] == "slice"]
    parts = [f"Release for {plot_text(after)}"]
    if slices:
        parts.append("sliced in " + " and ".join([", ".join(slices[:-1])] * (len(slices) > 1) + slices[-1:]))
    return ", ".join(parts + [f"{after.name(c)} {op_text(after, c)}" for c in COORDS if role[c] == "reduce"])


def description(s, plan, head=True) -> str:
    """The plot's axes and what the other coordinates are held or reduced to."""
    role, axes = s.role, plot_text(s)
    parts = [axes[0].upper() + axes[1:] if axes[0].isascii() else axes]
    for c in COORDS:
        if role[c] == "slice":
            text, note = value_text(s, c)
            parts.append(text if c == "time" else "temporal mean" if text == "Mean" else f"period {text.replace(s.clock.unit.name, s.clock.unit.short)}" + ", " * s.directed + note.partition(",")[0] * s.directed
                         if c == "frequency" else text)
            if c == "time" and s.periodic:
                parts[-1] += f" ({note})"
            elif c == "time" and "between" in note:
                parts[-1] += " (blend)" if s.archive.basis is None else " (between states)"
            elif note == "geopotential height":
                parts[-1] += " geopotential height"
            elif c not in ("time", "frequency") and "native" in note:
                parts[-1] += f" ({note})"
        elif c == "time" and s.periodic:       # an axis, or the range
            text = windows_text(s)
            if role[c] == "reduce":
                text = f"{range_text(s, c)}" + ("" if text.startswith("one") else f", {text}")
            parts.append(text)
        elif c == "frequency" and s.signal:
            parts.append(f"only {reduction_text(s, c)}" if s.limited(c) else reduction_text(s, c))
        elif role[c] == "reduce":
            weights = "pₛ-weighted " if plan is not None and plan.mass_plan is not None \
                and c in ("latitude", "longitude") else ""
            where = f" over {range_text(s, c)}" if c in ("time", "frequency") or s.coord(c) != c or s.limited(c) else ""
            parts.append(f"{weights}{s.name(c)} {op_text(s, c)}{where}")
    if s.info.vertical in SURFACES and role["vertical"] != "none" and "reduce" in role.values():
        then = "/".join(sorted({"averaged" if s.op[c] == "mean" else "reduced" for c in COORDS if role[c] == "reduce"}))
        parts.append("interpolated first" + f", then {then}" * (not s.periodic))
    parts += [f"only {range_text(s, c)}" for c in ("latitude", "longitude", "vertical") if s.cut(c)]
    if plan is not None and s.q.formed:        # what the sums were made of
        parts += [n for n in plan.notes if n.startswith(("without ∂z", "∂z")) or s.q.plane]
    if s.quantity == "mass_streamfunction" and s.info.vertical in SURFACES:
        parts.append(f"of the flow above each σ surface, drawn at its mean {s.info.vertical}")
    if s.fewer and _shown(s, False) != ITSELF:         # else the title says it
        parts.insert(1, f"rebuilt from {many(s)}")
    if s.fewer and (n := continued(s)):
        parts.append("series continued past its states" if role["time"] == "slice" and not s.periodic else f"series continued for {n} state{'s' * (n > 1)}")
    if s.periodic:
        parts += wave_notes(s)
    return " · ".join(parts if head else parts[1:])


def continued(s) -> int:
    """How many of the states shown lie outside those that the kept frequencies were found from: there the series goes on by itself."""
    if s.role["time"] == "slice" and not s.periodic:
        shown = {math.floor(s.value["time"]), math.ceil(s.value["time"])}
    else:
        shown = range(s.trange[0], s.trange[1] + 1)
    return int((~np.isin(list(shown), s.ranking.window.states)).sum())


def wave_notes(s) -> list:
    """What the values of an oscillation are, where the plot alone does not say it."""
    w, off = periods.windows(s.info.times, s.selection()), periods.left_out(s.info.times).size
    out = [f"{off} of {s.info.times.size} states left out"] * (off > 0)
    if s.signal:
        return out + ["less mean and trend"] * s.detrend
    if any(s.role[c] == "reduce" and s.op[c] == "mean" and s.coord(c) == c for c in ("vertical", "latitude", "longitude")):
        out.append("mean of the spectra" if s.spec_value == "power" else "spectrum of the mean")
    if s.spec_value == "coherence":
        point = point_text(s).partition(", ")[2]
        if point and not (s.role["vertical"] == "slice" and s.value["vertical"] == s.reference["vertical"]):
            out.append(f"point at {point}")
        level, slow = f"{periods.chance(w.starts.size, w.overlap):.2f}", np.abs(w.f) * w.length < 2 - 1e-9
        out.append("no chance level" if slow.all() else      # its count of windows is not that of slower oscillations
                   f"chance {level} to {s.clock.length(w.length / 2)}" if slow.any() else f"chance level {level}")
    elif w.f.size == 1 and w.f[0] == 0:
        out += ["phase 0° where positive, 180° where negative"] * (s.spec_value == "amplitude" and not s.directed)
    elif s.spec_value == "amplitude":
        out.append(f"phase at {s.clock.text(w.middle)}")
    if s.detrend:
        out.append("less mean and trend")
    elif s.role["frequency"] == "slice" and 0 < abs(w.f[0]) * w.length < 1 - 1e-9:
        out.append(f"fitted: {abs(w.f[0]) * w.length:.2g} cycle seen")
    return out


def axis_note(spec, clock=Clock()) -> str:
    """What stands beside the name of an axis; the ticks of latitude and longitude carry °N and °E."""
    c = spec["coordinate"]
    if c in ("latitude", "longitude"):
        return ""
    if c == "frequency":
        unit = clock.unit.name
        if spec.get("even") and spec["signed"]:
            return unit_text(f"cycles per {clock.unit.short}", cycle_power(spec, clock)) + ", eastward (E) or westward (W)"
        return (f"← westward (−) · period, {clock.unit.short} · eastward (+) →" if spec["signed"] else
                f"as period, {unit}, logarithmic")
    if c == "time":
        return unit_text(clock.unit.name, time_power(spec, clock))
    if c in ("degree", "order"):
        return ("total" if c == "degree" else "zonal") + " wavenumber" + ", logarithmic" * (not spec.get("even"))
    return spec["label"].partition("(")[2].rstrip(")")


def wave_text(s, lay, ix, iy) -> str:
    """The wave of a cell of the plot of order and frequency: its length, frequency, period and phase speed, which is that of its
    crests and not of its energy. Empty on another plot."""
    specs = {lay[a]["coordinate"]: float(lay[a]["positions"][i]) for a, i in (("x", ix), ("y", iy)) if lay[a] is not None and i >= 0}
    m, f, unit = specs.get("order"), specs.get("frequency"), s.clock.unit
    if m is None or f is None or not s.directed:
        return ""
    around = 2 * math.pi * s.info.radius
    out = [f"m = {m:.0f}" + (f", {tidy(f'{around / m / 1e3:.0f}')} km" if m and math.isfinite(around) else "")]
    if not math.isfinite(f):
        return " · ".join([*out, "the sum of the periods outside the range"])
    if f == 0:
        return " · ".join([*out, "the mean: it does not move"])
    way, one = " E" if f > 0 else " W", f"per {unit.short}"
    out.append(f"{tidy(f'{abs(f) * unit.seconds:.3g}')} cycles{way * (m > 0)} {one}, period {s.clock.length(1 / abs(f), bare=True)}")
    if not m:
        return " · ".join([*out, "no phase speed: no crest along the parallel"])
    turns = abs(f) / m
    speed = f", {tidy(f'{turns * around:.3g}')} m s⁻¹ on the equator" if math.isfinite(around) else ""
    return " · ".join([*out, f"crests: {tidy(f'{turns * unit.seconds:.3g}')} turns or {tidy(f'{360 * turns * unit.seconds:.3g}')}°{way} {one}{speed}"])


def samples(lay, sel=None) -> str:
    """How the plot of ``sel`` was sampled along its axes."""
    specs = [lay[a] for a in ("x", "y") if lay[a] is not None]
    if not specs:
        return "One value"
    waves = sel is not None and "frequency" in sel
    kinds = dict(time="windows" if waves else "saved states", frequency="periods", vertical="native levels", degree="degrees", order="orders")
    of = [sp["along"] + "s" if sp.get("along") else "native interfaces" if sp.get("staggered") else kinds.get(sp["coordinate"], "native nodes" if sp.get("native") else "")
          for sp in specs]
    n = [str(sp["positions"].size if sp["coordinate"] != "frequency" else int((np.abs(sp["positions"]) > 0).sum())) for sp in specs]
    coarse = " · coarser than the run: a mean of many states" if lay.get("coarse") else ""
    if sel is not None and surface(sel):
        return f"{' × '.join(n)} samples, linear in ln σ" + coarse + (
            " · grey: outside the levels · brown: underground" if len(specs) == 2 else "")
    if not any(of) and waves:
        return f"Transformed at {' × '.join(n)}"
    if not any(of):
        return f"Exact synthesis at {' × '.join(n)}" + coarse
    return " × ".join(f"{k} {what or 'samples'}" for k, what in zip(n, of)) + coarse


# -- the panel -----------------------------------------------------------------------
def run_text(info) -> str:
    if info.solver == "external":
        return " · ".join((EXTERNAL.format(info.manifest["external"]), f"{info.nlat} × {info.nlon} × {info.nlev}",
                           f"{info.times.size} states"))
    out = [MODELS.get(info.solver, info.solver.upper()), f"L = {info.l_max}"]
    return " · ".join(out + ([f"{info.nlev} levels"] if info.nlev else []) + [f"{info.times.size} states" + ("" if info.basis is None else f" as {info.basis.count} functions of time")])


def quantity_text(qid) -> tuple:
    """(symbol, name) of a quantity in the panel."""
    q = QUANTITIES[qid]
    return SYMBOLS.get(qid, q.symbol), SHORT.get(qid, q.name)


def speed_text(s, c, speed) -> str:
    """How fast the track moves (state.State.advance's rules)."""
    if c is None:
        return ""
    if c == "time":
        return f"{speed:.3g} states/s"
    if s.coord(c) != c:
        return f"{speed / 4:.3g} {s.coord(c)}s/s"
    if c in ("vertical", "frequency"):         # a share of the track, whatever its scale
        return f"{speed / 2:.3g} %/s"
    return f"{speed / 200 * (180 if c == 'latitude' else 360):.3g}°/s"


__all__ = ["rest_note", "found", "part_text", "shown_text", "axis_note", "wave_text", "plot_text", "outcome", "value_text", "status_text", "unseen_text", "range_text", "reduction_text", "op_text", "point_text", "title", "units",
           "description", "kept_text", "samples", "run_text", "quantity_text", "speed_text", "left_out_text", "wave_notes", "windows_text"]
