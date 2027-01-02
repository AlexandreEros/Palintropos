"""What the window's menus hold, without a window or a GPU.

A menu opens from a button and holds the choices that need no place of their own beside the plot. :func:`sheet` gives the open
one as a :class:`Sheet`: the boxes of its buttons and sliders, which layout.Layout.at reads, and the words and states with
which pieces.Menu draws them, so that the two cannot differ. Names are those of controls.Controls.click.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass

from . import dimensions as dim
from . import fewer
from .catalog import QUANTITIES
from .controls import LIMIT_MODES
from .figures import limit_text, unit_text
from .layout import Box, middle
from .overlays import CHOICES, CLOSED, SIDES, SPACE
from .state import DERIVED, EDDIES, FLUXES, MOTION, STORED, SURFACE, here
from .surfaces import SURFACES
from .theme import COORDINATE, DIM, SOFT, TEXT
from .wording import found, left_out_text, op_text, quantity_text, range_text, run_text, units

PAD, LINE = 14, 28
LIMITS = dict(sweep="Whole run", frame="This frame", manual="Manual")
#: the vertical coordinates a plot can have
VERTICALS = {"σ": "σ", "level": "Level", "pressure": "Pressure", "height": "Height", "depth": "Depth"}


@dataclass(frozen=True)
class Button:
    text: str
    on: bool = False
    enabled: bool = True
    lit: str | None = None             # its colour when on, where it is not the accent
    plain: bool = False                # part of a group
    left: tuple | None = None          # (symbol, unit) of an entry of a list


class Sheet:
    """A menu under construction: each call puts one line below the last."""

    def __init__(self, name, x, y, w):
        self.name, self.x, self.y, self.w = name, x, y, w
        self.at = y + PAD
        self.buttons, self.looks, self.sliders, self.knobs = {}, {}, {}, {}
        self.words, self.groups, self.fields = [], [], {}

    @property
    def box(self):
        return Box(self.x, self.y, self.w, self.at - self.y + PAD - 6)

    def moved(self, dx, dy):
        """The sheet at another place."""
        def shift(b):
            return Box(b.x + dx, b.y + dy, b.w, b.h)

        self.x, self.y, self.at = self.x + dx, self.y + dy, self.at + dy
        for boxes in (self.buttons, self.sliders):
            boxes.update({k: shift(b) for k, b in boxes.items()})
        self.words = [(x + dx, y + dy, *rest) for x, y, *rest in self.words]
        self.groups = [shift(b) for b in self.groups]
        return self

    def head(self, text):
        self.words.append((self.x + PAD, self.at + 6, text, SOFT, True, self.w - 2 * PAD))
        self.at += 22

    def text(self, text, colour=SOFT):
        for line in textwrap.wrap(text, int((self.w - 2 * PAD) / 6.1)):
            self.words.append((self.x + PAD, self.at + 6, line, colour, False, self.w - 2 * PAD))
            self.at += 16
        self.at += 4

    def row(self, *buttons, joined=False):
        """[(name, width, Button)] on one line; ``joined`` ones exclude each other."""
        x = self.x + PAD
        for name, w, look in buttons:
            self.buttons[name] = Box(x, self.at, w, 24)
            self.looks[name] = look
            x += w + (0 if joined else 8)
        if joined:
            self.groups.append(Box(self.x + PAD, self.at, x - self.x - PAD, 24))
        self.at += LINE + 4

    def slider(self, name, label, text, spans, knobs, colour=None):
        self.words.append((self.x + PAD, self.at + 8, label, TEXT, False, 70))
        self.sliders[name] = middle(self.x + PAD + 78, self.at + 8, 150, 4)
        self.knobs[name] = (spans, knobs, colour)
        self.words.append((self.x + PAD + 242, self.at + 8, text, SOFT, False, self.w - 2 * PAD - 242))
        self.at += LINE - 2

    def field(self, name, label, text, w=66, after=""):
        """A number that can be typed."""
        x = self.x + PAD
        if label:
            self.words.append((x, self.at + 12, label, TEXT, False, 7 * len(label) + 10))
            x += 7 * len(label) + 12
        self.buttons["field:" + name], self.looks["field:" + name] = Box(x, self.at, w, 24), None
        self.fields[name] = text
        if after:
            self.words.append((x + w + 8, self.at + 12, after, TEXT, False, self.x + self.w - PAD - x - w - 8))
        self.at += LINE + 4


def sheet(at, controls):
    """The open menu, or None."""
    name = controls.st["menu"]
    if not name:
        return None
    s, kind, what = controls.s, *name.partition(":")[::2]
    boxes = at.controls(s)
    if kind != "at" and "menu:" + kind not in boxes or kind == "at" and dim.part(s, what) == dim.NONE:
        return None                            # its button is not there any more
    if kind == "at":
        below = at.cells[what] if at.open else at.chips(s).get(dim.slot(s, what)) or at.header(s)["panel"]
        out = _coordinate(Sheet(name, 0, 0, 412), controls, what, boxes, at.sliders(s))
    else:
        below = boxes["menu:" + kind]
        width = dict(quantity=880, limits=300, lines=430, shows=392, earlier=392, clock=260, run=420)[kind]
        out = dict(quantity=_quantity, limits=_limits, lines=_lines, shows=_shows, earlier=_earlier, clock=_clock, run=_run)[kind](
            Sheet(name, 0, 0, width), controls)
    # below its button or, where there is no room, above it; inside the window
    y = below.bottom + 6 if below.bottom + 6 + out.box.h < at.h - 8 else below.y - 6 - out.box.h
    if kind == "at" and at.open:               # beside the panel, which stays in sight
        return out.moved(at.px - out.w - 8, min(max(below.cy - out.box.h / 2, 72), at.h - out.box.h - 8))
    return out.moved(min(max(below.x, 8), at.w - out.w - 8), max(y, 8))


# -- one of the eight coordinates ------------------------------------------------------
ROLES = (("x", "x axis"), ("y", "y axis"), ("slice", "Slice"), ("mean", "Mean"), ("min", "Min"), ("max", "Max"))
SAYS = dict(
    order="Waves round a parallel, m of them.", degree="The total wavenumber n of a spherical harmonic: the larger, the finer.",
    mode="Shapes along the vertical.", frequency="Oscillations in time, written as their period: a slow one has a long period and a "
    "low frequency.")


def _coordinate(out, controls, c, boxes, rows):
    s, st = controls.s, controls.st
    now, spectral, at = dim.part(s, c), c in dim.SPECTRAL, dim.slot(s, c)
    out.head(dim.capital(dim.name(s, c)))
    if c == "mode":
        out.text(SAYS[c])
        out.text("Not computed yet. All of them enter.")
        return out
    buttons = []
    for role, text in ROLES:
        role = "sum" if spectral and role == "mean" else role
        on = now == role or role == "mean" and now == dim.WINDOW
        buttons.append((f"e:{c}:{role}", 60, Button("Sum" if role == "sum" else text, on, on or dim.allowed(s, c, role)[0], COORDINATE[c], True)))
    out.row(*buttons, joined=True)
    if spectral:
        more = [(f"e:{c}:rest", 150, Button("All, not a coordinate", now == dim.REST, True, COORDINATE[c]))]
        if c == "frequency":
            more.append((f"e:{c}:filter", 190, Button("Filter: rebuild the field", now == dim.FILTER, dim.allowed(s, c, dim.FILTER)[0], COORDINATE[c])))
        out.row(*more)
        out.text(SAYS[c])
    if c in ("degree", "order"):
        a, b = s.band[c]
        L = max(s.info.l_max, 1)
        if "band:" + c not in rows:
            out.slider("band:" + c, "Use only", f"{a} to {b}", [(a / L, b / L)], [a / L, b / L], COORDINATE[c])
        k, total = s.band_count()
        out.row(("whole_band", 130, Button("Use all", k == total)))
        out.text(f"{k} of {total} coefficients of the triangle m ≤ n are used, for fields and spectra alike.")
    elif at is not None and s.role[at] in ("x", "y") and s.ranged(at):
        a, b = s.range_fracs(c)
        out.slider("slider:" + c, "Range", range_text(s, c).removesuffix(" " + s.clock.unit.short),
                   [(a, b)] if a <= b else [(a, 1.0), (0.0, b)], [a, b], COORDINATE[c])
        out.row(("whole:" + c, 130, Button("Whole range", s.trange == [0, s.info.times.size - 1] if c == "time" else not s.limited(c))))
        if c in SPACE and (s.q.plane or st["lines"] and st["line_of"] in ("mass", "wind")):
            _sides(out, s, c)
    if c == "longitude":
        _anomaly(out, s)
    if c == "vertical":
        choices, level = s.vertical_choices(), s.info.vertical not in SURFACES
        out.head("Vertical coordinate")
        out.row(*(("vertical:" + v, 70, Button(text, s.info.vertical == v, v in choices, plain=True)) for v, text in VERTICALS.items()
                  if v != ("σ" if s.archive.vertical == "level" else "level")), joined=True)
        axis = level and s.role["vertical"] in ("x", "y")
        weights = s.info.solver == "pe" and "ln_ps" in s.info.fields and level
        out.row(("sigma", 110, Button("Log axis", s.sigma_scale == "log" and s.info.vertical != "height", s.info.vertical != "height")),
                ("smooth", 90, Button("Smooth", st["smooth"] and level, axis)),
                ("mass", 130, Button("pₛ-weighted means", s.mass, weights)))
    if c in ("order", "frequency") and s.dispersion:
        out.row(("speeds", 250, Button("Linear axes and lines of one speed", s.wave_scale == "linear", True, COORDINATE[c])))
    if c == "vertical" and "snap" not in boxes:
        out.row(("snap", 130, Button("Snap to levels", s.snap and level and not s.info.gridded, level and not s.info.gridded)))
    if c == "frequency" and s.periodic:
        if s.role[c] == "slice" and s.frequency():
            f = s.frequency()
            out.text(f"Period {s.clock.length(1 / abs(f))}: frequency {'−' if f < 0 else '+' if s.directed else ''}"
                     f"{abs(f) * s.clock.unit.seconds:.3g} per {s.clock.length(s.clock.unit.seconds)[2:]}" + (", westward" if f < 0 else ", eastward") * s.directed + ".", TEXT)
        f = s.window_frac()
        out.slider("window", "Window", s.clock.length(s.states * s.dt), [(0.0, f)], [f], COORDINATE[c])
        if left_out_text(s):
            out.text(left_out_text(s))
        out.row(("whole:window", 110, Button("Automatic", s.window is None)), ("detrend", 170, Button("Remove mean and trend", s.detrend)))
        if s.directed:
            out.text("Positive frequency: the wave travels eastward (E). Negative: westward (W). Order m is never negative here.")
        else:
            out.text("At one place an oscillation has no direction of travel, so its frequency has no sign. Coefficients have one.")
    if c in ("time", "frequency"):
        why = fewer.refusal(s.archive)
        out.row(("fewer", 250, Button("Keep only the strongest frequencies", s.kept is not None, not why, COORDINATE["frequency"])))
        if why:
            out.text(f"Fewer frequencies: {why}.", DIM)
    if c == "time":
        out.head("Written in")
        _units(out, s)
        if s.clock.why_seconds:
            out.text(s.clock.why_seconds)
    why = next((w for ok, w in (dim.allowed(s, c, "sum" if r == "mean" and spectral else r) for r, _ in ROLES) if not ok), "")
    if why:
        out.text(why[0].upper() + why[1:] + ".", DIM)
    return out


def _units(out, s):
    units_ = s.clock.units()
    out.row(*(("clock:" + u.id, 338 // len(units_) if out.w > 300 else 110, Button(u.short, u.id == s.clock.unit.id, plain=True)) for u in units_), joined=True)


def _clock(out, controls):
    s = controls.s
    out.head("Times are written in")
    for u in s.clock.units():
        out.row(("clock:" + u.id, out.w - 2 * PAD, Button(u.name, u.id == s.clock.unit.id)))
    out.text(s.clock.why_seconds or "Typed as " + ", ".join(f"2{u.typed}" for u in s.clock.units()) + ".")
    return out


# -- what is shown ---------------------------------------------------------------------
def groups():
    """[(column, heading, quantities)] of the selector."""
    return [(0, "Stored in the run", STORED), (0, "Surface", SURFACE), (0, "Vertical motion and streamfunctions", MOTION), (1, "Derived", DERIVED), (2, "Eddies: products of zonal anomalies", EDDIES), (2, "Radiative fluxes", tuple(q for q, _ in FLUXES))]


def _quantity(out, controls):
    s, st = controls.s, controls.st
    out.fields["find"] = st["find"]
    out.buttons["field:find"], out.looks["field:find"] = Box(PAD, PAD, out.w - 2 * PAD, 28), None
    there, top = {q.id for q in s.quantities()}, PAD + 50
    heights, w = [top] * 3, (out.w - 2 * PAD - 24) / 3
    any_ = False
    for col, head, ids in groups():
        x, y = PAD + col * (w + 12), heights[col]
        shown = [(qid, here(s.archive, qid)) for qid in ids]
        shown = [(qid, q) for qid, q in shown if found(q, st["find"]) or found(qid, st["find"])]
        if not shown:
            continue
        any_ = True
        out.words.append((x + 8, y, head, SOFT, True, w - 10))
        y += 24
        for qid, q in shown:
            symbol, name = quantity_text(q)
            out.buttons["q:" + qid] = middle(x, y, w, 26)
            out.looks["q:" + qid] = Button(name, q == s.quantity, q in there, plain=True, left=(symbol, unit_text(QUANTITIES[q].units, 0)))
            y += 27
        heights[col] = y + 10
    if not any_:
        out.words.append((PAD + 8, top, f"Nothing here is called “{st['find']}”", TEXT, False, 400))
        heights[0] += 20
    out.at = max(heights) - 14
    _anomaly(out, s)
    out.text("Dimmed: this run does not have it, or it has no coefficients of its own." if s.directed else "Dimmed: this run does not have it.", DIM)
    return out


def _anomaly(out, s):
    why = s.no_anomaly()
    out.row(("anomaly", 230, Button("Zonal anomaly, X′ = X − [X]", s.departs, not why)))
    out.text(f"{s.q.name}: {why}." if why else "[X] is the mean round the parallel, at the same time and level.", DIM if why else SOFT)


def _sides(out, s, c):
    """The two sides of an axis of the plane a streamfunction is of."""
    if c == "longitude" and not s.limited(c):
        out.text("Sides: none, the circle of longitude is whole.")
        return
    pole = [c == "latitude" and abs(v) == 90 for v in s.rng[c]]
    out.row(*((f"side:{c}:{k}", 150, Button(f"{dim.capital(SIDES[c][k])}: " + ("a pole" if pole[k] else s.side(c, k)), s.side(c, k) == CLOSED, not pole[k]))
              for k in (0, 1)))


def _lines(out, controls):
    s, st = controls.s, controls.st
    out.head("Lines over the plot")
    names = dict(own="Of the quantity itself", flow="Streamlines of the wind in the plane", mass="ψ of the mass flux in the plane", wind="ψ of the wind in the plane",
                 overturning="Ψ, meridional overturning")
    for which in ("own", *CHOICES):
        out.row(("which:" + which, 290, Button(names[which], st["lines"] and st["line_of"] == which, not controls.no_lines(which))))
    out.row(("lines", 130, Button("Show lines", st["lines"])))
    why = controls.no_lines()
    if why:
        out.text(why[0].upper() + why[1:] + ".", DIM)
    if st["line_of"] in ("mass", "wind") or s.q.plane:
        out.text("ψ is of the solenoidal part of the flow. At a closed side none of it crosses; an open one it is free to cross. Click to change.")
        for c in SPACE:
            if s.role[c] in ("x", "y") and s.coord(c) == c:
                _sides(out, s, c)
    return out


def _limits(out, controls):
    s, d = controls.s, controls.disp()
    out.head("The colours, or a value axis, span")
    out.row(*(("limits:" + m, 90, Button(LIMITS[m], d["mode"] == m, plain=True)) for m in LIMIT_MODES), joined=True)
    out.text("The two ends can be typed beside the colours.")
    e = d["exponent"] or 0
    out.field("step", "Contours every", "auto" if d["step"] is None else limit_text(d["step"], e), 60, unit_text(units(s), e))
    return out


def _shows(out, controls):
    s = controls.s
    now = s.spec_value
    if s.directed:
        out.head("Of each complex coefficient" if s.spectral else "Of each wave round a parallel")
        ke = s.quantity == "kinetic_energy"
        out.row(("value:power", 110, Button("Power", now == "power", plain=True)),
                ("value:amplitude", 170, Button("Magnitude and phase", now == "amplitude", not ke, plain=True)), joined=True)
        out.text("Power is the share of the variance, a real number that can be summed. Magnitude and phase are the coefficient "
                 "itself, which cannot: of it only means are taken." if now == "power" else
                 "The coefficient itself: a complex number. Sums, minima and maxima are of power.")
        out.text("A field rebuilt from some coefficients is a map with fewer of them: set their range in the menus of n and m, on a map.")
    else:
        out.head("Of the oscillations")
        out.row(*(("value:" + v, 88, Button(text, now == v, plain=True)) for v, text in
                  (("power", "Power"), ("amplitude", "Magnitude"), ("coherence", "Coherence"), ("signal", "Field"))), joined=True)
        out.text({"power": "The variance each period explains, a real number that can be summed.",
                  "amplitude": "The Fourier coefficient of a period, a complex number: its magnitude, and its phase where the plot has colours for it.",
                  "coherence": "How steadily each place keeps its phase to a point, from 0 to 1. Click the plot to choose the point.",
                  "signal": "The quantity itself at each time, rebuilt from the periods of a range and with nothing else in it."}[now])
    if s.directed and s.periodic:
        out.text(f"In time, over windows: {op_text(s, 'frequency') if s.role['frequency'] == 'reduce' else 'each period on its own'}.")
    out.row(("log", 130, Button("Logarithmic", s.spec_log, now not in ("coherence", "signal"))))
    return out


def _earlier(out, controls):
    s, spec = controls.s, controls.st["earlier"]
    out.head("Earlier lines behind this one")
    out.row(("earlier:on", 110, Button("Show them", spec.on)))
    out.field("count", "How many", str(spec.count), 50)
    unit = s.clock.using(spec.unit)
    every = spec.spacing(s.clock, s.dt) / unit.unit.seconds
    out.field("every", "One every", f"{every:.4g}", 66, unit.unit.name)
    out.row(*(("every:" + u.id, 338 // len(s.clock.units()), Button(u.short, u.id == unit.unit.id, plain=True)) for u in s.clock.units()), joined=True)
    out.row(("earlier:state", 160, Button("Nearest saved state", not spec.mean, plain=True)),
            ("earlier:mean", 160, Button("Mean of the interval", spec.mean, plain=True)), joined=True)
    t = s.selection()["time"]
    n = len(spec.groups(s.info.times, int(round(t["index"])), spec.spacing(s.clock, s.dt))) if t["role"] == "fixed" else 0
    if spec.on:
        out.text(spec.text(s.clock, s.dt, n) + ".")
    return out


def _run(out, controls):
    s = controls.s
    out.head(s.archive.root.stem)
    out.text(run_text(s.archive), TEXT)
    out.text(str(s.archive.run_id))
    if s.archive.sky.note:
        note = s.archive.sky.note
        out.text(note[0].upper() + note[1:] + ".")
    return out


__all__ = ["Button", "LIMITS", "Sheet", "groups", "sheet"]
