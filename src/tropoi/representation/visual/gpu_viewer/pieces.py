"""The pieces of the window: header, plot, colours, slices and timeline, planet, coordinates, menus, last line and shortcuts.

Each draws one part of the canvas from the session ``st`` and the state in it, in the boxes of
``layout``, and changes nothing but the canvas. Clicks reach ``controls`` through the same boxes.
"""
from __future__ import annotations

import re
import textwrap

import numpy as np

from . import cascade, contours, display, fewer, globe, icons, menus, overlays, periods
from . import dimensions as dim
from .figures import WIDE, exponent, latitude_text, limit_text, longitude_text, surface_unit, tidy, unit_text, with_unit
from .layout import ROW, Box, chip_width
from .surfaces import SURFACES
from .theme import (ACCENT, BACKGROUND, BORDER, COORDINATE, DIM, DIVERGENT, DOWNSCALE, ON_ACCENT, PANEL, PLOT, RAISED, RIM, SIZE, SOFT, TEXT, UPSCALE,
                    VOID, WELL, colour_map)
from .wording import (BRIEF, axis_note, description, kept_text, part_text, plot_text, quantity_text, range_text, reduction_note, reduction_text, run_text, shown_text,
                      speed_text, title, units, unseen_text, value_text)

PLAY = {False: "▶", True: "❚❚"}     # the button that plays a slice, by whether it is playing
DIAL = 15                           # height of the spectrum above the track of frequency


class Piece:
    name = ""

    def __init__(self, canvas, layout, controls, paper=False):
        self.canvas, self.at, self.controls, self.st = canvas, layout, controls, controls.st
        self.paper = paper                 # for a saved image: words and colours, nothing to click
        self.seen = None

    def update(self, *what):
        """Draw the piece again when what it shows has changed."""
        sig = self.signature(*what)
        if sig != self.seen:
            self.seen = sig
            with self.canvas.part(self.name):
                self.draw(*what)

    def signature(self, *what):
        return what

    def draw(self, *what):
        raise NotImplementedError

    def button(self, name, box, text, on=False, enabled=True, size=8, plain=False, lit=ACCENT):
        """A button: raised, or part of a group (``plain``); lit when ``on``, dimmed when it cannot act."""
        c = self.canvas
        if on:
            c.rect("b:" + name, box, lit, 3, 4)
        elif not plain:
            c.frame("b:" + name, box, PANEL if self.name not in ("header", "plot") else BACKGROUND, z=1, radius=4)
        c.text("t:" + name, round(box.cx), round(box.cy), text, size,
               ON_ACCENT if on else TEXT if enabled else DIM, "center", box.w - 4)

    def group(self, name, boxes):
        """The border around buttons that exclude each other."""
        a, b = boxes[0], boxes[-1]
        self.canvas.frame("g:" + name, Box(a.x - 3, a.y - 2, b.right - a.x + 6, a.h + 4), WELL, radius=5)

    def icon(self, c, x, y, colour=None, z=4):
        """The icon of the coordinate in slot ``c``, upright, centred at (x, y)."""
        self.canvas.stencil("icon:" + c, x - icons.SIZE // 2, y - icons.SIZE // 2, icons.mask("frequency" if c == "kept" else c),
                            colour or COORDINATE[c], z)

    def chip(self, c, box, text, turned=False, held=False):
        """The label of the coordinate in slot ``c``: a grip, its icon and its name in a frame of its colour,
        filled with it while it is ``held``."""
        canvas, room, colour, z = self.canvas, max(box.w, box.h) - 38, COORDINATE[c], 9 if held else 1
        if self.paper:
            x, y = (box.cx, box.y + 5 + room / 2) if turned else (box.x + 31 + room / 2, box.cy)
            canvas.text("name:" + c, x, y, text, 8.5, TEXT, "center", room, True, turn=-90 * turned)
            return
        ink, dots = (ON_ACCENT, ON_ACCENT) if held else (TEXT, DIM)
        canvas.frame("chip:" + c, box, colour if held else WELL, TEXT if held else colour, z)
        w, h = icons.GRIP
        if turned:
            canvas.stencil("grip:" + c, box.cx - h / 2, box.bottom - 5 - w, icons.grip(True), dots, z + 3)
            self.icon(c, box.cx, box.bottom - 21)
            canvas.text("name:" + c, box.cx, box.y + 5 + room / 2, text, 8.5, ink, "center", room, True, turn=-90)
        else:
            canvas.stencil("grip:" + c, box.x + 5, box.cy - h / 2, icons.grip(), dots, z + 3)
            self.icon(c, box.x + 21, box.cy, ink if held else None, z + 3)
            canvas.text("name:" + c, box.x + 31 + room / 2, box.cy, text, 8.5, ink, "center", room, True, z=z + 3)

    def slider(self, name, box, spans, knobs, tall=12, colour=ACCENT):
        c = self.canvas
        c.rect(f"s:{name}", box, BORDER, 2)
        for k, (a, b) in enumerate(spans):
            c.rect(f"s:{name}:{k}", Box(box.x + a * box.w, box.y, max((b - a) * box.w, 0), box.h), colour, 3)
        for k, f in enumerate(knobs):
            c.rect(f"k:{name}:{k}", Box(round(box.x + f * box.w) - 3, box.cy - tall / 2, 6, tall), TEXT, 5, 3)


def brief(name):
    """A title without what the line under it also says, or the plot shows: a point is marked there."""
    return re.sub(" of its (oscillations|temporal mean)| with .*", "", name)


class Header(Piece):
    """What the plot shows: the quantity, its axes and its values; the buttons of the plot, and the run."""
    name = "header"

    def signature(self, runs, fr):
        s, st = self.controls.s, self.st
        kind = None if fr is None else (fr["lay"]["kind"], fr["lay"]["phase"])
        return (self.at.open, st["archive"], runs, s.quantity, tuple(s.role.values()), tuple(s.op.values()), s.domain, s.info.vertical, s.spec_value, s.spec_log,
                self.controls.disp()["mode"], self.controls.disp()["exponent"], st["style"], st["lines"], kind, st["menu"], st["earlier"], s.departs,
                shown_text(s), st["line_of"], self.controls.no_lines(), s.clock.unit.id, title(s))

    def draw(self, runs, fr):
        c, at, st, s = self.canvas, self.at, self.st, self.controls.s
        boxes, b = at.header(s), at.selector
        phase = fr is not None and fr["lay"]["phase"]
        if self.paper:
            info, (name, symbol) = s.archive, title(s)
            c.text("name", 18, 28, f"{symbol} · {name}", 12.5, TEXT, bold=True, room=at.px - 330, shorten=True)
            c.text("axes", 18, 52, f"{dim.capital(plot_text(s))} · {shown_text(s, phase)}", 8.5, SOFT, room=at.px - 330, shorten=True)
            c.text("run", at.px - 14, 28, info.root.stem, 9, TEXT, "right", room=290, shorten=True)
            c.text("model", at.px - 14, 52, run_text(info), 7.5, SOFT, "right", room=290, shorten=True)
            return
        # the quantity
        symbol, name = quantity_text(s.quantity)
        symbol += "′" * s.departs
        c.text("label", b.x + 2, 15, "Field or diagnostic", 8, SOFT)
        c.frame("selector", b, WELL, ACCENT if st["menu"] == "quantity" else RIM, radius=6)
        unit = unit_text(s.q.units, (self.controls.disp()["exponent"] or 0) if not s.waves else 0)
        c.text("symbol", b.x + 13, b.cy, symbol, 11 if len(symbol) < 5 else 8, TEXT, bold=True, room=47)
        c.text("name", b.x + 61, b.cy, BRIEF.get(s.quantity, name), 10, TEXT, bold=True, room=b.w - 61 - 26 - (12 + 6.2 * len(unit) if unit else 0), shorten=True)
        c.text("unit", b.right - 26, b.cy, unit, 8, SOFT, "right", 72)
        c.text("open", b.right - 14, b.cy, "▾", 9, TEXT, "center")
        # what is drawn
        room = min(v.x for v in boxes.values()) - at.heading - 14
        text = plot_text(s)
        c.text("axes", at.heading, 36, dim.capital(text), 12.5, TEXT, bold=True, room=room, brief=dim.capital(text.replace("frequency", "freq.")))
        c.text("shown", at.heading, 57, shown_text(s, phase), 8, SOFT, room=room)
        # the buttons
        if "menu:earlier" in boxes:
            spec = st["earlier"]
            every = s.clock.using(spec.unit or s.clock.chosen).length(spec.spacing(s.clock, s.dt))
            self.button("menu:earlier", boxes["menu:earlier"], f"Earlier: {spec.count} × {every}" if spec.on else "Earlier: none", st["menu"] == "earlier")
        if "menu:shows" in boxes:
            text = dict(power="energy" if s.quantity == "kinetic_energy" else "power", amplitude="complex value" if phase else "magnitude", coherence="coherence", signal="rebuilt field")[s.spec_value]
            self.button("menu:shows", boxes["menu:shows"], "Shows: " + text, st["menu"] == "shows")
        if "lines" in boxes:
            why, line = self.controls.no_lines(), overlays.of(s.quantity, st["line_of"])
            text = ("No lines of its own" if line is None else line.button if not why else "Lines: whole field" if s.departs and st["line_of"] == "own"
                    else "Lines: not on this plot")
            self.button("lines", boxes["lines"], text, st["lines"] and not why, not why)
            self.button("menu:lines", boxes["menu:lines"], "▾", st["menu"] == "lines")
        if "style:map" in boxes:
            for style, text in (("map", "Continuous"), ("contours", "Contours")):
                self.button("style:" + style, boxes["style:" + style], text, st["style"] == style and not phase, not phase)
        self.button("menu:limits", boxes["menu:limits"], "Limits: " + menus.LIMITS[self.controls.disp()["mode"]].lower(), st["menu"] == "limits")
        self.button("panel", boxes["panel"], "Planet", at.open)
        # the run
        info, b = s.archive, boxes["menu:run"]
        c.text("run", b.x, 42, info.root.stem, 10.5, TEXT, bold=True, room=b.w, shorten=True)
        c.text("model", b.x, 60, run_text(info).partition(" · ")[2].rpartition(" · ")[0], 7.5, SOFT, room=b.w, shorten=True)
        a, z = boxes["arch_prev"], boxes["arch_next"]
        self.button("arch_prev", a, "‹", size=11, enabled=runs > 1)
        self.button("arch_next", z, "›", size=11, enabled=runs > 1)
        c.text("runs", (a.right + z.x) / 2, a.cy, f"{st['archive'] + 1}/{runs}", 8, SOFT, "center", 30)


class Plot(Piece):
    """The plot's axes, and the words in it."""
    name = "plot"

    def signature(self, fr, lims, e):
        st, s = self.st, self.controls.s
        contour = fr["contour"] and lims[2]
        numbers = lims if fr["lay"]["kind"] != "field" else contour
        got = fr["flux"]
        return (id(fr["lay"]), self.at.plot, tuple(s.role.values()), numbers, e, s.clock.unit.id, title(s)[1],
                got and (got["why"], got.get("limit"), got.get("done"), got.get("now") is None),
                fr["earlier"], st["earlier"], repr(s.reference) if s.periodic else "")

    def draw(self, fr, lims, e):
        c, at, s, lay = self.canvas, self.at, self.controls.s, fr["lay"]
        p, kind, symbol = at.plot, lay["kind"], title(s)[1]
        unit = unit_text(units(s), e)
        parts = {k: Box(p.x, p.y + top, p.w, h) for k, (top, h) in lay["panels"].items()} or dict(values=p)
        for k, b in parts.items():
            c.frame("edge:" + k, Box(b.x - 1, b.y - 1, b.w + 2, b.h + 2), PLOT, BORDER, z=0, radius=0)
        v = parts["values"]
        log = lay.get("log")
        value = ("log₁₀ scale, " if log else "") + unit
        for a, n in (("x", p.w), ("y", v.h)):
            spec = lay[a]
            if spec is not None:
                ticks, label = display.ticks(spec, n, gap=38 if a == "x" else 18, clock=s.clock), axis_note(spec, s.clock)
            elif kind == "line":
                ticks = (display.log_ticks(*lims[:2], n, max(3, round(n / 55))) if log else
                         display.value_ticks(*lims[:2], n, e=e))
                label = f"{symbol}, {value}" if value else symbol
            else:
                ticks, label = [], ""
            if spec is not None and spec["coordinate"] == "order" and s.dispersion and kind == "field" and display.rays(lay, s.clock):
                label += f" · dashed: speed, turns per {s.clock.unit.short}"
            c_ = next((k for k, role in s.role.items() if role == a), None) if spec is not None else None
            self.axis(a, ticks, label, kind == "line", c_, parts)
            for i, (at_, wide) in enumerate(spec.get("cuts", ()) if spec is not None else ()):      # where cells of another kind begin
                scale = n / (spec["range"][1] - spec["range"][0])
                cut = (at_ - spec["range"][0]) * scale
                if wide * scale >= 4:          # not among cells as thin as the line
                    c.rect(f"cut:{a}{i}", (p.x + cut - 1, v.y, 3, v.h) if a == "x" else (p.x, v.bottom - cut - 1, p.w, 3), VOID, 5)
        if lay["panels"]:
            for k, (x, text) in enumerate(display.wavelength_ticks(lay["x"], p.w, s.info.radius)):
                c.rect(f"l{k}", (p.x + x, v.y - 5, 1, 4), DIM)
                c.text(f"lt{k}", min(p.x + x, p.right - 26), v.y - 13, text + (" km" if k == 0 else ""), 8, SOFT,
                       "center")
        if fr["flux"]:
            self.cascade(fr, lims, parts)
        if s.dispersion and kind == "field":
            self.rays(lay, p)
        if s.periodic and s.spec_value == "coherence":
            self.point(lay, p)
        c.text("value", p.x + p.w / 2, p.y + p.h / 2, "" if kind != "value" else
               f"10^{limit_text(lims[0])} {unit}" if log else with_unit(limit_text(lims[0], e), units(s), e),
               28, TEXT, "center")

    def point(self, lay, p):
        """A cross at the point coherence is with, on the axes the plot has of it."""
        at = {}
        for a in ("x", "y"):
            spec = lay[a]
            v = None if spec is None else self.controls.s.reference.get(spec["coordinate"])
            if v is None:
                continue
            if spec["coordinate"] == "vertical":
                v = float(np.interp(v, *(np.asarray(k)[np.argsort(spec["positions"])] for k in (spec["positions"], spec["display"]))))
            d0, d1 = spec["range"]
            at[a] = (v - d0) / (d1 - d0)
        c, x, y = self.canvas, p.x + at.get("x", 0) * p.w, p.bottom - at.get("y", 0) * p.h
        for name, size, colour in (("under", 5, BACKGROUND), ("over", 1, TEXT)):       # light on dark, on any colour
            z, half = 6 if name == "under" else 7, size / 2
            if len(at) == 2:
                c.rect("px:" + name, (x - 9, y - half, 18, size), colour, z)
                c.rect("py:" + name, (x - half, y - 9, size, 18), colour, z)
            elif "x" in at:
                c.rect("px:" + name, (x - half, p.y, size, p.h), colour, z, alpha=120)
            elif "y" in at:
                c.rect("py:" + name, (p.x, y - half, p.w, size), colour, z, alpha=120)

    def rays(self, lay, p):
        """Dashed lines of one phase speed, light on dark, each with its turns per unit of time near its end."""
        c, unit, size = self.canvas, self.controls.s.clock.unit, (int(p.h), int(p.w))
        lines = display.rays(lay, self.controls.s.clock)
        if not lines:
            return
        white = np.full((*size, 4), 255, np.uint8)
        white[..., 3] = display.ray_mask(lines, size[1], size[0])
        for name, shift, colour, z, alpha in (("under", 1, BACKGROUND, 5, 170), ("over", 0, TEXT, 6, 170)):
            c.raster("rays:" + name, Box(p.x, p.y, p.w, p.h), np.roll(white, shift, 0) if shift else white, (id(lay), unit.id, size), z, colour, alpha)
        for k, (turns, (x0, y0), (x1, y1)) in enumerate(lines):
            x, y = p.x + (x0 + 0.86 * (x1 - x0)) * p.w, p.bottom - (y0 + 0.86 * (y1 - y0)) * p.h
            c.text(f"ray{k}", x - 6, y + (-9 if turns > 0 else 10), tidy(f"{abs(turns):.3g}") + " turns" * (k < 2), 8, TEXT, "right", z=7)

    def cascade(self, fr, lims, parts):
        """The words of the energy by degree and of the two panels of its flux."""
        c, s, got = self.canvas, self.controls.s, fr["flux"]
        v, flux, run = parts["values"], parts["flux"], parts["run"]
        lines = [("Kinetic energy of each degree", ACCENT)]
        if "delta" in s.info.fields:
            lines.append(("of which divergent wind", DIVERGENT))
        if self.st["earlier"].on:
            lines.append((self.st["earlier"].text(s.clock, s.dt, fr["earlier"]), SOFT))
        if fr["lay"]["log"]:
            lines.append(("Dashed: slopes to compare with, not fits", DIM))
            for name, y in cascade.guides(fr["lay"]["x"], int(v.w), int(v.h), lims):
                there = np.flatnonzero(~np.isnan(y))
                if there.size:
                    c.text("slope:" + name, v.x + there[-1] + 5 if there[-1] < v.w - 40 else v.right - 30,
                           v.bottom - y[there[-1]] - 11, name, 8, SOFT, z=6)
        for k, (text, colour) in enumerate(lines):         # on the linear scale most degrees lie near 0
            if fr["lay"]["log"]:
                c.text(f"line{k}", v.x + 10, v.bottom - 13 - 15 * (len(lines) - 1 - k), text, 8, colour, z=6)
            else:
                c.text(f"line{k}", v.right - 10, v.y + 13 + 15 * k, text, 8, colour, "right", z=6)
        # the flux
        head = "Flux Π(n), rotational wind"
        if not got["why"]:
            e = exponent(0.0, got["limit"], most=WIDE)
            head += f": square-root scale to ±{with_unit(limit_text(got['limit'], e), 'm² s⁻³', e)}"
            head += " · without divergent wind, vertical advection, conversion"
            if s.band != s.full_band():
                head += " · whole band"
        c.text("flux", flux.x, flux.y - 12, head, 8, SOFT, room=flux.w)
        if got["why"]:
            c.text("why", flux.cx, flux.cy, got["why"], 8.5, SOFT, "center", flux.w - 20, z=6)
        else:
            c.text("down", flux.right - 10, flux.y + 11, "To smaller scales →", 8, DOWNSCALE, "right", z=6)
            c.text("up", flux.x + 10, flux.bottom - 11, "← To larger scales", 8, UPSCALE, z=6)
            for y, text in ((flux.y + 6, "+"), (flux.cy, "0"), (flux.bottom - 6, "−")):
                c.text("sign" + text, flux.x - 7, y, text, 8, SOFT, "right")
        states = s.info.times.size
        c.text("run", run.x, run.y - 12, f"The same flux through the run, {axis_note(cascade.time_axis(s.info), s.clock)}" + (
            f": {got['done']} of {states} states computed" if got.get("done", states) < states else ""), 8, SOFT,
            room=run.w)
        for k, (y, text) in enumerate(display.ticks(cascade.time_axis(s.info), run.h, 3, clock=s.clock)):
            c.rect(f"d{k}", (run.x - 5, run.bottom - y, 4, 1), DIM)
            c.text(f"dt{k}", run.x - 7, min(max(run.bottom - y, run.y + 5), run.bottom - 5), text, 8, SOFT,
                   "right", 44)

    def axis(self, a, ticks, label, grid, k, parts):
        """Ticks and label of axis ``a``: the coordinate ``k`` with a note, or the values of a line. The lines of
        the grid cross every one of the ``parts`` of the plot that x is the axis of."""
        c, at, p, v = self.canvas, self.at, self.at.plot, parts["values"]
        box = at.chips(self.controls.s).get(k)
        if box is not None:
            self.chip(k, box, self.controls.s.name(k), a == "y")
        if a == "x":
            for k, (x, text) in enumerate(ticks):
                x += p.x
                c.rect(f"x{k}", (x, p.bottom, 1, 4), DIM)
                for part, b in parts.items() if grid else ():
                    c.rect(f"xg{k}:{part}", (x, b.y, 1, b.h), SOFT, 5, alpha=40)
                c.text(f"xt{k}", x, at.ticks_y, text, 8, SOFT, "center")
            if box is None:
                c.text("xlabel", p.cx, at.xlabel_y, label, 8.5, TEXT, "center")
            else:
                c.text("xlabel", box.right + 9, at.xlabel_y, label, 8, SOFT, room=p.right - box.right)
        else:
            for k, (y, text) in enumerate(ticks):
                y = v.bottom - y
                c.rect(f"y{k}", (p.x - 5, y, 4, 1), DIM)
                if grid:
                    c.rect(f"yg{k}", (p.x, y, p.w, 1), SOFT, 5, alpha=40)
                c.text(f"yt{k}", p.x - 7, min(max(y, v.y + 5), v.bottom - 5), text, 8, SOFT, "right", 44)
            if box is None:
                c.text("ylabel", at.ylabel_x + 12, v.cy, label, 8.5, TEXT, "center", turn=-90)
            else:                              # above the name, as it reads upwards
                c.text("ylabel", box.cx, box.y - 9, label, 8, SOFT, turn=-90, room=box.y - 9 - p.y, brief=label.partition(" · dashed")[0] if " · dashed" in label else label.partition(", east")[0].replace("cycles per ", "cycles/" if label.startswith("10") else "cycles per ") if ", east" in label else "← W (−) · E (+) →" if "ward" in label else label.rpartition(", ")[2])


# what a long line leaves out
SPARE = (r" \(native [^)]*\)|(?:(?<=er period)|(?<=er periods)) to [\d.]+ (?:sidereal d|solar d|Earth d|[a-z]+)|, strength: magnitude| · interpolated first(?= · )"
         r"| geopotential(?= height)|(?:no chance level · )?fitted: (?=\S+ cycle seen)|power (?=not shown)")


class About(Piece):
    """The line under the title: what the plot shows or, while a label is dragged, what letting go gives."""
    name = "about"

    def signature(self, fr, lims, e):
        return self.at.px, self.line(fr, lims, e)

    def line(self, fr, lims, e):
        carried, s = self.controls.carried(), self.controls.s
        if carried is not None or fr is None:
            return carried["text"] if carried else ""
        about = [text] if (text := description(s, fr["plan"], head=False)) else []
        if fr["contour"] and lims[2] > 0:
            about.append(f"Filled contours every {with_unit(limit_text(lims[2], e), units(s), e)}")
        if fr["lay"]["phase"]:
            about.append("colour: lead" if s.waves and s.spec_value == "coherence" else
                         "colour: phase, strength: magnitude")
        if self.st.get("unseen") and fr["lay"]["kind"] != "value":
            about.append(unseen_text(s, self.st["unseen"]))
        if fr["legend"]:
            about.append(fr["legend"] if fr["legend"].startswith("Streamlines") else fr["legend"] if s.quantity in overlays.PLANES else "Lines: " + fr["legend"])
        return " · ".join(about)

    def draw(self, fr, lims, e):
        text = self.line(fr, lims, e)
        self.canvas.text("about", 18, self.at.about_y, text, 8, TEXT if self.controls.carried() else SOFT, room=self.at.px - 30,
                         brief=re.sub(SPARE, "", text))


class Carried(Piece):
    """A label being dragged: the places it can go to, the one under it lit if it can be dropped there."""
    name = "carried"

    def signature(self):
        carry = self.controls.carried()
        return carry and (carry["c"], carry["at"], carry["place"], carry["after"] is not None)

    def draw(self):
        c, at, s, carry = self.canvas, self.at, self.controls.s, self.controls.carried()
        if carry is None:
            return
        chips, place, can = at.chips(s), carry["place"], carry["after"] is not None
        carried, z = carry["c"], 7
        boxes = {**at.places(), **{"on:" + d: chips[d] for d in at.others(s) if d != carried}}
        for k, box in boxes.items():
            lit = k == place and can
            if k.startswith("on:"):
                if not lit:
                    continue
                box = Box(box.x - 3, box.y - 3, box.w + 6, box.h + 6)
            if lit:
                c.rect("lit:" + k, box, ACCENT, 6, alpha=50)
            c.stencil("place:" + k, box.x, box.y, icons.dashes(int(box.w), int(box.h)), ACCENT if lit else DIM, z)
        c.rect("from", at.whence(s, carried), BACKGROUND, 6, alpha=170)      # where it is now, faded
        name = self.controls.called(carried)
        w, (x, y) = chip_width(name), carry["at"]
        self.chip(carried, Box(min(max(x - w / 2, 0), at.w - w), min(max(y - 11, 0), at.h - 22), w, 22),
                  name, held=True)


class ColourBar(Piece):
    """The colours of the values beside the plot, their limits at both ends; of complex values, magnitude and argument."""
    name = "bar"

    def signature(self, fr, lims, e):
        st, d, s = self.st, self.controls.disp(), self.controls.s
        return (id(fr["lay"]), self.at.bar, fr["contour"], lims, e, d["mode"], d["step"], st["edit"], units(s), id(fr["lut"]))

    def draw(self, fr, lims, e):
        c, at, st, lay = self.canvas, self.at, self.st, fr["lay"]
        boxes, bar, kind, phase = at.controls(self.controls.s), at.bar, lay["kind"], lay["phase"]
        shown = dict(lo=limit_text(lims[0], e), hi=limit_text(lims[1], e) if kind != "value" else "")
        for f in shown:
            box, typing = boxes["field:" + f], st["edit"] is not None and st["edit"][0] == f
            if not self.paper:
                c.frame("f:" + f, box, WELL, ACCENT if typing else BORDER, radius=4)
            c.text("ft:" + f, box.x + (2 if self.paper else 7), round(box.cy), st["edit"][1] + "|" if typing else shown[f], 8.5, TEXT, room=box.w - 9, shorten=typing)
        unit = unit_text(units(self.controls.s), e)
        c.text("units", bar.x + 2, at.plot.bottom + 13, "log₁₀ " + unit if lay.get("log") else unit, 7.5, SOFT, room=at.px - bar.x - 4)
        if kind != "field":
            return
        n = int(bar.h)

        def strip(name, x, colours):
            """Colours from the bottom up, as RGBA words."""
            rows = np.ascontiguousarray(colours.astype(np.uint32)[::-1]).view(np.uint8).reshape(len(colours), -1, 4)
            c.raster(name, Box(x, bar.y, 17 if not phase else 13, n), rows, rows.tobytes())

        if phase:                              # both, since the plot has the one as strength and the other as hue
            hues = np.roll(colour_map("argument"), -SIZE // 2)             # from 0 to 2 pi
            anchors = hues[[0, SIZE // 3, 2 * SIZE // 3]]
            strip("magnitude", bar.x, display.phase_key(np.repeat(anchors, (4, 5, 4)), n))
            strip("argument", bar.x + 32, hues[np.arange(n) * SIZE // n][:, None])
            for k, (f, text) in enumerate((i / 6, t) for i, t in enumerate(("0", "π/3", "2π/3", "π", "4π/3", "5π/3", "2π"))):
                y = bar.bottom - f * (n - 1)
                c.rect(f"m{k}", (bar.x + 45, y, 3, 1), DIM)
                c.text(f"mt{k}", bar.x + 50, min(max(y, bar.y + 5), bar.bottom - 5), text, 7, SOFT, room=at.px - bar.x - 52)
            c.text("of magnitude", bar.x + 23, bar.cy, "magnitude", 7.5, SOFT, "center", turn=-90)
            return
        strip("colours", bar.x, contours.bar(fr["lut"], lims, n)[:, None])
        if fr["contour"]:
            ticks = contours.bar_ticks(lims, n, e=e)
        elif lay.get("log"):
            ticks = display.log_ticks(*lims[:2], n, 7)
        else:
            ticks = display.value_ticks(*lims[:2], n, 7, e)
        last = None
        for k, (x, text) in enumerate(ticks):
            y = bar.bottom - min(x, n - 1)
            c.rect(f"m{k}", (bar.right, y, 4, 1), DIM)
            if last is None or abs(y - last) >= 13:
                last = y
                c.text(f"mt{k}", bar.right + 7, min(max(y, bar.y + 5), bar.bottom - 5), text, 7.5, SOFT, room=at.px - bar.right - 8)


class Track(Piece):
    """A row for each slice and reduction, and below them the timeline."""
    name = "track"

    def dial(self, s, track):
        """The spectrum of the plot, above the track of frequency."""
        mask = display.dial(*self.st["dial"], int(track.w), DIAL, lambda v: s.frac("frequency", v), 1 / (s.states * s.dt))
        white = np.full((*mask.shape, 4), 255, np.uint8)
        white[..., 3] = mask
        self.canvas.raster("dial", Box(track.x, track.y - 1 - DIAL, int(track.w), DIAL), white, (self.st["dial_key"], track), 1,
                           COORDINATE["frequency"], 150)

    def signature(self, blending):
        s, st = self.controls.s, self.st
        return (id(s.info), self.at.strip, self.at.px, s.quantity, tuple(s.role.values()), tuple(s.op.values()), s.playing, blending, s.domain,
                repr(s.rng), repr(s.band), tuple(s.trange), tuple(float(f"{v:.6g}") for v in s.value.values()), s.snap,
                s.sigma_scale, s.track, s.track and st["speed"][s.track], st["interp"], s.window, s.spec_value, s.detrend, s.clock, st["menu"] == "clock", s.kept, id(s.ranking), s.kept is not None and s.ranking is None and round(st["ranker"].done, 2),
                s.role["frequency"] == "slice" and (st.get("dial_key"), st.get("dial") is None))

    def reduced(self, s, k):
        """(spans, knobs) of the range the slot ``k`` covers."""
        if s.coord(k) != k:
            a, b = (v / max(s.info.l_max, 1) for v in s.band[s.coord(k)])
        else:
            a, b = s.range_fracs(k)
        return [(a, b)] if a <= b else [(a, 1.0), (0.0, b)], [a, b]

    def draw(self, blending):
        c, at, s, st = self.canvas, self.at, self.controls.s, self.st
        boxes, chips, sliders = at.controls(s), at.chips(s), at.sliders(s)
        c.rect("ground", (0, at.strip, at.w, at.status - at.strip), PANEL, 0)
        c.rect("rule", (0, at.strip, at.w, 1), BORDER, 1)
        rows = at.slice_boxes(s)
        for k, box in rows.items():
            can, x = s.role[k] == "slice", box.x + 156
            if can:
                self.button("play:" + k, boxes["play:" + k], PLAY[s.playing == k], s.playing == k, lit=COORDINATE[k])
            self.chip(k, chips[k], s.name(k))
            text, note = value_text(s, k) if can else (range_text(s, k) if s.limited(k) or s.coord(k) != k else reduction_text(s, k), reduction_note(s, k))
            if can and k == "frequency" and text != "Mean":
                text = "Period " + text
            c.text("what:" + k, x, box.cy - 8, text, 8.5, TEXT, room=166, shorten=True)
            c.text("note:" + k, x, box.cy + 9, note, 7.5, SOFT, room=166, shorten=True)
            f = s.frac(k, s.frequency() if k == "frequency" else None) if can else None
            spans, knobs = ([(0.0, f)], [f]) if can else self.reduced(s, k)
            name = next(n for n in sliders if n in ("slider:" + k, "band:" + s.coord(k)))
            if k == "frequency" and can and st.get("dial") is not None:
                self.dial(s, sliders[name])
            self.slider("row:" + k, sliders[name], spans, knobs, 18, COORDINATE[k])
            if k == "frequency" and can:
                self.own(s, sliders[name])
                if sliders[name].w > 500:
                    self.marks(s, k, sliders[name], 5, 14)
            if "whole:" + s.coord(k) in boxes and not can:
                self.button("whole:" + k, boxes["whole:" + s.coord(k)], "All")
        if "other_side" in boxes:
            self.button("other_side", boxes["other_side"], "↔", size=9)
        if "snap" in boxes:
            self.button("snap", boxes["snap"], "Snap", s.snap, "vertical" not in rows or not s.info.gridded)
        if s.kept is not None:
            self.few(s, boxes, sliders)
        if not rows:
            c.text("others", 54, at.track_y - 48 - ROW * (s.kept is not None), "Every other coordinate is on the plot: drop one here to slice it", 8, DIM)
        self.timeline(s, boxes, chips, blending)

    def few(self, s, boxes, sliders):
        """The row for how many of its frequencies the run is rebuilt from."""
        c, box, colour = self.canvas, self.at.kept_box(), COORDINATE["frequency"]
        self.icon("kept", box.x + 14, box.cy, colour)
        c.text("kept", box.x + 30, box.cy, "Frequencies kept", 8.5, TEXT, room=120, bold=True)
        self.button("whole:kept", boxes["whole:kept"], "All")
        if s.ranking is None:
            c.text("what:kept", box.x + 156, box.cy - 8, "Ranking them by strength", 8.5, TEXT, room=300)
            c.text("note:kept", box.x + 156, box.cy + 9, f"{100 * self.st['ranker'].done:.0f}%, once for each run", 7.5, SOFT, room=300)
            return
        (many, which, holds, size), track = kept_text(s), sliders["kept"]
        c.text("what:kept", box.x + 156, box.cy - 8, many, 8.5, TEXT, room=166, shorten=True)
        c.text("note:kept", box.x + 156, box.cy + 9, which, 7.5, SOFT, room=166, shorten=True)
        c.text("holds:kept", track.right + 16, box.cy - 8, holds, 8, TEXT, room=276, shorten=True)
        c.text("size:kept", track.right + 16, box.cy + 9, size, 7.5, SOFT, room=276, shorten=True)
        f, most = s.ranking.frac(s.kept), s.ranking.most
        self.slider("kept", track, [(0.0, f)], [f], 18, colour)
        for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000):
            x = track.x + s.ranking.frac(v) * track.w
            if v == 1 or x < track.right - 30:
                c.rect(f"m:kept{v}", (x, track.bottom + 5, 1, 4), DIM)
                c.text(f"mt:kept{v}", x, track.bottom + 14, str(v), 7.5, SOFT, "center")
        c.rect("m:keptall", (track.right, track.bottom + 5, 1, 4), DIM)
        c.text("mt:keptall", track.right, track.bottom + 14, "all", 7.5, SOFT, "center")

    def own(self, s, track):
        """A gap in the track where the window's own frequencies begin."""
        if not s.directed and not s.detrend:
            self.canvas.rect("own", (track.x + s.frac("frequency", 1 / (s.states * s.dt)) * track.w - 3, track.y - 2, 4, track.h + 4), PANEL, 4)

    def marks(self, s, k, track, near, far):
        """The ticks below a track and their values."""
        for j, (g, text) in enumerate(self.ticks(s, k)):
            self.canvas.rect(f"m:{k}{j}", (track.x + g * track.w, track.bottom + near, 1, 4), DIM)
            self.canvas.text(f"mt:{k}{j}", track.x + g * track.w, track.bottom + far, text, 7.5, SOFT, "center")

    def timeline(self, s, boxes, chips, blending):
        c, at, st, k, track = self.canvas, self.at, self.st, s.base, self.at.track
        sliced = k is not None and s.role[k] == "slice"
        self.button("step_back", boxes["step_back"], "‹", enabled=sliced, size=12)
        self.button("step_on", boxes["step_on"], "›", enabled=sliced, size=12)
        c.rect("b:play", boxes["play"], ACCENT if sliced else RAISED, 2, 8)
        c.text("t:play", boxes["play"].cx, boxes["play"].cy, PLAY[s.playing is not None and s.playing == k], 14, ON_ACCENT if sliced else DIM, "center")
        y, x = at.track_y, 252
        if k is None:
            c.text("big", 136, y - 9, "No slice", 12, TEXT, bold=True)
            c.text("note", 136, y + 12, "All are on the plot or reduced: drop one here to slice it", 8, SOFT, room=370)
            c.rect("line", track, BORDER, 2)
            return
        self.chip(k, chips[k], s.name(k))
        value, note = value_text(s, k) if sliced else (range_text(s, k), "window" if s.periodic and k == "time" else reduction_note(s, k))
        if k == "time":                        # its unit is a button
            value = value.removesuffix(" " + s.clock.unit.short)
            self.button("menu:clock", boxes["menu:clock"], s.clock.unit.name + " ▾", st["menu"] == "clock")
            c.text("big", x + 4, y - 11, value, 12.5, TEXT, bold=True, room=track.x - x - 20, shorten=True)
            c.text("note", x + 112, y + 13, note, 7.5, SOFT, room=track.x - x - 140, brief=re.sub("window from |saved ", "", note), shorten=True)
        else:
            c.text("big", x + 4, y - 11, ("Period " if k == "frequency" and sliced and value != "Mean" else "") + value, 12.5, TEXT, bold=True,
                   room=track.x - x - 20, shorten=True)
            c.text("note", x + 4, y + 13, note, 8, SOFT, room=track.x - x - 20, shorten=True)
        if k == "frequency" and sliced and st.get("dial") is not None:
            self.dial(s, track)
        if sliced:
            f = s.frac(k, s.frequency() if k == "frequency" else None)
            spans, knobs = [(0.0, f)], [f]
        else:
            spans, knobs = self.reduced(s, k)
        self.slider("track", track, spans, knobs, 22, COORDINATE[k])
        if k == "frequency":
            self.own(s, track)
        self.marks(s, k, track, 5, 18)
        # the speed is that of the slice played last, wherever its row is
        self.button("slower", boxes["slower"], "−", size=10)
        self.button("faster", boxes["faster"], "+", size=10)
        a, b, runs = boxes["slower"], boxes["faster"], s.track
        if runs is not None:
            own = runs == k
            if not own:
                self.canvas.stencil("icon:speed", a.right + 4, a.cy - icons.SIZE // 2, icons.mask(s.coord(runs)), COORDINATE[runs])
            c.text("speed", (a.right + b.x) / 2 + (0 if own else 9), a.cy, speed_text(s, runs, st["speed"][runs]), 7.5, TEXT, "center",
                   b.x - a.right - (4 if own else 22), shorten=True)
        if "blend" in boxes:
            self.button("blend", boxes["blend"], "Blend states", blending, k == "time" and not s.periodic)
        else:
            self.button("whole:track", boxes["whole:" + s.coord(k)], "Whole range")

    @staticmethod
    def ticks(s, k):
        """(fraction of the track, text): round values of its coordinate."""
        info = s.info
        if k == "frequency":
            lo, hi, one = s.slowest(), 0.5 / s.dt, 1 / (s.states * s.dt)
            d0, d1 = (-hi, hi) if s.directed else (float(np.log(lo)), float(np.log(hi)))
            if s.has_mean and not s.directed:
                d0 -= (d1 - d0) * periods.MEAN / (1 - periods.MEAN)
            names = [(0.0 if s.directed else d0, "mean")] * s.has_mean
            if lo < one and not s.directed:
                names.append((float(np.log(lo * one)) / 2, "fitted"))
            spec = dict(coordinate=k, signed=s.directed, longest=1 / one, shortest=1 / hi, range=(d0, d1), names=names)
            return display.ticks(spec, 1, gap=0.085 if s.clock.unit.id != "s" else 0.11, clock=s.clock)
        if k == "time":
            t = info.times
            if t.size < 2:
                return []
            spec = dict(coordinate="time", range=(t[0], t[-1]))
            return [(float(np.interp(t[0] + x * (t[-1] - t[0]), t, np.arange(t.size))) / (t.size - 1), text)
                    for x, text in display.ticks(spec, 1, clock=s.clock, alone=True)]
        if s.coord(k) != k:
            return [(s.frac(k, v), str(v)) for v in range(0, info.l_max + 1, max(1, -(-info.l_max // 7)))]
        if k == "vertical":
            lv = info.full_levels
            if info.vertical in SURFACES:
                lv = lv * surface_unit(info.vertical, lv[-1])[0]
            lv = np.log(lv) if s.log else lv
            spec = dict(coordinate=k, range=(lv[0], lv[-1]), scale="log" if s.log else "linear")
            return display.ticks(spec, 1) if lv[-1] > lv[0] else []
        lo, hi = (-90.0, 90.0) if k == "latitude" else (-180.0, 180.0)
        return display.ticks(dict(coordinate=k, range=(lo, hi)), 1)


class Planet(Piece):
    """The globe that shows where on the planet the plot is, and the orbit."""
    name = "planet"

    def signature(self, fr, picture):
        s, st, at = self.controls.s, self.st, self.at
        if not at.open:
            return None
        lay = fr["lay"] if fr is not None else None
        drawn = st["on_globe"] and lay is not None and lay["kind"] == "field" and not lay["panels"] and fr["sel"]["quantity"] == s.quantity and not any(map(s.cut, ("longitude", "latitude", "vertical")))
        scene, text = globe.scene(s, drawn)
        key = None
        if drawn and (scene.surface in ("map", "turned") or scene.wall):
            key = st["archive"], repr(fr["sel"]), st.get("last_lims"), st["style"], st["lines"], st["line_of"], st["smooth"]
        return at.panel, at.globe, tuple(round(v, 1) for v in st["view"]), scene, text, key, st["on_globe"], st["orbit"], self.sky_text(s), self.phase(s)

    @staticmethod
    def time(s):
        """The time shown (s), or None where the plot has more than one."""
        t = s.info.times
        return float(np.interp(s.value["time"], np.arange(t.size), t)) if s.role["time"] == "slice" and not s.periodic else None

    @classmethod
    def phase(cls, s):
        """Orbits since t = 0 at the time shown, or None."""
        t = cls.time(s)
        p = None if t is None else s.archive.sky.phase(t)
        return None if p is None else round(p, 3)

    @classmethod
    def sky_text(cls, s) -> tuple:
        """What is on record of the star and the orbit."""
        sky, phase, out = s.archive.sky, cls.phase(s), []
        if sky.orbit is None:
            out.append("No orbit is on record")
        elif phase is not None:
            out.append(f"Phase {phase % 1:.2f}, orbit {int(phase // 1)}")
        else:
            a, b = (sky.phase(s.info.times[i]) for i in s.trange)
            out.append(f"Orbits {a:.4g} to {b:.4g}")
        star = globe.star(s)
        if star is not None:
            out.append(f"Substellar {latitude_text(star[0], 1)}, {longitude_text(star[1], 1)}")
        elif sky.orbit is not None:
            out.append("Substellar point: at one time only" if sky.turning else "Lit by the mean over a day")
        if sky.orbit and sky.day:
            spins = sky.orbit / sky.day
            out.append("One spin per orbit" if abs(spins - 1) < 1e-6 else f"{spins:.4g} spins per orbit")
        if not sky.day:
            out.append("It does not rotate" if sky.still else "No rotation on record")
        elif sky.backwards:
            out.append("Retrograde rotation")
        return (*out, "Not to scale")

    def draw(self, fr, picture):
        c, at, s, st = self.canvas, self.at, self.controls.s, self.st
        if not at.open:
            return
        _, _, view, scene, text, key, *_ = self.seen
        boxes = at.controls(s)
        c.frame("ground", at.panel, PANEL, radius=8, z=0)
        for k, line in enumerate(textwrap.wrap(text.replace(" = ", "\xa0=\xa0"), 29)[:2]):
            c.text(f"title{k}", at.panel.x + 13, at.panel.y + (26 if len(text) <= 29 else 19 + 16 * k), line, 8.5, TEXT, bold=True, room=boxes["on_globe"].x - at.panel.x - 18)
        self.button("on_globe", boxes["on_globe"], "Field", st["on_globe"])
        self.button("turn_back", boxes["turn_back"], "↺", size=10)
        self.button("orbit", boxes["orbit"], "Orbit", st["orbit"])
        c.raster("globe", at.globe, globe.draw(int(at.globe.w), view, scene, picture if key is not None else None), (at.globe, view, scene, key))
        if not st["orbit"]:
            return
        sky, star = s.archive.sky, globe.star(s)
        if sky.orbit is not None:
            phase = self.phase(s)
            c.raster("orbit", at.orbit, globe.orbit(int(at.orbit.w), phase, None if star is None else star[1], self.angle(sky, phase)), (at.orbit, phase, star))
        y = at.sky.y + 6
        for k, text in enumerate(self.sky_text(s)):
            for i, line in enumerate((text if len(text) * 6.2 < at.sky.w else text.replace(", orbit", "\norbit")).splitlines() if ", orbit" in text else textwrap.wrap(text, int(at.sky.w / 6.1))):
                c.text(f"sky{k}:{i}", at.sky.x, y, line, 8, TEXT if k == 0 else SOFT, room=at.sky.w)
                y += 15

    @staticmethod
    def angle(sky, phase):
        """The angle travelled since t = 0, in turns: on an orbit that is not a circle, not the share of the period."""
        if phase is None or not sky.light.eccentricity:
            return None
        a, b = (float(sky.light.true_anomaly(t)) for t in (phase * sky.orbit, 0.0))
        return (a - b) / (2 * np.pi) % 1


class Panel(Piece):
    """The eight coordinates: each dimension in its physical and its spectral view, and what each of them does."""
    name = "panel"

    def signature(self):
        s = self.controls.s
        return self.at.open and (self.at.panel, tuple(part_text(s, c) for c in dim.EIGHT), s.info.vertical, s.coord("latitude"), s.selected, self.st["menu"])

    def draw(self):
        c, at, s = self.canvas, self.at, self.controls.s
        if not at.open:
            return
        boxes, chosen = at.controls(s), self.st["menu"]
        c.text("physical", at.cells["longitude"].x + 1, at.heads_y, "Physical", 8, SOFT)
        c.text("spectral", at.cells["order"].x + 1, at.heads_y, "Spectral", 8, SOFT)
        for k in dim.EIGHT:
            box, does, colour = at.cells[k], dim.part(s, k), COORDINATE[k]
            rest = does in (dim.OVER, dim.REST, dim.NONE) and part_text(s, k)[:1] not in "0123456789"
            on = chosen == "at:" + k or dim.slot(s, k) == s.selected and not rest
            c.frame("cell:" + k, box, RAISED if on else WELL, BORDER if rest else colour, radius=5)
            c.stencil("icon:" + k, box.x + 8, box.cy - icons.SIZE // 2, icons.mask(k), colour, 4, 130 if rest else 255)
            text = part_text(s, k)
            c.text("name:" + k, box.x + 28, box.cy, dim.name(s, k), 8.5, DIM if rest else TEXT, room=box.w - 32 - 7 * len(text))
            c.text("does:" + k, box.right - 9, box.cy, text, 8.5, DIM if rest else colour, "right", bold=True)
        for k in dim.PHYSICAL:
            box = boxes["swap:" + k]
            c.text("swap:" + k, box.cx, box.cy, "⇄", 11, TEXT if dim.part(s, k) != dim.NONE and k != "vertical" else DIM, "center")


class Menu(Piece):
    """The open menu, over everything else."""
    name = "menu"

    def signature(self, sheet):
        return sheet and (sheet.name, sheet.box, repr(sheet.looks), sheet.words, repr(sheet.knobs), sheet.fields, self.st["edit"])

    def draw(self, sheet):
        c, st = self.canvas, self.st
        if sheet is None:
            return
        c.rect("shade", Box(sheet.x - 3, sheet.y - 3, sheet.w + 6, sheet.box.h + 6), BACKGROUND, -2, 9, alpha=150)
        c.frame("ground", sheet.box, PANEL, RIM, z=-1, radius=8)
        for k, (x, y, text, colour, bold, room) in enumerate(sheet.words):
            c.text(f"word{k}", x, y, text, 8, colour, bold=bold, room=room, shorten=sheet.name == "run")
        for k, box in enumerate(sheet.groups):
            c.frame(f"group{k}", Box(box.x - 2, box.y - 2, box.w + 4, box.h + 4), WELL, z=1, radius=6)
        for name, box in sheet.buttons.items():
            look = sheet.looks[name]
            if look is None:                   # a number or a text that is typed
                f = name.partition(":")[2]
                typing = st["edit"] is not None and st["edit"][0] == f
                c.frame("f:" + f, box, WELL, ACCENT if typing else BORDER, z=2, radius=4)
                text = (st["edit"][1] + "|") if typing else sheet.fields[f]
                c.text("ft:" + f, box.x + 8, box.cy, text if text != "|" or f != "find" else "|  Find by name or symbol", 8.5, TEXT if text != "|" else DIM, room=box.w - 12, shorten=True)
            elif look.left is not None:        # an entry of the list of quantities
                colour = ON_ACCENT if look.on else TEXT if look.enabled else DIM
                if look.on:
                    c.rect("b:" + name, box, ACCENT, 3, 4)
                symbol, unit = look.left
                c.text("s:" + name, box.x + 8, box.cy, symbol, 8, colour, bold=True, room=47)
                c.text("n:" + name, box.x + 57, box.cy, look.text, 8.5, colour, room=box.w - 57 - 12 - 6 * len(unit), shorten=True)
                c.text("u:" + name, box.right - 8, box.cy, unit, 7.5, colour if look.on or not look.enabled else SOFT, "right", 72)
            else:
                self.button(name, box, look.text, look.on, look.enabled, 8, look.plain, look.lit or ACCENT)
        for name, box in sheet.sliders.items():
            spans, knobs, colour = sheet.knobs[name]
            self.slider(name, box, spans, knobs, 16, colour or ACCENT)


class Status(Piece):
    """The last line: what the last action said, or how the plot was computed."""
    name = "status"

    def signature(self, *what):
        return (*what, id(self.controls.s.archive), self.controls.s.kept is None)

    def draw(self, message, how, layout, fps, helping):
        c, at = self.canvas, self.at
        boxes = at.controls(self.controls.s)
        c.rect("rule", (0, at.status, at.w, 1), BORDER, 1)
        c.rect("ground", (0, at.status, at.w, at.h - at.status), BACKGROUND, 0)
        box, s = boxes["fewer"], self.controls.s
        if message:
            c.text("message", 18, at.status_y, message, 8, TEXT, room=box.x - 24, shorten=True)
        else:
            c.text("how", 18, at.status_y, how, 8, SOFT, room=box.x - 260)
            c.text("fps", box.x - 14, at.status_y, fps, 8, SOFT, "right", 230)
        self.button("fewer", box, "Fewer frequencies", s.kept is not None, not fewer.refusal(s.archive), plain=True, lit=COORDINATE["frequency"])
        self.button("layout", boxes["layout"], f"Layout: {layout}", plain=True)
        self.button("save", boxes["save"], "Save PNG", plain=True)
        self.button("help", boxes["help"], "Shortcuts", helping)


class Shortcuts(Piece):
    """H: every key, beside its control where that is in sight, the others in a list."""
    name = "keys"

    def signature(self, on):
        s = self.controls.s
        return (on, self.at.plot, self.at.px, s.quantity, s.selected, tuple(s.role.values()), s.domain, s.base) if on else (on,)

    def draw(self, on):
        if not on:
            return
        c, at = self.canvas, self.at
        near, rest = at.tags(self.controls.s)
        for key, box in near:
            c.frame("k:" + key, box, TEXT, BACKGROUND, z=8, radius=3)
            c.text("t:" + key, round(box.cx), round(box.cy), key, 7.5, BACKGROUND, "center", bold=True, z=10)
        half = -(-len(rest) // 2)
        box = Box(at.plot.x + 20, at.plot.y + 20, 560, 44 + 20 * half)
        c.frame("list", box, PANEL, RIM, z=6, radius=8)
        c.text("head", box.x + 14, box.y + 18, "More shortcuts", 8.5, TEXT, bold=True, z=10)
        for k, (key, what) in enumerate(rest):
            x, y = box.x + 14 + k // half * 280, box.y + 42 + 20 * (k % half)
            c.text("r:" + key, x + 66, y, key, 7.5, TEXT, "right", bold=True, z=10, room=74)
            c.text("w:" + key, x + 76, y, what, 8, SOFT, room=200, z=10)


__all__ = ["Header", "Plot", "About", "Carried", "ColourBar", "Track", "Planet", "Panel", "Menu", "Status", "Shortcuts"]
