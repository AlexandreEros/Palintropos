"""The pieces of the window: plot, colour bar, slices and track, panel, bottom line and shortcuts.

Each draws one part of the canvas from the session ``st`` and the state in it, in the boxes of
``layout``, and changes nothing but the canvas. Clicks reach ``controls`` through the same boxes.
"""
from __future__ import annotations

import re

import numpy as np
from pyglet import gl

import pyglet

from . import cascade, contours, display, icons, overlays, periods
from .catalog import COORDS
from .controls import FIELDS, LIMIT_MODES
from .figures import WIDE, exponent, limit_text, surface_unit, unit_text, with_unit
from .layout import VERTICALS, Box, chip_width, middle
from .overlays import LINES
from .state import DERIVED, FLUXES, ROLE_BUTTONS, STORED, SURFACE, here
from .surfaces import SURFACES
from .theme import ACCENT, BACKGROUND, BORDER, COORDINATE, DIM, ON_ACCENT, PANEL, PLOT, RAISED, SOFT, TEXT, WELL
from .wording import (axis_note, description, op_text, quantity_text, reduction_text, row_text, run_text, speed_text,
                      title, units, unseen_text, value_text)

PLAY = {False: "▶", True: "❚❚"}     # the button that plays a slice, by whether it is playing
DIAL = 15                           # height of the spectrum above the track of frequency
LIMIT_NAMES = dict(sweep="Whole run", frame="This frame", manual="Manual")


class Piece:
    name = ""

    def __init__(self, canvas, layout, controls):
        self.canvas, self.at, self.controls, self.st = canvas, layout, controls, controls.st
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
            c.frame("b:" + name, box, PANEL if self.name != "plot" else BACKGROUND, z=1, radius=4)
        c.text("t:" + name, round(box.cx), round(box.cy), text, size,
               ON_ACCENT if on else TEXT if enabled else DIM, "center", box.w - 4)

    def group(self, name, boxes):
        """The border around buttons that exclude each other."""
        a, b = boxes[0], boxes[-1]
        self.canvas.frame("g:" + name, Box(a.x - 3, a.y - 2, b.right - a.x + 6, a.h + 4), WELL, radius=5)

    def icon(self, c, x, y, colour=None, z=4):
        """The icon of the coordinate in slot ``c``, upright, centred at (x, y)."""
        self.canvas.stencil("icon:" + c, x - icons.SIZE // 2, y - icons.SIZE // 2, icons.mask(c),
                            colour or COORDINATE[c], z)

    def chip(self, c, box, text, turned=False, held=False):
        """The label of the coordinate in slot ``c``: a grip, its icon and its name in a frame of its colour,
        filled with it while it is ``held``."""
        canvas, room, colour, z = self.canvas, max(box.w, box.h) - 36, COORDINATE[c], 9 if held else 1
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
    return re.sub(r", .*\d [dh]\b.*", ", filtered", re.sub(" of its (oscillations|temporal mean)| with .*", "", name))


class Plot(Piece):
    """Title, the plot's buttons and its axes."""
    name = "plot"

    def signature(self, fr, lims, e):
        st, s = self.st, self.controls.s
        contour = fr["contour"] and lims[2]
        numbers = lims if fr["lay"]["kind"] != "field" else contour
        got = fr["flux"]
        return (id(fr["lay"]), title(s), tuple(s.role.values()), numbers, e, st["style"], st["lines"],
                overlays.refusal(s.quantity, fr["sel"]),
                got and (got["why"], got.get("limit"), got.get("done"), got.get("now") is None),
                self.days(fr) if got else 0, repr(s.reference) if s.periodic else "")

    def draw(self, fr, lims, e):
        c, at, st, s, lay = self.canvas, self.at, self.st, self.controls.s, fr["lay"]
        p, kind, boxes = at.plot, lay["kind"], at.controls(s)
        room = boxes["lines"].x - p.x - 20
        name, symbol = title(s)
        t = c.text("title", p.x, 24, name, 13, TEXT, bold=True, room=room - 56, brief=brief(name))
        c.text("symbol", p.x + t.content_width + 10, 24, symbol, 13, SOFT, room=room - t.content_width - 10)
        unit = unit_text(units(s), e)
        # buttons
        why = overlays.refusal(s.quantity, fr["sel"])
        text = LINES[s.quantity].button if s.quantity in LINES else "No lines of its own"
        self.button("lines", boxes["lines"], text if not why or s.quantity not in LINES else "Lines: on maps only",
                    st["lines"] and not why, not why)
        self.group("style", [boxes["style:map"], boxes["style:contours"]])
        for style, text in (("map", "Continuous"), ("contours", "Filled contours")):
            self.button("style:" + style, boxes["style:" + style], text, st["style"] == style, kind == "field" and
                        not lay["phase"], plain=True)
        # axes
        parts = {k: Box(p.x, p.y + top, p.w, h) for k, (top, h) in lay["panels"].items()} or dict(values=p)
        for k, b in parts.items():
            c.frame("edge:" + k, Box(b.x - 1, b.y - 1, b.w + 2, b.h + 2), PLOT, BORDER, z=0, radius=0)
        v = parts["values"]
        log = lay.get("log")
        value = ("log₁₀ scale, " if log else "") + unit
        for a, n in (("x", p.w), ("y", v.h)):
            spec = lay[a]
            if spec is not None:
                ticks, label = display.ticks(spec, n, gap=38 if a == "x" else 18), axis_note(spec)
            elif kind == "line":
                ticks = (display.log_ticks(*lims[:2], n, max(3, round(n / 55))) if log else
                         display.value_ticks(*lims[:2], n, e=e))
                label = f"{symbol}, {value}" if value else symbol
            else:
                ticks, label = [], ""
            c_ = next((k for k, role in s.role.items() if role == a), None) if spec is not None else None
            self.axis(a, ticks, label, kind == "line", c_, parts)
            for i, (at_, wide) in enumerate(spec.get("cuts", ()) if spec is not None else ()):      # where cells of another kind begin
                scale = n / (spec["range"][1] - spec["range"][0])
                cut = (at_ - spec["range"][0]) * scale
                if wide * scale >= 4:          # not among cells as thin as the line
                    c.rect(f"cut:{a}{i}", (p.x + cut - 1, v.y, 3, v.h) if a == "x" else (p.x, v.bottom - cut - 1, p.w, 3), BACKGROUND, 5)
        if lay["panels"]:
            for k, (x, text) in enumerate(display.wavelength_ticks(lay["x"], p.w, s.info.radius)):
                c.rect(f"l{k}", (p.x + x, v.y - 5, 1, 4), DIM)
                c.text(f"lt{k}", min(p.x + x, p.right - 26), v.y - 13, text + (" km" if k == 0 else ""), 8, SOFT,
                       "center")
        if fr["flux"]:
            self.cascade(fr, lims, parts)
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

    def days(self, fr):
        """How many of the days before are drawn behind the energy."""
        t = fr["sel"]["time"]
        return len(cascade.earlier(self.controls.s.info.times, int(round(t["index"])))) if t["role"] == "fixed" else 0

    def cascade(self, fr, lims, parts):
        """The words of the energy by degree and of the two panels of its flux."""
        c, s, got, days = self.canvas, self.controls.s, fr["flux"], self.days(fr)
        v, flux, run = parts["values"], parts["flux"], parts["run"]
        lines = [("Kinetic energy of each degree", ACCENT)]
        if "delta" in s.info.fields:
            lines.append(("of which divergent wind", cascade.DIVERGENT))
        if days:
            lines.append((f"Faint: {days} earlier days" if days > 1 else "Faint: the day before", SOFT))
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
        head = "Flux Π(n) through each degree, rotational wind only"
        if not got["why"]:
            e = exponent(0.0, got["limit"], most=WIDE)
            head += f": square-root scale to ±{with_unit(limit_text(got['limit'], e), 'm² s⁻³', e)}"
            head += " · not in it: divergent wind, vertical advection, conversion"
            if s.band != s.full_band():
                head += " · whole band"
        c.text("flux", flux.x, flux.y - 12, head, 8, SOFT, room=flux.w)
        if got["why"]:
            c.text("why", flux.cx, flux.cy, got["why"], 8.5, SOFT, "center", flux.w - 20, z=6)
        else:
            c.text("down", flux.right - 10, flux.y + 11, "To smaller scales →", 8, cascade.DOWNSCALE, "right", z=6)
            c.text("up", flux.x + 10, flux.bottom - 11, "← To larger scales", 8, cascade.UPSCALE, z=6)
            for y, text in ((flux.y + 6, "+"), (flux.cy, "0"), (flux.bottom - 6, "−")):
                c.text("sign" + text, flux.x - 7, y, text, 8, SOFT, "right")
        states = s.info.times.size
        c.text("run", run.x, run.y - 12, "The same flux through the run" + (
            f": {got['done']} of {states} states computed" if got.get("done", states) < states else ""), 8, SOFT,
            room=run.w)
        for k, (y, text) in enumerate(display.ticks(cascade.time_axis(s.info), run.h, 3)):
            c.rect(f"d{k}", (run.x - 5, run.bottom - y, 4, 1), DIM)
            c.text(f"dt{k}", run.x - 7, min(max(run.bottom - y, run.y + 5), run.bottom - 5), f"d {text}", 8, SOFT,
                   "right", run.x - 22)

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
                c.text("xlabel", box.right + 9, at.xlabel_y, label, 8, SOFT)
        else:
            for k, (y, text) in enumerate(ticks):
                y = v.bottom - y
                c.rect(f"y{k}", (p.x - 5, y, 4, 1), DIM)
                if grid:
                    c.rect(f"yg{k}", (p.x, y, p.w, 1), SOFT, 5, alpha=40)
                c.text(f"yt{k}", p.x - 7, min(max(y, v.y + 5), v.bottom - 5), text, 8, SOFT, "right", p.x - 22)
            if box is None:
                c.text("ylabel", at.ylabel_x, v.cy, label, 8.5, TEXT, "center", turn=-90)
            else:                              # above the name, as it reads upwards
                c.text("ylabel", box.cx, box.y - 9, label, 8, SOFT, turn=-90)


# what a long line leaves out
SPARE = (r" \(native [^)]*\)|(?:(?<=er period)|(?<=er periods)) to [\d.]+ [dh]|, strength: magnitude| · interpolated first(?= · )"
         r"| geopotential(?= height)|(?:no chance level · )?fitted: (?=\S+ cycle seen)|power (?=not shown)")


class About(Piece):
    """The line under the title: what the plot shows or, while a label is dragged, what letting go gives."""
    name = "about"

    def signature(self, fr, lims, e):
        return self.line(fr, lims, e)

    def line(self, fr, lims, e):
        carried, s = self.controls.carried(), self.controls.s
        if carried is not None or fr is None:
            return carried["text"] if carried else ""
        about = [description(s, fr["plan"])]
        if fr["contour"] and lims[2] > 0:
            about.append(f"Filled contours every {with_unit(limit_text(lims[2], e), units(s), e)}")
        if fr["lay"]["phase"]:
            about.append("colour: lead" if s.waves and s.spec_value == "coherence" else
                         "colour: phase, strength: magnitude")
        if self.st.get("unseen") and fr["lay"]["kind"] != "value":
            about.append(unseen_text(s, self.st["unseen"]))
        if fr["legend"]:
            about.append(fr["legend"] if fr["legend"].startswith("Streamlines") else "Lines: " + fr["legend"])
        return " · ".join(about)

    def draw(self, fr, lims, e):
        p = self.at.plot
        text = self.line(fr, lims, e)
        self.canvas.text("about", p.x, 51, text, 8, TEXT if self.controls.carried() else SOFT, room=p.w,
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
        boxes = {**at.places(), **{"on:" + d: chips[d] for d in at.others(s) if d != carry["c"]}}
        for k, box in boxes.items():
            lit = k == place and can
            if k.startswith("on:"):
                if not lit:
                    continue
                box = Box(box.x - 3, box.y - 3, box.w + 6, box.h + 6)
            if lit:
                c.rect("lit:" + k, box, ACCENT, 6, alpha=50)
            c.stencil("place:" + k, box.x, box.y, icons.dashes(int(box.w), int(box.h)), ACCENT if lit else DIM, 7)
        c.rect("from", chips[carry["c"]], BACKGROUND, 6, alpha=170)      # where it is now, faded
        w, (x, y) = chip_width(s.name(carry["c"])), carry["at"]
        self.chip(carry["c"], Box(min(max(x - w / 2, 0), at.w - w), min(max(y - 11, 0), at.h - 22), w, 22),
                  s.name(carry["c"]), held=True)


class ColourBar(Piece):
    """How the limits are chosen, the limits, the colours between them and the contour interval."""
    name = "bar"

    def __init__(self, *args):
        super().__init__(*args)
        self.texture = pyglet.image.Texture.create(int(self.at.bar.w), 1, internalformat=gl.GL_RGBA8)

    def signature(self, fr, lims, e, luts):
        st, d, s = self.st, self.controls.disp(), self.controls.s
        return (id(fr["lay"]), fr["contour"], lims, e, d["mode"], d["step"], st["edit"], units(s), id(fr["lut"]))

    def draw(self, fr, lims, e, luts):
        c, at, d, st, lay = self.canvas, self.at, self.controls.disp(), self.st, fr["lay"]
        boxes, bar, kind, phase = at.controls(self.controls.s), at.bar, lay["kind"], lay["phase"]
        self.group("limits", [boxes["limits:" + m] for m in LIMIT_MODES])
        for m in LIMIT_MODES:
            self.button("limits:" + m, boxes["limits:" + m], LIMIT_NAMES[m], d["mode"] == m, plain=True)
        shown = dict(lo=limit_text(lims[0], e), hi=limit_text(lims[1], e) if kind != "value" else "",
                     step="auto" if d["step"] is None else limit_text(d["step"], e))
        for f in FIELDS:
            box, typing = boxes["field:" + f], st["edit"] is not None and st["edit"][0] == f
            c.frame("f:" + f, box, WELL, ACCENT if typing else BORDER, radius=4)
            c.text("ft:" + f, round(box.cx), round(box.cy), st["edit"][1] + "|" if typing else shown[f], 8,
                   TEXT if f != "step" or d["step"] else SOFT, "center", box.w - 4, shorten=typing)
        c.text("interval", boxes["field:step"].x - 7, at.bar_y, "Interval", 8, SOFT, "right")
        unit = unit_text(units(self.controls.s), e)
        c.text("units", boxes["field:hi"].right + 8, at.bar_y, "log₁₀ " + unit if lay.get("log") else unit, 8, TEXT,
               room=boxes["field:step"].x - boxes["field:hi"].right - 68)
        if kind != "field":
            c.text("none", bar.cx, at.bar_y, "limits of the value axis" if kind == "line" else "no colours: a single value",
                   8, DIM, "center")
            return
        n = int(bar.w)
        colours = luts["phase"][np.arange(n) * luts["phase"].size // n] if phase else contours.bar(fr["lut"], lims, n)
        row = np.ascontiguousarray(colours.astype(np.uint32))
        gl.glBindTexture(self.texture.target, self.texture.id)
        gl.glTexSubImage2D(self.texture.target, 0, 0, 0, n, 1, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, row.ctypes.data)
        c.image("colours", bar, self.texture)
        if phase:
            ticks = [((v + 180) / 360 * n, f"{v}°".replace("-", "−")) for v in (-180, -90, 0, 90, 180)]
        elif fr["contour"]:
            ticks = contours.bar_ticks(lims, n, e=e)
        elif lay.get("log"):
            ticks = display.log_ticks(*lims[:2], n, 7)
        else:
            ticks = display.value_ticks(*lims[:2], n, 7, e)
        for k, (x, text) in enumerate(ticks):
            c.rect(f"m{k}", (bar.x + min(x, n - 1), bar.bottom, 1, 4), DIM)
            c.text(f"mt{k}", bar.x + x, at.bar_ticks_y, text, 7.5, SOFT, "center")


class Track(Piece):
    """The other slices and reductions, and below them the track of the slice that plays."""
    name = "track"

    def __init__(self, *args):
        super().__init__(*args)
        self.texture = pyglet.image.Texture.create(int(self.at.track.w), DIAL, internalformat=gl.GL_RGBA8)

    def dial(self, s, track):
        """The spectrum of the plot, above the track of frequency."""
        mask = display.dial(*self.st["dial"], self.texture.width, DIAL, lambda v: s.frac("frequency", v), 1 / (s.states * s.dt))
        white = np.full((*mask.shape, 4), 255, np.uint8)
        white[..., 3] = mask[::-1]             # OpenGL's rows start at the bottom
        gl.glBindTexture(self.texture.target, self.texture.id)
        gl.glTexSubImage2D(self.texture.target, 0, 0, 0, self.texture.width, DIAL, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, white.ctypes.data)
        self.canvas.image("dial", (track.x, track.y - 1 - DIAL, self.texture.width, DIAL), self.texture, 1,
                          COORDINATE["frequency"], 150)

    def signature(self, blending):
        s, st = self.controls.s, self.st
        c = s.track
        return (id(s.info), s.quantity, tuple(s.role.values()), tuple(s.op.values()), s.playing, blending, s.domain,
                repr(s.rng), repr(s.band), tuple(s.trange), tuple(float(f"{v:.6g}") for v in s.value.values()), s.snap,
                s.sigma_scale, c, c and st["speed"][c], st["interp"], s.window, s.spec_value, s.detrend,
                c == "frequency" and (st.get("dial_key"), st.get("dial") is None))

    def draw(self, blending):
        c, at, s, st = self.canvas, self.at, self.controls.s, self.st
        p, boxes, track = at.plot, at.controls(s), at.track
        c.rect("ground", (0, at.strip, at.px, at.status - at.strip), PANEL, 0)
        c.rect("rule", (0, at.strip, at.px, 1), BORDER, 1)
        rows, chips = at.slice_boxes(s), at.chips(s)
        for k, box in rows.items():
            can = s.role[k] == "slice"
            self.button("play:" + k, boxes["play:" + k], PLAY[False], enabled=can, plain=True)
            self.chip(k, chips[k], s.name(k))
            x = chips[k].right + 6
            text = value_text(s, k)[0] if can else f"{op_text(s, k)}, {reduction_text(s, k)}"
            c.text("what:" + k, x, box.cy, text, 7.5, SOFT, room=box.right - x)
        if not rows:
            c.text("others", p.x, at.slices_y, "Every other coordinate is on the plot: drop one here for a second slice", 8, DIM)
        # the track
        k = s.track
        self.button("step_back", boxes["step_back"], "‹", enabled=k is not None, size=14, plain=True)
        self.button("step_on", boxes["step_on"], "›", enabled=k is not None, size=14, plain=True)
        c.rect("b:play", boxes["play"], ACCENT if k else RAISED, 2, 8)
        c.text("t:play", boxes["play"].cx, boxes["play"].cy, PLAY[s.playing is not None], 14,
               ON_ACCENT if k else DIM, "center")
        y, x = at.track_y, p.x + 70
        if k is None:
            c.text("big", x, y - 8, "No slice", 13, TEXT, bold=True)
            c.text("note", x, y + 12, "Drop a coordinate here to slice it", 8, SOFT)
            c.rect("line", track, BORDER, 2)
            return
        self.chip(k, chips[k], s.name(k))
        value, note = value_text(s, k)
        c.text("big", x + 106, y - 8, value, 13, TEXT, bold=True, room=track.x - x - 116)
        c.text("note", x + 106, y + 12, note, 8, SOFT, room=track.x - x - 116,
               brief=re.sub(r"(?<=st)ward|(?<=between) native|(?<=cycle) seen", "", note))
        if k == "frequency" and st.get("dial") is not None:
            self.dial(s, track)
        f = s.frac(k, s.frequency() if k == "frequency" else None)
        self.slider("track", track, [(0.0, f)], [f], 24, COORDINATE[k])
        if k == "frequency" and not s.spectral and not s.detrend:       # where the window's own frequencies begin
            c.rect("own", (track.x + s.frac(k, 1 / (s.states * s.dt)) * track.w - 3, track.y - 2, 4, track.h + 4), PANEL, 4)
        for j, (g, text) in enumerate(self.ticks(s, k)):
            c.rect(f"m{j}", (track.x + g * track.w, track.bottom + 5, 1, 4), DIM)
            c.text(f"mt{j}", track.x + g * track.w, track.bottom + 18, text, 7.5, SOFT, "center")
        self.button("slower", boxes["slower"], "−", size=9)
        self.button("faster", boxes["faster"], "+", size=9)
        a, b = boxes["slower"], boxes["faster"]
        c.text("speed", (a.right + b.x) / 2, a.cy, speed_text(s, k, st["speed"][k]), 8, TEXT, "center", b.x - a.right - 4)
        box = boxes["blend"]
        c.frame("b:blend", middle(box.x, box.cy, 13, 13), ACCENT if blending else WELL, radius=2)
        c.text("t:blend", box.x + 20, box.cy, "Blend states", 8, SOFT if k == "time" and not s.periodic else DIM)

    @staticmethod
    def ticks(s, k):
        """(fraction of the track, text): round values of its coordinate."""
        info = s.info
        if k == "frequency":
            lo, hi, one = s.slowest(), 0.5 / s.dt, 1 / (s.states * s.dt)
            d0, d1 = (-hi, hi) if s.spectral else (float(np.log(lo)), float(np.log(hi)))
            if s.has_mean and not s.spectral:
                d0 -= (d1 - d0) * periods.MEAN / (1 - periods.MEAN)
            names = [(0.0 if s.spectral else d0, "mean")] * s.has_mean
            if lo < one and not s.spectral:
                names.append((float(np.log(lo * one)) / 2, "fitted"))
            spec = dict(coordinate=k, signed=s.spectral, longest=1 / one, shortest=1 / hi, range=(d0, d1), names=names)
            return display.ticks(spec, 1, gap=0.085)
        if k == "time":
            t = info.times
            if t.size < 2:
                return []
            spec = dict(coordinate="time", range=(t[0], t[-1]))
            return [(float(np.interp(t[0] + x * (t[-1] - t[0]), t, np.arange(t.size))) / (t.size - 1), text)
                    for x, text in display.ticks(spec, 1)]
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


class Panel(Piece):
    """The run, its quantities, the roles of the coordinates, the band and the options."""
    name = "panel"

    def signature(self, runs):
        s, st = self.controls.s, self.st
        return (st["archive"], runs, s.quantity, s.selected, tuple(s.role.values()), tuple(s.op.values()), s.domain,
                s.info.vertical, s.spec_value, s.spec_log, s.snap, s.sigma_scale, s.mass, st["smooth"], s.playing, s.track,
                repr(s.rng), repr(s.band), tuple(s.trange), tuple(float(f"{v:.6g}") for v in s.value.values()), s.window,
                s.detrend)

    def draw(self, runs):
        c, at, s = self.canvas, self.at, self.controls.s
        self.boxes = at.controls(s)
        c.rect("ground", (at.px, 0, at.w - at.px, at.h), PANEL, 0)
        c.rect("side", (at.px, 0, 1, at.h), BORDER, 1)
        for k, y in enumerate(at.rules):
            c.rect(f"rule{k}", (at.px, y, at.w - at.px, 1), BORDER, 1)
        self.run(s, runs)
        self.quantities(s)
        self.coordinates(s)
        self.band(s)
        self.options(s)

    def head(self, name, y, text):
        self.canvas.text("h:" + name, self.at.x, y, text, 8, SOFT, bold=True)

    def run(self, s, runs):
        c, at, info = self.canvas, self.at, s.archive
        y = at.run_y
        c.text("run", at.x, y[0], info.root.stem, 11, TEXT, bold=True, room=at.inner - 96, shorten=True)
        c.text("model", at.x, y[1], run_text(info), 8, TEXT, room=at.inner, brief=run_text(info).rpartition(" · ")[0])
        c.text("id", at.x, y[2], info.run_id, 7.5, DIM, room=at.inner, shorten=True)
        self.button("arch_prev", self.boxes["arch_prev"], "‹", size=11, enabled=runs > 1, plain=True)
        self.button("arch_next", self.boxes["arch_next"], "›", size=11, enabled=runs > 1, plain=True)
        c.text("runs", at.x + at.inner - 44, y[0], f"{self.st['archive'] + 1}/{runs}", 8, SOFT, "center", 46)

    def quantities(self, s):
        c, at, there = self.canvas, self.at, {q.id for q in s.quantities()}
        y = at.quantities_y
        self.head("stored", y, "Stored in the run")
        c.text("h:derived", self.boxes["q:" + DERIVED[0]].x + 6, y, "Derived", 8, SOFT, bold=True)
        self.head("surface", self.boxes["q:" + SURFACE[0]].cy - 21.5, "Surface")
        for qid in (*STORED, *SURFACE, *DERIVED):
            box, shown = self.boxes["q:" + qid], here(s.archive, qid)
            on = shown == s.quantity
            colour = ON_ACCENT if on else TEXT if shown in there else DIM
            if on:
                c.rect("b:" + qid, box, ACCENT, 2, 4)
            symbol, name = quantity_text(shown)
            c.text("s:" + qid, box.x + 6, box.cy, symbol, 8, colour, room=27)
            c.text("n:" + qid, box.x + 33, box.cy, name, 8, colour, room=box.w - 33)
        for k, text in ((0, "Longwave"), (3, "Shortwave")):
            box = self.boxes["q:" + FLUXES[k][0]]
            c.text("h:" + text, box.x - 4, box.cy, text, 7.5, SOFT if here(s.archive, FLUXES[k][0]) in there else DIM, "right")
        for qid, text in FLUXES:
            shown = here(s.archive, qid)
            self.button("q:" + qid, self.boxes["q:" + qid], text, shown == s.quantity, shown in there, 7.5, plain=True)

    def coordinates(self, s):
        c, at, st = self.canvas, self.at, self.st
        self.head("grid", at.grid_y, "Coordinates")
        self.group("domain", [self.boxes["domain:grid"], self.boxes["domain:spectral"]])
        for d, text in (("grid", "Grid"), ("spectral", "Spectrum")):
            self.button("domain:" + d, self.boxes["domain:" + d], text, s.domain == d, plain=True)
        self.button("frequency", self.boxes["frequency"], "Frequency", s.periodic, not s.no_periods(), lit=COORDINATE["frequency"])
        for b in ROLE_BUTTONS:
            box = self.boxes[f"r:{COORDS[0]}:{b}"]
            c.text("role:" + b, box.cx, at.grid_y + 24, b, 7.5, DIM, "center")
        sliders = at.sliders(s)
        for k in COORDS:
            role, there = s.role[k], s.role[k] != "none"
            y, name = at.row_y(k), self.boxes["c:" + k]
            if k == s.selected and there:
                c.rect("b:c:" + k, name, RAISED, 1, 4)
            self.icon(k, at.x + 5, y, COORDINATE[k] if there else DIM)
            c.text("c:" + k, at.x + 17, y, s.name(k), 8.5, TEXT if there else DIM, bold=k == s.selected, room=62)
            c.rect("well:" + k, Box(at.cells, y - 10, 37 * 6, 20), WELL, 1, 4)
            for b in ROLE_BUTTONS if there or k == "frequency" and not s.no_periods() else ():
                on = role == b or role == "reduce" and s.op[k] == b
                text = (op_text(s, k) if role == "reduce" else b) if on else "·" if s.allowed(k, b)[0] else ""
                self.button(f"r:{k}:{b}", self.boxes[f"r:{k}:{b}"], text, on, plain=True, lit=COORDINATE[k])
            text, box = row_text(s, k), sliders.get("slider:" + k)
            right = self.boxes["whole:" + k].x if "whole:" + k in self.boxes else at.x + at.inner
            if k == "longitude" and "other_side" in self.boxes:
                right = self.boxes["other_side"].x
                self.button("other_side", self.boxes["other_side"], "↔", size=8)
            if "whole:" + k in self.boxes:
                self.button("whole:" + k, self.boxes["whole:" + k], "all", size=7.5)
            x = at.x
            if box is not None:
                x = box.right + 9
                if role == "slice":
                    self.slider(k, box, (), [s.frac(k)])
                else:
                    a, b = s.range_fracs(k)
                    self.slider(k, box, [(a, b)] if a <= b else [(a, 1.0), (0.0, b)], [a, b], colour=COORDINATE[k])
            c.text("w:" + k, x, y + 19, text, 7.5, SOFT if there else DIM, room=right - x - 3)

    def band(self, s):
        c, at, L = self.canvas, self.at, max(s.info.l_max, 1)
        self.head("band", at.band_y, "Band of coefficients")
        k, total = s.band_count()
        box = self.boxes["whole_band"]
        c.text("t:whole_band", box.right, box.cy, f"all {total}" if k == total else f"{k} of {total}", 8,
               SOFT if k == total else TEXT, "right", box.w)
        for n, w in (("degree", "n"), ("order", "m")):
            box, (a, b) = at.sliders(s)["band:" + n], s.band[n]
            c.text("band:" + n, at.x, box.cy, f"{n} {w}", 8, TEXT)
            self.slider(n, box, [(a / L, b / L)], [a / L, b / L])
            c.text("range:" + n, at.x + at.inner, box.cy, f"{a}–{b}", 8, SOFT, "right")

    def options(self, s):
        at, st, there = self.at, self.st, s.role["vertical"] != "none"
        y = at.options_y
        self.head("vertical", y, "Vertical")
        now, choices = s.info.vertical, s.vertical_choices()
        self.group("vertical", [self.boxes["vertical:" + v] for v in VERTICALS])
        for v, text in zip(VERTICALS, ("σ", "Pressure", "Height", "Depth")):
            box = self.boxes["vertical:" + v]
            if v == "σ" and s.archive.vertical == "level":      # another model's levels have its place
                v, text = "level", "Lev"
            self.button("vertical:" + v, box, text, there and now == v, v in choices, plain=True)
        levels = there and now not in SURFACES        # what follows is about native levels
        axis = levels and s.role["vertical"] in ("x", "y")
        self.button("sigma", self.boxes["sigma"], "Log axis", s.sigma_scale == "log" and there and now != "height", there and now != "height")
        self.button("smooth", self.boxes["smooth"], "Smooth", st["smooth"] and levels, axis)
        can = levels and not s.info.gridded or s.role["frequency"] == "slice"
        self.button("snap", self.boxes["snap"], "Snap", s.snap and can, can)
        weights = s.info.solver == "pe" and "ln_ps" in s.info.fields and now not in SURFACES
        self.button("mass", self.boxes["mass"], "pₛ-weighted", s.mass, weights)
        if not s.waves and not s.periodic:
            return
        self.head("spectrum", y + 52, "Window" if s.periodic else "Spectrum")
        if s.periodic:
            box, f = at.sliders(s)["window"], s.window_frac()
            self.slider("window", box, [(0.0, f)], [f], colour=COORDINATE["frequency"])
            text = periods.period_text(s.states * s.dt, long=True)
            self.canvas.text("window", box.right + 10, box.cy, text, 8, TEXT, room=self.boxes["detrend"].x - box.right - 12)
            self.button("detrend", self.boxes["detrend"], "Detrend", s.detrend, size=7.5)
            self.button("whole:window", self.boxes["whole:window"], "auto", s.window is None, size=7.5)
        values = [("power", "Power"), ("amplitude", "Magnitude and phase")] if s.spectral else [
            ("power", "Power"), ("amplitude", "Magnitude"), ("coherence", "Coherence"), ("signal", "Signal")]
        self.group("value", [self.boxes["value:" + v] for v, _ in values])
        for v, text in values:
            self.button("value:" + v, self.boxes["value:" + v], text, s.spec_value == v, plain=True)
        self.button("log", self.boxes["log"], "Log scale" if s.spectral else "Log", s.spec_log, s.spec_value not in ("coherence", "signal"))


class Status(Piece):
    """The bottom line: what the last action said, or how the plot was computed."""
    name = "status"

    def draw(self, message, how, layout, fps, helping):
        c, at = self.canvas, self.at
        boxes = at.controls(self.controls.s)
        c.rect("rule", (0, at.status, at.px, 1), BORDER, 1)
        c.rect("ground", (0, at.status, at.px, at.h - at.status), PANEL, 0)
        box = boxes["layout"]
        if message:
            c.text("message", 20, at.status_y, message, 8, TEXT, room=box.x - 24)
        else:
            c.text("how", 20, at.status_y, how, 8, SOFT, room=box.x - 260)
            c.text("fps", box.x - 14, at.status_y, fps, 8, SOFT, "right", 220)
        c.text("t:layout", box.x + 4, box.cy, f"Layout: {layout}", 8, SOFT, room=box.w - 4)
        self.button("save", boxes["save"], "Save PNG", plain=True)
        self.button("help", boxes["help"], "Shortcuts", helping, plain=True)


class Shortcuts(Piece):
    """H: every key beside its control."""
    name = "keys"

    def signature(self, on):
        s = self.controls.s
        return (on, s.quantity, s.selected, tuple(s.role.values()), s.domain) if on else (on,)

    def draw(self, on):
        for key, box in self.at.tags(self.controls.s)[0] if on else ():
            self.canvas.frame("k:" + key, box, TEXT, BACKGROUND, z=8, radius=3)
            self.canvas.text("t:" + key, round(box.cx), round(box.cy), key, 7.5, BACKGROUND, "center", bold=True, z=10)


__all__ = ["Plot", "About", "Carried", "ColourBar", "Track", "Panel", "Status", "Shortcuts"]
