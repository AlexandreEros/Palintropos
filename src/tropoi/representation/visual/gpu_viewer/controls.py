"""What the window's buttons, sliders and keys do, without a window or a GPU.

The view reports a click as a button's name, a key as one of ``KEYS`` and a drag as a fraction of a
slider; everything here changes only the session ``st`` (a dictionary the window, its frames and
the checks share) and the ``State`` in it. The few jobs that need the GPU or the window are asked
of ``jobs``: open_archive(i), rearrange(), set_layout(name), save(whole), toggle_help() and quit().
"""
from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np

from . import dimensions as dim
from . import drops, fewer, globe, overlays
from .catalog import QUANTITIES, unavailable
from .figures import exponent, limit_text, scaled
from .overlays import CHOICES, OPEN, CLOSED, SIDES, STREAMLINES
from .cascade import Earlier
from .state import DERIVED, FLUXES, STORED, SURFACE, here
from .surfaces import SURFACES
from .wording import found, outcome, point_text

LIMIT_MODES = ("sweep", "frame", "manual")
CARRY = 4                      # pixels a pressed label moves before it is dragged
FEW = 2                        # frequencies kept at first: on a planet with seasons and days, mostly these two
FIELDS = dict(lo="min", hi="max", step="interval")
#: pyglet's name of each key -> the command it gives (a method of Controls); Shift reverses Q and A
#: and makes a step ten times as long
KEYS = dict(SPACE="do_play", RIGHT="do_step_on", LEFT="do_step_back", UP="do_select_up", DOWN="do_select_down",
            Q="do_quantity", A="do_archive", I="do_blend", N="do_snap", K="do_limits", W="do_other_side",
            R="do_whole_range", V="do_sigma_scale", C="do_contours", O="do_lines", M="do_smooth",
            B="do_whole_band", J="do_which_lines", P="do_mass", D="do_domain", F="do_frequency", Z="do_vertical", E="do_phase", G="do_log", L="do_layout",
            PLUS="do_faster", EQUAL="do_faster", NUM_ADD="do_faster", MINUS="do_slower", NUM_SUBTRACT="do_slower",
            S="do_save", U="do_panel", T="do_detrend", H="do_help", X="do_anomaly", Y="do_fewer", ESCAPE="do_quit")
#: buttons that do what a key does
SWITCHES = dict(frequency="do_frequency", detrend="do_detrend", fewer="do_fewer", lines="do_lines", smooth="do_smooth", mass="do_mass", anomaly="do_anomaly", log="do_log", sigma="do_sigma_scale", speeds="do_sigma_scale",
                snap="do_snap", other_side="do_other_side", whole_band="do_whole_band", blend="do_blend",
                faster="do_faster", slower="do_slower", layout="do_layout", panel="do_panel", save="do_save", help="do_help")
#: what the session holds of the window itself: the open menu, the text the quantities are searched for, whether the panel is
#: unfolded, the lines of earlier times, and the globe
def session() -> dict:
    return dict(menu=None, find="", open=True, line_of="own", earlier=Earlier(), view=globe.VIEW, on_globe=True, orbit=True)


#: the keys that end the typing of a number
EDIT_KEYS = ("RETURN", "NUM_ENTER", "TAB", "ESCAPE")


class Controls:
    def __init__(self, st, jobs):
        self.st, self.jobs = st, jobs

    @property
    def s(self):
        return self.st["state"]

    def changed(self):
        """The frame being computed no longer shows the selection."""
        self.st["pending"] = None

    def blending(self):
        """Time moves between the saved states: I asks for it, and so do streamlines while they are drawn."""
        st, s = self.st, self.s
        line = overlays.of(s.quantity, st["line_of"])
        return st["interp"] or bool(st["lines"] and line is not None and line.kind == STREAMLINES and not self.no_lines())

    def no_lines(self, which=None) -> str:
        """Why the plot cannot carry the lines ``which`` (None: those chosen); empty when it can."""
        return overlays.refusal(self.s.quantity, self.s.selection(), which or self.st["line_of"], self.s.archive)

    def disp(self):
        """Display settings of the values drawn: a quantity's, or those of its spectrum (power or
        magnitude, linear or log), which have other units."""
        s = self.s
        view = (s.quantity, *((s.spec_value, s.spec_log, s.periodic) if s.waves else ("signal", s.signed) if s.signal else ()))
        view += ("anomaly",) * s.departs
        on = s.info.vertical in SURFACES
        if on:
            view += (s.info.vertical,)
        # over the whole column the change with height would hide the pattern on one surface
        mode = "frame" if on and s.quantity in ("geopotential", "density", "pressure") else "sweep"
        return self.st["disp"].setdefault(view, dict(mode=mode, manual=None, step=None, exponent=None))

    def exponent(self, lims, most):
        """The power of ten the values drawn between ``lims`` are shown in; log values have none."""
        s, d = self.s, self.disp()
        d["exponent"] = 0 if s.waves and s.spec_log and s.spec_value != "coherence" else exponent(*lims[:2], d["exponent"], most)
        return d["exponent"]

    # -- keys ------------------------------------------------------------------------
    def key(self, name, shift=False):
        """The key pyglet calls ``name``, when no number is being typed. A label being dragged goes back."""
        if self.carried() is not None:
            self.st["carry"] = None
            if name == "ESCAPE":
                return
        self.st["msg"] = ""
        if name == "ESCAPE" and self.st["menu"]:
            self.st["menu"] = None
            return
        command = KEYS.get(name)
        if command is not None:
            before = dim.parts(self.s)
            self.st["msg"] = self.told(before, getattr(self, command)(shift))
        self.changed()

    def told(self, before, said) -> str:
        """``said``, and where spectral slices that nobody has placed have started."""
        return "; ".join(filter(None, (said, dim.first_places(self.s, before))))

    def do_play(self, shift):
        return self.s.toggle_play()

    def do_step_on(self, shift, n=1):
        s = self.s
        if s.scalar(s.selected):
            s.step(s.selected, n * (10 if shift else 1), self.blending())

    def do_step_back(self, shift):
        self.do_step_on(shift, -1)

    def do_select_down(self, shift, n=1):
        s = self.s
        cs = s.coords()
        s.selected = cs[((cs.index(s.selected) if s.selected in cs else 0) + n) % len(cs)]

    def do_select_up(self, shift):
        self.do_select_down(shift, -1)

    def do_quantity(self, shift):
        s = self.s
        qs = [q.id for q in s.quantities()]
        return self.show_quantity(qs[(qs.index(s.quantity) + (-1 if shift else 1)) % len(qs)])

    def do_archive(self, shift):
        self.jobs.open_archive(self.st["archive"] + (-1 if shift else 1))
        return self.st["msg"]

    def do_blend(self, shift):
        self.st["interp"] = not self.st["interp"]

    def do_snap(self, shift):
        self.s.snap = not self.s.snap

    def do_limits(self, shift):
        return self.set_mode(LIMIT_MODES[(LIMIT_MODES.index(self.disp()["mode"]) + 1) % 3])

    def do_other_side(self, shift):
        """Swap the ends of a longitude range: day side <-> night side."""
        if self.s.role["longitude"] != "reduce":
            return "W swaps the ends of a longitude range: give longitude mean, min or max"
        self.s.rng["longitude"].reverse()

    def do_whole_range(self, shift):
        self.whole_range(self.s.selected)

    def whole_range(self, c):
        s = self.s
        if c == "time":
            s.trange = [0, s.info.times.size - 1]
        else:
            s.rng[c] = s.full_ranges()[c]

    def do_sigma_scale(self, shift):
        kind = "wave_scale" if self.s.dispersion else "sigma_scale"
        setattr(self.s, kind, "log" if getattr(self.s, kind) == "linear" else "linear")

    def do_vertical(self, shift):
        """The next vertical coordinate the plot can have."""
        choices = self.s.vertical_choices()
        if len(choices) < 2:
            return self.set_vertical("pressure")
        return self.set_vertical(choices[(choices.index(self.s.info.vertical) + 1) % len(choices)])

    def set_vertical(self, kind):
        if not self.s.not_on(kind):
            if not self.jobs.ready():          # learning reads the GPU, which would block the window
                return "the GPU has not finished the last frame: choose it again when it has"
            self.s.learn(kind, self.jobs)
        return self.s.set_vertical(kind)

    def do_contours(self, shift):
        self.st["style"] = "contours" if self.st["style"] == "map" else "map"

    def do_lines(self, shift):
        self.st["lines"] = not self.st["lines"]
        if not self.st["lines"]:
            return ""
        why = self.no_lines()
        return why + ("; J chooses others" if why and any(not self.no_lines(w) for w in CHOICES) else "")

    def do_which_lines(self, shift):
        """The next lines this plot can carry; the first press shows them."""
        st = self.st
        every = [w for w in ("own", *CHOICES) if not self.no_lines(w)]
        if not every:
            return self.no_lines("flow")
        at = every.index(st["line_of"]) if st["line_of"] in every else -1
        if st["lines"] or at < 0:
            at = (at + (-1 if shift else 1)) % len(every)
        return self.set_lines(every[at])

    def set_lines(self, which):
        self.st["lines"], self.st["line_of"] = True, which
        return self.no_lines()

    def set_side(self, c, which):
        """Close an open side of the plane of a streamfunction, or open a closed one."""
        s = self.s
        s.sides[c][which] = OPEN if s.side(c, which) == CLOSED else CLOSED
        return f"{SIDES[c][which]}: " + ("open, the flow is free to cross" if s.sides[c][which] == OPEN else "closed, no solenoidal flow crosses")

    def do_smooth(self, shift):
        self.st["smooth"] = not self.st["smooth"]

    def do_whole_band(self, shift):
        self.s.band = self.s.full_band()

    def do_mass(self, shift):
        s = self.s
        s.mass = not s.mass
        if not s.mass:
            return ""
        if not (s.info.solver == "pe" and "ln_ps" in s.info.fields):
            s.mass = False
            return "pₛ weights need a primitive-equation archive with ln pₛ"
        if not s.mass_applies():
            return "pₛ weights: on; they apply to latitude and longitude means of a σ-level quantity"
        if s.role["time"] == "reduce" and s.op["time"] == "mean":
            return "pₛ weights with a time mean synthesise every saved state on every native longitude: slow"

    def do_anomaly(self, shift):
        """The quantity less its mean round each parallel, or the quantity itself."""
        s = self.s
        why = s.no_anomaly()
        return f"{s.q.name}: {why}" if why else s.set_anomaly(not s.anomaly)

    def do_domain(self, shift):
        msg = self.s.set_domain("grid" if self.s.directed else "spectral")
        self.jobs.rearrange()
        return msg

    def do_frequency(self, shift):
        s = self.s
        return s.set_frequency(not s.periodic)

    def do_detrend(self, shift):
        """Windows as they are, or less their mean and line of best fit."""
        s = self.s
        if not s.periodic:
            return "a mean and a trend are removed from windows of oscillations in time (F)"
        s.detrend = not s.detrend

    def do_fewer(self, shift):
        """The run rebuilt from its strongest frequencies, or the saved states."""
        s = self.s
        if s.kept is not None:
            s.kept = None
            return ""
        return self.keep_few(("count", FEW))

    def keep_few(self, asked):
        """Rebuild the run from so many frequencies, ("count", n) or ("share", f), once they are ranked."""
        s = self.s
        if why := fewer.refusal(s.archive):
            return f"fewer frequencies: {why}"
        s.kept, self.st["asked"] = 1, asked
        if s.ranking is None:
            self.jobs.rank()
            return ""
        return self.ranked()

    def ranked(self):
        """The ranking is there: keep what was asked for."""
        s, (kind, v) = self.s, self.st["asked"]
        if s.kept is not None:
            s.kept = min(max(round(v * s.ranking.most), 1) if kind == "share" else v, s.ranking.most)
            self.changed()
        return ""

    def do_phase(self, shift):
        """The next value; with shift the signal, and back to the amplitudes it is made of."""
        s = self.s
        if shift and s.periodic and not s.directed:
            return self.set_value("amplitude" if s.signal else "signal")
        values = ("power", "amplitude", "coherence")[:3 if s.periodic and not s.directed else 2]
        at = values.index(s.spec_value) if s.spec_value in values else 0
        return self.set_value(values[(at + 1) % len(values)])

    def do_log(self, shift):
        self.s.spec_log = not self.s.spec_log

    def do_panel(self, shift):
        """Fold the planet and the coordinates away, or show them again."""
        self.st["open"] = not self.st["open"]

    def do_layout(self, shift):
        self.st["layout"] = "rearranged" if self.st["layout"] == "strided" else "strided"
        self.jobs.set_layout(self.st["layout"])

    def do_faster(self, shift, by=1.5):
        self.st["speed"][self.s.track or self.s.selected] *= by

    def do_slower(self, shift):
        self.do_faster(shift, 1 / 1.5)

    def do_save(self, shift):
        """The plot as an image for a page; Shift: the whole window as it is."""
        return self.jobs.save(shift) or "saving it when the GPU has finished the last frame"

    def do_help(self, shift):
        self.jobs.toggle_help()

    def do_quit(self, shift):
        self.jobs.quit()

    # -- buttons ---------------------------------------------------------------------
    def click(self, k):
        """The button ``k`` of the panel."""
        self.st["msg"] = ""
        self.commit()                          # leaving a number field applies it
        if k is not None:
            before = dim.parts(self.s)
            self.st["msg"] = self.told(before, self._click(k)) or self.st["msg"]
        self.changed()

    def _click(self, k):
        s, (kind, _, what) = self.s, k.partition(":")
        if kind in ("arch_prev", "arch_next"):
            return self.do_archive(kind == "arch_prev")
        if kind == "q":
            self.st["menu"] = None
            return self.show_quantity(what)
        if kind == "menu":
            return self.open_menu(what)
        if kind in ("c", "chip"):              # one of the eight, in the panel; or the label of a slot
            c = what if kind == "c" else s.coord(what)
            if dim.part(s, c) == dim.NONE:
                return dim.allowed(s, c, "x")[1]
            if dim.slot(s, c) and s.role[dim.slot(s, c)] != "none":
                s.selected = dim.slot(s, c)
            return self.open_menu("at:" + c)
        elif kind == "e":                      # a role for one of the eight
            return self.with_domain(lambda: dim.assign(s, *what.split(":")))
        elif kind == "swap":
            return self.with_domain(lambda: dim.exchange(s, what))
        elif kind == "clock":
            s.clock = s.clock.using(what)
        elif kind == "every":
            spec = self.st["earlier"]
            self.st["earlier"] = replace(spec, unit=what, every=spec.every or 1.0)
        elif kind == "earlier":
            spec = self.st["earlier"]
            self.st["earlier"] = replace(spec, on=not spec.on) if what == "on" else replace(spec, mean=what == "mean")
        elif kind in ("on_globe", "orbit"):
            self.st[kind] = not self.st[kind]
        elif kind == "turn_back":
            self.st["view"] = globe.VIEW
        elif kind == "r":
            return s.set_role(*what.split(":"))
        elif kind == "play":                   # a slice of the slices row, or the track's
            return s.toggle_play(what or s.base)
        elif kind in ("step_on", "step_back"):
            if s.base is not None and s.scalar(s.base):
                s.step(s.base, 1 if kind == "step_on" else -1, self.blending())
        elif k == "whole:kept":
            s.kept = None
        elif k == "whole:window":
            s.window = None
        elif what in s.band:                   # all degrees, or all orders
            s.band[what] = s.full_band()[what]
        elif kind == "whole":
            self.whole_range(what)
        elif kind == "vertical":
            return self.set_vertical(what)
        elif kind == "domain":
            if what != s.domain:
                return self.do_domain(False)
        elif kind == "which":
            return self.set_lines(what)
        elif kind == "side":
            c, _, k = what.partition(":")
            return self.set_side(c, int(k))
        elif kind == "style":
            self.st["style"] = what
        elif kind == "value":
            return self.set_value(what)
        elif kind == "limits":
            return self.set_mode(what)
        elif kind == "field":
            self.begin_edit(what)
        else:                                  # the same command as a key
            return getattr(self, SWITCHES[kind])(False)

    def with_domain(self, change):
        """Do ``change``, which may show coefficients in place of a grid."""
        was, before = self.s.playing, self.s.domain
        msg = change()
        if self.s.domain != before:
            self.jobs.rearrange()
        return msg or self.s.handover(was)

    def open_menu(self, name):
        """Open a menu, or close it where it is open; the one of the quantities starts with a search."""
        st = self.st
        st["menu"] = None if st["menu"] == name else name
        if st["menu"] == "quantity":
            st["find"], st["edit"] = "", ("find", "")

    def outside(self):
        """The pointer is pressed beside the open menu: it closes."""
        if self.st["menu"] and self.st["edit"] is not None:
            self.commit()
        self.st["menu"] = None

    def show_quantity(self, qid):
        s = self.s
        qid = here(s.archive, qid)
        if qid not in {q.id for q in s.quantities()}:
            return f"{QUANTITIES[qid].name}: {self.why_not(qid)}"
        msg = s.set_quantity(qid)
        self.jobs.rearrange()
        return msg

    def why_not(self, qid):
        """Why the run shown cannot give a quantity in the current domain."""
        s = self.s
        return s.directed and s.without_waves(qid) or unavailable(s.archive, qid)

    def set_value(self, v):
        """Power, magnitude and phase, coherence, or the signal; reductions these cannot take become means, axes or slices."""
        s = self.s
        if not s.waves and not s.periodic:
            return "power and phase are of a spectrum (D) or of oscillations in time (F): choose one first"
        if v == "amplitude" and s.directed and s.quantity == "kinetic_energy":
            return "kinetic energy has no phase: it is a sum of squares"
        s.spec_value = v
        changed = s.settle()
        if v == "coherence":
            return f"coherence with {point_text(s)}: click the plot to choose another point"
        if v == "signal":
            s.selected = s.track or s.selected
            return "" if s.limited("frequency") else "every period, which is the field itself: choose some with the ends of the range under frequency"
        return "magnitude and phase: the only reductions of a complex number are means" if changed else ""

    def place(self, lat, lon):
        """Click the globe: slices of latitude and longitude, or the point coherence is with, go there."""
        s = self.s
        if s.spectral:
            self.st["msg"] = "a harmonic is everywhere on the sphere: it has no place to choose"
        elif s.periodic and s.spec_value == "coherence":
            s.reference.update(latitude=lat, longitude=lon)
            self.st["msg"] = f"coherence with {point_text(s)}"
        else:
            there = [c for c in ("latitude", "longitude") if s.role[c] == "slice" and s.coord(c) == c]
            for c, v in (("latitude", lat), ("longitude", lon)):
                if c in there:
                    s.value[c] = float(v)
            self.st["msg"] = "" if there else "a click on the globe moves slices of latitude and longitude: there are none"
        self.changed()

    def turn(self, dx, dy):
        """Drag the globe by (dx, dy) degrees."""
        lat, lon = self.st["view"]
        self.st["view"] = min(max(lat + dy, -90.0), 90.0), (lon - dx + 180) % 360 - 180

    def point(self, fx, fy):
        """Click the plot at these fractions of its width and height, from the lower left: with coherence, its
        point goes there, and to the slices of the coordinates the plot does not have."""
        s, lay = self.s, self.st.get("lay")
        if not (s.periodic and s.spec_value == "coherence") or lay is None:
            return
        at = {c: s.value[c] for c in ("latitude", "longitude", "vertical")}
        for a, f in (("x", fx), ("y", fy)):
            spec = lay[a]
            if spec is None or spec["coordinate"] not in at:
                continue
            d0, d1 = spec["range"]
            d = d0 + f * (d1 - d0)
            if spec["coordinate"] == "vertical":
                d = float(spec["positions"][np.argmin(np.abs(spec["display"] - d))])
            at[spec["coordinate"]] = float(d)
        s.reference = at
        self.st["msg"] = f"coherence with {point_text(s)}"
        self.changed()

    # -- limits and interval ---------------------------------------------------------
    def set_mode(self, mode):
        """Limits of the current quantity; manual starts from the limits on screen."""
        st, d = self.st, self.disp()
        if mode == "manual" and d["manual"] is None:
            lims = st.get("last_lims")
            if st.get("last_kind") == "value" or not lims or not lims[1] > lims[0]:
                return "no limits on screen to start from: type min and max"
            d["manual"] = tuple(float(f"{v:.4g}") for v in lims[:2])
            if not d["manual"][1] > d["manual"][0]:
                d["manual"] = tuple(lims[:2])
        d["mode"] = mode

    def begin_edit(self, f):
        if f == "find":
            self.st["edit"] = "find", self.st["find"]
            return
        if f in ("count", "every"):
            self.st["edit"] = f, ""
            return
        d = self.disp()
        v = d["step"] if f == "step" else d["manual"][f == "hi"] if d["mode"] == "manual" else None
        self.st["edit"] = (f, "" if v is None else f"{scaled(v, d['exponent'] or 0):g}")

    def type(self, text):
        if self.st["edit"] is not None:
            f, old = self.st["edit"]
            if f == "find":
                self.st["find"] = (old + "".join(ch for ch in text if ch.isprintable()))[:40]
                self.st["edit"] = f, self.st["find"]
                return
            new = "".join(ch for ch in text.replace("−", "-").replace(",", ".") if ch in "0123456789.+-eE")
            self.st["edit"] = (f, (old + new)[:14])
            self.changed()

    def backspace(self):
        if self.st["edit"] is not None:
            self.st["edit"] = (self.st["edit"][0], self.st["edit"][1][:-1])
            if self.st["edit"][0] == "find":
                self.st["find"] = self.st["edit"][1]
                return
            self.changed()

    def end_edit(self, name):
        """Enter applies the number being typed, Tab applies it and goes to the next field, Escape
        leaves it; the other keys only type."""
        self.st["msg"] = ""
        f = self.st["edit"][0]
        if f == "find" and name in EDIT_KEYS:  # Enter takes the first quantity found
            self.st["edit"], text = None, self.st["find"]
            if name != "ESCAPE" and text.strip():
                there = {q.id for q in self.s.quantities()}
                first = next((q for q in (*STORED, *SURFACE, *DERIVED, *(q for q, _ in FLUXES)) if here(self.s.archive, q) in there
                              and (found(here(self.s.archive, q), text) or found(q, text))), None)
                self.st["msg"] = f"no quantity of this run is called {text!r}" if first is None else self.show_quantity(first)
            self.st["menu"] = None
        elif name in EDIT_KEYS and name != "ESCAPE":
            self.commit()
            if name == "TAB":
                names = ["count", "every"] if f in ("count", "every") else ["lo", "hi"] if self.st["menu"] != "limits" else list(FIELDS)
                self.begin_edit(names[(names.index(f) + 1) % len(names)])
        elif name == "ESCAPE":
            self.st["edit"] = None
        self.changed()

    def commit(self):
        """Apply the field being typed; empty returns it to automatic."""
        st = self.st
        if st["edit"] is None:
            return
        f, text = st["edit"]
        st["edit"] = None
        if f == "find":
            return
        d = self.disp()
        e = d["exponent"] or 0                 # typed in the unit shown
        try:
            v = float(text) if text.strip() else None
            if v is not None and not math.isfinite(v):
                raise ValueError
        except ValueError:
            st["msg"] = f"{text!r} is not a number"
            return
        if f in ("count", "every"):
            if v is None:
                return
            if v <= 0 or f == "count" and (v != int(v) or v > Earlier.MOST):
                st["msg"] = f"the number of lines is a whole one, up to {Earlier.MOST}" if f == "count" else "the time between lines must be positive"
                return
            st["earlier"] = replace(st["earlier"], count=int(v)) if f == "count" else replace(
                st["earlier"], every=v, unit=self.s.clock.using(st["earlier"].unit).unit.id)
        elif f == "step":
            if v is not None and v <= 0:
                st["msg"] = "the contour interval must be positive"
                return
            d["step"] = None if v is None else scaled(v, -e)
        elif v is None:
            if d["mode"] == "manual":
                d["mode"], d["manual"] = "sweep", None
        else:
            v = scaled(v, -e)
            before = d["manual"] if d["mode"] == "manual" else (st.get("last_lims") or (0.0, 1.0))[:2]
            now = (v, before[1]) if f == "lo" else (before[0], v)
            if not now[1] > now[0]:            # moving to another range: keep the span
                span = before[1] - before[0]
                now = (v, v + span) if f == "lo" else (v - span, v)
                st["msg"] = f"limits set to {limit_text(now[0], e)} – {limit_text(now[1], e)}: the maximum must exceed the minimum"
            d["manual"], d["mode"] = now, "manual"

    def held(self, c):
        """Coordinate ``c`` is being dragged: playback waits."""
        return self.st["drag"] == "slider:" + c or self.st["drag"] == "track" and c == self.s.base

    # -- labels ----------------------------------------------------------------------
    def lift(self, button, x, y):
        """Press the label or name of a coordinate (``button``): it may become a drag."""
        if self.st["edit"] is not None:
            self.click(None)
        kind, _, c = button.partition(":")
        if kind == "c" and dim.slot(self.s, c):          # by the slot its roles are kept in; one at rest by its own name
            c = dim.slot(self.s, c)
        self.st["carry"] = dict(button=button, c=c, start=(x, y), at=(x, y), moving=False,
                                place=None, after=None, text="")

    def carried(self):
        """The drag of a label under way, or None."""
        carry = self.st["carry"]
        return carry if carry is not None and carry["moving"] else None

    def carry(self, x, y, place):
        """The pointer has moved to (x, y), over ``place``; what a drop would give is tried on a copy."""
        carry = self.st["carry"]
        if carry is None or carry["c"] == "vertical" and self.s.role["vertical"] == "none":
            return
        carry["at"] = x, y
        first = not carry["moving"]
        if first and math.dist(carry["start"], carry["at"]) < CARRY:
            return
        carry["moving"] = True
        if first or place != carry["place"]:
            after, why = drops.rehearse(self.s, carry["c"], place) if place else (None, "")
            carry.update(place=place, after=after, refused=why, text=why or (
                outcome(self.s, after) if after else
                f"Drop {self.called(carry['c'])} on an axis, on the timeline or among the slices"))

    def called(self, c) -> str:
        """The name of a slot, or of a coordinate at rest."""
        return self.s.name(c) if c in self.s.role else dim.name(self.s, c)

    def let_go(self):
        """Release: a press that has not moved selects the coordinate, a drag drops it."""
        carry, self.st["carry"] = self.st["carry"], None
        if carry is None:
            return
        if not carry["moving"]:
            self.click(carry["button"])
        elif carry["after"] is not None:
            before = self.s.domain
            self.st["msg"] = drops.follow(self.s, drops.clicks(self.s, carry["c"], carry["place"]))[1]
            if self.s.domain != before:
                self.jobs.rearrange()
            self.changed()
        elif carry["refused"]:
            self.st["msg"] = carry["refused"]

    # -- sliders ---------------------------------------------------------------------
    def grab(self, target, f):
        """Press a slider ("track", "slider:time", "band:degree") at the fraction ``f`` of its length."""
        self.st["drag"], self.st["knob"] = target, None
        kind, _, c = target.partition(":")
        if kind == "slider" and self.s.scalar(c):
            self.s.selected = c
        self.drag(f)

    def drag(self, f):
        st, s = self.st, self.s
        if st["drag"] is None:
            return
        kind, _, c = st["drag"].partition(":")
        if kind == "window":
            s.set_window(f)
            st["sweep_due"] = time.perf_counter() + 0.2
            return self.changed()
        if kind == "kept":
            s.set_kept(f)
            return self.changed()
        c = c or s.base                        # the timeline's own slider
        if c is None:
            return

        def nearer(a, b):                      # which end of a range follows the pointer
            return 0 if abs(f - a) <= abs(f - b) else 1

        def band():
            return (v / max(s.info.l_max, 1) for v in s.band[c])

        if kind == "band":
            if st.get("knob") is None:
                st["knob"] = nearer(*band())
            s.set_band(c, st["knob"], f)
            st["knob"] = nearer(*band())
        elif s.scalar(c):
            s.set_frac(c, f, self.blending())
            st["sweep_due"] = time.perf_counter() + 0.2
        elif s.ranged(c):
            if st.get("knob") is None:         # the nearer end moves for the whole drag
                st["knob"] = nearer(*s.range_fracs(c))
            s.set_range(c, st["knob"], f)
            if c != "longitude":               # ends kept in order: follow the moved one
                st["knob"] = nearer(*s.range_fracs(c))
        self.changed()

    def release(self):
        self.st["drag"] = self.st["knob"] = None
        self.st["sweep_due"] = 0.0

    def wheel(self, n):
        s = self.s
        if s.scalar(s.selected):
            s.step(s.selected, n, self.blending())
            self.st["sweep_due"] = time.perf_counter() + 0.2
        self.changed()


__all__ = ["Controls", "session", "KEYS", "EDIT_KEYS", "LIMIT_MODES", "FIELDS"]
