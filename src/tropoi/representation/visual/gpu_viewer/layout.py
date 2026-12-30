"""Where everything in the window is, without a window or a GPU.

Boxes are (x, y, width, height) in pixels from the top left corner, y downwards. ``Layout`` holds
the places that depend only on the window's size; ``Layout.controls`` gives the box of every button
that can be clicked in the state shown, and ``Layout.sliders`` that of every slider. The pieces that
draw (plot, colour bar, track, panel) and the mouse read the same boxes.
"""
from __future__ import annotations

from typing import NamedTuple

from .catalog import COORDS, TWINS
from .controls import KEYS, LIMIT_MODES
from .state import DERIVED, FLUXES, ROLE_BUTTONS, STORED, SURFACE

#: the choices of the vertical coordinate and the widths of their buttons
VERTICALS = {"σ": 30, "pressure": 68, "height": 56, "depth": 52}

#: the smallest window: a map of 948 x 474 pixels, exactly 2:1, beside the panel
SMALLEST = (1360, 760)
PANEL, LEFT, TOP = 336, 62, 70
RIGHT, BELOW = 14, 216                         # beside and below the plot


class Box(NamedTuple):
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self):
        return self.x + self.w / 2

    @property
    def cy(self):
        return self.y + self.h / 2

    @property
    def right(self):
        return self.x + self.w

    @property
    def bottom(self):
        return self.y + self.h

    def holds(self, x, y, reach=0):
        return self.x - reach <= x <= self.right + reach and self.y - reach <= y <= self.bottom + reach

    def meets(self, other, gap=0):
        return (self.x < other.right + gap and other.x < self.right + gap
                and self.y < other.bottom + gap and other.y < self.bottom + gap)


def middle(x, cy, w, h):
    """The box from ``x`` on, centred on the height ``cy``."""
    return Box(x, cy - h / 2, w, h)


def chip_width(name):
    """The width of the label of a coordinate: grip, icon, name and the space around them, in any font."""
    return 42 + 7 * len(name)


class Layout:
    def __init__(self, w, h):
        if w < SMALLEST[0] or h < SMALLEST[1]:
            raise ValueError("the window needs at least {} x {} pixels".format(*SMALLEST))
        self.w, self.h = w, h
        self.px = w - PANEL                    # the panel's left edge
        ph = min(h - TOP - BELOW, (self.px - LEFT - RIGHT) // 2)
        self.plot = Box(LEFT, TOP, 2 * ph, ph)
        under = self.plot.bottom
        self.ticks_y, self.xlabel_y, self.ylabel_x = under + 13, under + 31, 8
        self.bar_y = under + 60                # limits and colour bar, their ticks below
        self.bar = Box(LEFT + 296, self.bar_y - 7, self.plot.w - 296 - 277, 14)
        self.bar_ticks_y = self.bar_y + 17
        self.strip = under + 93                # slices and track, on the panel's colour
        self.slices_y, self.track_y = under + 112, under + 152
        self.track = Box(LEFT + 344, self.track_y - 11, self.plot.w - 344 - 154, 4)
        self.status = h - 26
        self.status_y = h - 13
        x = self.px + 20                       # the panel, from the top
        self.x, self.inner = x, PANEL - 33
        self.run_y, self.quantities_y = (24, 47, 63), 97
        self.grid_y, self.band_y, self.options_y = 355, 592, 664
        self.rules = (80, 336, 577, 648)       # lines between the panel's parts
        self.cells = x + 82

    # -- places of the text ----------------------------------------------------------
    def row_y(self, c):
        """The height of coordinate ``c``'s row of roles; its value is 19 pixels below."""
        return 398 + 37 * COORDS.index(c)

    def quantity_boxes(self):
        w, out = (self.inner - 6) / 2, {}
        for col, groups in enumerate(((STORED, SURFACE), (DERIVED,))):
            y = self.quantities_y + 21
            for group in groups:
                for qid in group:
                    out["q:" + qid] = middle(self.x - 6 + col * (w + 8), y, w + 4, 21)
                    y += 21.5
                y += 21.5                      # the next group's heading
        return out

    def flux_boxes(self):
        y, out = self.rules[1] - 15, {}
        w = dict(zip((q for q, _ in FLUXES), (20, 20, 40, 20, 20, 56)))
        for start, part in ((54, FLUXES[:3]), (200, FLUXES[3:])):
            x = self.x + start
            for qid, _ in part:
                out["q:" + qid] = middle(x, y, w[qid], 19)
                x += w[qid] + 2
        return out

    def chips(self, s):
        """{coordinate: box} of the labels with an icon: an axis's, those of the slices row and the track's."""
        p, out = self.plot, {}
        for c in COORDS:
            role, w = s.role[c], chip_width(s.name(c))
            if role == "x":
                out[c] = Box(round(p.cx - w / 2), self.xlabel_y - 10, w, 20)
            elif role == "y":                  # turned: it reads upwards
                out[c] = Box(1, round(p.cy - w / 2), 20, w)
            elif c == s.track:
                out[c] = middle(LEFT + 64, self.track_y, w, 22)
            elif role != "none":
                out[c] = middle(self.slice_boxes(s)[c].x + 25, self.slices_y, w, 20)
        return out

    def places(self):
        """{place: box}: where a label can be dropped (drops.py), besides the labels of the slices row."""
        p = self.plot
        return dict(x=Box(p.x, p.bottom + 3, p.w, 42), y=Box(1, p.y, p.x - 5, p.h),
                    slices=Box(2, self.strip + 2, self.px - 4, 32),
                    track=Box(2, self.strip + 36, self.px - 4, self.status - self.strip - 38))

    def place(self, s, c, x, y):
        """The place under the pointer for the label of ``c``, or None."""
        chips = self.chips(s)
        on = next((d for d in self.others(s) if d != c and chips[d].holds(x, y)), None)
        return "on:" + on if on else next((k for k, b in self.places().items() if b.holds(x, y)), None)

    # -- what can be clicked -----------------------------------------------------------
    def others(self, s):
        """The coordinates of the slices row: every slice and reduction but the track's."""
        return [c for c in COORDS if s.role[c] in ("slice", "reduce") and c != s.track]

    def slice_boxes(self, s):
        """Where the parts of the slices row start: {coordinate: box}."""
        w = self.plot.right - 14
        n = max(len(self.others(s)), 2)
        return {c: middle(14 + k * w / n, self.slices_y, w / n - 4, 24) for k, c in enumerate(self.others(s))}

    def controls(self, s):
        """{button: box} of all that can be clicked in the state ``s``."""
        p, x, out = self.plot, self.x, {}
        out["style:contours"] = Box(p.right - 101, 14, 98, 22)
        out["style:map"] = Box(p.right - 181, 14, 78, 22)
        out["lines"] = Box(p.right - 368, 12, 176, 26)
        # limits
        at = LEFT + 3
        for mode, w in zip(LIMIT_MODES, (72, 74, 56)):
            out["limits:" + mode] = middle(at, self.bar_y, w, 21)
            at += w
        out["field:lo"] = middle(self.bar.x - 73, self.bar_y, 66, 22)
        out["field:hi"] = middle(self.bar.right + 7, self.bar_y, 66, 22)
        out["field:step"] = middle(p.right - 50, self.bar_y, 50, 22)
        # slices and track
        out.update({"chip:" + c: b for c, b in self.chips(s).items()})
        for c, b in self.slice_boxes(s).items():
            out["play:" + c] = Box(b.x, b.y + 1, 24, 22)
        y = self.track_y
        out["step_back"] = middle(LEFT - 40, y, 22, 30)
        out["play"] = middle(LEFT - 14, y, 44, 44)
        out["step_on"] = middle(LEFT + 34, y, 22, 30)
        out["slower"] = middle(self.track.right + 24, y - 13, 22, 20)
        out["faster"] = middle(p.right - 22, y - 13, 22, 20)
        out["blend"] = middle(self.track.right + 24, y + 11, 110, 20)
        # bottom line
        out["help"] = middle(self.px - 86, self.status_y, 74, 20)
        out["save"] = middle(self.px - 164, self.status_y, 72, 20)
        out["layout"] = middle(self.px - 296, self.status_y, 126, 20)
        # panel
        out["arch_prev"] = middle(x + self.inner - 88, self.run_y[0], 20, 22)
        out["arch_next"] = middle(x + self.inner - 20, self.run_y[0], 20, 22)
        out.update(self.quantity_boxes())
        out.update(self.flux_boxes())
        out["frequency"] = middle(x + 84, self.grid_y, 82, 21)
        out["domain:grid"] = middle(x + self.inner - 119, self.grid_y, 46, 21)
        out["domain:spectral"] = middle(x + self.inner - 73, self.grid_y, 70, 21)
        for c in COORDS:
            y = self.row_y(c)
            out["c:" + c] = middle(x - 6, y, 84, 21)
            for k, b in enumerate(ROLE_BUTTONS):
                out[f"r:{c}:{b}"] = middle(self.cells + 37 * k, y, 36, 20)
            if self.ranged(s, c):
                out["whole:" + c] = middle(x + self.inner - 24, y + 19, 24, 15)
                if c == "longitude":
                    out["other_side"] = middle(x + self.inner - 50, y + 19, 24, 15)
        out["whole_band"] = middle(x + self.inner - 100, self.band_y, 100, 18)
        for k, (b, w) in enumerate((("sigma", 66), ("smooth", 62), ("snap", 50), ("mass", 94))):
            out[b] = middle(x + (0, 71, 138, 193)[k], self.options_y + 26, w, 22)
        left = x + self.inner - 3 - sum(VERTICALS.values())
        for b, w in VERTICALS.items():
            out["vertical:" + b], left = middle(left, self.options_y - 1, w, 21), left + w
        if s.waves or s.periodic:
            wide = (("value:power", 60), ("value:amplitude", 146))
            left = x + 3
            for b, w in wide if s.spectral else (("value:power", 50), ("value:amplitude", 72), ("value:coherence", 72), ("value:signal", 48)):
                out[b], left = middle(left, self.options_y + 75, w, 21), left + w
            out["log"] = middle(left + 5, self.options_y + 75, x + self.inner - 3 - left - 5, 21)
        if s.periodic:
            out["whole:window"] = middle(x + self.inner - 30, self.options_y + 52, 30, 18)
            out["detrend"] = middle(x + self.inner - 86, self.options_y + 52, 54, 18)
        return out

    @staticmethod
    def ranged(s, c):
        """Coordinate ``c`` covers a range that can be set: a reduction's, or that of time or frequency on an axis."""
        r = s.role[c]
        return r not in ("none", "slice") and (c in ("time", "frequency") or r == "reduce" and s.coord(c) == c)

    def sliders(self, s):
        """{slider: box}: "track", "slider:c" for the coordinates of the grid, "band:degree" and
        "band:order", and the length of the "window" of a frequency."""
        out = {}
        if s.track is not None:
            out["track"] = self.track
        for c in COORDS:
            if s.role[c] == "slice" or self.ranged(s, c):
                out["slider:" + c] = middle(self.x + 2, self.row_y(c) + 19, 124, 4)
        for k, c in enumerate(("degree", "order")):
            out["band:" + c] = middle(self.x + 68, self.band_y + 20 + 18 * k, 180, 4)
        if s.periodic:
            out["window"] = middle(self.x + 56, self.options_y + 52, 82, 4)
        return out

    def at(self, s, x, y):
        """("button" or "slider", name) under the pointer, or (None, None)."""
        for k, b in self.controls(s).items():
            if b.holds(x, y):
                return "button", k
        near = [(abs(y - b.cy), k) for k, b in self.sliders(s).items()
                if b.x - 8 <= x <= b.right + 8 and abs(y - b.cy) <= (16 if k == "track" else 9)]
        return ("slider", min(near)[1]) if near else (None, None)

    # -- shortcuts -------------------------------------------------------------------
    def tags(self, s):
        """[(key, box)]: every shortcut beside its control, and the text for those whose control is
        not there now."""
        boxes = self.controls(s)
        control = dict(do_play="play", do_step_on="step_on", do_step_back="step_back", do_select_up="c:" + s.selected,
                       do_quantity="q:" + s.quantity, do_archive="arch_next", do_blend="blend", do_snap="snap",
                       do_limits="limits:manual", do_other_side="other_side", do_whole_range="whole:" + s.selected,
                       do_sigma_scale="sigma", do_contours="style:contours", do_lines="lines", do_smooth="smooth",
                       do_whole_band="whole_band", do_mass="mass", do_domain="domain:spectral", do_frequency="frequency", do_detrend="detrend",
                       do_vertical="vertical:pressure",
                       do_phase="value:amplitude", do_log="log", do_layout="layout", do_faster="faster",
                       do_slower="slower", do_save="save", do_help="help")
        control["do_quantity"] = next((k for k in ("q:" + s.quantity, "q:" + SHARED.get(s.quantity, "")) if k in boxes),
                                      "q:temperature")
        out, absent = [], []
        for command, name in control.items():
            key = NAMES.get(command) or next(k for k, v in KEYS.items() if v == command)
            if name in boxes:
                b = boxes[name]
                w = 10 + 8 * len(key)
                place = (b.cx - w / 2, b.bottom - 8) if name == "play" else (min(b.right - w / 2, self.w - w - 1), b.y - 9)
                out.append((key, Box(*place, w, 16)))
            else:
                absent.append(f"{key} {ABSENT[command]}")
        return out, " · ".join([*absent, "Shift+Q, A back", "Shift+←, → ten steps", "Esc quit"])


#: the button that serves two quantities (the geopotential of either model)
SHARED = dict(free_surface_geopotential="geopotential", **{t: q for q, t in TWINS.items()})
#: how a key is written on its tag, where its name will not do
NAMES = dict(do_play="Space", do_step_on="→", do_step_back="←", do_select_up="↑↓", do_faster="+", do_slower="−")
#: the shortcuts whose control comes and goes
ABSENT = dict(do_other_side="other side", do_whole_range="whole range", do_phase="phase", do_log="log scale", do_detrend="detrend")

__all__ = ["Box", "Layout", "SMALLEST", "SHARED"]
