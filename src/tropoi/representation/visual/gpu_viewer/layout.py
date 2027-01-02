"""Where everything in the window is, without a window or a GPU.

Boxes are (x, y, width, height) in pixels from the top left corner, y downwards. The plot has the middle; above it are
the quantity and what is shown of it, beside it its colours, below it a row for each slice and, lowest, the timeline. At
the right, unless it is folded away, are the planet and the eight coordinates. ``Layout.arrange`` finds the places for a
state: a map is 2:1, other plots fill the room, and the rows take what they need. ``controls`` gives the box of every
button that can be clicked and ``sliders`` that of every slider; what a menu holds is in menus.py. The pieces that draw and
the mouse read the same boxes.
"""
from __future__ import annotations

from typing import NamedTuple

from . import cascade
from . import dimensions as dim
from .catalog import COORDS
from .controls import KEYS

#: the smallest window
SMALLEST = (1360, 760)
EDGE, PANEL, TOP = 16, 352, 98                 # around everything; the panel's width; the plot's top
LEFT, BELOW, BESIDE = 78, 62, 102              # room beside the plot for its axis, below it, and for its colours
ROW, BASE, BOTTOM = 37, 86, 37                 # a row of a slice, the timeline and the last line
CELL = (145, 30, 34)                           # a coordinate of the panel: width, height, distance of the rows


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


def is_map(s) -> bool:
    return not s.directed and s.role["longitude"] == "x" and s.role["latitude"] == "y" and not (s.cut("longitude") or s.cut("latitude"))


class Layout:
    def __init__(self, w, h):
        if w < SMALLEST[0] or h < SMALLEST[1]:
            raise ValueError("the window needs at least {} x {} pixels".format(*SMALLEST))
        self.w, self.h = w, h
        self.status = h - BOTTOM
        self.status_y = h - BOTTOM / 2
        self.track_y = self.status - 47
        self.track = Box(520, self.track_y - 3, w - 154 - 520, 4)
        self.selector = Box(EDGE, 26, 272, 38)
        self.heading, self.about_y = 304, 82
        self.arrange()

    def arrange(self, s=None, open=True):
        """Find the places for the state ``s`` (without one, a map) and the panel, ``open`` or folded away."""
        self.open = open
        self.px = self.w - EDGE - PANEL if open else self.w - EDGE + 10
        self.strip = self.status - BASE - ROW * (1 if s is None else self.rows(s) + self.kept(s))
        room = Box(LEFT, TOP, self.px - BESIDE - LEFT, self.strip - BELOW - TOP)
        if s is None or is_map(s):
            ph = int(min(room.h, room.w // 2))
            self.plot = Box(LEFT + (room.w - 2 * ph) // 2, TOP + (room.h - ph) // 2, 2 * ph, ph)
        else:
            self.plot = room
        p = self.plot
        self.ticks_y, self.xlabel_y, self.ylabel_x = p.bottom + 13, p.bottom + 34, p.x - 74
        self.bar = Box(p.right + 18, p.y + 32, 17, p.h - 64)
        self.panel = Box(self.px, 72, PANEL, self.strip - 82)
        self._planet()
        return self

    def _planet(self):
        """The parts of the panel: the globe, the orbit, and the eight coordinates below them."""
        p, (w, h, step) = self.panel, CELL
        first = p.bottom - 12 - 4 * step + (step - h)
        self.cells = {}
        for k, (a, b) in enumerate(dim.PARTNERS.items()):
            self.cells[a] = Box(p.x + 13, first + k * step, w, h)
            self.cells[b] = Box(p.right - 13 - w, first + k * step, w, h)
        self.heads_y = first - 12
        room = Box(p.x + 12, p.y + 46, p.w - 24, first - 24 - p.y - 46)
        if room.h >= 330:                      # the orbit below the globe, or beside it
            size = int(min(room.w, room.h - 92))
            self.globe = Box(round(p.cx - size / 2), room.y + (room.h - 84 - size) // 2, size, size)
            self.orbit = Box(p.x + 14, room.bottom - 80, 72, 72)
            self.sky = Box(p.x + 104, room.bottom - 78, p.w - 118, 68)
        else:
            size = int(min(204, room.h))
            self.globe = Box(p.x + 8, room.y + (room.h - size) // 2, size, size)
            self.orbit = Box(self.globe.right + 18, room.cy - 86, 72, 72)
            self.sky = Box(self.globe.right + 14, room.cy + 2, p.right - self.globe.right - 24, 68)

    # -- the rows below the plot -------------------------------------------------------
    def others(self, s):
        """The coordinates with a row above the timeline: every slice and reduction but the lowest one's."""
        return [c for c in COORDS if s.role[c] in ("slice", "reduce") and c != s.base]

    def rows(self, s) -> int:
        return min(max(len(self.others(s)), 1), 2)

    def slice_boxes(self, s):
        """The rows of the slices: {coordinate: box}, two beside each other where there are more than two."""
        cs, rows, above = self.others(s), self.rows(s), self.kept(s)
        columns = max(-(-len(cs) // rows), 1)
        w = (self.w - 2 * EDGE + 24) / columns
        return {c: middle(EDGE + k % columns * w, self.track_y - 48 - ROW * (rows - 1 - k // columns + above), w - 24, 34)
                for k, c in enumerate(cs)}

    @staticmethod
    def kept(s) -> bool:
        """There is a row, the lowest, for how many frequencies the run is rebuilt from."""
        return s.kept is not None

    def kept_box(self):
        return middle(EDGE, self.track_y - 48, self.w - 2 * EDGE, 34)

    # -- labels ----------------------------------------------------------------------
    def chips(self, s):
        """{coordinate: box} of the labels with an icon: an axis's, those of the rows and the timeline's."""
        p, out, rows = self.plot, {}, self.slice_boxes(s)
        for c in COORDS:
            role, w = s.role[c], chip_width(s.name(c))
            if role == "x":
                out[c] = Box(round(p.cx - w / 2), self.xlabel_y - 12, w, 24)
            elif role == "y":                  # turned: it reads upwards
                out[c] = Box(self.ylabel_x, round(p.cy - w / 2), 24, w)
            elif c == s.base:
                out[c] = middle(136, self.track_y, w, 24)
            elif role != "none":
                out[c] = middle(rows[c].x + 38, rows[c].cy, w, 24)
        return out

    def places(self):
        """{place: box}: where a label can be dropped (drops.py), besides the labels of the rows."""
        p = self.plot
        return dict(x=Box(p.x, p.bottom + 3, p.w, 56), y=Box(self.ylabel_x - 3, p.y, 72, p.h),
                    slices=Box(2, self.strip + 2, self.w - 4, self.status - BASE - self.strip + 2),
                    track=Box(2, self.status - BASE + 6, self.w - 4, BASE - 8))

    def place(self, s, c, x, y):
        """The place under the pointer for the label of ``c``, or None."""
        chips = self.chips(s)
        on = next((d for d in self.others(s) if d != c and chips[d].holds(x, y)), None)
        return "on:" + on if on else next((k for k, b in self.places().items() if b.holds(x, y)), None)

    def whence(self, s, c):
        """Where the label or name of ``c`` is that a drag starts from."""
        return self.chips(s).get(c) or self.cells[c]

    # -- what can be clicked -----------------------------------------------------------
    def header(self, s):
        """The buttons above the plot, from the right."""
        right, out = self.w - EDGE, {}

        def put(name, w, gap=8):
            nonlocal right
            out[name] = middle(right - w, 50, w, 28)
            right -= w + gap

        put("panel", 63, 14)
        put("arch_next", 28, 31)
        put("arch_prev", 28, 6)
        put("menu:run", 130)
        put("menu:limits", 134)
        if "x" in s.role.values() and "y" in s.role.values():
            put("style:contours", 80, 0)
            put("style:map", 86)
        if s.waves or s.periodic:
            put("menu:shows", 152)
        else:
            put("menu:lines", 24, 0)
            put("lines", 152)
        if self.earlier(s):
            put("menu:earlier", 180)
        return out

    @staticmethod
    def earlier(s) -> bool:
        """The plot is the energy by degree at one time, which can have earlier ones behind it."""
        return s.role["time"] == "slice" and cascade.shown(s.selection())

    def controls(self, s):
        """{button: box} of all that can be clicked in the state ``s`` while no menu is open."""
        p, out = self.plot, self.header(s)
        out["menu:quantity"] = self.selector
        out["field:hi"] = Box(self.bar.x, p.y, 74, 24)
        out["field:lo"] = Box(self.bar.x, p.bottom - 24, 74, 24)
        out.update({"chip:" + c: b for c, b in self.chips(s).items()})
        snap = False
        for c, b in self.slice_boxes(s).items():
            if s.role[c] == "slice":
                out["play:" + c] = middle(b.x, b.cy, 28, 28)
                if c in ("vertical", "frequency") and not snap:
                    snap, out["snap"] = True, middle(b.right - 54, b.cy, 54, 26)
            else:
                out["whole:" + self.ranged_name(s, c)] = middle(b.right - 40, b.cy, 40, 26)
                if c == "longitude" and s.coord(c) == c:
                    out["other_side"] = middle(b.right - 80, b.cy, 34, 26)
        y, k = self.track_y, s.base
        out["step_back"] = middle(16, y, 28, 28)
        out["play"] = middle(48, y, 44, 44)
        out["step_on"] = middle(96, y, 28, 28)
        if k == "time":
            out["menu:clock"] = middle(252, y + 13, 104, 22)
        out["slower"] = middle(self.w - EDGE - 126, y - 14, 28, 26)
        out["faster"] = middle(self.w - EDGE - 28, y - 14, 28, 26)
        if k is not None and s.role[k] == "reduce":
            out["whole:" + self.ranged_name(s, k)] = middle(self.w - EDGE - 126, y + 16, 126, 24)
        else:
            out["blend"] = middle(self.w - EDGE - 126, y + 16, 126, 24)
        out["help"] = middle(self.w - EDGE - 84, self.status_y, 84, 26)
        out["save"] = middle(self.w - EDGE - 178, self.status_y, 86, 26)
        out["layout"] = middle(self.w - EDGE - 322, self.status_y, 136, 26)
        out["fewer"] = middle(self.w - EDGE - 478, self.status_y, 148, 26)
        if self.kept(s):
            out["whole:kept"] = middle(self.w - EDGE - 40, self.kept_box().cy, 40, 26)
        if self.open:
            q = self.panel
            out["orbit"] = Box(q.right - 60, q.y + 12, 48, 28)
            out["turn_back"] = Box(q.right - 94, q.y + 12, 28, 28)
            out["on_globe"] = Box(q.right - 148, q.y + 12, 48, 28)
            for c, b in self.cells.items():
                out["c:" + c] = b
            for a in dim.PHYSICAL:
                b = self.cells[a]
                out["swap:" + a] = Box(b.right + 2, b.y, self.cells[dim.PARTNERS[a]].x - b.right - 4, b.h)
        return out

    @staticmethod
    def ranged_name(s, c) -> str:
        """The range of the slot ``c``: over degree or order it is the band of coefficients."""
        return s.coord(c)

    @staticmethod
    def ranged(s, c):
        """Coordinate ``c`` covers a range that can be set (state.State.ranged)."""
        return s.ranged(c)

    def sliders(self, s):
        """{slider: box}: the "track" of the timeline, and "slider:c", or "band:degree" and "band:order", of the rows."""
        out = {"track": self.track} if s.base is not None else {}
        for c, b in self.slice_boxes(s).items():
            reduced = s.role[c] == "reduce"
            end = 94 if reduced and s.coord(c) == "longitude" else 68
            name = "band:" + s.coord(c) if reduced and s.coord(c) != c else "slider:" + c
            out[name] = middle(b.x + 330, b.cy, b.w - 330 - end, 4)
        if self.kept(s) and s.ranking is not None:
            b = self.kept_box()
            out["kept"] = middle(b.x + 330, b.cy, b.w - 330 - 348, 4)
        return out

    def at(self, s, x, y, sheet=None):
        """("button" or "slider", name) under the pointer, ("menu", None) on the open menu ``sheet`` beside its parts,
        ("globe", None), or (None, None)."""
        inside = sheet is not None and sheet.box.holds(x, y)
        buttons, sliders = (sheet.buttons, sheet.sliders) if inside else (self.controls(s), self.sliders(s))
        for k, b in buttons.items():
            if b.holds(x, y):
                return "button", k
        near = [(abs(y - b.cy), k) for k, b in sliders.items()
                if b.x - 8 <= x <= b.right + 8 and abs(y - b.cy) <= (16 if k == "track" else 12)]
        if near:
            return "slider", min(near)[1]
        return ("menu", None) if inside else ("globe", None) if self.open and self.globe.holds(x, y) else (None, None)

    # -- shortcuts -------------------------------------------------------------------
    def tags(self, s):
        """([(key, box)], [(key, what it does)]): the shortcuts whose control is in sight, beside it, and the others."""
        boxes = self.controls(s)
        control = dict(do_play="play", do_step_on="step_on", do_step_back="step_back", do_quantity="menu:quantity", do_archive="arch_next",
                       do_blend="blend", do_fewer="fewer", do_snap="snap", do_limits="menu:limits", do_other_side="other_side", do_contours="style:contours",
                       do_lines="lines", do_which_lines="menu:lines", do_phase="menu:shows", do_layout="layout", do_faster="faster", do_slower="slower",
                       do_save="save", do_help="help", do_panel="panel", do_frequency="swap:time")
        near, rest = [], []
        for command, what in WHAT.items():
            key = NAMES.get(command) or next(k for k, v in KEYS.items() if v == command)
            b = boxes.get(control.get(command))
            if b is None:
                rest.append((key, what))
                continue
            w = 10 + 8 * len(key)
            near.append((key, Box(b.cx - w / 2, b.bottom - 8, w, 16) if command == "do_play" else
                         Box(min(b.right - w / 2, self.w - w - 1), b.y - 9, w, 16)))
        return near, rest + MORE


#: what each shortcut does
WHAT = dict(do_play="play or pause", do_step_on="a step on", do_step_back="a step back", do_select_up="select a coordinate",
            do_quantity="next quantity", do_archive="next run", do_blend="blend saved states", do_snap="snap to native values",
            do_limits="how limits are chosen", do_other_side="other side of a longitude range", do_whole_range="whole range of the selected",
            do_sigma_scale="logarithmic axis", do_vertical="σ, pressure or height", do_smooth="interpolate between levels",
            do_mass="weight means by pₛ", do_anomaly="less the zonal mean", do_contours="contours", do_lines="lines over the plot", do_which_lines="other lines", do_whole_band="all coefficients",
            do_domain="grid or coefficients", do_frequency="time or frequency", do_detrend="remove mean and trend", do_fewer="only the strongest frequencies",
            do_phase="power, magnitude, coherence", do_log="logarithmic values", do_panel="show or fold the panel",
            do_layout="layout of the GPU data", do_faster="faster", do_slower="slower", do_save="save the plot as a PNG", do_help="these shortcuts")
#: how a key is written on its tag, where its name will not do
NAMES = dict(do_play="Space", do_step_on="→", do_step_back="←", do_select_up="↑↓", do_faster="+", do_slower="−")
MORE = [("Shift+Q, A", "the quantity or run before"), ("Shift+E", "the filtered field"), ("Shift+←, →", "ten steps"), ("Shift+S", "save the whole window"),
        ("Esc", "close a menu; quit")]

__all__ = ["Box", "Layout", "SMALLEST", "chip_width", "is_map", "middle"]
