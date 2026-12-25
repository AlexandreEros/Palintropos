"""Interactive window: any role assignment of time, sigma, latitude and longitude.

Right-hand panel: choose the archive and the quantity; for each coordinate a
row of role buttons (x, y, slice, mean, min, max), a button that plays it, and a slider for its
value (or, for time on an axis or reduced, its first/last saved state; for a
reduced sigma, latitude or longitude, the range of native samples it covers); then
the display controls (sigma scale, colour map or contours, limits, interval).

Two axes draw a field, one axis a line (x: a series, y: a profile), none the
single value. Choosing x or y swaps roles with the coordinate that held it;
any other role simply leaves the axis empty. One slice has the playback track, the
last one played (state.py); Space plays or pauses it. Moving, selecting or
stepping another slice leaves the track alone.

Keys: Space play/pause, Left/Right step the selected coordinate, Up/Down select
a coordinate, Q/Shift-Q quantity, A/Shift-A archive, V sigma scale (linear /
log), C colour map / contours, O the quantity's own lines over its map (contours or streamlines), M smooth colour map along sigma (linear in ln sigma), P weight
latitude and longitude means by surface pressure, B every coefficient again (whole band), K limits (sweep / frame / manual), W swap the
ends of a longitude range (day side <-> night side), R whole range of the
selected coordinate, I blend between saved states, N snap sigma to native levels, L layout, +/- playback
speed, S save PNG, H help, Esc quit.

The frame is computed on the GPU and copied to pinned host memory for the
OpenGL texture (CUDA-OpenGL interop is unavailable under WSL2); frame N+1 is
computed while frame N is drawn.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import cupy as cp
import numpy as np

from . import contours, display, overlays
from .archive import GpuArchive, fmt_time
from .catalog import (COORDINATES, COORDS, NOT_COVERED, NOT_SPECTRAL, QUANTITIES, SAME, SPECTRA, SelectionError,
                      coordinates, unavailable)
from .engine import (MAX_LEVELS, ORDER, Engine, fmax_reduce, fmin_reduce, lut_diverging, lut_phase, lut_sequential,
                     write_png)
from .overlays import LINES, STREAMLINES
from .state import QUANTITY_ROWS, ROLE_BUTTONS, State, here
from .strokes import LineLayer, inks

PLAY = {False: "▶", True: "❚❚"}     # the button that plays a slice, by whether it is playing
LIMIT_MODES = ("sweep", "frame", "manual")
SWEEP_SAMPLES = 16_000_000     # samples a line's exact sweep may evaluate at once
NAMES = dict(time="time", vertical="σ", latitude="latitude", longitude="longitude")


def options(sel):
    """What a selection holds besides the quantity and its four coordinates (weighting, band, ...):
    part of every cache key that depends on the selection."""
    return tuple(sorted((k, repr(v)) for k, v in sel.items() if k != "quantity" and k not in COORDINATES))


def host_lut(signed):
    return (lut_diverging() if signed else lut_sequential()).astype(np.uint32)


@dataclass
class Options:
    """How the window opens. ``measure`` is a comma list of WINDOW_PERSPECTIVES (or
    all) to time in the window before it closes; a name may end in +contours or +lines."""
    layout: str = "strided"
    size: str = "1360x760"
    fps: float = 0.0               # redraw target; 0 = as fast as the loop allows
    sigma_scale: str = "linear"
    contours: bool = False
    smooth: bool = False
    lines: bool = False            # each map's own contours or streamlines (overlays.LINES)
    out: str = "."                 # where S saves PNGs
    measure: str | None = None
    measure_frames: int = 600
    screenshot: str | None = None  # prefix: one screenshot per measured perspective


def run(infos, args: Options, start=0, drive=None, opening=None):
    """Open the window on ``infos[start]``, at the selection ``opening`` (opening.Opening)
    names if one is given; A steps through the others. ``drive`` is
    called once with the live handlers' state (the window check)."""
    import pyglet
    from pyglet import gl

    if not infos:
        raise SystemExit("no spectral archives found")
    W, H = (int(v) for v in args.size.lower().split("x"))
    x0, y0 = 78, 84
    pw, ph = W - 78 - 420, H - 84 - 118
    win = pyglet.window.Window(W, H, caption="Palintropos GPU viewer",
                               vsync=False, resizable=False)
    batch = pyglet.graphics.Batch()
    bg, fg = pyglet.graphics.Group(0), pyglet.graphics.Group(1)
    tex = pyglet.image.Texture.create(pw, ph, internalformat=gl.GL_RGBA8)
    gl.glBindTexture(tex.target, tex.id)
    gl.glTexParameteri(tex.target, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
    gl.glTexParameteri(tex.target, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
    sprite = pyglet.sprite.Sprite(tex, x=x0, y=y0, batch=batch, group=bg)
    cb_x = x0 + pw + 16
    luts = {signed: host_lut(signed) for signed in (True, False)}
    luts["phase"] = lut_phase().astype(np.uint32)
    cbar_tex = pyglet.image.Texture.create(1, ph, internalformat=gl.GL_RGBA8)
    cbar = pyglet.sprite.Sprite(cbar_tex, x=cb_x, y=y0, batch=batch, group=bg)
    cbar.scale_x = 16
    frame_box = pyglet.shapes.Box(x0 - 1, y0 - 1, pw + 2, ph + 2, thickness=1, color=(150, 150, 150),
                                  batch=batch, group=fg)
    gray, white, dim = (200, 200, 200, 255), (255, 255, 255, 255), (150, 150, 150, 255)
    L = lambda text, x, y, size=10, color=gray, **kw: pyglet.text.Label(  # noqa: E731
        text, x=x, y=y, font_size=size, color=color, batch=batch, group=fg, **kw)
    lab = dict(title=L("", 12, H - 22, 11, white), sub=L("", 12, H - 42, 9), notes=L("", 12, H - 60, 9, dim),
               cb_hi=L("", cb_x + 20, y0 + ph - 10, 9), cb_lo=L("", cb_x + 20, y0 + 2, 9),
               cb_units=L("", cb_x, y0 + ph + 6, 9),
               legend=L("", x0, y0 + ph + 8, 10, (235, 235, 235, 255)),
               value=L("", x0 + pw // 2, y0 + ph // 2, 28, white, anchor_x="center", anchor_y="center"),
               xlab=L("", x0 + pw // 2, y0 - 40, 9, anchor_x="center"),
               ylab=L("", 14, y0 + ph // 2, 9, anchor_x="center", anchor_y="center", rotation=90),
               fps=L("", x0 + pw, H - 42, 9, anchor_x="right"),
               status=L("", 12, 4, 8, dim),
               help=L("Space play/pause · ←/→ step · ↑/↓ select coordinate · Q quantity · A archive · V σ linear/log · "
                      "D spectrum · E power/phase · G log · C contours · O lines · M σ smooth · P pₛ weights · B band · K limits · W other side · R whole range · I blend states · N native σ · L layout · +/− speed · S png · H help · Esc", 12, 20, 8, dim))
    lab["ylab"].rotation = -90
    px0 = W - 330
    panel = {}

    def button(key, text, x, y, w, h=18):
        r = pyglet.shapes.Rectangle(x, y, w, h, color=(55, 55, 60), batch=batch, group=bg)
        t = L(text, x + w // 2, y + h // 2, 8, white, anchor_x="center", anchor_y="center")
        panel[key] = dict(rect=r, label=t, box=(x, y, w, h))
        return panel[key]

    button("arch_prev", "<", px0, H - 30, 22)
    button("arch_next", ">", px0 + 26, H - 30, 22)
    lab["arch"] = L("", px0 + 56, H - 26, 9, white)
    lab["arch2"] = L("", px0, H - 48, 8, dim)
    lab["arch3"] = L("", px0, H - 62, 8, dim)
    qy0 = H - 90
    lab["qhead"] = L("Quantity", px0, qy0 + 4, 9, white)
    QPOS = {}
    for r, row in enumerate(QUANTITY_ROWS):
        n = max(len(row), 3)
        for k, (qid, text) in enumerate(row):
            QPOS[qid] = button("q:" + qid, text, px0 + k * 312 // n, qy0 - 22 - r * 21, 312 // n - 3)
    panel["q:" + SAME["geopotential"]] = panel["q:geopotential"]      # one button for both models
    oy0 = qy0 - 22 - len(QUANTITY_ROWS) * 21 - 3
    button("lines", "", px0, oy0, 309)
    cy0 = oy0 - 8
    ROW = 65
    sliders = {}
    for j, c in enumerate(COORDS):
        top = cy0 - j * ROW
        button("c:" + c, NAMES[c], px0, top - 18, 72)
        for k, b in enumerate(ROLE_BUTTONS):
            button(f"r:{c}:{b}", b, px0 + 76 + k * 35, top - 18, 33)
        button("play:" + c, PLAY[False], px0 + 76 + len(ROLE_BUTTONS) * 35, top - 18, 33)
        track = pyglet.shapes.Rectangle(px0, top - 38, 310, 4, color=(90, 90, 90), batch=batch, group=bg)
        segs = [pyglet.shapes.Rectangle(px0, top - 39, 0, 6, color=(200, 160, 50), batch=batch, group=fg)
                for _ in range(2)]                # the part of the track a range covers (two: wrapped)
        knob = pyglet.shapes.Rectangle(px0, top - 45, 6, 18, color=(240, 200, 60), batch=batch, group=fg)
        knob2 = pyglet.shapes.Rectangle(px0, top - 45, 6, 18, color=(240, 200, 60), batch=batch, group=fg)
        sliders[c] = dict(track=track, knob=knob, knob2=knob2, segs=segs, y=top - 36, label=L("", px0, top - 60, 9))
    by0 = cy0 - 4 * ROW                           # band of coefficients (spectral selection)
    lab["band"] = L("", px0, by0 - 8, 9)
    bands = {}
    for j, c in enumerate(("degree", "order")):
        y = by0 - 25 - j * 17
        track = pyglet.shapes.Rectangle(px0, y - 2, 310, 4, color=(90, 90, 90), batch=batch, group=bg)
        seg = pyglet.shapes.Rectangle(px0, y - 3, 0, 6, color=(200, 160, 50), batch=batch, group=fg)
        knobs = [pyglet.shapes.Rectangle(px0, y - 7, 6, 14, color=(240, 200, 60), batch=batch, group=fg)
                 for _ in range(2)]
        bands[c] = dict(track=track, seg=seg, knobs=knobs, y=y, label=L("nm"[j], px0 + 316, y - 5, 9))
    dy0 = by0 - 62                                # display controls
    for k, (key, text) in enumerate((("sigma:linear", "σ linear"), ("sigma:log", "σ log"), ("smooth", "σ smooth"),
                                     ("style:map", "map"), ("style:contours", "contours"))):
        button(key, text, px0 + k * 63, dy0 - 18, 60)
    for k, (key, text) in enumerate((("domain", "spectrum"), ("value:power", "power"), ("value:amplitude", "mag·phase"),
                                     ("log", "log"), ("mass", "pₛ weights"))):
        button(key, text, px0 + k * 63, dy0 - 42, 60)
    lab["lhead"] = L("Limits", px0, dy0 - 60, 9, white)
    for k, m in enumerate(LIMIT_MODES):
        button("limits:" + m, m, px0 + 79 + k * 79, dy0 - 65, 75)
    FIELDS = dict(lo="min", hi="max", step="interval")
    for k, (f, text) in enumerate(FIELDS.items()):
        lab["f:" + f] = L(text, px0 + k * 104, dy0 - 80, 8, dim)
        button("field:" + f, "", px0 + k * 104, dy0 - 103, 100)
    ticks = {}
    for key in ("x", "y", "bar"):                  # reused, not rebuilt: labels are slow to create
        ticks[key] = [(L("", 0, 0, 8, anchor_x="center" if key == "x" else "right" if key == "y" else "left",
                         anchor_y="baseline" if key == "x" else "center"),
                       pyglet.shapes.Line(0, 0, 0, 0, color=(150, 150, 150), batch=batch, group=fg))
                      for _ in range(14 if key != "bar" else 48)]

    st = dict(archive=None, arch=None, eng=None, state=None, layout=args.layout, interp=False,
              smooth=args.smooth, lines=args.lines, layer=None,
              style="contours" if args.contours else "map", disp={}, edit=None,
              speed=dict(time=12.0, vertical=20.0, latitude=20.0, longitude=20.0), 
              sweep=None, sweep_key=None, sweep_due=0.0, drag=None, frames=[],
              last=time.perf_counter(), dt=0.0, pending=None, msg="", layout_key=None, lay=None, text_at=0.0,
              measure=None, records=[], flip_ms=[], draw_ms=[], split=[0, 0, 0, 0])
    rgba = cp.empty((ph, pw), dtype=cp.uint32)
    tiles = cp.empty(contours.tiles_for(pw, ph) + (3,), dtype=cp.int32)
    line_tiles = cp.empty_like(tiles)              # labels of the contours over a map
    pinned = [cp.cuda.alloc_pinned_memory(ph * pw * 4 + 16 + 2 * tiles.nbytes) for _ in range(2)]
    hosts = [np.frombuffer(p, np.uint32, ph * pw).reshape(ph, pw) for p in pinned]
    host_lims = [np.frombuffer(p, np.float32, 4, offset=ph * pw * 4) for p in pinned]
    host_tiles = [np.frombuffer(p, np.int32, tiles.size, offset=ph * pw * 4 + 16).reshape(tiles.shape)
                  for p in pinned]
    host_line_tiles = [np.frombuffer(p, np.int32, tiles.size, offset=ph * pw * 4 + 16 + tiles.nbytes).reshape(tiles.shape)
                       for p in pinned]

    def set_text(name, text):
        if lab[name].text != text:
            lab[name].text = text

    def blending():
        """Time moves between the saved states: I asks for it, and so do streamlines while they are drawn."""
        s = st["state"]
        return st["interp"] or bool(st["lines"] and s.quantity in LINES and LINES[s.quantity].kind == STREAMLINES
                                    and not overlays.refusal(s.quantity, s.selection()))

    def disp():
        """Display settings of the current quantity: limits and interval have its units."""
        return st["disp"].setdefault(st["state"].quantity, dict(mode="sweep", manual=None, step=None))

    def open_archive(i):
        i %= len(infos)
        info = infos[i]
        old = st["state"]
        if st["arch"] is not None:
            st["eng"] = st["layer"] = None         # the layer holds the engine
            st["arch"].free()
            st["arch"] = None
            cp.get_default_memory_pool().free_all_blocks()
        set_text("title", f"loading {info.label} ...")
        st["arch"] = GpuArchive(info)
        st["eng"] = Engine(st["arch"], layout=st["layout"])
        st["layer"] = LineLayer(st["eng"], pw, ph)
        st["archive"] = i
        s = State(info, old.quantity if old else None)     # the quantity, where it has it
        s.sigma_scale = old.sigma_scale if old else args.sigma_scale
        if old is not None:
            s.keep(old)
        elif opening is not None:
            opening.apply(s)
        st["state"] = s
        st["pending"] = None
        st["layout_key"] = None
        st["sweep"] = st["sweep_key"] = None
        a = info
        set_text("arch", f"{i + 1}/{len(infos)}  {a.run_id[:38]}")
        set_text("arch2", f"{a.solver.upper()} · L={a.l_max} · {a.nlev or 'no'} levels · {a.times.size} saved states · "
                          f"{st['arch'].nbytes / 2**20:.0f} MiB on GPU")
        set_text("arch3", a.label[-60:])

    def layout_for(sel):
        scale = st["state"].sigma_scale
        key = (sel["quantity"], scale, options(sel)) + tuple(
            (c, sel[c]["role"], sel[c].get("first"), sel[c].get("last"), sel[c].get("op")) for c in coordinates(sel))
        if key != st["layout_key"]:
            lay = display.build(st["state"].info, sel, pw, ph, sigma_scale=scale)
            for k in ("ix", "iy"):
                if k in lay:
                    lay[k + "_d"] = cp.asarray(lay[k])
            for k in ("bx", "by", "line"):
                if k in lay:
                    lay[k + "_d"] = [cp.asarray(a) for a in lay[k]]
            if "smooth" in lay:
                lay["smooth_d"] = [[cp.asarray(a) for a in b] for b in lay["smooth"]]
            st["lay"], st["layout_key"] = lay, key
        return st["lay"]

    def set_ticks(axis, items, grid=False):
        """Move the axis's pool of labels and marks to ``items`` ((pixel, text) pairs)."""
        items = items[:len(ticks[axis])]
        for (t, m), (p, text) in zip(ticks[axis], items):
            if axis == "x":
                tx, ty, line = int(x0 + p), y0 - 18, (x0 + p, y0 - 5, x0 + p, y0 + ph if grid else y0)
            elif axis == "y":
                tx, ty, line = x0 - 8, int(y0 + p), (x0 - 5, y0 + p, x0 + pw if grid else x0, y0 + p)
            else:
                tx, ty, line = cb_x + 21, int(y0 + p), (cb_x + 16, y0 + p, cb_x + 19, y0 + p)
            if t.text != text:
                t.text = text
            if (t.x, t.y) != (tx, ty):
                t.position = (tx, ty, 0)
            m.x, m.y, m.x2, m.y2 = line
            m.color = (150, 150, 150, 60 if grid else 255)
            t.visible = m.visible = True
        for t, m in ticks[axis][len(items):]:
            if t.visible:
                t.visible = m.visible = False

    def show_axes(lay, lims, lut):
        """Ticks, labels and colour bar of the frame on screen; redone only when they change."""
        s = st["state"]
        kind, q = lay["kind"], s.q
        contour = kind == "field" and lims[2] > 0
        sig = (st["layout_key"], id(lay), lims, contour)
        if sig == st.get("axes_sig"):
            return
        relay = sig[:2] != (st.get("axes_sig") or (None, None))[:2]
        st["axes_sig"] = sig
        units = q.units
        if s.spectral:
            sp = SPECTRA[q.id]
            units = sp.power_units if s.spec_value == "power" else sp.units
        name = f"{q.name} ({units})" if not s.spectral else (
            f"{'power' if s.spec_value == 'power' else 'magnitude'} ({units})")
        log, phase = lay.get("log"), lay.get("phase")
        num = display.power_text if log else (lambda v: f"{v:.4g}")
        end = display.power_text if log else display.short_text
        for a, n in (("x", pw), ("y", ph)):
            if lay[a] is not None:
                if relay:
                    set_ticks(a, display.ticks(lay[a], n), grid=kind == "line")
                    set_text(a + "lab", lay[a]["label"])
            elif kind == "line":
                set_ticks(a, (display.log_ticks if log else display.value_ticks)(lims[0], lims[1], n), grid=True)
                set_text(a + "lab", name + (", log scale" if log else ""))
            else:
                set_ticks(a, [])
                set_text(a + "lab", "")
        cbar.visible = kind == "field"
        set_text("cb_units", ("phase (°)" if phase else units) if kind == "field" else "")
        set_text("cb_hi", end(lims[1]) if kind == "field" and not contour and not phase else "")
        set_text("cb_lo", end(lims[0]) if kind == "field" and not contour and not phase else "")
        if phase:
            set_ticks("bar", [((v + 180) / 360 * ph, f"{v:+d}" if v else "0") for v in (-180, -90, 0, 90, 180)])
            st["phase_note"] = f"opacity: magnitude {num(lims[0])} to {num(lims[1])} {units}"
        else:
            set_ticks("bar", contours.bar_ticks(lims, ph) if contour else [])
            st["phase_note"] = ""
        set_text("value", f"{num(lims[0])} {units}" if kind == "value" else "")
        if kind == "field":
            col = (np.ascontiguousarray(luts["phase"][(np.arange(ph) * luts["phase"].size) // ph]) if phase
                   else np.ascontiguousarray(contours.bar(lut, lims, ph).astype(np.uint32)))
            gl.glBindTexture(cbar_tex.target, cbar_tex.id)
            gl.glTexSubImage2D(cbar_tex.target, 0, 0, 0, 1, ph, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, col.ctypes.data)

    def sweep_limits(sel, active):
        """Limits over the moving coordinate's range, host sync: a coarse sample of its values for
        a field; for a line every saved state or level (or pixel samples), where affordable."""
        eng, s = st["eng"], st["state"]
        info = s.info
        cs = coordinates(sel)
        active = None if active is None else s.coord(active)
        roles = [sel[c]["role"] for c in cs]
        free = next((a for a in ("y", "x") if a not in roles), None)
        runs = None
        if active is not None and free is not None:
            ss = dict(sel)
            ss[active] = dict(role=free, first=0, last=info.times.size - 1)
            lay = display.build(info, ss, 240, 240, budget=2_000_000)
            n = 1
            for c in cs:
                if ss[c]["role"] == "reduce":
                    n *= display.expanded_count(info, ss, c, s.q)
            for a in ("x", "y"):
                n *= lay[a]["positions"].size if lay[a] is not None else 1
            if n <= SWEEP_SAMPLES:
                runs = [ss]
        if runs is None:
            lay = display.build(info, sel, 96, 64, budget=2_000_000)
            runs = [sel]
            if active is not None:
                f = (np.arange(12) + 0.5) / 12
                part = dict(time=lambda: [dict(index=float(round(x * (info.times.size - 1)))) for x in f],
                            vertical=lambda: [dict(level=int(k)) for k in
                                              np.unique(np.linspace(0, info.nlev - 1, 12).round())],
                            latitude=lambda: [dict(value=-90 + 180 * x) for x in f],
                            longitude=lambda: [dict(value=-180 + 360 * x) for x in f],
                            degree=lambda: [dict(value=int(k)) for k in range(info.l_max + 1)],
                            order=lambda: [dict(value=int(k)) for k in range(info.l_max + 1)])[active]()
                runs = [{**sel, active: dict(role="fixed", **v)} for v in part]
        vals = []
        for ss in runs:
            v, _ = eng.evaluate(ss, lay["points"])
            if ss.get("domain") == "spectral" and ss.get("value") == "amplitude":
                v = v[0]                       # magnitude: what the limits scale
            with eng.stream:                   # same stream as the values (non-blocking)
                vals.append(cp.stack([fmin_reduce(v), fmax_reduce(v)]))
        with eng.stream:
            mm = cp.stack(vals)
        mm = eng.fetch(mm)
        if np.isnan(mm).all():
            return None
        lo, hi = float(np.nanmin(mm[:, 0])), float(np.nanmax(mm[:, 1]))
        if s.q.signed and free is None:        # colours: zero at the centre
            a = max(abs(lo), abs(hi))
            lo, hi = -a, a
        return (lo, hi) if np.isfinite(lo) and np.isfinite(hi) else None

    def limits_for(sel, now):
        """sweep: limits over the whole range of the slice on the track, recomputed when the
        perspective changes (at once) or another slice's value changes (debounced)."""
        s, d = st["state"], disp()
        if d["mode"] == "frame":
            return None
        if d["mode"] == "manual":
            return d["manual"]
        active = s.track
        cs = coordinates(sel)
        persp = (st["archive"], sel["quantity"], active, options(sel)) + tuple(
            (c, sel[c]["role"], sel[c].get("op"), sel[c].get("first"), sel[c].get("last")) for c in cs)
        vals = tuple((sel[c].get("index"), sel[c].get("sigma"), sel[c].get("level"), sel[c].get("value"))
                     for c in cs if c != (None if active is None else s.coord(active)))
        if persp != st["sweep_key"] or (vals != st.get("sweep_vals") and now >= st["sweep_due"]):
            st["sweep"] = sweep_limits(sel, active)
            st["sweep_key"], st["sweep_vals"] = persp, vals
        return st["sweep"]

    def submit(slot, now):
        s, eng = st["state"], st["eng"]
        sel = s.selection()
        try:
            lay = layout_for(sel)
            lims = limits_for(sel, now)
            vals, plan = eng.evaluate(sel, lay["points"], interpolate_time=blending())
            phase = lay["phase"]
            if s.spectral and s.spec_value == "amplitude" and not phase:
                vals = vals[0]                 # a line or a value: the magnitude
            contour = st["style"] == "contours" and lay["kind"] == "field" and not phase
            signed = s.q.signed and not s.spectral
            lut, lut_h = "signed" if signed else "sequential", luts[signed]
            if signed and lims is not None and lims[0] != -lims[1] and lay["kind"] == "field":
                if st.get("centred", (None,))[0] != tuple(lims):
                    h = contours.centred(lut_h, *lims)
                    st["centred"] = (tuple(lims), h, cp.asarray(h))
                _, lut_h, lut = st["centred"]
            if phase:
                eng.present_phase(vals, lay["ix_d"], lay["iy_d"], rgba, limits=lims)
            elif contour:
                eng.present_contours(vals, lay["bx_d"], lay["by_d"], rgba, tiles, lut=lut, limits=lims,
                                     signed=signed, interval=disp()["step"])
                tiles.get(stream=eng.stream, out=host_tiles[slot], blocking=False)
            elif lay["kind"] == "field" and st["smooth"] and "smooth" in lay:
                eng.present_smooth(vals, *lay["smooth_d"], rgba, lut=lut, limits=lims, signed=signed)
            elif lay["kind"] == "field":
                eng.present(vals, lay["ix_d"], lay["iy_d"], rgba, lut=lut, limits=lims, signed=signed)
            elif lay["kind"] == "line":
                eng.present_line(vals, lay["line_d"], rgba, profile=lay["y"] is not None, dots=lay["dots"],
                                 limits=lims, signed=signed, exact_limits=disp()["mode"] == "manual")
            else:
                eng.present_value(vals, rgba)
            legend, line_step = "", None
            if st["lines"] and s.quantity in LINES:
                legend, line_step = st["layer"].draw(sel, lay, vals, rgba, line_tiles, blending(), st["dt"])
                if line_step:
                    line_tiles.get(stream=eng.stream, out=host_line_tiles[slot], blocking=False)
            rgba.get(stream=eng.stream, out=hosts[slot], blocking=False)
            eng.lim.get(stream=eng.stream, out=host_lims[slot], blocking=False)
            ev = eng.stream.record()
        except SelectionError as err:
            st["msg"] = str(err)
            return None
        return dict(ev=ev, slot=slot, plan=plan, lay=lay, sel=sel, submitted=time.perf_counter(),
                    contour=contour, lut=lut_h, step=disp()["step"], legend=legend, line_step=line_step)

    def show(fr, now):
        t0 = time.perf_counter()
        fr["ev"].synchronize()
        lims = tuple(float(v) for v in host_lims[fr["slot"]][:3])
        t1 = time.perf_counter()
        if fr["contour"]:
            contours.stamp(hosts[fr["slot"]], host_tiles[fr["slot"]], fr["lut"], lims)
        if fr["line_step"]:
            contours.stamp_plain(hosts[fr["slot"]], host_line_tiles[fr["slot"]], fr["line_step"], *inks(fr["sel"]["quantity"]))
        gl.glBindTexture(tex.target, tex.id)
        gl.glTexSubImage2D(tex.target, 0, 0, 0, pw, ph, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE,
                           hosts[fr["slot"]].ctypes.data)
        t2 = time.perf_counter()
        st["split"] = [(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t1 - fr["submitted"]) * 1e3]
        st["last_lims"], st["last_kind"] = lims, fr["lay"]["kind"]
        st["labels_due"] = now - st["text_at"] > 1 / 12 or st["state"].playing is None
        update_panel()
        due = st["labels_due"]
        if due or fr["lay"]["kind"] != "field" or id(fr["lay"]) != st.get("axes_lay"):
            st["axes_lay"] = id(fr["lay"])
            show_axes(fr["lay"], lims, fr["lut"])          # a line's value axis must match its own frame
        if due:
            st["text_at"] = now
            s, plan = st["state"], fr["plan"]
            set_text("title", s.describe(plan))
            set_text("legend", fr["legend"])
            lay = fr["lay"]
            samp = []
            for a in ("x", "y"):
                spec = lay[a]
                if spec is None:
                    continue
                n = spec["positions"].size
                kinds = dict(time="saved states", vertical="native levels", degree="degrees", order="orders")
                other = "native nodes" if spec.get("native") else "samples (exact synthesis)"
                samp.append(f"{a}: {n} {kinds.get(spec['coordinate'], other)}")
            set_text("sub", "   ".join(samp) + f"   limits: {disp()['mode']}   layout: {st['layout']}"
                     + ("   time blend on" if blending() else "")
                     + (f"   {st['phase_note']}" if st.get("phase_note") else ""))
            coarse = (f"interval {fr['step']:g} would draw more than {MAX_LEVELS} levels; drawn every {lims[2]:g}"
                      if fr["contour"] and fr["step"] and lims[2] > fr["step"] * 1.0001 else "")
            set_text("notes", st["msg"] or coarse or "; ".join(plan.notes))
            if len(st["frames"]) >= 10:
                set_text("fps", f"{1 / np.mean(st['frames'][-30:]):.0f} FPS (waited {st['split'][0]:.1f} ms for GPU)")
        st["split"].append((time.perf_counter() - t2) * 1e3)

    def update_panel():
        s = st["state"]
        role, d = s.role, disp()
        sig = (st["archive"], s.quantity, s.selected, (s.snap, tuple(tuple(v) for v in s.band.values()),
                                                       s.domain, s.spec_value, s.spec_log),
               tuple(role.values()), tuple(s.op.values()),
               s.sigma_scale, st["style"], (s.track, s.playing), d["mode"], d["step"], st["edit"], (st["smooth"], s.mass, st["lines"]),
               d["manual"], tuple(s.trange), tuple(round(v, 7) for v in s.value.values()),
               tuple(tuple(v) for v in s.rng.values()))
        if sig == st.get("panel_sig"):
            return
        restyle = sig[:14] != (st.get("panel_sig") or ())[:14]
        on, off = (40, 110, 170), (55, 55, 60)
        st["panel_sig"] = sig
        if restyle:
            for m in display.SIGMA_SCALES:
                panel["sigma:" + m]["rect"].color = on if s.sigma_scale == m else off
            for m in ("map", "contours"):
                panel["style:" + m]["rect"].color = on if st["style"] == m else off
            panel["smooth"]["rect"].color = on if st["smooth"] else off
            why = overlays.refusal(s.quantity, s.selection())
            text = why or "Lines: " + LINES[s.quantity].button
            panel["lines"]["rect"].color = (35, 35, 35) if why else on if st["lines"] else off
            panel["lines"]["label"].color = (120, 120, 120, 255) if why else white
            if panel["lines"]["label"].text != text:
                panel["lines"]["label"].text = text
            panel["mass"]["rect"].color = on if s.mass else off
            panel["domain"]["rect"].color = on if s.spectral else off
            for m in ("power", "amplitude"):
                panel["value:" + m]["rect"].color = on if s.spectral and s.spec_value == m else off
            panel["log"]["rect"].color = on if s.spectral and s.spec_log else off
            for m in LIMIT_MODES:
                panel["limits:" + m]["rect"].color = on if d["mode"] == m else off
            for f in FIELDS:
                editing = st["edit"] is not None and st["edit"][0] == f
                v = d["step"] if f == "step" else d["manual"] and d["mode"] == "manual" and d["manual"][f == "hi"]
                text = st["edit"][1] + "|" if editing else "auto" if v is None or v is False else f"{v:g}"
                p = panel["field:" + f]
                p["rect"].color = (90, 75, 25) if editing else (40, 40, 44)
                if p["label"].text != text:
                    p["label"].text = text
        if restyle:
            for c, b in bands.items():
                f0, f1 = (v / max(s.info.l_max, 1) for v in s.band[c])
                b["knobs"][0].x, b["knobs"][1].x = px0 + f0 * 304, px0 + f1 * 304
                b["seg"].x, b["seg"].width = px0 + 3 + f0 * 304, (f1 - f0) * 304
            set_text("band", s.band_text())
        for qid, b in (QPOS.items() if restyle else ()):
            qid = here(s.archive, qid)
            ok = qid in {q.id for q in s.quantities()}
            b["rect"].color = (40, 110, 170) if qid == s.quantity else (55, 55, 60) if ok else (35, 35, 35)
            b["label"].color = white if ok else (90, 90, 90, 255)
        for c in COORDS:
            r = role[c]
            for b in (ROLE_BUTTONS if restyle else ()):
                cur = (r == b) or (r == "reduce" and s.op[c] == b)
                ok, _ = s.allowed(c, b)
                p = panel[f"r:{c}:{b}"]
                p["rect"].color = (40, 110, 170) if cur else (55, 55, 60) if ok else (30, 30, 30)
                p["label"].color = white if ok else (80, 80, 80, 255)
            if restyle:
                panel["c:" + c]["rect"].color = (150, 110, 30) if c == s.selected else (55, 55, 60)
                if panel["c:" + c]["label"].text != s.name(c):
                    panel["c:" + c]["label"].text = s.name(c)
                mean = "sum" if s.coord(c) != c else "mean"
                if panel[f"r:{c}:mean"]["label"].text != mean:
                    panel[f"r:{c}:mean"]["label"].text = mean
                plays, p = s.playing == c, panel["play:" + c]
                p["rect"].color = on if s.track == c else off if r == "slice" else (30, 30, 30)
                p["label"].color = white if r == "slice" else (80, 80, 80, 255)
                if p["label"].text != PLAY[plays]:
                    p["label"].text = PLAY[plays]
            sl = sliders[c]
            vis = r != "none"
            on_track = "" if s.track != c else "  · on track, playing" if s.playing == c else "  · on track"
            sl["track"].visible = vis
            wave = s.coord(c) != c                    # degree n or order m
            ranged = c == "time" and r != "slice" or r == "reduce" and not wave
            sl["knob"].visible = vis and (r == "slice" or ranged)
            sl["knob2"].visible = vis and ranged
            for g in sl["segs"]:
                g.visible = False
            if wave and r == "slice":
                sl["knob"].x = px0 + s.frac(c) * 304
                text = f"{'nm'[c == 'longitude']} = {int(round(s.value[c]))} of 0–{s.info.l_max}" + on_track
            elif wave and r == "reduce":
                b = s.band["order" if c == "longitude" else "degree"]
                text = f"{s.op[c].replace('mean', 'sum')} over {'nm'[c == 'longitude']} {b[0]}–{b[1]} (the band)"
            elif r == "slice":
                sl["knob"].x = px0 + s.frac(c) * 304
                text = dict(time=lambda: f"{fmt_time(float(np.interp(s.value['time'], np.arange(s.info.times.size), s.info.times)))}"
                                         f"  (state {s.value['time']:.1f} of {s.info.times.size - 1})",
                            vertical=lambda: s.info.level_text(s.value["vertical"])
                            + ("  (nearest native)" if s.info.gridded else "  (snap to native)" if s.snap else ""),
                            latitude=lambda: f"{s.value['latitude']:.2f}° N",
                            longitude=lambda: f"{s.value['longitude']:.2f}° E")[c]() + on_track
            elif ranged:
                f0, f1 = s.range_fracs(c)
                sl["knob"].x, sl["knob2"].x = px0 + f0 * 304, px0 + f1 * 304
                spans = [(f0, f1)] if f1 >= f0 else [(f0, 1.0), (0.0, f1)]
                for g, (a, b) in zip(sl["segs"], spans):
                    g.x, g.width, g.visible = px0 + 3 + a * 304, (b - a) * 304, vis
                if c == "time":
                    text = (f"saved states {s.trange[0]}–{s.trange[1]}  "
                            f"({fmt_time(s.info.times[s.trange[0]])} – {fmt_time(s.info.times[s.trange[1]])})")
                else:
                    text = f"{s.op[c]} over {s.info.vertical + ' ' if c == 'vertical' and s.op[c] != 'mean' else ''}{s.range_text(c, count=True)}"
            elif r == "none":
                text = "absent for this quantity"
            else:
                text = f"{r} axis"
            if sl["label"].text != text and (restyle or st.get("labels_due", True)):
                sl["label"].text = text

    def hit(x, y):
        for k, p in panel.items():
            bx, by, bw, bh = p["box"]
            if bx <= x <= bx + bw and by <= y <= by + bh:
                return k
        return None

    def change():
        st["pending"] = None

    @win.event
    def on_draw():
        now = time.perf_counter()
        if "drawn" in st:
            st["flip_ms"].append((now - st["drawn"]) * 1e3)
        dt = now - st["last"]
        st["frames"].append(dt)
        st["frames"] = st["frames"][-30:]
        st["last"], st["dt"] = now, min(dt, 0.1)
        if st["measure"] is not None:
            st["measure"].tick(dt)
        if st["pending"] is None:
            st["pending"] = submit(0, now)
        fr = st["pending"]
        if fr is not None:
            show(fr, now)
            s = st["state"]
            p = s.playing
            if p is not None and st["drag"] != "slider:" + p:
                s.advance(p, dt, st["speed"][p], blending())
            st["pending"] = submit(1 - fr["slot"], now)
        else:
            set_text("notes", st["msg"])
        t3 = time.perf_counter()
        win.clear()
        batch.draw()
        st["drawn"] = time.perf_counter()
        st["draw_ms"].append((st["drawn"] - t3) * 1e3)
        if st["measure"] is not None and fr is not None:
            st["measure"].record(now, st["split"])

    def toggle_domain():
        s = st["state"]
        msg = s.set_domain("grid" if s.spectral else "spectral")
        if st["layout"] == "rearranged":
            st["eng"].rearrange(s.q)
        return msg

    def set_value(v):
        """Power, or magnitude and phase; reductions a complex coefficient cannot take become axes or
        slices."""
        s = st["state"]
        if not s.spectral:
            return "power and magnitude/phase are views of the spectrum: press D (or spectrum) first"
        if v == "amplitude" and SPECTRA[s.quantity].ke:
            return "kinetic energy has no phase: it is a sum of squares"
        s.spec_value = v
        msg = ""
        if v == "amplitude":
            for c in COORDS:
                if s.role[c] == "reduce" and not s.allowed(c, s.op[c])[0]:
                    s.chosen[c] = "y" if c != "time" and "y" not in s.chosen.values() else "slice"
                    msg = "magnitude and phase: reductions of a complex coefficient are means only"
        return msg

    def toggle_mass():
        s = st["state"]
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
        return ""

    def set_mode(mode):
        """Limits of the current quantity; manual starts from the limits on screen."""
        d = disp()
        if mode == "manual" and d["manual"] is None:
            lims = st.get("last_lims")
            if st.get("last_kind") == "value" or not lims or not lims[1] > lims[0]:
                st["msg"] = "no limits on screen to start from: type min and max"
                return
            d["manual"] = tuple(float(f"{v:.4g}") for v in lims[:2])
            if not d["manual"][1] > d["manual"][0]:
                d["manual"] = tuple(lims[:2])
        d["mode"] = mode

    def begin_edit(f):
        d = disp()
        v = d["step"] if f == "step" else d["manual"][f == "hi"] if d["mode"] == "manual" else None
        st["edit"] = (f, "" if v is None else f"{v:g}")

    def commit():
        """Apply the field being typed; empty returns it to automatic."""
        if st["edit"] is None:
            return
        f, text = st["edit"]
        st["edit"] = None
        d = disp()
        try:
            v = float(text) if text.strip() else None
            if v is not None and not math.isfinite(v):
                raise ValueError
        except ValueError:
            st["msg"] = f"{text!r} is not a number"
            return
        if f == "step":
            if v is not None and v <= 0:
                st["msg"] = "the contour interval must be positive"
                return
            d["step"] = v
        elif v is None:
            if d["mode"] == "manual":
                d["mode"], d["manual"] = "sweep", None
        else:
            before = d["manual"] if d["mode"] == "manual" else (st.get("last_lims") or (0.0, 1.0))[:2]
            now = (v, before[1]) if f == "lo" else (before[0], v)
            if not now[1] > now[0]:            # moving to another range: keep the span
                span = before[1] - before[0]
                now = (v, v + span) if f == "lo" else (v - span, v)
                st["msg"] = f"limits set to {now[0]:g} – {now[1]:g}: the maximum must exceed the minimum"
            d["manual"], d["mode"] = now, "manual"

    @win.event
    def on_text(text):
        if st["edit"] is not None:
            f, old = st["edit"]
            new = "".join(ch for ch in text.replace("−", "-").replace(",", ".") if ch in "0123456789.+-eE")
            st["edit"] = (f, (old + new)[:14])
            change()

    @win.event
    def on_text_motion(motion):
        if st["edit"] is not None and motion == pyglet.window.key.MOTION_BACKSPACE:
            st["edit"] = (st["edit"][0], st["edit"][1][:-1])
            change()

    @win.event
    def on_key_press(sym, mod):
        key = pyglet.window.key
        s = st["state"]
        st["msg"] = ""
        if st["edit"] is not None:             # typing a number: no shortcuts
            f = st["edit"][0]
            if sym in (key.RETURN, key.NUM_ENTER, key.TAB):
                commit()
                if sym == key.TAB:
                    names = list(FIELDS)
                    begin_edit(names[(names.index(f) + 1) % len(names)])
            elif sym == key.ESCAPE:
                st["edit"] = None
            change()
            return pyglet.event.EVENT_HANDLED
        shift = mod & key.MOD_SHIFT
        if sym == key.SPACE:
            st["msg"] = s.toggle_play()
        elif sym in (key.RIGHT, key.LEFT):
            n = 1 if sym == key.RIGHT else -1
            if s.scalar(s.selected):
                s.step(s.selected, n * (10 if shift else 1), blending())
        elif sym in (key.UP, key.DOWN):
            cs = s.coords()
            i = cs.index(s.selected) if s.selected in cs else 0
            s.selected = cs[(i + (-1 if sym == key.UP else 1)) % len(cs)]
        elif sym == key.Q:
            qs = [q.id for q in s.quantities()]
            st["msg"] = s.set_quantity(qs[(qs.index(s.quantity) + (-1 if shift else 1)) % len(qs)])
            if st["layout"] == "rearranged":
                st["eng"].rearrange(s.q)
        elif sym == key.A:
            open_archive(st["archive"] + (-1 if shift else 1))
        elif sym == key.I:
            st["interp"] = not st["interp"]
        elif sym == key.N:
            s.snap = not s.snap
        elif sym == key.K:
            set_mode(LIMIT_MODES[(LIMIT_MODES.index(disp()["mode"]) + 1) % 3])
        elif sym == key.W:                     # the other side: swap the longitude range's ends
            if s.role["longitude"] == "reduce":
                s.rng["longitude"].reverse()
            else:
                st["msg"] = "W swaps the ends of a longitude range: give longitude mean, min or max"
        elif sym == key.R:                     # the selected coordinate's range back to all of it
            if s.selected == "time":
                s.trange = [0, s.info.times.size - 1]
            else:
                s.rng[s.selected] = s.full_ranges()[s.selected]
        elif sym == key.V:
            s.sigma_scale = "log" if s.sigma_scale == "linear" else "linear"
        elif sym == key.C:
            st["style"] = "contours" if st["style"] == "map" else "map"
        elif sym == key.O:
            st["lines"] = not st["lines"]
        elif sym == key.M:
            st["smooth"] = not st["smooth"]
        elif sym == key.B:                     # every coefficient again
            s.band = s.full_band()
        elif sym == key.P:
            st["msg"] = toggle_mass()
        elif sym == key.D:
            st["msg"] = toggle_domain()
        elif sym == key.E:
            st["msg"] = set_value("amplitude" if s.spec_value == "power" else "power")
        elif sym == key.G:
            s.spec_log = not s.spec_log
        elif sym == key.L:
            st["layout"] = "rearranged" if st["layout"] == "strided" else "strided"
            st["eng"].set_layout(st["layout"], s.q)
        elif sym in (key.PLUS, key.EQUAL, key.NUM_ADD):
            st["speed"][s.track or s.selected] *= 1.5
        elif sym in (key.MINUS, key.NUM_SUBTRACT):
            st["speed"][s.track or s.selected] /= 1.5
        elif sym == key.S:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            name = Path(args.out) / f"explorer-{s.quantity}-{int(time.time())}.png"
            pyglet.image.get_buffer_manager().get_color_buffer().save(str(name))
            st["msg"] = f"saved {name}"
        elif sym == key.H:
            lab["help"].visible = not lab["help"].visible
        elif sym == key.ESCAPE:
            pyglet.app.exit()
        change()

    def drag_to(x, y):
        s = st["state"]
        d = st["drag"]
        if d is None:
            return
        f = (x - px0) / 304
        if d.startswith("band:"):
            c = d.split(":")[1]
            if st.get("knob") is None:
                f0, f1 = (v / max(s.info.l_max, 1) for v in s.band[c])
                st["knob"] = 0 if abs(f - f0) <= abs(f - f1) else 1
            s.set_band(c, st["knob"], f)
            lo, hi = (v / max(s.info.l_max, 1) for v in s.band[c])
            st["knob"] = 0 if abs(f - lo) <= abs(f - hi) else 1
        elif d.startswith("slider:"):
            c = d.split(":")[1]
            if s.scalar(c):
                s.set_frac(c, f, blending())
                st["sweep_due"] = time.perf_counter() + 0.2
            elif c == "time" or s.role[c] == "reduce":
                if st.get("knob") is None:             # the nearer end moves for the whole drag
                    f0, f1 = s.range_fracs(c)
                    st["knob"] = 0 if abs(f - f0) <= abs(f - f1) else 1
                s.set_range(c, st["knob"], f)
                if c != "longitude":                   # ends kept in order: follow the moved one
                    lo, hi = s.range_fracs(c)
                    st["knob"] = 0 if abs(f - lo) <= abs(f - hi) else 1
        change()

    @win.event
    def on_mouse_press(x, y, button, mod):
        s = st["state"]
        k = hit(x, y)
        st["msg"] = ""
        commit()                               # leaving a number field applies it
        if k == "arch_prev":
            open_archive(st["archive"] - 1)
        elif k == "arch_next":
            open_archive(st["archive"] + 1)
        elif k and k.startswith("q:"):
            qid = here(s.archive, k[2:])
            if qid in {q.id for q in s.quantities()}:
                st["msg"] = s.set_quantity(qid)
                if st["layout"] == "rearranged":
                    st["eng"].rearrange(s.q)
            else:
                st["msg"] = f"{QUANTITIES[qid].name}: " + (
                    NOT_SPECTRAL.get(qid, "no spectrum here") if s.spectral else unavailable(s.archive, qid))
        elif k and k.startswith("c:"):
            if s.role[k[2:]] != "none":
                s.selected = k[2:]
        elif k and k.startswith("r:"):
            _, c, b = k.split(":")
            st["msg"] = s.set_role(c, b)
        elif k and k.startswith("play:"):
            st["msg"] = s.toggle_play(k[5:])
        elif k and k.startswith("sigma:"):
            s.sigma_scale = k[6:]
        elif k and k.startswith("style:"):
            st["style"] = k[6:]
        elif k == "lines":
            st["lines"] = not st["lines"]
        elif k == "smooth":
            st["smooth"] = not st["smooth"]
        elif k == "mass":
            st["msg"] = toggle_mass()
        elif k == "domain":
            st["msg"] = toggle_domain()
        elif k and k.startswith("value:"):
            st["msg"] = set_value(k[6:])
        elif k == "log":
            s.spec_log = not s.spec_log
        elif k and k.startswith("limits:"):
            set_mode(k[7:])
        elif k and k.startswith("field:"):
            begin_edit(k[6:])
        else:
            for c, b in bands.items():
                if abs(y - b["y"]) < 9 and px0 - 8 <= x <= px0 + 312:
                    st["drag"], st["knob"] = "band:" + c, None
                    drag_to(x, y)
            for c, sl in sliders.items():
                if st["drag"] is None and abs(y - sl["y"]) < 12 and px0 - 8 <= x <= px0 + 318 and s.role[c] != "none":
                    st["drag"] = "slider:" + c
                    st["knob"] = None
                    if s.scalar(c):
                        s.selected = c
                    drag_to(x, y)
        change()

    @win.event
    def on_mouse_drag(x, y, dx, dy, button, mod):
        drag_to(x, y)

    @win.event
    def on_mouse_release(x, y, button, mod):
        st["drag"] = None
        st["knob"] = None
        st["sweep_due"] = 0.0

    @win.event
    def on_mouse_scroll(x, y, sx_, sy_):
        s = st["state"]
        if s.scalar(s.selected):
            s.step(s.selected, int(sy_), blending())
            st["sweep_due"] = time.perf_counter() + 0.2
        change()

    lab["status"].text = f"Not on this GPU path: {NOT_COVERED}"
    open_archive(start)
    if drive is not None:                 # tests: run a script against the live handlers
        drive(dict(st=st, win=win, panel=panel, sliders=sliders, bands=bands, disp=disp, hosts=hosts, px0=px0, lab=lab))
    if args.measure:
        st["measure"] = Measure(args, st, open_archive, win, pyglet)
    pyglet.app.run(interval=0 if args.fps <= 0 else 1.0 / args.fps)
    res = st["measure"].results if st["measure"] is not None else None
    win.close()
    return res


#: Perspectives the window measurement plays through (role assignments + what moves).
WINDOW_PERSPECTIVES = {
    "map_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"), "temperature", "time"),
    "vorticity_map_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"), "zeta", "time"),
    "divergence_map_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"), "delta", "time"),
    "wind_speed_map_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"), "wind_speed", "time"),
    "wind_speed_map_play_sigma": (dict(time="slice", vertical="slice", latitude="y", longitude="x"),
                                  "wind_speed", "vertical"),
    "geopotential_map_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"),
                                   "geopotential", "time"),
    "ln_ps_map_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"), "ln_ps", "time"),
    "time_height_play_longitude": (dict(time="x", vertical="y", latitude="slice", longitude="slice"),
                                   "temperature", "longitude"),
    "hovmoller_play_latitude": (dict(time="y", vertical="slice", latitude="slice", longitude="x"),
                                "u", "latitude"),
    "zonal_mean_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"), "u", "time"),
    "time_lat_zonal_mean_play_sigma": (dict(time="x", vertical="slice", latitude="y", longitude="reduce"),
                                       "temperature", "vertical"),
    "meridional_section_play_longitude": (dict(time="slice", vertical="y", latitude="x", longitude="slice"),
                                          "wind_speed", "longitude"),
    "profile_play_time": (dict(time="slice", vertical="y", latitude="slice", longitude="slice"),
                          "temperature", "time"),
    "latitude_line_play_time": (dict(time="slice", vertical="slice", latitude="x", longitude="reduce"),
                                "u", "time"),
    "time_series_play_longitude": (dict(time="x", vertical="slice", latitude="slice", longitude="slice"),
                                   "temperature", "longitude"),
    # fourth entry, options: rng (ranges; 90 -> -90 E is a night side), op (reductions), smooth
    "time_lat_night_mean_play_sigma": (dict(time="x", vertical="slice", latitude="y", longitude="reduce"),
                                       "temperature", "vertical", dict(rng=dict(longitude=[90.0, -90.0]))),
    "night_mean_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"), "u", "time",
                             dict(rng=dict(longitude=[90.0, -90.0]))),
    "zonal_mean_wind_speed_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"),
                                        "wind_speed", "time"),
    "night_mean_wind_speed_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"),
                                        "wind_speed", "time", dict(rng=dict(longitude=[90.0, -90.0]))),
    # vertical means (delta sigma) and the smooth colour map
    "column_mean_map_play_time": (dict(time="slice", vertical="reduce", latitude="y", longitude="x"),
                                  "temperature", "time", dict(op=dict(vertical="mean"))),
    "upper_mean_wind_speed_map_play_time": (dict(time="slice", vertical="reduce", latitude="y", longitude="x"),
                                            "wind_speed", "time",
                                            dict(op=dict(vertical="mean"), rng=dict(vertical=[0.0, 0.3]))),
    "zonal_mean_smooth_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"), "u", "time",
                                    dict(smooth=True)),
    # surface-pressure-weighted horizontal means
    "zonal_mean_ps_weighted_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"),
                                         "u", "time", dict(mass=True)),
    "night_mean_ps_weighted_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"),
                                         "temperature", "time", dict(mass=True, rng=dict(longitude=[90.0, -90.0]))),
    # spectra: slots latitude/longitude hold degree n / order m
    "power_vs_degree_play_time": (dict(time="slice", vertical="slice", latitude="x", longitude="reduce"),
                                  "temperature", "time", dict(domain="spectral")),
    "power_triangle_play_sigma": (dict(time="slice", vertical="slice", latitude="x", longitude="y"),
                                  "temperature", "vertical", dict(domain="spectral")),
    "phase_triangle_play_time": (dict(time="slice", vertical="slice", latitude="x", longitude="y"),
                                 "temperature", "time", dict(domain="spectral", value="amplitude")),
    "ke_degree_vs_time_play_sigma": (dict(time="x", vertical="slice", latitude="y", longitude="reduce"),
                                     "kinetic_energy", "vertical", dict(domain="spectral")),
    "ke_degree_vs_sigma_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"),
                                     "kinetic_energy", "time", dict(domain="spectral")),
}


def _stats(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return None
    return dict(median=float(np.median(x)), p90=float(np.percentile(x, 90)),
                p99=float(np.percentile(x, 99)), max=float(x.max()), n=int(x.size))


class Measure:
    """Plays each requested perspective for N frames and records frame times."""

    def __init__(self, args, st, open_archive, win, pyglet):
        names = list(WINDOW_PERSPECTIVES) if args.measure == "all" else args.measure.split(",")
        names = [m for n in names for m in ([x + n[3:] for x in WINDOW_PERSPECTIVES] if n.split("+")[0] == "all" else [n])]
        unknown = [n for n in names if n.split("+")[0] not in WINDOW_PERSPECTIVES or not set(n.split("+")[1:]) <= {"contours", "lines"}]
        if unknown:
            raise SystemExit(f"unknown perspectives {unknown}; choose from {list(WINDOW_PERSPECTIVES)} or all")
        self.names = names
        self.n = args.measure_frames
        self.shot = args.screenshot
        self.st, self.win, self.pyglet = st, win, pyglet
        self.out = Path(args.out)
        self.i, self.count, self.times, self.parts = -1, 0, [], []
        self.results = dict(perspectives=[])
        self.next()

    def next(self):
        st = self.st
        if self.i >= 0:
            self.finish()
        self.i += 1
        if self.i >= len(self.names):
            self.pyglet.app.exit()
            return
        name, *more = self.names[self.i].split("+")
        roles, q, play, *opt = WINDOW_PERSPECTIVES[name]
        opt = opt[0] if opt else {}
        s = st["state"]
        s.set_domain(opt.get("domain", "grid"))
        s.quantity = q = here(s.archive, q)
        s.rng = s.full_ranges()
        s.rng.update({c: list(v) for c, v in opt.get("rng", {}).items()})
        s.chosen.update(roles)
        s.op.update(dict(longitude="mean", latitude="mean", vertical="max"), **opt.get("op", {}))
        st["smooth"] = bool(opt.get("smooth"))
        s.mass = bool(opt.get("mass"))
        s.spec_value = opt.get("value", "power")
        s.selected = play
        s.play(play)
        self.play, self.seen = play, set()
        st["disp"].clear()
        lines = "lines" in more
        st.update(style="contours" if "contours" in more else "map", pending=None, lines=lines)
        st["flip_ms"].clear()
        st["draw_ms"].clear()
        self.count, self.times, self.parts = 0, [], []

    def tick(self, dt):
        pass

    def record(self, now, split):
        self.times.append(now)
        self.parts.append(list(split[:4]) + [0] * (4 - len(split[:4])))
        self.count += 1
        self.seen.add(self.st["state"].value[self.play])
        if self.count == self.n:
            if self.shot:
                buf = self.pyglet.image.get_buffer_manager().get_color_buffer()
                buf.save(str(self.out / f"{self.shot}-{self.names[self.i]}.png"))
            self.next()

    def finish(self):
        t = np.array(self.times)
        dt = np.diff(t)[10:] * 1e3
        sp = np.array(self.parts)[10:]
        st = self.st
        self.results["perspectives"].append(dict(
            name=self.names[self.i], frames=int(dt.size), played=self.play, distinct_values=len(self.seen), presented_frame_ms=_stats(dt),
            fps_at_median=float(1e3 / np.median(dt)), frac_over_16_7ms=float((dt > 1e3 / 60).mean()),
            parts_ms=dict(wait_for_gpu=_stats(sp[:, 0]), texture_upload=_stats(sp[:, 1]),
                          submit_to_ready=_stats(sp[:, 2]), ui_update=_stats(sp[:, 3]),
                          gl_draw=_stats(st["draw_ms"][10:]), flip_and_event_loop=_stats(st["flip_ms"][10:]))))
        from pyglet import gl
        self.results.update(sigma_scale=st["state"].sigma_scale, gl_renderer=gl.gl_info.get_renderer(), window=[self.win.width, self.win.height],
                            archive=st["state"].info.label, layout=st["layout"])
        r = self.results["perspectives"][-1]
        print(f"{r['name']:38s} median {r['presented_frame_ms']['median']:.2f} ms ({r['fps_at_median']:.0f} FPS) "
              f"p99 {r['presented_frame_ms']['p99']:.2f} ms  over 16.7 ms: {100 * r['frac_over_16_7ms']:.1f}%",
              flush=True)


def render_png(info, sel, out, layout="strided", size=(860, 560), sigma_scale="linear", contour=False,
               limits=None, interval=None, smooth=False):
    """Headless: one selection to a PNG (plot area only, no axes or colour bar)."""
    arch = GpuArchive(info)
    eng = Engine(arch, layout=layout)
    pw, ph = size
    lay = display.build(info.on(QUANTITIES[sel["quantity"]]), sel, pw, ph, sigma_scale=sigma_scale)
    vals, plan = eng.evaluate(sel, lay["points"])
    signed, dev = plan.q.signed, lambda k: [cp.asarray(a) for a in lay[k]]
    rgba = cp.empty((ph, pw), dtype=cp.uint32)
    tiles = cp.empty(contours.tiles_for(pw, ph) + (3,), dtype=cp.int32)
    lut_h = host_lut(signed)
    if signed and limits is not None:
        lut_h = contours.centred(lut_h, *limits)
    lut = cp.asarray(lut_h)
    contour = contour and lay["kind"] == "field" and not lay["phase"]
    signed = signed and sel.get("domain") != "spectral"
    if sel.get("domain") == "spectral" and sel.get("value") == "amplitude" and not lay["phase"]:
        vals = vals[0]
    if lay["phase"]:
        eng.present_phase(vals, cp.asarray(lay["ix"]), cp.asarray(lay["iy"]), rgba, limits=limits)
    elif contour:
        eng.present_contours(vals, dev("bx"), dev("by"), rgba, tiles, lut=lut, limits=limits, signed=signed,
                             interval=interval)
    elif lay["kind"] == "field" and smooth and "smooth" in lay:
        eng.present_smooth(vals, *[[cp.asarray(a) for a in b] for b in lay["smooth"]], rgba, lut=lut, limits=limits,
                           signed=signed)
    elif lay["kind"] == "field":
        eng.present(vals, cp.asarray(lay["ix"]), cp.asarray(lay["iy"]), rgba, lut=lut, limits=limits, signed=signed)
    elif lay["kind"] == "line":
        eng.present_line(vals, dev("line"), rgba, profile=lay["y"] is not None, dots=lay["dots"], limits=limits,
                         signed=signed, exact_limits=limits is not None)
    else:
        eng.present_value(vals, rgba)
    host, lims = eng.fetch(rgba), eng.fetch(eng.lim)
    if lay["kind"] == "value":
        print(f"value {float(lims[0]):.7g} {plan.q.units} (no plot axis: nothing drawn)")
        return None
    if contour:
        contours.stamp(host, eng.fetch(tiles), lut_h, lims)
    name = Path(out) / f"png-{sel['quantity']}-{time.time_ns() // 1_000_000}.png"
    write_png(name, host)
    print("wrote", name, "limits", [float(v) for v in lims[:2]],
          *(["interval", float(f"{lims[2]:.6g}")] if contour else []))
    return name


__all__ = ["run", "render_png", "ORDER"]
