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

import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cupy as cp
import numpy as np

from . import contours, display, overlays
from .archive import GpuArchive, fmt_time
from .catalog import COORDS, NOT_COVERED, QUANTITIES, SAME, SPECTRA
from .controls import EDIT_KEYS, FIELDS, KEYS, LIMIT_MODES, Controls
from .engine import MAX_LEVELS, ORDER, Engine, write_png
from .frames import Frames, host_lut
from .overlays import LINES
from .state import QUANTITY_ROWS, ROLE_BUTTONS, State, here
from .strokes import LineLayer, inks

PLAY = {False: "▶", True: "❚❚"}     # the button that plays a slice, by whether it is playing
NAMES = dict(time="time", vertical="σ", latitude="latitude", longitude="longitude")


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

    def save():
        Path(args.out).mkdir(parents=True, exist_ok=True)
        name = Path(args.out) / f"explorer-{st['state'].quantity}-{int(time.time())}.png"
        pyglet.image.get_buffer_manager().get_color_buffer().save(str(name))
        return name

    def rearrange():
        if st["layout"] == "rearranged":
            st["eng"].rearrange(st["state"].q)

    def toggle_help():
        lab["help"].visible = not lab["help"].visible

    controls = Controls(st, SimpleNamespace(
        open_archive=lambda i: open_archive(i), rearrange=rearrange, save=save, toggle_help=toggle_help,
        set_layout=lambda name: st["eng"].set_layout(name, st["state"].q), quit=pyglet.app.exit))
    disp, blending = controls.disp, controls.blending
    frames = Frames(st, controls, pw, ph)
    hosts, luts = frames.hosts, frames.luts

    def set_text(name, text):
        if lab[name].text != text:
            lab[name].text = text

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

    def show(fr, now):
        t0 = time.perf_counter()
        fr["ev"].synchronize()
        lims = tuple(float(v) for v in frames.host_lims[fr["slot"]][:3])
        t1 = time.perf_counter()
        if fr["contour"]:
            contours.stamp(hosts[fr["slot"]], frames.host_tiles[fr["slot"]], fr["lut"], lims)
        if fr["line_step"]:
            contours.stamp_plain(hosts[fr["slot"]], frames.host_line_tiles[fr["slot"]], fr["line_step"], *inks(fr["sel"]["quantity"]))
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
            st["pending"] = frames.submit(0, now)
        fr = st["pending"]
        if fr is not None:
            show(fr, now)
            s = st["state"]
            p = s.playing
            if p is not None and st["drag"] != "slider:" + p:
                s.advance(p, dt, st["speed"][p], blending())
            st["pending"] = frames.submit(1 - fr["slot"], now)
        else:
            set_text("notes", st["msg"])
        t3 = time.perf_counter()
        win.clear()
        batch.draw()
        st["drawn"] = time.perf_counter()
        st["draw_ms"].append((st["drawn"] - t3) * 1e3)
        if st["measure"] is not None and fr is not None:
            st["measure"].record(now, st["split"])

    typing = pyglet.window.key.MOTION_BACKSPACE
    #: some keys have two names in pyglet (Enter is Return): look the symbols up, not the names
    names = {getattr(pyglet.window.key, name): name for name in (*KEYS, *EDIT_KEYS)}

    @win.event
    def on_text(text):
        controls.type(text)

    @win.event
    def on_text_motion(motion):
        if motion == typing:
            controls.backspace()

    @win.event
    def on_key_press(sym, mod):
        name = names.get(sym)
        if st["edit"] is not None:             # typing a number: no shortcuts
            controls.end_edit(name)
            return pyglet.event.EVENT_HANDLED
        controls.key(name, bool(mod & pyglet.window.key.MOD_SHIFT))

    @win.event
    def on_mouse_press(x, y, button, mod):
        k = hit(x, y)
        controls.click(k)
        if k is None:
            f, role = (x - px0) / 304, st["state"].role
            on = (["band:" + c for c, b in bands.items() if abs(y - b["y"]) < 9 and px0 - 8 <= x <= px0 + 312]
                  + ["slider:" + c for c, sl in sliders.items()
                     if abs(y - sl["y"]) < 12 and px0 - 8 <= x <= px0 + 318 and role[c] != "none"])
            if on:
                controls.grab(on[0], f)

    @win.event
    def on_mouse_drag(x, y, dx, dy, button, mod):
        controls.drag((x - px0) / 304)

    @win.event
    def on_mouse_release(x, y, button, mod):
        controls.release()

    @win.event
    def on_mouse_scroll(x, y, sx, sy):
        controls.wheel(int(sy))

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
