"""Interactive window: any role assignment of time, sigma, latitude and longitude.

Right-hand panel: choose the archive and the quantity; for each coordinate a
row of role buttons (x, y, fixed, mean, min, max) and a slider for its fixed
value (or, for time on an axis or reduced, its first/last saved state).
Choosing x or y for a coordinate swaps roles with the coordinate that held
it; giving an axis coordinate another role hands the axis to the next free
coordinate, so a plot always has two axes. Space plays the active fixed
coordinate (click a coordinate's name to make it active).

Keys: Space play/pause, Left/Right step the active coordinate, Up/Down choose
the active coordinate, Q/Shift-Q quantity, A/Shift-A archive, I blend between
saved states (off: saved states only), N snap sigma to native levels, K colour
limits (sweep / frame / hold), L layout (strided / rearranged), +/- speed,
S save PNG, H help, Esc quit.

The frame is computed on the GPU and copied to pinned host memory for the
OpenGL texture (CUDA-OpenGL interop is unavailable under WSL2); frame N+1 is
computed while frame N is drawn.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import cupy as cp
import numpy as np

import display
from archive import GpuArchive, fmt_time, sigma_label
from engine import (fmin_reduce, fmax_reduce, COORDS, NO_QUADRATURE, NO_VERTICAL_MEAN, NOT_COVERED, ORDER, QUANTITIES, Engine,
                    SelectionError, available, has_vertical, write_png)

ROLE_BUTTONS = ("x", "y", "fixed", "mean", "min", "max")
NAMES = dict(time="time", vertical="σ", latitude="latitude", longitude="longitude")


class State:
    """Roles and remembered values of the four coordinates for one archive."""

    def __init__(self, info, quantity=None):
        self.info = info
        qs = [q.id for q in available(info)]
        self.quantity = quantity if quantity in qs else ("temperature" if "temperature" in qs else qs[0])
        S = info.times.size
        self.role = dict(time="fixed", vertical="fixed", latitude="y", longitude="x")
        self.op = dict(time="mean", vertical="max", latitude="mean", longitude="mean")
        self.value = dict(time=float(S - 1),
                          vertical=float(info.full_levels[info.nlev // 2]) if info.nlev else 1.0,
                          latitude=0.0, longitude=0.0)
        self.trange = [0, S - 1]
        self.snap = False
        self.active = "time"
        self.fit_vertical()

    @property
    def q(self):
        return QUANTITIES[self.quantity]

    def vertical_ok(self):
        return has_vertical(self.info, self.q)

    def fit_vertical(self):
        if not self.vertical_ok():
            if self.role["vertical"] in ("x", "y"):
                self.hand_over(self.role["vertical"], exclude="vertical")
            self.role["vertical"] = "none"
        elif self.role["vertical"] == "none":
            self.role["vertical"] = "fixed"
        if self.role[self.active] == "none":
            self.active = "time"

    def coords(self):
        return [c for c in COORDS if self.role[c] != "none"]

    def hand_over(self, axis, exclude):
        """Give ``axis`` to the first coordinate that is neither an axis nor absent."""
        for c in COORDS:
            if c != exclude and self.role[c] not in ("x", "y", "none"):
                self.role[c] = axis
                return
        raise SelectionError("no coordinate left to take the axis")

    def allowed(self, c, button):
        if self.role[c] == "none":
            return False, "absent for this quantity"
        if button == "mean" and c == "vertical":
            return False, NO_VERTICAL_MEAN
        if button in ("mean", "min", "max") and c in ("latitude", "longitude") and not self.info.quadrature:
            return False, NO_QUADRATURE
        return True, ""

    def set_role(self, c, button):
        ok, why = self.allowed(c, button)
        if not ok:
            return why
        old = self.role[c]
        new = "reduce" if button in ("mean", "min", "max") else button
        if new == "reduce":
            self.op[c] = button
        if new in ("x", "y"):
            holder = next((d for d in COORDS if d != c and self.role[d] == new), None)
            if holder is not None:
                if old == "reduce" and not self.allowed(holder, self.op[c])[0]:
                    old = "fixed"
                elif old == "reduce":
                    self.op[holder] = self.op[c]
                self.role[holder] = old
        elif old in ("x", "y"):
            self.role[c] = new
            try:
                self.hand_over(old, exclude=c)
            except SelectionError:
                self.role[c] = old
                return "a plot needs two axes"
        self.role[c] = new
        return ""

    def selection(self):
        sel = {"quantity": self.quantity}
        S = self.info.times.size
        for c in COORDS:
            r = self.role[c]
            part = {"role": r}
            if r == "reduce":
                part["op"] = self.op[c]
            if c == "time" and r != "fixed":
                part["first"], part["last"] = self.trange
            elif c == "time":
                part["index"] = min(max(self.value["time"], 0.0), S - 1)
            elif c == "vertical" and r == "fixed":
                if self.snap:
                    part["level"] = int(np.argmin(np.abs(np.log(self.info.full_levels) - math.log(self.value["vertical"]))))
                else:
                    part["sigma"] = self.value["vertical"]
            elif c in ("latitude", "longitude") and r == "fixed":
                part["value"] = self.value[c]
            sel[c] = part
        return sel

    # slider fraction <-> value
    def frac(self, c):
        v, info = self.value[c], self.info
        if c == "time":
            return v / max(info.times.size - 1, 1)
        if c == "vertical":
            lo, hi = math.log(info.full_levels[0]), math.log(info.full_levels[-1])
            return (math.log(v) - lo) / (hi - lo) if hi > lo else 0.0
        return (v + 90) / 180 if c == "latitude" else (v + 180) / 360

    def set_frac(self, c, f, interp=False):
        f = min(max(f, 0.0), 1.0)
        info = self.info
        if c == "time":
            x = f * (info.times.size - 1)
            self.value[c] = x if interp else float(round(x))
        elif c == "vertical":
            lo, hi = math.log(info.full_levels[0]), math.log(info.full_levels[-1])
            self.value[c] = math.exp(lo + f * (hi - lo))
        elif c == "latitude":
            self.value[c] = -90 + 180 * f
        else:
            self.value[c] = -180 + 360 * f

    def step(self, c, n, interp=False):
        info = self.info
        if c == "time":
            S = info.times.size
            self.value[c] = (round(self.value[c]) + n) % S
        elif c == "vertical":
            k = int(np.argmin(np.abs(info.full_levels - self.value[c])))
            self.value[c] = float(info.full_levels[min(max(k + n, 0), info.nlev - 1)])
        elif c == "latitude":
            self.value[c] = min(max(self.value[c] + n, -90.0), 90.0)
        else:
            self.value[c] = (self.value[c] + n + 180) % 360 - 180

    def advance(self, c, dt, speed, interp):
        """Playback of the active fixed coordinate; wraps around. Time moves through
        saved states (speed in states per second) unless blending is on."""
        info = self.info
        if c == "time":
            S = info.times.size
            pos = getattr(self, "_tpos", self.value["time"])
            if abs(pos - self.value["time"]) >= 1:        # moved by hand meanwhile
                pos = self.value["time"]
            pos += speed * dt
            if pos >= S - (0 if not interp else 1):
                pos = 0.0
            self._tpos = pos
            self.value["time"] = min(pos, S - 1) if interp else float(min(math.floor(pos), S - 1))
        else:
            f = self.frac(c) + dt * speed / 200.0
            self.set_frac(c, f - math.floor(f) if f > 1 else f, interp)

    def describe(self, plan):
        """Plain description of the selection for the title lines."""
        info, q = self.info, self.q
        axes = {self.role[c]: c for c in COORDS if self.role[c] in ("x", "y")}
        head = f"{NAMES[axes['y']]} × {NAMES[axes['x']]}"
        parts = []
        for c in COORDS:
            r = self.role[c]
            if r == "fixed":
                if c == "time":
                    x = self.value["time"]
                    parts.append(f"time {fmt_time(float(plan.coords['time'].positions[0]))}"
                                 + (f" (saved state {int(round(x))})" if x == round(x) else " (blend)"))
                elif c == "vertical":
                    sel = self.selection()["vertical"]
                    parts.append(f"σ = {sigma_label(info.full_levels[sel['level']])} (native level {sel['level'] + 1})"
                                 if "level" in sel else f"σ = {sigma_label(self.value['vertical'])}")
                else:
                    parts.append(f"{c} {self.value[c]:.1f}°")
            elif r == "reduce":
                f = plan.coords[c].fold
                parts.append(f"{NAMES[c]} {self.op[c]}" + (" (folded)" if f else ""))
        return f"{q.name} ({q.symbol}, {q.units}) · {head} · " + " · ".join(parts)


def run(infos, args):
    import pyglet
    from pyglet import gl

    if not infos:
        raise SystemExit("no spectral archives found")
    W, H = (int(v) for v in args.size.lower().split("x"))
    x0, y0 = 78, 84
    pw, ph = W - 78 - 420, H - 84 - 118
    win = pyglet.window.Window(W, H, caption="Spectral archive explorer (experimental, GPU)",
                               vsync=False, resizable=False)
    batch = pyglet.graphics.Batch()
    bg, fg = pyglet.graphics.Group(0), pyglet.graphics.Group(1)
    tex = pyglet.image.Texture.create(pw, ph, internalformat=gl.GL_RGBA8)
    gl.glBindTexture(tex.target, tex.id)
    gl.glTexParameteri(tex.target, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
    gl.glTexParameteri(tex.target, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
    sprite = pyglet.sprite.Sprite(tex, x=x0, y=y0, batch=batch, group=bg)
    cb_x = x0 + pw + 16
    cbars = {}
    for name in ("signed", "sequential"):
        t = pyglet.image.Texture.create(1, 256, internalformat=gl.GL_RGBA8)
        gl.glBindTexture(t.target, t.id)
        from engine import lut_diverging, lut_sequential
        lut = np.ascontiguousarray((lut_diverging() if name == "signed" else lut_sequential()).astype(np.uint32))
        gl.glTexSubImage2D(t.target, 0, 0, 0, 1, 256, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, lut.ctypes.data)
        s = pyglet.sprite.Sprite(t, x=cb_x, y=y0, batch=batch, group=bg)
        s.scale_x, s.scale_y = 16, ph / 256
        cbars[name] = s
    frame_box = pyglet.shapes.Box(x0 - 1, y0 - 1, pw + 2, ph + 2, thickness=1, color=(150, 150, 150),
                                  batch=batch, group=fg)
    gray, white, dim = (200, 200, 200, 255), (255, 255, 255, 255), (150, 150, 150, 255)
    L = lambda text, x, y, size=10, color=gray, **kw: pyglet.text.Label(  # noqa: E731
        text, x=x, y=y, font_size=size, color=color, batch=batch, group=fg, **kw)
    lab = dict(title=L("", 12, H - 22, 11, white), sub=L("", 12, H - 42, 9), notes=L("", 12, H - 60, 9, dim),
               cb_hi=L("", cb_x + 20, y0 + ph - 10, 9), cb_lo=L("", cb_x + 20, y0 + 2, 9),
               cb_units=L("", cb_x + 22, y0 + ph // 2, 9, anchor_y="center"),
               xlab=L("", x0 + pw // 2, y0 - 40, 9, anchor_x="center"),
               ylab=L("", 14, y0 + ph // 2, 9, anchor_x="center", anchor_y="center", rotation=90),
               fps=L("", x0 + pw, H - 42, 9, anchor_x="right"),
               status=L("", 12, 4, 8, dim),
               help=L("Space play · ←/→ step · ↑/↓ active coordinate · Q quantity · A archive · I blend states · "
                      "N native σ · K limits · L layout · S png · H help · Esc", 12, 20, 8, dim))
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
    for i, q in enumerate(QUANTITIES.values()):
        x = px0 + (i % 2) * 160
        y = qy0 - 22 - (i // 2) * 21
        QPOS[q.id] = button("q:" + q.id, q.name[:24], x, y, 156)
    cy0 = qy0 - 22 - 6 * 21 - 12
    ROW = 92
    sliders = {}
    for j, c in enumerate(COORDS):
        top = cy0 - j * ROW
        button("c:" + c, NAMES[c], px0, top - 18, 80)
        for k, b in enumerate(ROLE_BUTTONS):
            button(f"r:{c}:{b}", b, px0 + 86 + k * 39, top - 18, 36)
        track = pyglet.shapes.Rectangle(px0, top - 44, 310, 4, color=(90, 90, 90), batch=batch, group=bg)
        knob = pyglet.shapes.Rectangle(px0, top - 51, 6, 18, color=(240, 200, 60), batch=batch, group=fg)
        knob2 = pyglet.shapes.Rectangle(px0, top - 51, 6, 18, color=(240, 200, 60), batch=batch, group=fg)
        sliders[c] = dict(track=track, knob=knob, knob2=knob2, y=top - 42, label=L("", px0, top - 70, 9))
    tick_labels, tick_marks = [], []

    st = dict(archive=None, arch=None, eng=None, state=None, layout=args.layout, play=False, interp=False,
              speed=dict(time=12.0, vertical=20.0, latitude=20.0, longitude=20.0), limits="sweep",
              hold=None, sweep=None, sweep_key=None, sweep_due=0.0, drag=None, frames=[],
              last=time.perf_counter(), pending=None, msg="", layout_key=None, lay=None, text_at=0.0,
              measure=None, records=[], flip_ms=[], draw_ms=[], split=[0, 0, 0, 0])
    rgba = cp.empty((ph, pw), dtype=cp.uint32)
    pinned = [cp.cuda.alloc_pinned_memory(ph * pw * 4 + 8) for _ in range(2)]
    hosts = [np.frombuffer(p, np.uint32, ph * pw).reshape(ph, pw) for p in pinned]
    host_lims = [np.frombuffer(p, np.float32, 2, offset=ph * pw * 4) for p in pinned]

    def set_text(name, text):
        if lab[name].text != text:
            lab[name].text = text

    def open_archive(i):
        i %= len(infos)
        info = infos[i]
        old = st["state"]
        if st["arch"] is not None:
            st["eng"] = None
            st["arch"].free()
            st["arch"] = None
            cp.get_default_memory_pool().free_all_blocks()
        set_text("title", f"loading {info.label} ...")
        st["arch"] = GpuArchive(info)
        st["eng"] = Engine(st["arch"], layout=st["layout"])
        st["archive"] = i
        s = State(info, old.quantity if old else None)
        if old is not None:                      # keep the perspective where it still applies
            for c in COORDS:
                if old.role[c] != "none" and s.role[c] != "none":
                    s.role[c] = old.role[c]
                    s.op[c] = old.op[c]
            if not info.quadrature:
                for c in ("latitude", "longitude"):
                    if s.role[c] == "reduce":
                        s.role[c] = "fixed"
            s.active = old.active if s.role.get(old.active) != "none" else "time"
            axes = [c for c in COORDS if s.role[c] in ("x", "y")]
            if sorted(s.role[c] for c in axes) != ["x", "y"]:
                s.role.update(time="fixed", latitude="y", longitude="x")
                if s.role["vertical"] != "none":
                    s.role["vertical"] = "fixed"
        st["state"] = s
        st["pending"] = None
        st["layout_key"] = None
        st["sweep"] = st["sweep_key"] = None
        a = info
        set_text("arch", f"{i + 1}/{len(infos)}  {a.run_id[:38]}")
        set_text("arch2", f"{a.solver.upper()} · L={a.l_max} · {a.nlev or 'no'} levels · {a.times.size} saved states · "
                          f"{st['arch'].A.nbytes / 2**20:.0f} MiB on GPU")
        set_text("arch3", a.label[-60:])

    def layout_for(sel):
        key = (sel["quantity"],) + tuple((c, sel[c]["role"], sel[c].get("first"), sel[c].get("last"),
                                          sel[c].get("op")) for c in COORDS)
        if key != st["layout_key"]:
            lay = display.build(st["state"].info, sel, pw, ph)
            lay["ix_d"], lay["iy_d"] = cp.asarray(lay["ix"]), cp.asarray(lay["iy"])
            st["lay"], st["layout_key"] = lay, key
            make_ticks(lay)
        return st["lay"]

    def make_ticks(lay):
        for t in tick_labels + tick_marks:
            t.delete()
        tick_labels.clear()
        tick_marks.clear()
        for px, text in display.ticks(lay["x"], pw):
            tick_labels.append(L(text, int(x0 + px), y0 - 18, 8, anchor_x="center"))
            tick_marks.append(pyglet.shapes.Line(x0 + px, y0 - 5, x0 + px, y0, color=(150, 150, 150),
                                                 batch=batch, group=fg))
        for py, text in display.ticks(lay["y"], ph):
            tick_labels.append(L(text, x0 - 8, int(y0 + py), 8, anchor_x="right", anchor_y="center"))
            tick_marks.append(pyglet.shapes.Line(x0 - 5, y0 + py, x0, y0 + py, color=(150, 150, 150),
                                                 batch=batch, group=fg))
        set_text("xlab", lay["x"]["label"])
        set_text("ylab", lay["y"]["label"])

    def sweep_limits(sel, active):
        """Colour limits over the active coordinate's range (coarse samples), host sync."""
        eng, s = st["eng"], st["state"]
        vals = []
        lay = display.build(s.info, sel, 96, 64, budget=2_000_000)
        n = 12 if s.role[active] == "fixed" else 1
        for i in range(n):
            ss = {k: (dict(v) if isinstance(v, dict) else v) for k, v in sel.items()}
            if n > 1:
                f = (i + 0.5) / n
                if active == "time":
                    ss["time"]["index"] = float(round(f * (s.info.times.size - 1)))
                elif active == "vertical":
                    lo, hi = math.log(s.info.full_levels[0]), math.log(s.info.full_levels[-1])
                    ss["vertical"] = {"role": "fixed", "sigma": math.exp(lo + f * (hi - lo))}
                elif active == "latitude":
                    ss["latitude"]["value"] = -90 + 180 * f
                else:
                    ss["longitude"]["value"] = -180 + 360 * f
            v, _ = eng.evaluate(ss, lay["points"])
            with eng.stream:                   # same stream as the values (non-blocking)
                vals.append(cp.stack([fmin_reduce(v), fmax_reduce(v)]))
        with eng.stream:
            mm = cp.stack(vals)
        mm = eng.fetch(mm)
        lo, hi = float(np.nanmin(mm[:, 0])), float(np.nanmax(mm[:, 1]))
        if s.q.signed:
            a = max(abs(lo), abs(hi))
            lo, hi = -a, a
        return (lo, hi) if np.isfinite(lo) and np.isfinite(hi) else None

    def limits_for(sel, now):
        """sweep: limits over the active fixed coordinate's whole range, recomputed when
        the perspective changes (at once) or another fixed value changes (debounced)."""
        s = st["state"]
        if st["limits"] == "frame":
            return None
        if st["limits"] == "hold":
            return st["hold"]
        active = s.active if s.role[s.active] == "fixed" else None
        persp = (st["archive"], sel["quantity"], active) + tuple(
            (c, sel[c]["role"], sel[c].get("op"), sel[c].get("first"), sel[c].get("last")) for c in COORDS)
        vals = tuple((sel[c].get("index"), sel[c].get("sigma"), sel[c].get("level"), sel[c].get("value"))
                     for c in COORDS if c != active)
        if persp != st["sweep_key"] or (vals != st.get("sweep_vals") and now >= st["sweep_due"]):
            st["sweep"] = sweep_limits(sel, active or "time")
            st["sweep_key"], st["sweep_vals"] = persp, vals
        return st["sweep"]

    def submit(slot, now):
        s, eng = st["state"], st["eng"]
        sel = s.selection()
        try:
            lay = layout_for(sel)
            lims = limits_for(sel, now)
            vals, plan = eng.evaluate(sel, lay["points"], interpolate_time=st["interp"])
            eng.present(vals, lay["ix_d"], lay["iy_d"], rgba, lut="signed" if s.q.signed else "sequential",
                        limits=lims, signed=s.q.signed)
            rgba.get(stream=eng.stream, out=hosts[slot], blocking=False)
            eng.lim.get(stream=eng.stream, out=host_lims[slot], blocking=False)
            ev = eng.stream.record()
            st["msg"] = ""
        except SelectionError as err:
            st["msg"] = str(err)
            return None
        return dict(ev=ev, slot=slot, plan=plan, lay=lay, sel=sel, submitted=time.perf_counter(),
                    lims=lims)

    def show(fr, now):
        t0 = time.perf_counter()
        fr["ev"].synchronize()
        t1 = time.perf_counter()
        gl.glBindTexture(tex.target, tex.id)
        gl.glTexSubImage2D(tex.target, 0, 0, 0, pw, ph, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE,
                           hosts[fr["slot"]].ctypes.data)
        t2 = time.perf_counter()
        st["split"] = [(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t1 - fr["submitted"]) * 1e3]
        st["last_lims"] = tuple(float(v) for v in host_lims[fr["slot"]])
        st["labels_due"] = now - st["text_at"] > 1 / 12 or not st["play"]
        update_panel()
        if now - st["text_at"] > 1 / 12 or not st["play"]:
            st["text_at"] = now
            s, plan = st["state"], fr["plan"]
            lo, hi = st["last_lims"]
            set_text("cb_hi", f"{hi:.4g}")
            set_text("cb_lo", f"{lo:.4g}")
            set_text("cb_units", s.q.units)
            for name, spr in cbars.items():
                spr.visible = (name == "signed") == s.q.signed
            set_text("title", s.describe(plan))
            lay = fr["lay"]
            samp = []
            for a in ("x", "y"):
                spec = lay[a]
                n = spec["positions"].size
                samp.append(f"{a}: {n} {'saved states' if spec['coordinate'] == 'time' else 'native levels' if spec['coordinate'] == 'vertical' else 'samples (exact synthesis)'}")
            set_text("sub", "   ".join(samp) + f"   limits: {st['limits']}   layout: {st['layout']}"
                     + ("   time blend on" if st["interp"] else ""))
            set_text("notes", st["msg"] or "; ".join(plan.notes))
            if len(st["frames"]) >= 10:
                set_text("fps", f"{1 / np.mean(st['frames'][-30:]):.0f} FPS (waited {st['split'][0]:.1f} ms for GPU)")
        st["split"].append((time.perf_counter() - t2) * 1e3)

    def update_panel():
        s = st["state"]
        sig = (st["archive"], s.quantity, s.active, s.snap, tuple(s.role.values()), tuple(s.op.values()),
               tuple(s.trange), tuple(round(v, 4) for v in s.value.values()))
        if sig == st.get("panel_sig"):
            return
        styles = sig[:6]
        restyle = styles != (st.get("panel_sig") or (None,) * 8)[:6]
        st["panel_sig"] = sig
        for qid, b in (QPOS.items() if restyle else ()):
            ok = qid in {q.id for q in available(s.info)}
            b["rect"].color = (40, 110, 170) if qid == s.quantity else (55, 55, 60) if ok else (35, 35, 35)
            b["label"].color = white if ok else (90, 90, 90, 255)
        for c in COORDS:
            r = s.role[c]
            for b in (ROLE_BUTTONS if restyle else ()):
                cur = (r == b) or (r == "reduce" and s.op[c] == b)
                ok, _ = s.allowed(c, b)
                p = panel[f"r:{c}:{b}"]
                p["rect"].color = (40, 110, 170) if cur else (55, 55, 60) if ok else (30, 30, 30)
                p["label"].color = white if ok else (80, 80, 80, 255)
            if restyle:
                panel["c:" + c]["rect"].color = (150, 110, 30) if c == s.active else (55, 55, 60)
            sl = sliders[c]
            vis = r != "none"
            sl["track"].visible = vis
            sl["knob"].visible = vis and (r == "fixed" or c == "time" and r != "none")
            sl["knob2"].visible = vis and c == "time" and r != "fixed"
            if r == "fixed":
                sl["knob"].x = px0 + s.frac(c) * 304
                text = dict(time=lambda: f"{fmt_time(float(np.interp(s.value['time'], np.arange(s.info.times.size), s.info.times)))}"
                                         f"  (state {s.value['time']:.1f} of {s.info.times.size - 1})",
                            vertical=lambda: f"σ = {sigma_label(s.value['vertical'])}" + ("  (snap to native)" if s.snap else ""),
                            latitude=lambda: f"{s.value['latitude']:.2f}° N",
                            longitude=lambda: f"{s.value['longitude']:.2f}° E")[c]()
            elif c == "time" and r != "none":
                n = s.info.times.size - 1
                sl["knob"].x = px0 + s.trange[0] / max(n, 1) * 304
                sl["knob2"].x = px0 + s.trange[1] / max(n, 1) * 304
                text = (f"saved states {s.trange[0]}–{s.trange[1]}  "
                        f"({fmt_time(s.info.times[s.trange[0]])} – {fmt_time(s.info.times[s.trange[1]])})")
            elif r == "none":
                text = "absent for this quantity"
            elif r == "reduce":
                text = f"{s.op[c]} over native samples"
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
        st["last"] = now
        if st["measure"] is not None:
            st["measure"].tick(dt)
        if st["pending"] is None:
            st["pending"] = submit(0, now)
        fr = st["pending"]
        if fr is not None:
            show(fr, now)
            s = st["state"]
            if st["play"] and s.role[s.active] == "fixed":
                s.advance(s.active, dt, st["speed"][s.active], st["interp"])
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

    @win.event
    def on_key_press(sym, mod):
        key = pyglet.window.key
        s = st["state"]
        shift = mod & key.MOD_SHIFT
        if sym == key.SPACE:
            if s.role[s.active] != "fixed":
                s.active = next((c for c in COORDS if s.role[c] == "fixed"), s.active)
            st["play"] = not st["play"]
        elif sym in (key.RIGHT, key.LEFT):
            n = 1 if sym == key.RIGHT else -1
            if s.role[s.active] == "fixed":
                s.step(s.active, n * (10 if shift else 1), st["interp"])
        elif sym in (key.UP, key.DOWN):
            cs = s.coords()
            i = cs.index(s.active) if s.active in cs else 0
            s.active = cs[(i + (-1 if sym == key.UP else 1)) % len(cs)]
        elif sym == key.Q:
            qs = [q.id for q in available(s.info)]
            s.quantity = qs[(qs.index(s.quantity) + (-1 if shift else 1)) % len(qs)]
            s.fit_vertical()
            if st["layout"] == "rearranged":
                st["eng"].rearrange(s.q)
        elif sym == key.A:
            open_archive(st["archive"] + (-1 if shift else 1))
        elif sym == key.I:
            st["interp"] = not st["interp"]
        elif sym == key.N:
            s.snap = not s.snap
        elif sym == key.K:
            modes = ["sweep", "frame", "hold"]
            st["limits"] = modes[(modes.index(st["limits"]) + 1) % 3]
            st["hold"] = st.get("last_lims")
        elif sym == key.L:
            st["layout"] = "rearranged" if st["layout"] == "strided" else "strided"
            st["eng"].set_layout(st["layout"], s.q)
        elif sym in (key.PLUS, key.EQUAL, key.NUM_ADD):
            st["speed"][s.active] *= 1.5
        elif sym in (key.MINUS, key.NUM_SUBTRACT):
            st["speed"][s.active] /= 1.5
        elif sym == key.S:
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
        if d.startswith("slider:"):
            c = d.split(":")[1]
            if s.role[c] == "fixed":
                s.set_frac(c, f, st["interp"])
                st["sweep_due"] = time.perf_counter() + 0.2
            elif c == "time":
                n = s.info.times.size - 1
                v = int(round(min(max(f, 0), 1) * n))
                which = 0 if abs(v - s.trange[0]) <= abs(v - s.trange[1]) else 1
                if st.get("knob") is None:
                    st["knob"] = which
                s.trange[st["knob"]] = v
                s.trange.sort()
        change()

    @win.event
    def on_mouse_press(x, y, button, mod):
        s = st["state"]
        k = hit(x, y)
        if k == "arch_prev":
            open_archive(st["archive"] - 1)
        elif k == "arch_next":
            open_archive(st["archive"] + 1)
        elif k and k.startswith("q:"):
            qid = k[2:]
            if qid in {q.id for q in available(s.info)}:
                s.quantity = qid
                s.fit_vertical()
                if st["layout"] == "rearranged":
                    st["eng"].rearrange(s.q)
        elif k and k.startswith("c:"):
            if s.role[k[2:]] != "none":
                s.active = k[2:]
        elif k and k.startswith("r:"):
            _, c, b = k.split(":")
            why = s.set_role(c, b)
            st["msg"] = why
            if b == "fixed":
                s.active = c
        else:
            for c, sl in sliders.items():
                if abs(y - sl["y"]) < 12 and px0 - 8 <= x <= px0 + 318 and s.role[c] != "none":
                    st["drag"] = "slider:" + c
                    st["knob"] = None
                    if s.role[c] == "fixed":
                        s.active = c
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
        if s.role[s.active] == "fixed":
            s.step(s.active, int(sy_), st["interp"])
            st["sweep_due"] = time.perf_counter() + 0.2
        change()

    lab["status"].text = f"Not on this GPU path: {NOT_COVERED}"
    open_archive(0)
    if args.measure:
        st["measure"] = Measure(args, st, open_archive, win, pyglet)
    pyglet.app.run(interval=0 if args.fps <= 0 else 1.0 / args.fps)
    res = st["measure"].results if st["measure"] is not None else None
    win.close()
    return res


#: Perspectives the window measurement plays through (role assignments + what moves).
WINDOW_PERSPECTIVES = {
    "map_play_time": (dict(time="fixed", vertical="fixed", latitude="y", longitude="x"), "temperature", "time"),
    "time_height_play_longitude": (dict(time="x", vertical="y", latitude="fixed", longitude="fixed"),
                                   "temperature", "longitude"),
    "hovmoller_play_latitude": (dict(time="y", vertical="fixed", latitude="fixed", longitude="x"),
                                "u", "latitude"),
    "zonal_mean_play_time": (dict(time="fixed", vertical="y", latitude="x", longitude="reduce"), "u", "time"),
    "time_lat_zonal_mean_play_sigma": (dict(time="x", vertical="fixed", latitude="y", longitude="reduce"),
                                       "temperature", "vertical"),
    "meridional_section_play_longitude": (dict(time="fixed", vertical="y", latitude="x", longitude="fixed"),
                                          "wind_speed", "longitude"),
}


class Measure:
    """Plays each requested perspective for N frames and records frame times."""

    def __init__(self, args, st, open_archive, win, pyglet):
        names = list(WINDOW_PERSPECTIVES) if args.measure == "all" else args.measure.split(",")
        unknown = [n for n in names if n not in WINDOW_PERSPECTIVES]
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
        roles, q, play = WINDOW_PERSPECTIVES[self.names[self.i]]
        s = st["state"]
        s.quantity = q
        s.role.update(roles)
        s.op["longitude"] = "mean"
        s.fit_vertical()
        s.active = play
        st.update(play=True, limits="sweep", pending=None)
        st["flip_ms"].clear()
        st["draw_ms"].clear()
        self.count, self.times, self.parts = 0, [], []

    def tick(self, dt):
        pass

    def record(self, now, split):
        self.times.append(now)
        self.parts.append(list(split[:4]) + [0] * (4 - len(split[:4])))
        self.count += 1
        if self.count == self.n:
            if self.shot:
                buf = self.pyglet.image.get_buffer_manager().get_color_buffer()
                buf.save(str(self.out / f"{self.shot}-{self.names[self.i]}.png"))
            self.next()

    def finish(self):
        from bench import _stats
        t = np.array(self.times)
        dt = np.diff(t)[10:] * 1e3
        sp = np.array(self.parts)[10:]
        st = self.st
        self.results["perspectives"].append(dict(
            name=self.names[self.i], frames=int(dt.size), presented_frame_ms=_stats(dt),
            fps_at_median=float(1e3 / np.median(dt)), frac_over_16_7ms=float((dt > 1e3 / 60).mean()),
            parts_ms=dict(wait_for_gpu=_stats(sp[:, 0]), texture_upload=_stats(sp[:, 1]),
                          submit_to_ready=_stats(sp[:, 2]), ui_update=_stats(sp[:, 3]),
                          gl_draw=_stats(st["draw_ms"][10:]), flip_and_event_loop=_stats(st["flip_ms"][10:]))))
        from pyglet import gl
        self.results.update(gl_renderer=gl.gl_info.get_renderer(), window=[self.win.width, self.win.height],
                            archive=st["state"].info.label, layout=st["layout"])
        r = self.results["perspectives"][-1]
        print(f"{r['name']:38s} median {r['presented_frame_ms']['median']:.2f} ms ({r['fps_at_median']:.0f} FPS) "
              f"p99 {r['presented_frame_ms']['p99']:.2f} ms  over 16.7 ms: {100 * r['frac_over_16_7ms']:.1f}%",
              flush=True)


def render_png(info, sel, out, layout="strided", size=(860, 560)):
    """Headless: one selection to a PNG (plot area only)."""
    arch = GpuArchive(info)
    eng = Engine(arch, layout=layout)
    pw, ph = size
    lay = display.build(info, sel, pw, ph)
    vals, plan = eng.evaluate(sel, lay["points"])
    rgba = cp.empty((ph, pw), dtype=cp.uint32)
    eng.present(vals, cp.asarray(lay["ix"]), cp.asarray(lay["iy"]), rgba,
                lut="signed" if plan.q.signed else "sequential", signed=plan.q.signed)
    host = eng.fetch(rgba)
    name = Path(out) / f"png-{sel['quantity']}-{int(time.time())}.png"
    write_png(name, host)
    print("wrote", name, "limits", eng.fetch(eng.lim))
    return name


__all__ = ["run", "render_png", "ORDER"]
