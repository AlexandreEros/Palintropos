"""Interactive window: any role assignment of time, frequency, the vertical, latitude and longitude.

This module opens the window, runs its loop and hands its events on. What the window shows is a
state.State and a few display settings (``st``); controls.py changes them, frames.py computes the
plot from them, layout.py says where everything is and pieces.py draws it.

The playback track belongs to one slice, the last one played (state.py). Moving, selecting or
stepping another slice leaves the track alone. H shows every key beside its control.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cupy as cp
import numpy as np

from . import card, surfaces
from .archive import GpuArchive
from .cascade import Flux
from .controls import EDIT_KEYS, KEYS, Controls
from .engine import MAX_LEVELS, Engine
from .external import SOLVER
from .figures import NARROW, WIDE, limit_text, with_unit
from .frames import Frames
from .layout import Layout
from .measure import Measure
from .state import State
from .strokes import LineLayer
from .theme import BACKGROUND, rgb
from .wording import samples, units


@dataclass
class Options:
    """How the window opens. ``measure`` is a comma list of measure.WINDOW_PERSPECTIVES (or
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

    from .canvas import Canvas
    from .pieces import About, Carried, ColourBar, Panel, Plot, Shortcuts, Status, Track

    if not infos:
        raise SystemExit("no spectral archives found")
    at = Layout(*(int(v) for v in args.size.lower().split("x")))
    pw, ph = int(at.plot.w), int(at.plot.h)
    win = pyglet.window.Window(at.w, at.h, caption="Palintropos viewer", vsync=False, resizable=False)
    gl.glClearColor(*(v / 255 for v in rgb(BACKGROUND)), 1.0)
    canvas = Canvas(at.h)
    picture = pyglet.image.Texture.create(pw, ph, internalformat=gl.GL_RGBA8)
    gl.glBindTexture(picture.target, picture.id)
    for side in (gl.GL_TEXTURE_MIN_FILTER, gl.GL_TEXTURE_MAG_FILTER):
        gl.glTexParameteri(picture.target, side, gl.GL_NEAREST)
    with canvas.part("picture"):
        canvas.image("picture", at.plot, picture, 3)

    st = dict(archive=None, arch=None, eng=None, state=None, layout=args.layout, interp=False,
              smooth=args.smooth, lines=args.lines, layer=None, flux=None, help=False,
              style="contours" if args.contours else "map", disp={}, edit=None,
              speed=dict(time=12.0, frequency=10.0, vertical=20.0, latitude=20.0, longitude=20.0),
              sweep=None, sweep_key=None, dial=None, dial_key=None, sweep_due=0.0, drag=None, grabbed=None, carry=None, frames=[], plot=[pw, ph],
              last=time.perf_counter(), dt=0.0, pending=None, msg="", layout_key=None, lay=None, text_at=0.0,
              measure=None, flip_ms=[], draw_ms=[], split=[0, 0, 0, 0],
              card=card.Card(cp.cuda.Device().pci_bus_id), flight=None, sent=0.0, late=0.0, slow=None, todo=[])

    def save():
        Path(args.out).mkdir(parents=True, exist_ok=True)
        name = Path(args.out) / f"explorer-{st['state'].quantity}-{int(time.time())}.png"
        pyglet.image.get_buffer_manager().get_color_buffer().save(str(name))
        return name

    def rearrange():
        if st["layout"] == "rearranged":
            st["eng"].rearrange(st["state"].q)

    def toggle_help():
        st["help"] = not st["help"]

    def open_archive(i):
        i %= len(infos)
        info = infos[i]
        old = st["state"]
        beside = old is not None and SOLVER in (info.solver, old.archive.solver)      # the pressures of the run are needed
        if beside and not surfaces.refusal(old.archive, "temperature"):
            old.learn("pressure", st["eng"])
        if st["arch"] is not None:
            st["eng"] = st["layer"] = st["flux"] = None    # the layer holds the engine, the flux the states
            st["arch"].free()
            st["arch"] = None
            cp.get_default_memory_pool().free_all_blocks()
        st["arch"] = GpuArchive(info)
        st["eng"] = Engine(st["arch"], layout=st["layout"])
        st["layer"] = LineLayer(st["eng"], pw, ph)
        st["flux"] = Flux(st["arch"])
        st["archive"] = i
        s = State(info, old.quantity if old else None)     # the quantity, where it has it
        s.sigma_scale = old.sigma_scale if old else args.sigma_scale
        kind = old.vertical if old is not None else opening.surface if opening is not None else ""
        if kind in surfaces.SURFACES and not surfaces.refusal(info, "temperature", kind):
            s.learn(kind, st["eng"])
        if beside and not surfaces.refusal(info, "temperature"):
            s.learn("pressure", st["eng"])
        if old is not None:
            s.keep(old)
        elif opening is not None:
            opening.apply(s)
        st["state"] = s
        st["pending"] = None
        st["layout_key"] = None
        st["sweep"] = st["sweep_key"] = st["dial"] = st["dial_key"] = None
        win.set_caption(f"Palintropos viewer · {info.label} · {st['arch'].nbytes / 2**20:.0f} MiB on the GPU")

    def arrived():
        """Whether the last frame started is finished. The window waits for it only briefly at a time, so its
        controls answer while the GPU does not; nothing more is started meanwhile."""
        ready = st["flight"] is None or card.wait(lambda: st["flight"].done)
        st["late"] = 0.0 if ready else time.perf_counter() - st["sent"]
        return ready

    def in_turn(job):
        """``job`` uses the GPU and would block behind a frame that does not finish: it then waits in st["todo"]."""
        def ask(*args):
            if arrived():
                job(*args)
            else:
                st["todo"].append((job, args))
        return ask

    controls = Controls(st, SimpleNamespace(
        open_archive=in_turn(open_archive), ready=arrived, log_ps=lambda: st["eng"].log_ps(),
        level_geopotential=lambda: st["eng"].level_geopotential(), rearrange=in_turn(rearrange), save=save,
        toggle_help=toggle_help, set_layout=in_turn(lambda name: st["eng"].set_layout(name, st["state"].q)),
        quit=pyglet.app.exit))
    frames = Frames(st, controls, pw, ph)
    plot, about, bar, track, panel, status, keys, carried = (
        piece(canvas, at, controls) for piece in (Plot, About, ColourBar, Track, Panel, Status, Shortcuts, Carried))

    def notes(fr, lims, e):
        """What the bottom line says: the last action's message, else what the frame has to say."""
        if st["msg"]:
            return st["msg"]
        if st["help"]:
            return at.tags(st["state"])[1]
        if st["slow"] and time.perf_counter() < st["slow"][0]:
            return st["slow"][1]
        if fr["contour"] and fr["step"] and lims[2] > fr["step"] * 1.0001:
            step = with_unit(limit_text(fr["step"], e), units(st["state"]), e)
            return (f"an interval of {step} would draw more than {MAX_LEVELS} levels; "
                    f"drawn every {limit_text(lims[2], e)}")
        return ""

    def submit(slot, now):
        """Start the next frame. One that took long to start, on a card short of memory, is explained."""
        t = time.perf_counter()
        fr = frames.submit(slot, now)
        took = time.perf_counter() - t
        if fr is not None:
            st["flight"], st["sent"] = fr["ev"], t
        if took > card.LATE and st["card"].short():
            st["slow"] = (t + took + card.STAYS, card.notice(took, st["card"], waiting=False))
        return fr

    def waiting():
        """The last picture stays; the panel and the track follow the controls."""
        panel.update(len(infos))
        track.update(controls.blending())
        text = card.notice(st["late"], st["card"]) if st["late"] > card.LATE else st["msg"]
        if text:
            status.update(text, "", st["layout"], "", st["help"])

    def show(fr, now, t0):
        lims = tuple(float(v) for v in frames.host_lims[fr["slot"]][:3])
        t1 = time.perf_counter()
        # fewer digits fit beside a value axis than along the colour bar
        e = controls.exponent(lims, NARROW if fr["lay"]["kind"] == "line" else WIDE)
        frames.label(fr, lims, e)
        gl.glBindTexture(picture.target, picture.id)
        gl.glTexSubImage2D(picture.target, 0, 0, 0, pw, ph, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE,
                           frames.hosts[fr["slot"]].ctypes.data)
        t2 = time.perf_counter()
        st["split"] = [(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t1 - fr["submitted"]) * 1e3]
        st["last_lims"], st["last_kind"] = lims, fr["lay"]["kind"]
        due = now - st["text_at"] > 1 / 12 or st["state"].playing is None      # texts are slow to lay out
        if due:
            panel.update(len(infos))
            track.update(controls.blending())
        if due or fr["lay"]["kind"] != "field" or fr["lay"] is not st.get("shown"):
            st["shown"] = fr["lay"]
            plot.update(fr, lims, e)           # a line's value axis must match its own frame
            about.update(fr, lims, e)
            bar.update(fr, lims, e, frames.luts)
        if due:
            st["text_at"] = now
            fps = ""
            if len(st["frames"]) >= 10:
                fps = f"{1 / np.mean(st['frames'][-30:]):.0f} FPS · {st['split'][0]:.{1 if st['split'][0] < 100 else 0}f} ms waiting for the GPU"
            status.update(notes(fr, lims, e), samples(fr["lay"], fr["sel"]), st["layout"], fps, st["help"])
            keys.update(st["help"])
        st["split"].append((time.perf_counter() - t2) * 1e3)

    @win.event
    def on_draw():
        now = time.perf_counter()
        if "drawn" in st:
            st["flip_ms"].append((now - st["drawn"]) * 1e3)
        dt = now - st["last"]                  # since the last frame shown: playback keeps its pace through a wait
        st["dt"] = min(dt, 0.1)
        ready = arrived()
        while ready and st["todo"]:
            job, args = st["todo"].pop(0)
            job(*args)
        if ready and st["pending"] is None:
            st["pending"] = submit(0, now)
            ready = st["pending"] is None or arrived()
        fr = st["pending"] if ready else None
        if ready:
            st["frames"], st["last"] = [*st["frames"][-29:], dt], now
        if not ready:
            waiting()
        elif fr is not None:
            show(fr, now, now)
            s = st["state"]
            p = s.playing
            if p is not None and not controls.held(p):
                s.advance(p, dt, st["speed"][p], controls.blending())
            st["pending"] = submit(1 - fr["slot"], now)
        else:                                  # the engine refused the selection
            panel.update(len(infos))
            track.update(controls.blending())
            about.update(None, None, None)
            status.update(st["msg"], "", st["layout"], "", st["help"])
        carried.update()
        t3 = time.perf_counter()
        win.clear()
        canvas.batch.draw()
        st["drawn"] = time.perf_counter()
        st["draw_ms"].append((st["drawn"] - t3) * 1e3)
        if st["measure"] is not None and fr is not None:
            st["measure"].record(now, st["split"])

    #: some keys have two names in pyglet (Enter is Return): look the symbols up, not the names
    names = {getattr(pyglet.window.key, name): name for name in (*KEYS, *EDIT_KEYS)}

    @win.event
    def on_text(text):
        controls.type(text)

    @win.event
    def on_text_motion(motion):
        if motion == pyglet.window.key.MOTION_BACKSPACE:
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
        kind, name = at.at(st["state"], x, at.h - y)
        if kind == "button" and name.partition(":")[0] in ("c", "chip"):
            return controls.lift(name, x, at.h - y)
        controls.click(name if kind == "button" else None)
        if kind is None and at.plot.holds(x, at.h - y):
            controls.point((x - at.plot.x) / at.plot.w, (at.plot.bottom - (at.h - y)) / at.plot.h)
        if kind == "slider":
            st["grabbed"] = at.sliders(st["state"])[name]
            controls.grab(name, (x - st["grabbed"].x) / st["grabbed"].w)

    @win.event
    def on_mouse_drag(x, y, dx, dy, button, mod):
        if st["carry"] is not None:
            controls.carry(x, at.h - y, at.place(st["state"], st["carry"]["c"], x, at.h - y))
        elif st["drag"] is not None:
            controls.drag((x - st["grabbed"].x) / st["grabbed"].w)

    @win.event
    def on_mouse_release(x, y, button, mod):
        controls.let_go()
        controls.release()

    @win.event
    def on_mouse_scroll(x, y, sx, sy):
        controls.wheel(int(sy))

    open_archive(start)
    if drive is not None:                 # tests: run a script against the live handlers
        drive(dict(st=st, win=win, at=at, canvas=canvas, disp=controls.disp, controls=controls, hosts=frames.hosts))
    if args.measure:
        st["measure"] = Measure(args, st, open_archive, win, pyglet)
    pyglet.app.run(interval=0 if args.fps <= 0 else 1.0 / args.fps)
    res = st["measure"].results if st["measure"] is not None else None
    win.close()
    if st["late"] > card.LATE and not st["flight"].done:
        # CUDA's own clean-up would wait for the frame, perhaps for good, and leave the process behind
        print("the GPU has not finished the last frame; leaving without it", file=sys.stderr, flush=True)
        sys.stdout.flush()
        os._exit(1)
    return res


__all__ = ["run", "Options"]
