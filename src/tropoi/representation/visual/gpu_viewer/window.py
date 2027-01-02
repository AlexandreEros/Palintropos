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

from . import card, globe, menus, surfaces, theme
from .archive import GpuArchive
from .cascade import Flux
from .controls import EDIT_KEYS, KEYS, Controls, session
from .engine import MAX_LEVELS, Engine
from .external import SOLVER
from .fewer import read_kept
from .figures import NARROW, WIDE, limit_text, with_unit
from .frames import Frames
from .kept import ranker
from .layout import Layout
from .measure import Measure
from .state import State
from .strokes import LineLayer
from .theme import BACKGROUND, PAPER, SCREEN, rgb
from .wording import rest_note, samples, units, wave_text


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
    lines: bool = False            # contours or streamlines over the plot
    line_of: str = "own"           # which: the quantity's own, or one of overlays.CHOICES
    out: str = "."                 # where S saves PNGs
    theme: str = SCREEN[0]         # the window's colours, one of theme.SCREEN; saved images have their own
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
    from .pieces import About, Carried, ColourBar, Header, Menu, Panel, Planet, Plot, Shortcuts, Status, Track

    if not infos:
        raise SystemExit("no spectral archives found")
    at = Layout(*(int(v) for v in args.size.lower().split("x")))
    win = pyglet.window.Window(at.w, at.h, caption="Palintropos viewer", vsync=False, resizable=False)
    theme.use(args.theme)
    canvas = Canvas(at.h)

    def clear():
        gl.glClearColor(*(v / 255 for v in rgb(BACKGROUND)), 1.0)
        win.clear()

    st = dict(session(), archive=None, arch=None, eng=None, state=None, layout=args.layout, interp=False,
              smooth=args.smooth, lines=args.lines, line_of=args.line_of, layer=None, flux=None, help=False,
              style="contours" if args.contours else "map", disp={}, edit=None,
              speed=dict(time=12.0, frequency=10.0, vertical=20.0, latitude=20.0, longitude=20.0),
              sweep=None, sweep_key=None, dial=None, dial_key=None, sweep_due=0.0, drag=None, grabbed=None, over=None, spin=None, carry=None, frames=[], plot=[0, 0],
              last=time.perf_counter(), dt=0.0, pending=None, msg="", layout_key=None, lay=None, text_at=0.0, globe_at=0.0,
              measure=None, flip_ms=[], draw_ms=[], split=[0, 0, 0, 0],
              card=card.Card(cp.cuda.Device().pci_bus_id), ranker=None, flight=None, sent=0.0, late=0.0, slow=None, todo=[])

    def save(whole=False):
        """Save the plot with its axes, colours and words in the theme of saved images, or the ``whole`` window as it is;
        what the bottom line says of it."""
        Path(args.out).mkdir(parents=True, exist_ok=True)
        name = Path(args.out) / f"explorer-{st['state'].quantity}-{'window-' if whole else ''}{int(time.time())}.png"
        why = "" if whole else on_paper()
        if not why:
            image = pyglet.image.get_buffer_manager().get_color_buffer().get_image_data()
            (image if whole else image.get_region(0, at.h - int(at.strip), int(at.px), int(at.strip))).save(str(name))
        st["msg"] = f"not saved: {why}" if why else f"saved {name}"
        return st["msg"]

    def on_paper():
        """Draw the plot once more, in the theme of saved images, where the window is drawn before it is seen: the next frame
        covers it. Returns why it cannot."""
        fit()
        now, dt = time.perf_counter(), st["dt"]
        with theme.using(PAPER):
            st["dt"] = 0.0                     # the lights of the streamlines stay where they are
            fr = submit(0 if st["pending"] is None else 1 - st["pending"]["slot"], now)
            st["dt"] = dt
            if fr is None:
                return st["msg"] or "nothing is drawn of this selection"
            while not arrived():
                if st["late"] > card.LOST:
                    return card.notice(st["late"], st["card"])
            page = Canvas(at.h)
            lims, e = picture(fr, page)
            Header(page, at, controls, paper=True).update(len(infos), fr)
            for piece in (Plot, About, ColourBar):
                piece(page, at, controls, paper=True).update(fr, lims, e)
            clear()
            page.batch.draw()
        return ""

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
        if st["ranker"] is not None:
            st["ranker"].stop()
            st["ranker"] = None
        if st["arch"] is not None:
            st["eng"] = st["layer"] = st["flux"] = None    # the layer holds the engine, the flux the states
            st["arch"].free()
            st["arch"] = None
            cp.get_default_memory_pool().free_all_blocks()
        st["arch"] = GpuArchive(info)
        st["eng"] = Engine(st["arch"], layout=st["layout"])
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
        st["plot"] = [0, 0]                    # the lines are drawn by the engine of the run
        st["pending"] = None
        st["layout_key"] = None
        if old is None and opening is not None and opening.frequencies:
            st["msg"] = controls.keep_few(read_kept(opening.frequencies))
        st["sweep"] = st["sweep_key"] = st["dial"] = st["dial_key"] = None
        win.set_caption(f"Palintropos viewer · {info.label} · {st['arch'].nbytes / 2**20:.0f} MiB on the GPU")

    def rank():
        """Rank the frequencies of the run; the window goes on, and :func:`ranked` takes them when they are there."""
        if st["ranker"] is None or st["ranker"].error:
            st["ranker"] = ranker(st["eng"])
            st["ranker"].start()

    def ranked():
        r, s = st["ranker"], st["state"]
        if r is None or s.ranking is not None or r.is_alive():
            return
        if r.ranking is not None:
            s.ranking = r.ranking
            controls.ranked()
        elif s.kept is not None:
            s.kept, st["msg"] = None, r.error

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
                return job(*args)
            st["todo"].append((job, args))
        return ask

    controls = Controls(st, SimpleNamespace(
        open_archive=in_turn(open_archive), ready=arrived, log_ps=lambda: st["eng"].log_ps(),
        level_geopotential=lambda: st["eng"].level_geopotential(), rearrange=in_turn(rearrange), save=in_turn(save), rank=rank,
        toggle_help=toggle_help, set_layout=in_turn(lambda name: st["eng"].set_layout(name, st["state"].q)),
        quit=pyglet.app.exit))
    frames = Frames(st, controls, int(at.plot.w), int(at.plot.h))
    header, plot, about, bar, track, planet, panel, menu, status, keys, carried = (
        piece(canvas, at, controls) for piece in (Header, Plot, About, ColourBar, Track, Planet, Panel, Menu, Status, Shortcuts, Carried))

    def fit():
        """Lay the window out for the state; a plot of another size needs other buffers. No frame may be under way."""
        at.arrange(st["state"], st["open"])
        size = [int(at.plot.w), int(at.plot.h)]
        if size == st["plot"]:
            return
        if size != [frames.pw, frames.ph]:
            frames.resize(*size)
        st["layer"] = LineLayer(st["eng"], *size)
        st["plot"], st["pending"], st["layout_key"] = size, None, None

    def sheet():
        """The open menu; it closes with the button it belongs to."""
        found = menus.sheet(at, controls)
        if found is None:
            st["menu"] = None
        return found

    def follow(fr=None):
        """Draw what follows the controls and not the frame."""
        header.update(len(infos), fr)
        track.update(controls.blending())
        now = time.perf_counter()
        if st["drag"] is None or now - st["globe_at"] > 0.1:       # it takes 10 ms: not with every frame of a drag
            st["globe_at"] = now
            planet.update(fr, None if fr is None else frames.hosts[fr["slot"]])
        panel.update()

    def notes(fr, lims, e):
        """What the bottom line says: the wave under the pointer, else the last action's message, else what the frame has to say."""
        if st["over"] is not None and st["state"].dispersion and fr["lay"]["kind"] == "field" and not st["help"]:
            ix, iy = (int(fr["lay"][k][min(int(f * fr["lay"][k].size), fr["lay"][k].size - 1)]) for k, f in zip(("ix", "iy"), st["over"]))
            return wave_text(st["state"], fr["lay"], ix, iy)
        if st["msg"]:
            return st["msg"]
        if st["help"]:
            return ""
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
        """The last picture stays; the rest of the window follows the controls."""
        track.update(controls.blending())
        panel.update()
        text = card.notice(st["late"], st["card"]) if st["late"] > card.LATE else st["msg"]
        if text:
            status.update(text, "", st["layout"], "", st["help"])

    def picture(fr, canvas):
        """Lay the finished frame ``fr`` on ``canvas``; its limits, and the power of ten they are written in."""
        lims = tuple(float(v) for v in frames.host_lims[fr["slot"]][:3])
        # fewer digits fit beside a value axis than along the colour bar
        e = controls.exponent(lims, NARROW if fr["lay"]["kind"] == "line" else WIDE)
        frames.label(fr, lims, e)
        st["shot"] = st.get("shot", 0) + 1
        with canvas.part("picture"):           # the frame's first row is the lowest
            canvas.raster("picture", at.plot, frames.hosts[fr["slot"]][::-1].view(np.uint8).reshape(frames.ph, frames.pw, 4), st["shot"], 3)
        return lims, e

    def show(fr, now, t0):
        t1 = time.perf_counter()
        lims, e = picture(fr, canvas)
        t2 = time.perf_counter()
        st["split"] = [(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t1 - fr["submitted"]) * 1e3]
        st["last_lims"], st["last_kind"] = lims, fr["lay"]["kind"]
        due = now - st["text_at"] > 1 / 12 or st["state"].playing is None      # texts are slow to lay out
        if due:
            follow(fr)
        if due or fr["lay"]["kind"] != "field" or fr["lay"] is not st.get("shown"):
            st["shown"] = fr["lay"]
            plot.update(fr, lims, e)           # a line's value axis must match its own frame
            about.update(fr, lims, e)
            bar.update(fr, lims, e)
        if due:
            st["text_at"] = now
            fps = ""
            if len(st["frames"]) >= 10:
                fps = f"{1 / np.mean(st['frames'][-30:]):.0f} FPS · {st['split'][0]:.{1 if st['split'][0] < 100 else 0}f} ms waiting for the GPU"
            status.update(notes(fr, lims, e), samples(fr["lay"], fr["sel"]) + rest_note(st["state"]), st["layout"], fps, st["help"])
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
        ranked()
        if ready:
            fit()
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
            follow()
            about.update(None, None, None)
            status.update(st["msg"], "", st["layout"], "", st["help"])
        menu.update(sheet())
        carried.update()
        t3 = time.perf_counter()
        clear()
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
        shown = sheet()
        kind, name = at.at(st["state"], x, at.h - y, shown)
        if shown is not None and not shown.box.holds(x, at.h - y):
            if name != "menu:" + shown.name and name != "c:" + shown.name.partition(":")[2]:       # those close it themselves
                controls.outside()
        if kind == "menu":
            return
        if kind == "globe":
            st["spin"] = x, y, 0.0
            return
        if kind == "button" and name.partition(":")[0] in ("c", "chip"):
            return controls.lift(name, x, at.h - y)
        controls.click(name if kind == "button" else None)
        if kind is None and at.plot.holds(x, at.h - y):
            controls.point((x - at.plot.x) / at.plot.w, (at.plot.bottom - (at.h - y)) / at.plot.h)
        if kind == "slider":
            inside = shown is not None and name in shown.sliders and shown.box.holds(x, at.h - y)
            st["grabbed"] = (shown.sliders if inside else at.sliders(st["state"]))[name]
            controls.grab(name, (x - st["grabbed"].x) / st["grabbed"].w)

    @win.event
    def on_mouse_motion(x, y, dx, dy):
        """Where the pointer is on the plot, as fractions from the lower left: the bottom line tells of the wave there."""
        shown, down = sheet(), at.h - y
        over = at.plot.holds(x, down) and not (shown is not None and shown.box.holds(x, down))
        st["over"] = ((x - at.plot.x) / at.plot.w, (at.plot.bottom - down) / at.plot.h) if over else None

    @win.event
    def on_mouse_leave(x, y):
        st["over"] = None

    @win.event
    def on_mouse_drag(x, y, dx, dy, button, mod):
        if st["carry"] is not None:
            controls.carry(x, at.h - y, at.place(st["state"], st["carry"]["c"], x, at.h - y))
            if controls.carried() is not None:
                st["menu"] = None              # the places to drop it on must be in sight
        elif st["spin"] is not None:
            x0, y0, far = st["spin"]
            st["spin"] = x, y, far + abs(x - x0) + abs(y - y0)
            if st["spin"][2] >= 4:
                controls.turn(0.5 * (x - x0), 0.5 * (y0 - y))
        elif st["drag"] is not None:
            controls.drag((x - st["grabbed"].x) / st["grabbed"].w)

    @win.event
    def on_mouse_release(x, y, button, mod):
        spin, st["spin"] = st["spin"], None
        if spin is not None and spin[2] < 4:   # a click: the place under it
            g, s = at.globe, st["state"]
            there = globe.under(int(g.w), globe.scene(s, st["on_globe"])[0], st["view"], x - g.x, at.h - y - g.y)
            if there is not None:
                controls.place(*there)
        controls.let_go()
        controls.release()

    @win.event
    def on_mouse_scroll(x, y, sx, sy):
        controls.wheel(int(sy))

    open_archive(start)
    if drive is not None:                 # tests: run a script against the live handlers
        drive(dict(st=st, win=win, at=at, canvas=canvas, disp=controls.disp, controls=controls, frames=frames, sheet=sheet))
    if args.measure:
        st["measure"] = Measure(args, st, open_archive, win, pyglet)
    pyglet.app.run(interval=0 if args.fps <= 0 else 1.0 / args.fps)
    if st["ranker"] is not None:
        st["ranker"].stop()
    res = st["measure"].results if st["measure"] is not None else None
    win.close()
    if st["late"] > card.LATE and not st["flight"].done:
        # CUDA's own clean-up would wait for the frame, perhaps for good, and leave the process behind
        print("the GPU has not finished the last frame; leaving without it", file=sys.stderr, flush=True)
        sys.stdout.flush()
        os._exit(1)
    return res


__all__ = ["run", "Options"]
