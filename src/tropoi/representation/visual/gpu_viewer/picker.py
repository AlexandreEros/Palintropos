"""A window listing the archives found, to choose the one the viewer opens first.
It opens at once and fills in while ``archive.Search`` reads the manifests.

Type to filter, Up/Down/Page Up/Page Down or the wheel to move, Enter or a
click to open, Esc to clear the filter and then to leave without opening.
"""
from __future__ import annotations

ROW = 38
TOP = 74                      # height of the header above the list


def matching(infos, text):
    """Indices of the archives whose run id, path or solver contains every word."""
    words = text.lower().split()
    return [i for i, a in enumerate(infos)
            if all(w in f"{a.run_id} {a.label} {a.solver}".lower() for w in words)]


def detail(a) -> str:
    levels = f"{a.nlev} levels" if a.nlev else "no levels"
    states = "1 saved state" if a.times.size == 1 else f"{a.times.size} saved states"
    return (f"{a.solver.upper()} · L={a.l_max} · {levels} · {states} · "
            f"{a.state_bytes() / 2**20:.1f} MiB on GPU · {a.label}")


def choose(search, size=(980, 640), drive=None):
    """The index in ``search.infos`` of the chosen archive, or None. ``drive`` is called once with the
    window and its state (the window check)."""
    import pyglet
    from pyglet.window import key

    infos = search.infos
    W, H = size
    win = pyglet.window.Window(W, H, caption="Palintropos viewer: choose a run", resizable=False)
    batch = pyglet.graphics.Batch()
    back, front = pyglet.graphics.Group(0), pyglet.graphics.Group(1)
    text = lambda x, y, size, color: pyglet.text.Label(  # noqa: E731
        "", x=x, y=y, font_size=size, color=color, batch=batch, group=front)
    head = text(14, H - 30, 13, (255, 255, 255, 255))
    find = text(14, H - 56, 10, (240, 200, 60, 255))
    bar = pyglet.shapes.Rectangle(6, 0, W - 12, ROW - 2, color=(60, 75, 110), batch=batch, group=back)
    n = (H - TOP - 10) // ROW
    rows = [(text(14, H - TOP - i * ROW - 15, 10, (255, 255, 255, 255)),
             text(14, H - TOP - i * ROW - 31, 8, (165, 165, 165, 255))) for i in range(n)]
    st = dict(filter="", shown=[], at=0, first=0, chosen=None)

    def update():
        st["shown"] = shown = matching(infos, st["filter"])
        st["at"] = max(0, min(st["at"], len(shown) - 1))
        st["first"] = max(0, min(max(st["first"], st["at"] - n + 1), st["at"], max(0, len(shown) - 1)))
        head.text = f"Choose a run to open  ({len(shown)} of {len(infos)})" + (
            "" if search.done else f"  ·  reading {search.checked} of {search.total} directories ...")
        find.text = (f"Filter: {st['filter']}_" if st["filter"]
                     else "Type to filter · ↑/↓ or wheel to move · Enter or click to open · Esc to quit")
        bar.visible = bool(shown)
        bar.y = H - TOP - (st["at"] - st["first"]) * ROW - ROW + 1
        for i, (name, sub) in enumerate(rows):
            j = st["first"] + i
            a = infos[shown[j]] if j < len(shown) else None
            name.text = a.run_id[:110] if a else ""
            sub.text = detail(a)[:150] if a else ""

    def move(k):
        st["at"] += k
        update()

    def open_run():
        if st["shown"]:
            st["chosen"] = st["shown"][st["at"]]
            pyglet.app.exit()

    def row_at(y):
        j = st["first"] + int((H - TOP - y) // ROW)
        return j if H - TOP >= y and j < min(len(st["shown"]), st["first"] + n) else None

    @win.event
    def on_draw():
        win.clear()
        batch.draw()

    @win.event
    def on_key_press(sym, mod):
        steps = {key.UP: -1, key.DOWN: 1, key.PAGEUP: -n, key.PAGEDOWN: n,
                 key.HOME: -len(infos), key.END: len(infos)}
        if sym in steps:
            move(steps[sym])
        elif sym in (key.RETURN, key.NUM_ENTER):
            open_run()
        elif sym == key.BACKSPACE:
            st["filter"] = st["filter"][:-1]
            move(0)
        elif sym == key.ESCAPE:
            if st["filter"]:
                st["filter"] = ""
                move(0)
            else:
                pyglet.app.exit()
        return pyglet.event.EVENT_HANDLED

    @win.event
    def on_text(typed):
        typed = "".join(c for c in typed if c.isprintable())
        if typed:
            st["filter"] += typed
            move(0)

    @win.event
    def on_mouse_motion(x, y, dx, dy):
        j = row_at(y)
        if j is not None and j != st["at"]:
            move(j - st["at"])

    @win.event
    def on_mouse_press(x, y, button, mod):
        j = row_at(y)
        if j is not None:
            st["at"] = j
            open_run()

    @win.event
    def on_mouse_scroll(x, y, sx, sy):
        move(-int(sy))

    def poll(dt=0):
        if search.poll():
            update()
        if search.done:
            pyglet.clock.unschedule(poll)
            if not infos:                      # nothing to choose: the caller says so
                pyglet.app.exit()

    update()
    pyglet.clock.schedule_interval(poll, 0.1)
    if drive is not None:
        pyglet.clock.schedule_once(lambda dt: drive(win, st), 0)
    pyglet.app.run()
    pyglet.clock.unschedule(poll)
    win.close()
    return st["chosen"]


__all__ = ["choose", "matching", "detail"]
