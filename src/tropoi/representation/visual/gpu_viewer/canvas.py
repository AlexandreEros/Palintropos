"""Shapes and texts of the window that are redrawn only where they changed.

A piece of the window opens its part (``with canvas.part("track"):``) and draws all of it by name;
the canvas compares each item with what is on screen, touches only those that differ and hides the
part's items that were not drawn. Places are pixels from the top left corner, y downwards; a text's
``y`` is the middle of its line.
"""
from __future__ import annotations

from contextlib import contextmanager

import pyglet

from .theme import BORDER, TEXT, rgb


class Canvas:
    def __init__(self, height):
        self.height = height
        self.batch = pyglet.graphics.Batch()
        self.groups = {}
        self.items = {}                        # (part, name) -> [kind, spec, object]
        self.cut = {}                          # texts that did not fit: name -> (text, width, room)
        self._part, self._drawn = "", set()

    def group(self, z):
        return self.groups.setdefault(z, pyglet.graphics.Group(z))

    @contextmanager
    def part(self, name):
        self._part, self._drawn = name, set()
        self.cut = {k: v for k, v in self.cut.items() if k[0] != name}
        yield self
        for k, item in self.items.items():
            if k[0] == name and k not in self._drawn and item[2].visible:
                item[2].visible, item[1] = False, None

    def _item(self, name, kind, spec, make):
        """The object of an item, and its previous spec (None: draw it whole)."""
        k = (self._part, name)
        self._drawn.add(k)
        item = self.items.get(k)
        if item is not None and item[0] != kind:
            item[2].delete()
            item = None
        if item is None:
            item = self.items[k] = [kind, spec, make()]
            return item[2], None
        old, item[1] = item[1], spec
        if old is None:
            item[2].visible = True
        return item[2], old

    def rect(self, name, box, colour, z=1, radius=0, alpha=255):
        x, y = round(box[0]), round(box[1])
        w, h = round(box[2]), round(box[3])
        spec = (x, y, w, h, colour, alpha)
        kind = f"rect{radius}-{z}" + (f"-{w}x{h}" if radius else "")     # a rounded one is made to size
        at = dict(x=x, y=self.height - y - h, color=(*rgb(colour), alpha))

        def make():
            if radius:
                return pyglet.shapes.RoundedRectangle(width=w, height=h, radius=min(radius, w / 2, h / 2), segments=5,
                                                      batch=self.batch, group=self.group(z), **at)
            return pyglet.shapes.Rectangle(width=w, height=h, batch=self.batch, group=self.group(z), **at)

        shape, old = self._item(name, kind, spec, make)
        if old == spec:
            return
        if old is None or old[:2] != spec[:2]:
            shape.position = at["x"], at["y"]
        if not radius and (old is None or old[2:4] != spec[2:4]):
            shape.width, shape.height = w, h
        if old is None or old[4:] != spec[4:]:
            shape.color = at["color"]

    def frame(self, name, box, colour, border=BORDER, z=1, radius=5):
        """A filled box with a one-pixel border."""
        x, y, w, h = box
        self.rect(name + "/border", box, border, z, radius)
        self.rect(name, (x + 1, y + 1, w - 2, h - 2), colour, z + 1, max(radius - 1, 0))

    def text(self, name, x, y, text, size=8, colour=TEXT, anchor="left", room=None, bold=False, turn=0, z=4,
             shorten=False):
        """A line of text; more than ``room`` pixels of it are a fault (``cut``) unless it may be shortened."""
        x, y = round(x), round(y)              # whole pixels: glyphs blur between them
        spec = (x, y, text, colour)
        kind = f"text{size}-{anchor}-{bold}-{turn}-{z}"

        def make():
            return pyglet.text.Label(text, x=x, y=self.height - y, font_size=size, color=(*rgb(colour), 255),
                                     weight="bold" if bold else "normal", anchor_x=anchor, anchor_y="center",
                                     rotation=turn, batch=self.batch, group=self.group(z))

        label, old = self._item(name, kind, spec, make)
        if old != spec:
            if old is None or old[2] != text:
                label.text = text
            if old is None or old[:2] != spec[:2]:
                label.position = (x, self.height - y, 0)
            if old is None or old[3] != colour:
                label.color = (*rgb(colour), 255)
        if room is not None and text and label.content_width > room:
            if shorten:
                self._shorten(label, text, room)
            else:
                self.cut[self._part, name] = (text, label.content_width, room)
        return label

    @staticmethod
    def _shorten(label, text, room):
        """Leave out the middle of a long name."""
        n = max(int(len(text) * room / label.content_width) - 1, 4)
        while n > 3:
            label.text = text[:(n + 1) // 2] + "…" + text[len(text) - n // 2:]
            if label.content_width <= room:
                return
            n -= 1

    def image(self, name, box, texture, z=1):
        """A texture stretched over ``box``."""
        x, y, w, h = box

        def make():
            return pyglet.sprite.Sprite(texture, x=x, y=self.height - y - h, batch=self.batch, group=self.group(z))

        sprite, old = self._item(name, f"image-{id(texture)}", (x, y, w, h), make)
        if old is None:
            sprite.update(scale_x=w / texture.width, scale_y=h / texture.height)

    def words(self):
        """{(part, name): text} of the texts on screen."""
        return {k: item[2].text for k, item in self.items.items() if item[0].startswith("text") and item[2].visible}

    def boxes(self):
        """{(part, name): (x, y, width, height)} of the texts on screen, from the top left corner."""
        out = {}
        for k, (kind, spec, o) in self.items.items():
            if kind.startswith("text") and o.visible and o.text:
                w, h = o.content_width, 0.62 * o.content_height     # without the leading above and below
                if o.rotation:
                    w, h = h, w
                left = {"left": 0, "center": w / 2, "right": w}[o.anchor_x if not o.rotation else "center"]
                out[k] = (o.x - left, self.height - o.y - h / 2, w, h)
        return out


__all__ = ["Canvas"]
