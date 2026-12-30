"""Shapes and texts of the window that are redrawn only where they changed.

A piece of the window opens its part (``with canvas.part("track"):``) and draws all of it by name;
the canvas compares each item with what is on screen, touches only those that differ and hides the
part's items that were not drawn. Places are pixels from the top left corner, y downwards; a text's
``y`` is the middle of its line.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pyglet
from pyglet import gl

from .theme import BORDER, TEXT, rgb


#: parts that lie over all the others
ABOVE = dict(menu=20, keys=40, carried=40)


class Canvas:
    def __init__(self, height):
        self.height = height
        self.batch = pyglet.graphics.Batch()
        self.groups = {}
        self.items = {}                        # (part, name) -> [kind, spec, object]
        self.cut = {}                          # texts that did not fit: name -> (text, width, room)
        self.twice = set()                     # names two things of one part had in one drawing: the first is lost
        self.textures = {}                     # id of a mask -> (its texture, the mask)
        self.rasters = {}                      # (part, name) -> [texture, key of what is in it]
        self._part, self._drawn, self._above = "", set(), 0

    def group(self, z):
        z += self._above
        return self.groups.setdefault(z, pyglet.graphics.Group(z))

    @contextmanager
    def part(self, name):
        self._part, self._drawn, self._above = name, set(), ABOVE.get(name, 0)
        self.cut = {k: v for k, v in self.cut.items() if k[0] != name}
        yield self
        for k, item in self.items.items():
            if k[0] == name and k not in self._drawn and item[2].visible:
                item[2].visible, item[1] = False, None

    def _item(self, name, kind, spec, make):
        """The object of an item, and its previous spec (None: draw it whole)."""
        k = (self._part, name)
        if k in self._drawn:
            self.twice.add(k)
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
        if old is None or old[:4] != spec[:4]:         # its place is that of its lower edge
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
             shorten=False, brief=None):
        """A line of text; more than ``room`` pixels of it are a fault (``cut``) unless it may be shortened or has a
        ``brief`` form."""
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
                return label
            if brief is not None:
                label.text = brief
            if label.content_width > room:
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

    def image(self, name, box, texture, z=1, colour=None, alpha=255):
        """A texture stretched over ``box``, tinted ``colour``."""
        x, y, w, h = box

        def make():
            return pyglet.sprite.Sprite(texture, x=x, y=self.height - y - h, batch=self.batch, group=self.group(z))

        spec = (x, y, w, h, colour, alpha)
        sprite, old = self._item(name, f"image-{id(texture)}-{z}", spec, make)
        if old != spec:
            sprite.update(x=x, y=self.height - y - h, scale_x=w / texture.width, scale_y=h / texture.height)
            sprite.color = (*(rgb(colour) if colour else (255, 255, 255)), alpha)

    def stencil(self, name, x, y, mask, colour, z=4, alpha=255):
        """A mask of coverage (icons.py) in one colour, its top left corner at (x, y)."""
        h, w = mask.shape
        if id(mask) not in self.textures:
            white = np.full((h, w, 4), 255, np.uint8)
            white[..., 3] = mask[::-1]         # OpenGL's rows start at the bottom
            texture = pyglet.image.ImageData(w, h, "RGBA", white.tobytes()).get_texture()
            self.textures[id(mask)] = texture, mask      # with the mask, whose id must stay its own
        self.image(name, (round(x), round(y), w, h), self.textures[id(mask)][0], z, colour, alpha)

    def raster(self, name, box, rgba, key, z=1, colour=None, alpha=255):
        """Pixels (height, width, 4), the first row at the top, stretched over ``box``; sent when ``key`` has changed."""
        k, (h, w) = (self._part, name), rgba.shape[:2]
        held = self.rasters.get(k)
        if held is None or (held[0].width, held[0].height) != (w, h):
            held = self.rasters[k] = [pyglet.image.ImageData(w, h, "RGBA", bytes(4 * w * h)).get_texture(), None]
            for side in (gl.GL_TEXTURE_MIN_FILTER, gl.GL_TEXTURE_MAG_FILTER):
                gl.glTexParameteri(held[0].target, side, gl.GL_NEAREST)
        if held[1] != key:
            data = np.ascontiguousarray(rgba[::-1])
            gl.glBindTexture(held[0].target, held[0].id)
            gl.glTexSubImage2D(held[0].target, 0, 0, 0, w, h, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, data.ctypes.data)
            held[1] = key
        self.image(name, box, held[0], z, colour, alpha)

    def words(self):
        """{(part, name): text} of the texts on screen."""
        return {k: item[2].text for k, item in self.items.items() if item[0].startswith("text") and item[2].visible}

    def boxes(self):
        """{(part, name): (x, y, width, height)} of the texts and icons on screen, from the top left corner."""
        out = {}
        for k, (kind, spec, o) in self.items.items():
            if k[1].startswith("icon:") and o.visible:
                out[k] = spec[:4]
            if kind.startswith("text") and o.visible and o.text:
                w, h = o.content_width, 0.62 * o.content_height     # without the leading above and below
                before = {"left": 0, "center": w / 2, "right": w}[o.anchor_x]
                x, y = o.x, self.height - o.y
                out[k] = (x - h / 2, y - w + before, h, w) if o.rotation else (x - before, y - h / 2, w, h)
        return out


__all__ = ["Canvas"]
