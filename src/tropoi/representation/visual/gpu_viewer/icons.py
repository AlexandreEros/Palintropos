"""The coordinates' icons, as masks of coverage from 0 to 255, without a window or a GPU.

Longitude and latitude are the sphere seen from the equator: meridians bend towards the poles and
parallels are straight, so a quarter turn would make one read as the other. An icon is therefore
drawn upright always, also on a rotated label. It carries the identity; its colour (theme.COORDINATE)
is a second cue. The masks are drawn at the size they are shown, since fonts differ between systems.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

SIZE = 13                      # pixels of an icon, square
GRIP = (5, 9)                  # the six dots of a label that can be dragged: width, height
_FINE = 8                      # samples per pixel along each side
_LINE = 0.62                   # half the thickness of a line, pixels


def _near(d):
    return np.abs(d) <= _LINE


@lru_cache(maxsize=None)
def mask(kind: str, size: int = SIZE) -> np.ndarray:
    """The icon of one of the eight coordinates: (size, size) of uint8, top row first."""
    at = (np.arange(size * _FINE) + 0.5) / _FINE - size / 2
    x, y = at[None, :], at[:, None]            # pixels from the centre, y downwards
    r = np.hypot(x, y)
    R = size / 2 - _LINE - 0.1
    if kind == "vertical":                     # three arcs of one shape, stacked
        bow = 0.28 * size * (1 - np.sqrt(np.clip(1 - (x / (R + 1.5)) ** 2, 0, 1)))
        on = np.zeros((at.size, at.size), bool)
        for top in (-0.36, -0.06, 0.24):
            on |= _near(y - round(top * size) - bow)
        on &= np.abs(x) <= R
    elif kind == "mode":                       # one oscillation and a half, upwards
        k, high = 3 * np.pi / (2 * R), 0.3 * size
        slope = high * k * np.cos(k * (y + R))
        on = (np.abs(x + high * np.sin(k * (y + R))) <= _LINE * np.hypot(1, slope)) & (np.abs(y) <= R)
    elif kind == "frequency":                  # one oscillation and a half
        k, high = 3 * np.pi / (2 * R), 0.34 * size
        slope = high * k * np.cos(k * (x + R))
        on = (np.abs(y + high * np.sin(k * (x + R))) <= _LINE * np.hypot(1, slope)) & (np.abs(x) <= R)
    else:
        on = _near(r - R)
        inside = r <= R
        if kind == "longitude":
            for k in (-1, 1):                  # the meridians at 30 degrees either side: x = R cos(lat) / 2
                on |= inside & _near(x - k * 0.5 * np.sqrt(np.clip(R * R - y * y, 0, None)))
        elif kind == "latitude":
            for k in (-1, 1):                  # two parallels, each on one row of pixels
                on |= inside & _near(y - k * round(0.4 * R))
        elif kind == "order":                  # the lines where a wave round the parallels is zero, seen from the pole
            for a in np.radians((0, 60, 120)):
                on |= inside & _near(x * np.cos(a) - y * np.sin(a))
        elif kind == "degree":                 # the sphere in cells
            on |= inside & (_near(x) | _near(y))
        elif kind == "time":                   # hands at four o'clock
            on |= _near(x) & (y <= _LINE) & (y >= -0.62 * R)
            along, off = x * 0.866 + y * 0.5, x * 0.5 - y * 0.866
            on |= _near(off) & (along >= 0) & (along <= 0.5 * R)
        else:
            raise ValueError(kind)
    n = _FINE
    return np.rint(255 * on.reshape(size, n, size, n).mean(axis=(1, 3))).astype(np.uint8)


@lru_cache(maxsize=None)
def grip(across: bool = False) -> np.ndarray:
    """Two columns of three dots; ``across``, two rows of three."""
    w, h = GRIP
    out = np.zeros((h, w), np.uint8)
    out[[0, 1, 4, 5, 7, 8]] = 255
    out[:, 2] = 0
    return out.T if across else out


@lru_cache(maxsize=None)
def dashes(w: int, h: int) -> np.ndarray:
    """The dashed outline of a place a label can be dropped on."""
    out = np.zeros((h, w), np.uint8)
    across, down = np.arange(w) % 7 < 4, np.arange(h) % 7 < 4
    out[[0, -1]] = 255 * across
    out[:, [0, -1]] = np.maximum(out[:, [0, -1]], 255 * down[:, None])
    return out


__all__ = ["SIZE", "GRIP", "mask", "grip", "dashes"]
