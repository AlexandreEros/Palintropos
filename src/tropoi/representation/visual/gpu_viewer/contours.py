"""Host side of the contour display: level labels stamped into the frame, and the banded
colour bar. The anchors come from the GPU with the frame they belong to, so a label always
sits on the line it names, also during playback."""
from __future__ import annotations

import functools
import math

import numpy as np

from .display import level_text

TILE = (150, 90)               # pixels per label at most

_FONT = {                      # 5 x 7 bitmaps, one row per 5 characters
    "0": "01110100011000110001100011000101110", "1": "00100011000010000100001000010001110",
    "2": "01110100010000100010001000100011111", "3": "11111000100010000010000011000101110",
    "4": "00010001100101010010111110001000010", "5": "11111100001111000001000011000101110",
    "6": "00110010001000011110100011000101110", "7": "11111000010001000100010000100001000",
    "8": "01110100011000101110100011000101110", "9": "01110100011000101111000010001001100",
    "-": "00000000000000011111000000000000000", ".": "00000000000000000000000000110001100",
    "e": "00000000000111010001111111000001110",
}


@functools.lru_cache(maxsize=1024)
def bitmap(text: str) -> np.ndarray:
    """Boolean glyph image of ``text``, row 0 at the bottom, with a 2-pixel margin."""
    cols = []
    for ch in text:
        g = np.array([c == "1" for c in _FONT[ch]]).reshape(7, 5)
        cols += [g[:, 1:3] if ch == "." else g, np.zeros((7, 1), bool)]
    return np.pad(np.concatenate(cols[:-1], axis=1), 2)[::-1]


def tiles_for(pw: int, ph: int):
    return max(1, ph // TILE[1]), max(1, pw // TILE[0])


def colour(lut: np.ndarray, v, lo: float, hi: float):
    t = np.clip((np.asarray(v, float) - lo) / max(hi - lo, 1e-30), 0, 1)
    return lut[(np.nan_to_num(t) * (lut.size - 1) + 0.5).astype(int)]


def centred(lut: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """The part of a diverging table that limits not symmetric about zero show, so that zero
    keeps the neutral colour and equal magnitudes equal strength."""
    a = max(abs(lo), abs(hi))
    return colour(lut, np.linspace(lo, hi, lut.size), -a, a)


def ink(c: int) -> int:
    c = int(c)
    y = 0.299 * (c & 255) + 0.587 * (c >> 8 & 255) + 0.114 * (c >> 16 & 255)
    return 0xFF000000 if y > 110 else 0xFFFFFFFF


@functools.lru_cache(maxsize=4096)
def label(text: str, back: int) -> np.ndarray:
    return np.where(bitmap(text), np.uint32(ink(back)), np.uint32(back))


def stamp(host: np.ndarray, tiles: np.ndarray, lut: np.ndarray, lim) -> int:
    """Write the level labels into the RGBA frame (row 0 at the bottom); returns how many."""
    lo, hi, step = float(lim[0]), float(lim[1]), float(f"{float(lim[2]):.6g}")
    if not step > 0:
        return 0
    n = 0
    H, W = host.shape
    for x, y, k in tiles.reshape(-1, 3).tolist():
        if x < 0:
            continue
        b = label(level_text(k * step, step), int(colour(lut, k * step, lo, hi)))
        h, w = b.shape
        x0, y0 = min(max(x - w // 2, 0), W - w), min(max(y - h // 2, 0), H - h)
        host[y0:y0 + h, x0:x0 + w] = b
        n += 1
    return n


def stamp_plain(host: np.ndarray, tiles: np.ndarray, step: float, ink: int, back: int) -> int:
    """Labels k ``step`` of an overlay's contours, in its own ink on its own ground."""
    n, (H, W) = 0, host.shape
    for x, y, k in tiles.reshape(-1, 3).tolist():
        if x < 0:
            continue
        b = np.where(bitmap(level_text(k * step, step)), np.uint32(ink), np.uint32(back))
        h, w = b.shape
        x0, y0 = min(max(x - w // 2, 0), W - w), min(max(y - h // 2, 0), H - h)
        host[y0:y0 + h, x0:x0 + w] = b
        n += 1
    return n


def bar(lut: np.ndarray, lim, n: int) -> np.ndarray:
    """``n`` colours from the low to the high limit, banded when there is an interval."""
    lo, hi, step = (float(v) for v in lim[:3])
    v = lo + (np.arange(n) + 0.5) / n * (hi - lo)
    if step > 0:
        b = np.clip(np.floor(v / step), math.floor(lo / step + 1e-3), math.ceil(hi / step - 1e-3) - 1)
        v = (b + 0.5) * step
    return colour(lut, v, lo, hi)


def bar_ticks(lim, n: int, spacing: int = 14):
    """(pixel, text) of the levels along the bar, every j-th when they are too close."""
    lo, hi, step = float(lim[0]), float(lim[1]), float(f"{float(lim[2]):.6g}")
    if not (step > 0 and hi > lo):
        return []
    j = max(1, math.ceil(spacing / (step / (hi - lo) * n)))
    return [((k * step - lo) / (hi - lo) * n, level_text(k * step, step))
            for k in range(math.ceil(lo / step - 1e-3), math.floor(hi / step + 1e-3) + 1) if k % j == 0]


__all__ = ["centred", "stamp", "stamp_plain", "bar", "bar_ticks", "tiles_for", "bitmap", "ink", "colour"]
