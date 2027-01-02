"""Host side of the contour display: level labels stamped into the frame, and the banded
colour bar. The anchors come from the GPU with the frame they belong to, so a label always
sits on the line it names, also during playback."""
from __future__ import annotations

import functools
import math

import numpy as np

from .figures import level_text, tick_text

TILE = (150, 90)               # pixels per label at most
LABEL_BOX = (24, 8)            # half the largest label's size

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


def sheet_shape(pw: int, ph: int):
    """(rows, columns, record) of a plot's labels: one per tile, an anchor (x, y, level) and the
    colours under its box (LABEL_BOX is the box's half-size)."""
    return max(1, ph // TILE[1]), max(1, pw // TILE[0]), 3 + (2 * LABEL_BOX[0] + 1) * (2 * LABEL_BOX[1] + 1)


def colour(lut: np.ndarray, v, lo: float, hi: float):
    t = np.clip((np.asarray(v, float) - lo) / max(hi - lo, 1e-30), 0, 1)
    return lut[(np.nan_to_num(t) * (lut.size - 1) + 0.5).astype(int)]


def centred(lut: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """The part of a diverging table that limits not symmetric about zero show, so that zero
    keeps the neutral colour and equal magnitudes equal strength."""
    a = max(abs(lo), abs(hi))
    return colour(lut, np.linspace(lo, hi, lut.size), -a, a)


BLACK = 0xFF000000


def ink(c) -> int:
    """Black on light colours, white on dark ones, by their mean brightness."""
    c = np.asarray(c, dtype=np.int64)
    y = 0.299 * (c & 255) + 0.587 * (c >> 8 & 255) + 0.114 * (c >> 16 & 255)
    return BLACK if y.mean() > 110 else 0xFFFFFFFF


def stamp(host: np.ndarray, sheet: np.ndarray, step: float, e: int = 0) -> int:
    """Write the labels k ``step``, in units of 10^e, into the RGBA frame (row 0 at the bottom): the
    text on the field's own colours, which leaves a gap in the line as wide as the text. Returns
    how many."""
    mx, my = LABEL_BOX
    step, n = float(f"{float(step) / 10.0 ** e:.6g}"), 0
    if not step > 0:
        return 0
    for (x, y, k), under in zip(sheet[..., :3].reshape(-1, 3).tolist(),
                                sheet[..., 3:].reshape(-1, 2 * my + 1, 2 * mx + 1).view(np.uint32)):
        if x < 0:
            continue
        b = bitmap(level_text(k * step, step))
        h, w = b.shape
        top, left = y - h // 2, x - w // 2
        if top < 0 or left < 0 or top + h > host.shape[0] or left + w > host.shape[1]:
            continue
        ground = host[top:top + h, left:left + w].copy()       # a text wider than the box keeps its ends on the line
        i, j = my - h // 2, max(mx - w // 2, 0)
        inside = under[i:i + h, j:j + w]
        k0 = max(w // 2 - mx, 0)
        ground[:, k0:k0 + inside.shape[1]] = inside
        host[top:top + h, left:left + w] = np.where(b, np.uint32(ink(ground)), ground)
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


def bar_ticks(lim, n: int, spacing: int = 52, e: int = 0):
    """(pixel, text) of the levels along the bar, in units of 10^e; every j-th when they are too close."""
    lo, hi, step = float(lim[0]), float(lim[1]), float(f"{float(lim[2]):.6g}")
    if not (step > 0 and hi > lo):
        return []
    j = max(1, math.ceil(spacing / (step / (hi - lo) * n)))
    return [((k * step - lo) / (hi - lo) * n, tick_text(k * step, j * step, e))
            for k in range(math.ceil(lo / step - 1e-3), math.floor(hi / step + 1e-3) + 1) if k % j == 0]


__all__ = ["centred", "stamp", "bar", "bar_ticks", "sheet_shape", "LABEL_BOX", "bitmap", "ink", "BLACK", "colour"]
