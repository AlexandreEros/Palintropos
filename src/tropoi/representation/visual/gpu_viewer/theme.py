"""The window's colours: the dark theme of the Palintropos design system."""
from __future__ import annotations

from functools import cache

import numpy as np

BACKGROUND, PANEL, PLOT = "#1b1b1a", "#242423", "#121211"
BORDER, TEXT, SOFT, DIM = "#3a3a37", "#ecebe6", "#b3b2ac", "#85847e"
ACCENT, ON_ACCENT = "#5598e7", "#10100f"       # the accent, and text on it
WELL, RAISED = "#1b1b1a", "#343432"            # fields and rows cut into the panel; what stands out of it
GROUND = "#4a3728"                             # samples below the ground; other masked ones are grey
#: a colour for each kind of coordinate, beside its icon, wherever its label is; never in the plot, where
#: colours are values. Longitude has the hue at 90 degrees of the colour wheel, that of the imaginary unit.
#: On a light ground they are to be #4b7510, #b2352c, #4a50c4, #1d1d1b and #8a5f00 (frequency).
COORDINATE = dict(longitude="#aee35c", latitude="#f0837b", vertical="#9aa0ff", time="#ecebe6", frequency="#ffc65c")
COORDINATE.update(order=COORDINATE["longitude"], degree=COORDINATE["latitude"], mode=COORDINATE["vertical"])

STAR = "#ffd98a"                               # the star, and what points to it


def rgb(colour: str) -> tuple:
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


def pixel(colour: str) -> int:
    """The colour as an RGBA pixel of a frame."""
    r, g, b = rgb(colour)
    return 0xFF000000 | b << 16 | g << 8 | r


# -- maps of values to colours ---------------------------------------------------------------------
# Each is a table of 256 RGBA words, from the least value to the greatest. Steps of value are nearly equal steps of colour in
# OKLab (Ottosson 2020, https://bottosson.github.io/posts/oklab/), and the map says what kind of quantity it shows
# (catalog.Quantity.colours).

SIZE = 256
PALE = 0xFFF2F2F2                              # what complex values of no magnitude fade into
#: 33 colours of the maps "inferno" (from its 31st colour on) and "viridis" by N. J. Smith, S. van der Walt and E. Firing
#: (https://github.com/BIDS/colormap, CC0 1.0)
_STOPS = dict(
    temperature=("1e0c45290b55360961420a684d0d6c59106e64156e71196e7c1d6d87216b9225689d2964a82e5fb3325abd3853c73e4c"
                 "d04545d94d3de15635e8602dee6a24f3761bf78212f98e09fb9b06fca80dfbb61afac42af7d13df4df53f1ec6df3f68a"
                 "fcffa4"),
    magnitude=("440154470d6048186a482374472d7b4537814240863e49893b528b375b8d33638d2f6b8e2c728e297a8e26828e23898e"
               "21918c1f988b1fa08822a78528ae8032b67a3fbc734ec36b5ec96270cf5784d44b98d83eaddc30c2df23d8e219ece51b"
               "fde725"))
#: hue in OKLab (degrees) of the arguments 0, 2 pi / 3, 4 pi / 3 and 2 pi: red, green, blue and red again
_HUES = (29.0, 143.0, 264.0, 389.0)
_LIGHT, _CHROMA = 0.69, 0.19                   # of every argument: pure red, green and blue would differ in lightness


def _whole(v):
    return np.floor(np.asarray(v, dtype=float) + 0.5)


def oklab(colours) -> np.ndarray:
    """(..., 3): lightness, green to red and blue to yellow of sRGB colours from 0 to 255."""
    v = np.asarray(colours, dtype=float) / 255
    v = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    lms = np.cbrt(v @ np.array([[0.4122214708, 0.2119034982, 0.0883024619], [0.5363325363, 0.6806995451, 0.2817188376],
                                [0.0514459929, 0.1073969566, 0.6299787005]]))
    return lms @ np.array([[0.2104542553, 1.9779984951, 0.0259040371], [0.7936177850, -2.4285922050, 0.7827717662],
                           [-0.0040720468, 0.4505937099, -0.8086757660]])


def _srgb(light, chroma, hue) -> np.ndarray:
    """(n, 3) sRGB colours from 0 to 255 of lightness, chroma and hue (degrees) in OKLab, with less chroma where sRGB has no such
    colour."""
    light, chroma, hue = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (light, chroma, np.radians(hue))))

    def linear(c):
        a, b = c * np.cos(hue), c * np.sin(hue)
        lms = np.stack([light + 0.3963377774 * a + 0.2158037573 * b, light - 0.1055613458 * a - 0.0638541728 * b,
                        light - 0.0894841775 * a - 1.2914855480 * b], -1) ** 3
        return lms @ np.array([[4.0767416621, -1.2684380046, -0.0041960863], [-3.3077115913, 2.6097574011, -0.7034186147],
                               [0.2309699292, -0.3413193965, 1.7076147010]])

    def there(c):
        v = linear(c)
        return ((v > -0.0005) & (v < 1.0005)).all(-1)

    low, high = np.zeros_like(chroma), chroma.copy()
    for _ in range(18):
        middle = (low + high) / 2
        ok = there(middle)
        low, high = np.where(ok, middle, low), np.where(ok, high, middle)
    v = np.clip(linear(np.where(there(chroma), chroma, low)), 0, 1)
    return _whole(255 * np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055))


def _even(path, n) -> np.ndarray:
    """``n`` colours of ``path``, a function of 0 to 1, an equal distance apart in OKLab."""
    colours = path(np.linspace(0, 1, 801))
    far = np.cumsum(np.linalg.norm(np.diff(oklab(colours), axis=0), axis=1))
    return colours[np.minimum(np.searchsorted(far, np.linspace(0, 1, n) * far[-1]), 799)]


def _ramp(stops) -> np.ndarray:
    """The table through equally spaced colours."""
    stops = np.asarray(stops, dtype=float)
    x = np.linspace(0, len(stops) - 1, SIZE)
    return _whole(np.stack([np.interp(x, np.arange(len(stops)), stops[:, i]) for i in range(3)], -1))


def _arm(first, last) -> np.ndarray:
    """Half of the diverging map, from near white to a dark colour."""
    def path(t):
        chroma = 0.17 * np.sin(np.pi / 2 * np.minimum(1, 1.08 * t)) * np.where(t < 0.7, 1, 1 - 0.35 * (t - 0.7) / 0.3)
        return _srgb(0.955 - 0.625 * t, chroma, first + (last - first) * t)
    return _even(path, SIZE // 2)


def _argument() -> np.ndarray:
    """Every argument from -pi to pi, red at 0, green at 2 pi / 3 and blue at 4 pi / 3, at one lightness."""
    thirds = [_even(lambda t, a=a, b=b: _srgb(_LIGHT, _CHROMA, a + (b - a) * t), 87) for a, b in zip(_HUES, _HUES[1:])]
    return np.roll(_ramp(np.concatenate([thirds[0][:-1], thirds[1][:-1], thirds[2]])), SIZE // 2, axis=0)


_MAPS = dict(signed=lambda: np.concatenate([_arm(238, 262)[::-1], _arm(52, 22)]),
             mass=lambda: _even(lambda t: _srgb(0.24 + 0.70 * t, 0.095 * np.sin(np.pi * (0.12 + 0.8 * t)), 275 - 80 * t), SIZE),
             elevation=lambda: _even(lambda t: _srgb(0.30 + 0.64 * t, 0.085 * np.sin(np.pi * (0.2 + 0.72 * t)), 48 + 47 * t), SIZE),
             argument=_argument,
             # weak spectral coefficients recede into the plot; a masked one has a colour of its own
             power=lambda: _whole(rgb(PLOT) + np.minimum(np.linspace(0, 1.25, SIZE), 1)[:, None] * (channels(colour_map("magnitude")) - rgb(PLOT))),
             **{k: lambda v=v: _ramp([rgb("#" + v[i:i + 6]) for i in range(0, len(v), 6)]) for k, v in _STOPS.items()})
MAPS = tuple(_MAPS)


@cache
def colour_map(name: str) -> np.ndarray:
    """The table ``name`` (MAPS) as RGBA words; ``argument`` is cyclic, from -pi to pi."""
    r, g, b = _MAPS[name]().astype(np.uint32).T
    table = np.uint32(0xFF000000) | b << np.uint32(16) | g << np.uint32(8) | r
    table.flags.writeable = False
    return table


def channels(words) -> np.ndarray:
    """(..., 3) red, green and blue of RGBA words."""
    words = np.asarray(words, dtype=np.uint32)
    return np.stack([words >> np.uint32(s) & np.uint32(255) for s in (0, 8, 16)], -1).astype(float)


__all__ = ["MAPS", "PALE", "SIZE", "channels", "colour_map", "oklab", "BACKGROUND", "PANEL", "PLOT", "BORDER", "TEXT", "SOFT", "DIM", "ACCENT", "ON_ACCENT", "WELL", "RAISED", "GROUND",
           "COORDINATE", "STAR", "rgb", "pixel"]
