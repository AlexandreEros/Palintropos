"""The colours of the window and of saved images, in three themes.

A colour has the name of its role (``TEXT``, ``PLOT``, ...), and :func:`rgb` and :func:`pixel` look it up in the theme in use
when something is drawn. :func:`colour_map` does the same for the maps of values. So one picture can be drawn in another theme
than the window's (:func:`using`), and what is kept of a drawing has to be kept with :func:`current`.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import cache

import numpy as np

BACKGROUND, PANEL, PLOT = "background", "panel", "plot"
BORDER, TEXT, SOFT, DIM = "border", "text", "soft", "dim"
RIM = "rim"                                    # the border of what is opened or chosen
ACCENT, ON_ACCENT = "accent", "on accent"      # the accent, and text on it
WELL, RAISED = "well", "raised"                # fields and rows cut into the panel; what stands out of it
GROUND, MASKED = "ground", "masked"            # samples below the ground; other samples without a value
VOID = "void"                                  # where there can be no sample, as no order is above its degree
PALE = "pale"                                  # what complex values of no magnitude fade into
DOWNSCALE, UPSCALE, DIVERGENT, FAINT = "downscale", "upscale", "divergent", "faint"      # energy by degree (cascade.py)
STAR = "star"                                  # the star, and what points to it
#: a colour for each kind of coordinate, beside its icon, wherever its label is; never in the plot, where
#: colours are values. Longitude has the hue at 90 degrees of the colour wheel, that of the imaginary unit.
COORDINATE = {c: c for c in ("longitude", "latitude", "vertical", "time", "frequency")}
COORDINATE.update(order="longitude", degree="latitude", mode="vertical")

_ON_DARK = dict(longitude="#aee35c", latitude="#f0837b", vertical="#9aa0ff", frequency="#ffc65c", star="#ffd98a",
                downscale="#e8835f", upscale="#64a8d8", divergent="#d9b344")
#: each theme's colour of every role. Night: nothing is the dark of the page, and strong values glow. Plate: ink on white paper.
#: Instrument: the viewer's first theme, greys with pale zeros.
THEMES = dict(
    night=dict(_ON_DARK, background="#0a0c12", panel="#12151d", plot="#0a0c12", border="#2a303c", rim="#5a6475", text="#eef1f6",
               soft="#a7afbd", dim="#7b8494", accent="#8fc2ff", well="#0a0c12", raised="#232936", ground="#2c2019", masked="#4d5361",
               void="#2b2f36", pale="#0a0c12", faint="#3d4351", time="#eef1f6", **{"on accent": "#0a0c12"}),
    plate=dict(background="#ffffff", panel="#f6f5f2", plot="#ffffff", border="#bdbbb4", rim="#8f8d86", text="#222222",
               soft="#555555", dim="#767570", accent="#1b6ca8", well="#ffffff", raised="#e9e7e2", ground="#b9a58f", masked="#a9a7a0",
               void="#e6e4dd", pale="#ffffff", faint="#c9c7c0", star="#b07a00", downscale="#b5502c", upscale="#2b75a8",
               divergent="#8f6c00", longitude="#4b7510", latitude="#b2352c", vertical="#4a50c4", time="#1d1d1b", frequency="#8a5f00",
               **{"on accent": "#ffffff"}),
    instrument=dict(_ON_DARK, background="#1b1b1a", panel="#242423", plot="#121211", border="#3a3a37", rim="#6b6a65", text="#ecebe6",
                    soft="#b3b2ac", dim="#85847e", accent="#5598e7", well="#1b1b1a", raised="#343432", ground="#4a3728",
                    masked="#505050", void="#1b1b1a", pale="#f2f2f2", faint="#4c4c48", time="#ecebe6", **{"on accent": "#10100f"}))
SCREEN, PAPER = ("night", "instrument"), "plate"      # those a window can have, its own first, and that of saved images
_theme = SCREEN[0]


def use(name: str):
    """Draw in the theme ``name`` from now on."""
    global _theme
    if name not in THEMES:
        raise ValueError(f"no such theme: {name} ({', '.join(THEMES)})")
    _theme = name


def current() -> str:
    """The theme in use."""
    return _theme


@contextmanager
def using(name: str):
    """Draw in the theme ``name``, then in the one before."""
    before = _theme
    use(name)
    try:
        yield
    finally:
        use(before)


def rgb(colour: str) -> tuple:
    """Red, green and blue of a role in the theme in use, or of a colour written #rrggbb."""
    colour = colour if colour.startswith("#") else THEMES[_theme][colour]
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


def pixel(colour: str) -> int:
    """The colour as an RGBA pixel of a frame."""
    r, g, b = rgb(colour)
    return 0xFF000000 | b << 16 | g << 8 | r


# -- maps of values to colours ---------------------------------------------------------------------
# Each is a table of 256 RGBA words, from the least value to the greatest. Steps of value are nearly equal steps of colour in
# OKLab (Ottosson 2020, https://bottosson.github.io/posts/oklab/), and the map says what kind of quantity it shows
# (catalog.Quantity.colours). A theme has its own maps of amounts, of values about zero and of arguments; the others are shared.

SIZE = 256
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


def _argument(light, chroma) -> np.ndarray:
    """Every argument from -pi to pi, red at 0, green at 2 pi / 3 and blue at 4 pi / 3, at one lightness: pure red, green and
    blue would differ in it."""
    thirds = [_even(lambda t, a=a, b=b: _srgb(light, chroma, a + (b - a) * t), 87) for a, b in zip(_HUES, _HUES[1:])]
    return np.roll(_ramp(np.concatenate([thirds[0][:-1], thirds[1][:-1], thirds[2]])), SIZE // 2, axis=0)


def _glow(ground, light, chroma, first, last) -> np.ndarray:
    """From the dark ``ground`` through strong colours, hues ``first`` to ``last``, to a bright and slightly milky one."""
    ground = np.asarray(rgb(ground), dtype=float)
    dark = float(oklab(ground)[0])

    def path(t):
        colours = _srgb(dark + (light - dark) * t, chroma * np.sin(np.pi * 0.825 * t**0.9), first + (last - first) * t)
        return colours + (ground - colours[0]) * (1 - t[:, None]) ** 8        # the tint of the ground, gone where colours begin
    return _whole(np.clip(_even(path, SIZE), 0, 255))


def _green() -> np.ndarray:
    """From dark to pale green: mass and depth where amounts are blue."""
    return _even(lambda t: _srgb(0.26 + 0.68 * t, 0.095 * np.sin(np.pi * (0.12 + 0.8 * t)), 172 - 42 * t), SIZE)


def _ink() -> np.ndarray:
    """From pale to dark blue ink."""
    t = np.linspace(0, 1, SIZE)
    return _srgb(0.97 - 0.67 * t, 0.12 * np.sin(np.pi * (0.06 + 0.8 * t)), 235 + 30 * t)


_SHARED = dict(mass=lambda: _even(lambda t: _srgb(0.24 + 0.70 * t, 0.095 * np.sin(np.pi * (0.12 + 0.8 * t)), 275 - 80 * t), SIZE),
               elevation=lambda: _even(lambda t: _srgb(0.30 + 0.64 * t, 0.085 * np.sin(np.pi * (0.2 + 0.72 * t)), 48 + 47 * t), SIZE),
               signed=lambda: np.concatenate([_arm(238, 262)[::-1], _arm(52, 22)]),
               **{k: lambda v=v: _ramp([rgb("#" + v[i:i + 6]) for i in range(0, len(v), 6)]) for k, v in _STOPS.items()})
_NIGHT = THEMES["night"]["plot"]
#: what each theme has instead of a shared map, and for power and arguments
_OWN = dict(
    night=dict(magnitude=lambda: _glow(_NIGHT, 0.97, 0.13, 285, 200), power=lambda: _glow(_NIGHT, 0.97, 0.13, 285, 200),
               signed=lambda: np.concatenate([_glow(_NIGHT, 0.92, 0.135, 262, 225)[::-2], _glow(_NIGHT, 0.92, 0.15, 22, 62)[::2]]),
               mass=_green, argument=lambda: _argument(0.80, 0.11)),
    plate=dict(magnitude=_ink, power=_ink, mass=_green, argument=lambda: _argument(0.70, 0.10)),
    # weak spectral coefficients recede into the plot; a masked one has a colour of its own
    instrument=dict(power=lambda: _whole(rgb(PLOT) + np.minimum(np.linspace(0, 1.25, SIZE), 1)[:, None] * (channels(colour_map("magnitude")) - rgb(PLOT))),
                    argument=lambda: _argument(0.69, 0.19)))
MAPS = (*_SHARED, "power", "argument")


def colour_map(name: str) -> np.ndarray:
    """The table ``name`` (MAPS) of the theme in use as RGBA words; ``argument`` is cyclic, from -pi to pi."""
    return _table(_theme, name)


@cache
def _table(theme, name) -> np.ndarray:
    r, g, b = (_OWN[theme].get(name) or _SHARED[name])().astype(np.uint32).T
    table = np.uint32(0xFF000000) | b << np.uint32(16) | g << np.uint32(8) | r
    table.flags.writeable = False
    return table


def channels(words) -> np.ndarray:
    """(..., 3) red, green and blue of RGBA words."""
    words = np.asarray(words, dtype=np.uint32)
    return np.stack([words >> np.uint32(s) & np.uint32(255) for s in (0, 8, 16)], -1).astype(float)


__all__ = ["MAPS", "SIZE", "THEMES", "SCREEN", "PAPER", "use", "using", "current", "channels", "colour_map", "oklab", "rgb", "pixel",
           "BACKGROUND", "PANEL", "PLOT", "BORDER", "RIM", "TEXT", "SOFT", "DIM", "ACCENT", "ON_ACCENT", "WELL", "RAISED", "GROUND", "MASKED",
           "VOID", "PALE", "DOWNSCALE", "UPSCALE", "DIVERGENT", "FAINT", "COORDINATE", "STAR"]
