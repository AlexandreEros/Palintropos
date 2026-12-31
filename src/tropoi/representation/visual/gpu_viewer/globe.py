"""The globe beside the plot, which shows where on the planet the plot is, and the planet's orbit (host side, no CuPy).

The globe computes no value. A map is the plot's own picture on a sphere, and a section through the vertical its picture
on the wall it stands for: a meridian, a parallel, or for a mean round the parallels the limb. Places held at a value,
and ranges, are lines and shades in the colours of their coordinates. A degree and an order are the shape of their
spherical harmonic, which the data only turn and scale. The height of the atmosphere is drawn 0.3 radii thick and
follows the plot's vertical scale: nothing here is to scale, and the window says so.

Pictures are arrays of RGBA pixels, uint8, the first row at the top. Directions are unit vectors (x right, y up, z towards
the eye); a view is the latitude and longitude that face the eye.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import dimensions as dim
from .figures import latitude_text, longitude_text
from .theme import COORDINATE, PLOT, STAR, TEXT, channels, colour_map, rgb

AIR = 0.3                      # thickness of the atmosphere drawn, in radii
GRID = 30                      # degrees between the lines of the graticule
VIEW = (18.0, 25.0)            # it opens turned a little, so that it reads as a sphere


@dataclass(frozen=True)
class Scene:
    """What the globe shows. Fractions of the atmosphere run from the ground (0) to its top (1)."""
    air: bool = False              # the run has levels: an atmosphere is drawn round the ball
    surface: str = ""              # "map" or "turned" (latitude along x): the picture covers the ball; "wave": a harmonic does
    wall: str = ""                 # "meridian", "parallel" or "limb": where the picture stands upright
    across: bool = False           # the picture of a wall has the vertical along x
    level: float | None = None     # the height of a slice of the vertical
    layer: tuple | None = None     # the heights a reduction over the vertical covers
    latitude: float | None = None
    longitude: float | None = None
    latitudes: tuple | None = None         # the range of a reduction, where it is not everything
    longitudes: tuple | None = None        # from the first eastward to the second
    degree: int | None = None
    order: int | None = None
    star: tuple | None = None      # (latitude, longitude) of the point below the star


def vector(lat, lon, view):
    """The direction of a place, as the eye at ``view`` sees it."""
    a, b, v = np.radians(lat), np.radians(np.subtract(lon, view[1])), math.radians(view[0])
    x, side, up = np.cos(a) * np.sin(b), np.cos(a) * np.cos(b), np.sin(a)
    return np.stack(np.broadcast_arrays(x, up * math.cos(v) - side * math.sin(v), up * math.sin(v) + side * math.cos(v)))


def place(x, y, z, view):
    """(latitude, longitude) of a direction the eye at ``view`` sees."""
    v = math.radians(view[0])
    up, side = y * math.cos(v) + z * math.sin(v), z * math.cos(v) - y * math.sin(v)
    return np.degrees(np.arcsin(np.clip(up, -1, 1))), (view[1] + np.degrees(np.arctan2(x, side)) + 180) % 360 - 180


def scale(size, air) -> float:
    """Pixels to a radius of the planet."""
    return size / 2 / (1 + AIR + 0.06 if air else 1.1)


def under(size, scene, view, px, py):
    """(latitude, longitude) at the pixel (px, py) of a globe of ``size`` pixels, or None beside the ball."""
    R = scale(size, scene.air) * _ball(scene)
    x, y = (px - size / 2) / R, (size / 2 - py) / R
    if x * x + y * y > 1:
        return None
    lat, lon = place(x, y, math.sqrt(1 - x * x - y * y), view)
    return float(lat), float(lon)


def _ball(scene) -> float:
    """The radius of what is drawn as the ball: a map at a level is the shell of that level."""
    return 1 + AIR * scene.level if scene.surface in ("map", "turned") and scene.level is not None and scene.air else 1.0


@lru_cache(maxsize=4)
def _sphere(size, radius, view):
    """For each pixel, in units of the ball: x, y, z (NaN beside it), latitude, longitude, and how much of the pixel it covers."""
    at = (np.arange(size) + 0.5 - size / 2) / radius
    x, y = np.meshgrid(at, -at)
    q = np.hypot(x, y)
    with np.errstate(invalid="ignore"):
        z = np.sqrt(1 - q * q)
    lat, lon = place(x, y, z, view)
    return x, y, z, lat, lon, np.clip((1 - q) * radius + 0.5, 0, 1)


def _line(f, width=1.0, jump=None):
    """How much of each pixel the line f = 0 covers, ``width`` pixels wide; ``jump``: where |f| leaps by more, there is no line."""
    gy, gx = np.gradient(f)
    slope = np.hypot(gx, gy)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.clip(width / 2 + 0.5 - np.abs(f) / slope, 0, 1)
        if jump is not None:
            out[slope > jump] = 0
    return np.nan_to_num(out)


@lru_cache(maxsize=4)
def _graticule(size, radius, view):
    """How much of each pixel the lines of the graticule cover."""
    _, _, z, lat, lon, _ = _sphere(size, radius, view)
    inner = np.isfinite(z)
    out = np.zeros((size, size))
    for v in range(-90 + GRID, 90, GRID):
        out = np.maximum(out, _line(lat - v))
    for v in range(-180, 180, GRID):
        out = np.maximum(out, _meridian(lon, v))
    return out * inner


def _meridian(lon, at, width=1.0):
    f = _around(lon, at)
    return _line(np.where(np.abs(f) < 90, f, np.nan), width, jump=60)


@lru_cache(maxsize=12)
def _held(size, radius, view, c, at, width):
    """How much of each pixel the parallel or meridian ``at`` covers."""
    _, _, z, lat, lon, _ = _sphere(size, radius, view)
    if c == "latitude" and abs(at) > 89.9:
        return np.zeros((size, size))
    return np.isfinite(z) * (_line(lat - at, width) if c == "latitude" else _meridian(lon, at, width))


@lru_cache(maxsize=4)
def _terminator(size, radius, view, star):
    """How much of each pixel the dashed line between day and night covers."""
    x, y, z, *_ = _sphere(size, radius, view)
    sun = vector(*star, view)
    dash = (np.degrees(np.arctan2(y, x)) // 5) % 2 == 0
    return np.isfinite(z) * dash * 0.9 * _line(x * sun[0] + y * sun[1] + z * sun[2], 1.4)


def _around(lon, at):
    """Degrees east of the meridian ``at``, from -180 to 180."""
    return (lon - at + 180) % 360 - 180


def _blend(rgb_, cover, colour):
    """Lay ``colour`` over an image where ``cover`` says."""
    rgb_ += cover[..., None] * (np.asarray(colour, dtype=float) - rgb_)


def _sample(picture, across, up):
    """Colours of the plot's ``picture`` (RGBA words, first row at the bottom) at fractions of its width and height."""
    h, w = picture.shape
    v = picture[np.clip((up * h).astype(int), 0, h - 1), np.clip((across * w).astype(int), 0, w - 1)]
    return np.stack([v >> s & 255 for s in (0, 8, 16)], -1).astype(float)


@lru_cache(maxsize=8)
def _shape(n, m, count=721):
    """P_n^m(sin latitude) from pole to pole, its largest value 1: the shape of a harmonic along a meridian."""
    x = np.sin(np.linspace(-np.pi / 2, np.pi / 2, count))
    below, p = np.zeros_like(x), np.sqrt(np.clip(1 - x * x, 0, None)) ** m
    for k in range(m + 1, n + 1):                  # (k - m) P_k = (2k - 1) x P_(k-1) - (k + m - 1) P_(k-2)
        below, p = p, ((2 * k - 1) * x * p - (k + m - 1) * below) / (k - m)
        top = np.abs(p).max()
        below, p = below / top, p / top
    return p / np.abs(p).max()


def harmonic(n, m, lat, lon):
    """The shape of a harmonic of degree ``n`` and order ``m``, from -1 to 1, its phase 0; without a degree the
    waves of the order alone, the same round every parallel."""
    along = 1.0 if n is None else np.interp(lat, np.linspace(-90, 90, 721), _shape(n, m or 0))
    return along * np.cos((m or 0) * np.radians(lon))


def _wave(v):
    """The colours of values from -1 to 1."""
    return channels(colour_map("signed"))[np.clip((v + 1) * 128, 0, 255).astype(int)]


def draw(size, view, scene, picture=None) -> np.ndarray:
    """The globe as (size, size, 4) pixels, clear around it."""
    R, air = scale(size, scene.air), scene.air
    out, alpha = np.zeros((size, size, 3)), np.zeros((size, size))
    at = np.arange(size) + 0.5 - size / 2
    px, py = np.meshgrid(at, -at)
    far = np.hypot(px, py) / R                     # radii from the centre
    view = tuple(float(v) for v in view)

    def ring(radius, colour, width=1.0):
        _blend(out, np.clip(width / 2 + 0.5 - np.abs(far - radius) * R, 0, 1), colour)

    if air:
        inside = np.clip((1 + AIR - far) * R + 0.5, 0, 1)
        alpha = np.maximum(alpha, inside)
        out[...] = (28, 28, 32)
        if scene.layer is not None:
            a, b = (1 + AIR * v for v in scene.layer)
            _blend(out, 0.3 * ((far >= a) & (far <= b)), rgb(COORDINATE["vertical"]))
        ring(1 + AIR - 0.5 / R, (64, 64, 70))
    ball = _ball(scene)
    x, y, z, lat, lon, cover = _sphere(size, R * ball, view)
    alpha = np.maximum(alpha, cover)
    walls = _walls(scene, view, px / R, py / R, picture) if scene.wall and picture is not None and air else []

    # the ball
    if scene.surface in ("map", "turned") and picture is not None:
        across, up = (lon + 180) / 360, (lat + 90) / 180
        colour = _sample(picture, np.nan_to_num(across if scene.surface == "map" else up), np.nan_to_num(up if scene.surface == "map" else across))
        lines, strength = (20, 20, 19), 0.35
    elif scene.surface == "wave":
        colour = _wave(harmonic(scene.degree, scene.order, np.nan_to_num(lat), np.nan_to_num(lon)))
        lines, strength = (20, 20, 19), 0.3
    else:
        light = np.full_like(x, 96.0)
        if scene.star is not None:
            sun = vector(*scene.star, view)
            light = 46 + 66 * np.clip(3 * np.nan_to_num(x * sun[0] + y * sun[1] + z * sun[2]) + 0.5, 0, 1)
        light = light * (0.72 + 0.28 * np.nan_to_num(z))
        colour = np.stack([light, light * 0.985, light * 0.95], -1)
        held, of = np.ones(x.shape, dtype=bool), []           # what lies in both ranges
        with np.errstate(invalid="ignore"):
            for ends, value, c in ((scene.latitudes, lat, "latitude"), (scene.longitudes, lon, "longitude")):
                if ends is not None:
                    held &= (value >= ends[0]) & (value <= ends[1]) if c == "latitude" else (value - ends[0]) % 360 <= (ends[1] - ends[0]) % 360
                    of.append(c)
        for c in of:
            _blend(colour, 0.4 * held, rgb(COORDINATE[c]))
        lines, strength = (236, 235, 230), 0.14
    _blend(out, cover, 0)
    out += cover[..., None] * colour
    where = size, R * ball, view
    _blend(out, strength * _graticule(*where), lines)
    if scene.star is not None:
        _blend(out, _terminator(*where, scene.star), lines if scene.surface else (200, 198, 190))
    # the places held
    for c, value, ends in (("latitude", scene.latitude, scene.latitudes), ("longitude", scene.longitude, scene.longitudes)):
        for v in (value,) if value is not None else ends or ():
            for width, colour in ((4.6, rgb(PLOT)), (2.4, rgb(COORDINATE[c]))):
                _blend(out, _held(*where, c, float(v), width), colour)
    for colours, seen, depth in walls:             # what of a wall the ball does not hide
        seen = seen & ((far >= 1) | (np.nan_to_num(depth) > np.sqrt(np.clip(1 - far * far, 0, None))))
        out[seen] = colours[seen]
    if air and scene.level is not None and not scene.surface:
        ring(1 + AIR * scene.level, rgb(COORDINATE["vertical"]), 2.2)
    if scene.latitude is not None and scene.longitude is not None:
        spot = vector(scene.latitude, scene.longitude, view) * ball
        if spot[2] >= 0:
            _dot(out, px, py, spot[0] * R, spot[1] * R, rgb(TEXT), 3.4)
    if scene.star is not None:
        sun = vector(*scene.star, view)
        if sun[2] > 0:
            _dot(out, px, py, sun[0] * R * ball, sun[1] * R * ball, rgb(STAR), 3.4)
        aside = math.hypot(sun[0], sun[1])
        if aside > 0.35:                           # a triangle at the edge points to the star
            ux, uy = sun[0] / aside, sun[1] / aside
            along, off = px * ux + py * uy, py * ux - px * uy
            start = R * (1 + AIR if air else 1) + 1.5
            tri = np.clip((start + 7 - along) * 0.62 - np.abs(off) + 0.5, 0, 1) * (along >= start)
            _blend(out, np.maximum(tri, 0), rgb(STAR))
            alpha = np.maximum(alpha, tri)
    return np.dstack([np.clip(out, 0, 255), 255 * alpha]).round().astype(np.uint8)


def _dot(out, px, py, x, y, colour, r):
    """A dot with a dark ring and one of its own colour round it, legible on any map."""
    d = np.hypot(px - x, py - y)
    _blend(out, np.clip(r + 4.2 - d, 0, 1), (18, 18, 17))
    _blend(out, np.clip(r + 3 - d, 0, 1), colour)
    _blend(out, np.clip(r + 1.4 - d, 0, 1), (18, 18, 17))
    _blend(out, np.clip(r + 0.5 - d, 0, 1), colour)


def _walls(scene, view, x, y, picture) -> list:
    """[(colours, where it is, how near)] of the wall the picture stands on, for pixels at (x, y) radii."""
    out = []

    def add(along, r, z):
        up = (r - 1) / AIR
        seen = (up >= 0) & (up <= 1) & np.isfinite(z)
        up, along = np.where(seen, up, 0.0), np.where(seen, along, 0.0)
        out.append((_sample(picture, up, along) if scene.across else _sample(picture, along, up), seen, z))

    with np.errstate(invalid="ignore", divide="ignore"):
        if scene.wall in ("meridian", "limb"):
            for lon in (scene.longitude,) if scene.wall == "meridian" else (view[1] - 90, view[1] + 90):
                pole, side = vector(90.0, 0.0, view), vector(0.0, lon, view)       # the half-plane a pole + b side, b >= 0
                det = pole[0] * side[1] - pole[1] * side[0]
                if abs(det) < 0.02:                # seen edge on
                    continue
                a, b = (x * side[1] - y * side[0]) / det, (pole[0] * y - pole[1] * x) / det
                r = np.where(b >= 0, np.hypot(a, b), np.nan)
                add((np.degrees(np.arctan2(a, b)) + 90) / 180, r, a * pole[2] + b * side[2])
        else:                                      # the cone of one latitude: (y cos v + z sin v) = sin(lat) r
            s, v = math.sin(math.radians(scene.latitude)), math.radians(view[0])
            c0, s0 = math.cos(v), math.sin(v)
            A, B, C = s0 * s0 - s * s, 2 * y * c0 * s0, y * y * c0 * c0 - s * s * (x * x + y * y)
            root = np.sqrt(B * B - 4 * A * C)
            for sign in (1, -1):
                z = (-B + sign * root) / (2 * A) if abs(A) > 1e-9 else -C / B
                r = np.sqrt(x * x + y * y + z * z)
                up = y * c0 + z * s0
                r = np.where(np.abs(up - s * r) < 1e-6, r, np.nan)
                _, lon = place(x / r, y / r, z / r, view)
                add((lon + 180) / 360, r, z)
            out.sort(key=lambda w: float(np.nansum(np.where(w[1], w[2], 0.0))))
    return out


def orbit(size, phase, star_lon=None, anomaly=None) -> np.ndarray:
    """The orbit from its north, the planet going round anticlockwise from the right, where it was at t = 0. ``phase``: orbits
    since then; its whole orbit is marked where that is None. Half the planet is lit, and a stroke on it is its prime
    meridian where ``star_lon``, the longitude below the star, is known. ``anomaly``: the angle travelled, in turns, where the
    orbit is not a circle."""
    out, alpha = np.zeros((size, size, 3)), np.zeros((size, size))
    at = np.arange(size) + 0.5 - size / 2
    x, y = np.meshgrid(at, -at)
    R, far = size / 2 - 11, np.hypot(x, y)
    turn = (np.degrees(np.arctan2(y, x)) / 360) % 1

    def lay(cover, colour):
        nonlocal alpha
        _blend(out, np.where(alpha > 0, cover, cover > 0), colour)
        alpha = np.maximum(alpha, cover)

    lay(np.clip(1 - np.abs(far - R), 0, 1), (90, 90, 85))
    done = 1.0 if phase is None else (anomaly if anomaly is not None else phase) % 1
    lay(np.clip(1.7 - np.abs(far - R), 0, 1) * (turn <= done), rgb(COORDINATE["time"]))
    lay(np.clip(7 - far, 0, 1), rgb(STAR))
    if phase is not None:
        a = 2 * math.pi * done
        dx, dy = x - R * math.cos(a), y - R * math.sin(a)
        d, day = np.hypot(dx, dy), -(dx * math.cos(a) + dy * math.sin(a))
        lay(np.clip(10 - d, 0, 1), rgb(PLOT))
        lay(np.clip(8.5 - d, 0, 1) * (day <= 0), (70, 70, 66))
        lay(np.clip(8.5 - d, 0, 1) * (day > 0), (222, 220, 212))
        if star_lon is not None:                   # the star stands over star_lon: the prime meridian is that far west of it
            b = a + math.pi - math.radians(star_lon)
            along, off = dx * math.cos(b) + dy * math.sin(b), dy * math.cos(b) - dx * math.sin(b)
            lay(np.clip(1.6 - np.abs(off), 0, 1) * (along > 4) * (along < 10), rgb(COORDINATE["longitude"]))
    return np.dstack([np.clip(out, 0, 255), 255 * alpha]).round().astype(np.uint8)


def height(s, v=None) -> float:
    """How high a value of the vertical is in the atmosphere drawn: 0 at the ground, 1 at the top, on the plot's scale."""
    f = s.frac("vertical", v)
    lv = s.info.full_levels
    return min(max(f if s.info.vertical == "height" and lv[-1] > lv[0] else 1 - f, 0.0), 1.0)


def star(s) -> tuple | None:
    """The point below the star at the time shown, or at any time where it stands still."""
    sky = s.archive.sky
    if not sky.turning:
        return None
    if s.role["time"] == "slice" and not s.periodic:
        t = s.info.times
        return tuple(round(v, 2) for v in sky.star(float(np.interp(s.value["time"], np.arange(t.size), t))))
    return sky.star(0) if sky.locked else None


def scene(s, drawn=True) -> tuple:
    """(:class:`Scene`, what it is) for the state ``s``; ``drawn``: the plot is a picture that can be laid on the globe."""
    parts, air = dim.parts(s), bool(s.archive.nlev)
    sky = star(s)
    if s.spectral:
        L = s.info.l_max
        n, m = (int(round(s.value[dim.SLOTS[c]])) if parts[c] == "slice" else None for c in ("degree", "order"))
        said = n is not None and m is not None
        n = n if n is not None else min(max(5, m or 0), L)
        m = m if m is not None else min(3, n)
        if m > n:
            return Scene(air), f"No harmonic has m = {m} above n = {n}"
        return Scene(air, "wave", degree=n, order=m), ("The shape of the harmonic" if said else "For example, the shape of the harmonic") + f" n = {n}, m = {m}"
    drawn = drawn and not s.directed               # powers of waves are not values at places
    v = parts["vertical"] if air and s.role["vertical"] != "none" and s.info.vertical != "depth" else "none"
    level = height(s) if v == "slice" else None
    layer = None
    if v in ("mean", "min", "max"):
        ends = [height(s, x) for x in s.rng["vertical"]]
        layer = min(ends), max(ends)
    lat, lon = parts["latitude"], parts["longitude"]
    at = dict(latitude=s.value["latitude"] if lat == "slice" else None, longitude=s.value["longitude"] if lon == "slice" else None,
              latitudes=tuple(s.rng["latitude"]) if lat not in ("slice", "none", "over") and s.limited("latitude") and s.ranged("latitude") else None,
              longitudes=tuple(s.rng["longitude"]) if lon not in ("slice", "none", "over") and s.limited("longitude") and s.ranged("longitude") else None)
    where = {"x", "y"}
    if {lat, lon} == where:
        if at["latitudes"] or at["longitudes"]:
            return Scene(air, level=level, layer=layer, star=sky, **at), "The part of the sphere on the plot"
        text = "The whole sphere" + (", on a shell" if level is not None else f", {v} over the column" if layer else "")
        return Scene(air, ("map" if lon == "x" else "turned") if drawn else "", level=level, layer=layer, star=sky), text
    if drawn and v in where and lat in where:
        if lon == "slice":
            return Scene(air, wall="meridian", across=v == "x", star=sky, **at), f"The meridian {longitude_text(at['longitude'], 1)}, upright"
        return Scene(air, wall="limb", across=v == "x", star=sky, **at), f"The {lon} over longitude, upright at the limb"
    if drawn and v in where and lon in where and lat == "slice" and abs(at["latitude"]) < 80:
        return Scene(air, wall="parallel", across=v == "x", star=sky, **at), f"The parallel {latitude_text(at['latitude'], 1)}, upright"
    said = []
    if s.directed:
        said.append(f"Waves round {latitude_text(at['latitude'], 1)}" if lat == "slice" else
                    "Waves round every parallel" if lat in where else f"Waves, {lat} over latitude")
    elif lat == lon == "slice":
        said.append(f"The place {latitude_text(at['latitude'], 1)} {longitude_text(at['longitude'], 1)}")
    else:
        if lat == "slice":
            said.append(f"the parallel {latitude_text(at['latitude'], 1)}")
        if lon == "slice":
            said.append(f"the meridian {longitude_text(at['longitude'], 1)}")
        said += [f"{r} over {c}s" for c, r in (("latitude", lat), ("longitude", lon)) if r in ("mean", "min", "max")]
        written = dict(latitude=latitude_text, longitude=longitude_text)
        said += [" to ".join(written[c](v) for v in s.rng[c]) if s.cut(c) else f"every {c}" for c, r in (("latitude", lat), ("longitude", lon)) if r in where]
    text = ", ".join(said)
    return Scene(air, level=level, layer=layer, star=sky, **at), text[0].upper() + text[1:]


__all__ = ["AIR", "Scene", "VIEW", "draw", "harmonic", "orbit", "place", "scene", "star", "under", "vector"]
