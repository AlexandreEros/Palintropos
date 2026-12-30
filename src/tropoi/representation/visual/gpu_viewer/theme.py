"""The window's colours: the dark theme of the Palintropos design system."""
from __future__ import annotations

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


__all__ = ["BACKGROUND", "PANEL", "PLOT", "BORDER", "TEXT", "SOFT", "DIM", "ACCENT", "ON_ACCENT", "WELL", "RAISED", "GROUND",
           "COORDINATE", "STAR", "rgb", "pixel"]
