"""The window's colours: the dark theme of the Palintropos design system."""
from __future__ import annotations

BACKGROUND, PANEL, PLOT = "#1b1b1a", "#242423", "#121211"
BORDER, TEXT, SOFT, DIM = "#3a3a37", "#ecebe6", "#b3b2ac", "#85847e"
ACCENT, ON_ACCENT = "#5598e7", "#10100f"       # the accent, and text on it
WELL, RAISED = "#1b1b1a", "#343432"            # fields and rows cut into the panel; what stands out of it


def rgb(colour: str) -> tuple:
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


def pixel(colour: str) -> int:
    """The colour as an RGBA pixel of a frame."""
    r, g, b = rgb(colour)
    return 0xFF000000 | b << 16 | g << 8 | r


__all__ = ["BACKGROUND", "PANEL", "PLOT", "BORDER", "TEXT", "SOFT", "DIM", "ACCENT", "ON_ACCENT", "WELL", "RAISED",
           "rgb", "pixel"]
