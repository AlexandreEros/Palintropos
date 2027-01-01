"""Numbers as the window writes them, without a window or a GPU.

Values that are very large or small are shown in a power of ten of their unit ("2.5" in "10⁻⁵ s⁻¹"),
the same on the limits, the colour bar and the contour labels, and typed in it too.
"""
from __future__ import annotations

import math

SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
#: values from this one on, or below 0.01, are shown in a power of ten: along a colour bar, and
#: beside a value axis, where there is room for fewer digits
WIDE, NARROW = 1e6, 1e3


def level_text(v: float, step: float) -> str:
    """A multiple of ``step`` written with the digits the step needs."""
    if abs(v) < step * 1e-6:
        return "0"
    e = math.floor(math.log10(step))
    sig = len(f"{step:.5e}".split("e")[0].rstrip("0").replace(".", ""))   # digits of the step
    digits = max(0, sig - 1 - e)                   # decimals that resolve the step
    top = math.floor(math.log10(abs(v)))
    if top >= 6 or digits > 4:
        m, x = f"{v:.{max(0, top + digits)}e}".split("e")
        return f"{m.rstrip('0').rstrip('.') if '.' in m else m}e{int(x)}"
    return f"{v:.{digits}f}"


def exponent(lo, hi, held=None, most=WIDE) -> int:
    """The power of ten to show values between ``lo`` and ``hi`` in; 0 for ordinary numbers. The one
    ``held`` stays while it still suits them, so that it does not flicker in playback."""
    top = max(abs(lo), abs(hi))
    if not (math.isfinite(top) and top > 0):
        return held or 0
    if held is not None and 0.05 <= top / 10.0 ** held < (most if held == 0 else 1000.0):
        return held
    return 0 if 0.01 <= top < most else math.floor(math.log10(top) + 1e-9)


def unit_text(units, e=0) -> str:
    """``units`` with their power of ten; a pure number has no unit of its own."""
    units = "" if units == "1" else units
    return (f"10{str(e).translate(SUPERSCRIPT)} {units}" if e else units).strip()


def with_unit(text, units, e=0) -> str:
    """A number already in units of 10^e, with its unit."""
    unit = unit_text(units, e)
    return f"{text} × {unit}" if e else f"{text} {unit}".strip()


def small(v) -> str:
    """A positive number that may be very small, to three digits."""
    if v == 0 or v >= 1e-3:
        return f"{v:.3g}"
    k = math.floor(math.log10(v))
    return f"{v / 10.0 ** k:.3g} × 10{str(k).translate(SUPERSCRIPT)}"


def nice_step(raw: float) -> float:
    """The smallest of 1, 2, 2.5, 5 x 10^k at least ``raw`` (the Viewer's niceStep)."""
    base = 10.0 ** math.floor(math.log10(raw))
    step = next(f * base for f in (1, 2, 2.5, 5, 10) if f * base >= raw * (1 - 1e-12))
    return float(f"{step:.3g}")


def pressure_unit(high) -> tuple:
    """(factor, unit) pressures up to ``high`` Pa are written in."""
    return (1e-5, "bar") if high >= 1e6 else (1e-2, "hPa")


def surface_unit(kind, high) -> tuple:
    """(factor, unit) the values of a vertical of "pressure" (Pa) or "height" (m) up to ``high`` are written in."""
    if kind == "height":
        return (1e-3, "km") if high >= 1000 else (1.0, "m")
    return pressure_unit(high)


def surface_text(kind, v, high) -> str:
    """The pressure (Pa) or height (m) ``v``, to four digits, in the unit of a run whose largest is ``high``."""
    factor, unit = surface_unit(kind, high)
    v = v * factor
    return f"{small(v) if 0 < v < 1e-3 else tidy(f'{v:.0f}' if abs(v) >= 1000 else f'{v:.4g}')} {unit}"


def tidy(text) -> str:
    """A written number with a real minus sign and thin spaces between thousands."""
    sign, digits = ("−", text[1:]) if text[:1] == "-" else ("", text)
    whole, dot, rest = digits.partition(".")
    if len(whole) > 4 and whole.isdigit():
        whole = f"{int(whole):,}".replace(",", "\u2009")
    return sign + whole + dot + rest


def limit_text(v, e=0) -> str:
    """A limit in units of 10^e, to four digits (whole numbers in full, two digits below 0.001)."""
    v = v / 10.0 ** e
    if abs(v) >= 1000:
        return tidy(f"{v:.0f}")
    text = f"{v:.{4 if abs(v) >= 1e-3 else 2}g}"
    return tidy(f"{v:.6f}".rstrip("0").rstrip(".") if "e" in text else text) if v else "0"


def scaled(v, e) -> float:
    """``v`` in units of 10^e, free of the rounding noise of the division."""
    return float(f"{v / 10.0 ** e:.12g}")


def tick_text(v, step, e=0) -> str:
    """The multiple ``v`` of ``step``, in units of 10^e."""
    return tidy(level_text(scaled(v, e), scaled(step, e)))


def power_label(x) -> str:
    """10^x for a whole ``x``, or 2 or 5 times one, as a tick of a log axis."""
    k = math.floor(x + 1e-9)
    m = round(10 ** (x - k))
    if -3 <= k < 3:
        return tidy(f"{m * 10.0 ** k:g}")
    return ("" if m == 1 else f"{m}·") + f"10{str(k).translate(SUPERSCRIPT)}"


def latitude_text(v, digits=1) -> str:
    v = round(v, digits)
    return f"{abs(v):g}°" + ("N" if v > 0 else "S" if v < 0 else "")


def longitude_text(v, digits=1) -> str:
    v = round(v, digits)
    return f"{abs(v):g}°" + ("E" if 0 < v < 180 else "W" if -180 < v < 0 else "")


__all__ = ["WIDE", "NARROW", "nice_step", "pressure_unit", "surface_unit", "surface_text", "exponent", "unit_text", "with_unit", "small", "tidy", "limit_text", "scaled", "level_text", "tick_text",
           "power_label", "latitude_text", "longitude_text"]
