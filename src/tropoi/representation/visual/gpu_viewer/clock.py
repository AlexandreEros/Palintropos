"""The planet's own time: its sidereal and its solar day, its orbit and its star, as the run records them (no CuPy).

A planet has no day of 86 400 seconds. Times are written in sidereal days of the planet shown, T_sid = 2 pi / omega,
or in a unit chosen in the window, the solar day T_sol among them where the star rises and sets; where the run records no rotation, or its planet does not rotate, in seconds. A
typed ``5d`` does not say whose day it means, and is refused with the ways of writing it that do (:func:`read_time`).
``tropoi plot --at 5d`` is another command with a convention of its own (views.parse_time), which stays.

The rotation is that of the dynamics: ``omega``, else the sidereal period of the planet. The place of the star is
that of the radiation (physics.insolation), which states its own spin; where the two differ, :attr:`Sky.note` says so.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path

from tropoi.physics.insolation import illumination_from_spec
from tropoi.representation.archive.compact import HARMONICS, clock

from .figures import tidy

HOUR, EARTH_DAY = 3600.0, 86400.0


@dataclass(frozen=True)
class Unit:
    id: str
    seconds: float
    name: str                          # after a number, in full
    short: str                         # and beside many of them
    typed: str                         # as an option of the command line takes it


@dataclass(frozen=True)
class Sky:
    """What a run says of its planet's motion."""
    day: float | None = None           # the sidereal day (s); None: not recorded, or no rotation
    still: bool = False                # the run says that the planet does not rotate
    backwards: bool = False            # it turns against its orbit
    light: object = None               # physics.insolation.StellarIllumination, or None without a star on record
    turning: bool = False              # the light says where the star stands, not only its mean over a day
    note: str = ""

    @property
    def orbit(self) -> float | None:
        """The period of the orbit (s), or None."""
        return self.light.period_s if self.light is not None else None

    @property
    def locked(self) -> bool:
        """The star stands still over one point: a circular orbit in the plane of the equator, and one spin in each orbit."""
        if not self.turning or self.light.eccentricity or self.light.obliquity_deg:
            return False
        return abs(self.light.rotation.angular_speed / self.light.mean_motion - 1) < 1e-9

    @property
    def solar(self) -> float | None:
        """The mean solar day (s), from noon to noon; None where the star does not go round the sky, or the run does not tell."""
        if not self.turning:
            return None
        day = self.light.mean_solar_day
        return day if day < 1e9 * self.orbit else None         # one spin in each orbit, but for the last digits

    def star(self, t) -> tuple | None:
        """(latitude, longitude) in degrees of the point below the star at ``t`` seconds; None where that is unknown."""
        if not self.turning:
            return None
        lat, lon = self.light.subsolar_point(float(t))
        return math.degrees(lat), math.degrees(lon)

    @property
    def periastron(self) -> float | None:
        """A time (s) at which the planet is nearest to its star, where the mean anomaly is 0; None without an orbit."""
        if self.light is None:
            return None
        e, v = self.light.eccentricity, self.light.true_anomaly(0.0)
        E = 2 * math.atan2(math.sqrt(1 - e) * math.sin(v / 2), math.sqrt(1 + e) * math.cos(v / 2))
        return -(E - e * math.sin(E)) / self.light.mean_motion

    def clocks(self, times, step, harmonics=None) -> list:
        """The cycles the star imposes on a run saved at ``times`` (s), ``step`` apart, as clocks (archive.compact): the solar day, and the orbit where
        the distance or the height of the star changes along it. ``harmonics``: at most so many of each, by name."""
        most, out = harmonics or {}, []
        if self.solar:
            out.append(clock("solar day", "H", "q", self.solar, 0.0, times, step, most.get("solar day", HARMONICS)))
        if self.orbit and (self.light.eccentricity or self.light.obliquity_deg):
            out.append(clock("orbit", "M", "p", self.orbit, self.periastron, times, step, most.get("orbit", HARMONICS)))
        return [c for c in out if c is not None]

    def phase(self, t) -> float | None:
        """Orbits since the epoch t = 0, whole ones included."""
        return float(t) / self.orbit if self.orbit else None


def sky_of(configuration) -> Sky:
    """The motion of the planet in a run's configuration; what it does not state stays unknown."""
    c = configuration if isinstance(configuration, dict) else {}
    planet = c.get("planet") if isinstance(c.get("planet"), dict) else {}
    omega = c.get("omega")
    if omega is None:
        hours = c.get("day_hours")
        period = planet.get("sidereal_day_s") if hours is None else float(hours) * HOUR
        omega = None if period is None else 2 * math.pi / float(period) if period else math.nan
    omega = None if omega is None or not math.isfinite(float(omega)) else float(omega)
    light, turning, note = None, False, ""
    spec = c.get("insolation")
    if isinstance(spec, dict) and spec.get("kind") in ("orbital", "diurnal_mean"):
        try:
            light = illumination_from_spec(spec)
        except (KeyError, TypeError, ValueError) as err:       # an archived form this version no longer reads
            note = f"the illumination on record cannot be read: {err}"
        else:
            turning = spec["kind"] == "orbital"
            spin = light.rotation.angular_speed
            if turning and omega is not None and abs(spin - omega) > 1e-6 * max(abs(omega), abs(spin)):
                note = "the star is lit with another rotation than the dynamics have"
    # physics.rotation records a retrograde spin as an axis tilted by more than 90 degrees
    backwards = bool(omega) and (omega < 0) != (light is not None and light.obliquity_deg > 90)
    return Sky(2 * math.pi / abs(omega) if omega else None, omega == 0.0, backwards, light, turning, note)


def configuration_of(root, geometry) -> dict:
    """The configuration of a run kept as a directory: its config.json, else what its manifest says of the planet."""
    path = Path(root) / "config.json"
    if path.is_file():
        document = json.loads(path.read_text(encoding="utf-8"))
        inner = document.get("config")
        found = inner if isinstance(inner, dict) else document
        if any(k in found for k in ("omega", "day_hours", "planet")):
            return found
    return dict(day_hours=geometry.get("day_hours"), planet=dict(sidereal_day_s=geometry.get("sidereal_day_s")))


@dataclass(frozen=True)
class Clock:
    """How the window writes the times of a run: its ``sky`` and the ``unit`` chosen ("": the first there is)."""
    sky: Sky = Sky()
    chosen: str = ""

    def units(self) -> tuple:
        """The units of time, the default first."""
        day, solar, orbit = self.sky.day, self.sky.solar, self.sky.orbit
        noon = (Unit("solar", solar, "solar days", "solar d", "T_sol"),) if solar else ()
        return ((Unit("sidereal", day, "sidereal days", "sidereal d", "T_sid"), *noon) if day else ()) + (
            Unit("s", 1.0, "seconds", "s", "s"), Unit("h", HOUR, "hours", "h", "h"),
            Unit("earth", EARTH_DAY, "Earth days", "Earth d", "earthd")) + (() if day else noon) + (
            (Unit("orbit", orbit, "orbits", "orbits", "T_orb"),) if orbit else ())

    @property
    def unit(self) -> Unit:
        units = self.units()
        return next((u for u in units if u.id == self.chosen), units[0])

    def using(self, unit) -> "Clock":
        return replace(self, chosen=unit)

    def number(self, seconds, digits=2) -> str:
        """``seconds`` in the unit chosen, without it: whole seconds, else ``digits`` decimals, more for a small number."""
        u = self.unit
        v = seconds / u.seconds
        if u.id == "s":
            return tidy(f"{v:.0f}") if abs(v - round(v)) < 1e-6 or abs(v) >= 1000 else tidy(f"{v:.3g}")
        return tidy(f"{v:.{digits}f}" if abs(v) >= 0.01 or v == 0 else f"{v:.2g}")

    def text(self, seconds, digits=2) -> str:
        """``seconds`` in the unit chosen, with it."""
        return f"{self.number(seconds, digits)} {self.unit.short}"

    def length(self, seconds, long=False, bare=False) -> str:
        """A period or a length of time, to three digits."""
        u = self.unit
        v = seconds / u.seconds
        e = math.floor(math.log10(v)) if v > 0 else 0
        text = tidy(f"{v:.0f}" if v >= 99.95 else f"{v:.3g}")
        if u.id == "s" and e >= 5:                 # periods in seconds have many digits
            text = f"{v / 10.0 ** e:.3g} × 10{str(e).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}"
        name = u.name[:-1] if text == "1" and u.name.endswith("s") else u.name
        return text if bare else f"{text} {name if long else u.short}"

    def typed(self, seconds) -> str:
        """``seconds`` as an option of the command line takes them."""
        u = self.unit
        return f"{seconds / u.seconds:.6g}{u.typed}"

    @property
    def why_seconds(self) -> str:
        """Why there is no sidereal day to count in; empty where there is one."""
        return "" if self.sky.day else "this planet does not rotate" if self.sky.still else "this run does not record a rotation"


_TIME = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([A-Za-z_]*)\s*$")


def read_time(text, clock) -> float:
    """``2.5T_sid`` (sidereal days of this planet), ``2.5T_sol`` (its solar days), ``3T_orb`` (its orbits), ``14.5earthd`` (86 400 s), ``12h``, ``3600s``
    or ``3600`` in seconds. ``5d`` is refused: it does not say whose day."""
    match = _TIME.match(str(text))
    number, name = (match.group(1), match.group(2)) if match else ("", "")
    unit = name.lower()
    if match and unit in ("d", "day", "days"):
        v = float(number)
        own = (f"{number}T_sid for sidereal days of this planet ({tidy(f'{clock.sky.day / HOUR:.4g}')} h each)" if clock.sky.day
               else f"seconds or hours ({clock.why_seconds})")
        if clock.sky.solar:
            own += f", {number}T_sol for its solar days ({tidy(f'{clock.sky.solar / HOUR:.4g}')} h each)"
        raise ValueError(f"{text!r} does not say whose day it is: write {own}, {number}earthd for days of 86 400 s, "
                         f"or {v * 24:g}h for the same in hours")
    if match and unit == "t_sid" and not clock.sky.day:
        raise ValueError(f"{clock.why_seconds}, so it has no sidereal day: write the time in seconds, 3600s, or hours, 12h")
    if match and unit == "t_sol" and not clock.sky.solar:
        why = "the star does not go round the sky of this planet" if clock.sky.turning else "this run does not record where its star stands"
        raise ValueError(f"{why}, so it has no solar day: write the time in seconds, 3600s, or hours, 12h")
    if match and unit == "t_orb" and not clock.sky.orbit:
        raise ValueError("this run does not record an orbit: write the time in seconds, 3600s, or hours, 12h")
    known = {u.typed.lower(): u.seconds for u in clock.units()} | {"": 1.0}
    if unit not in known or not match:
        raise ValueError(f"cannot read a time from {text!r} (use e.g. " + ("2.5T_sid, " if clock.sky.day else "") + "14.5earthd, 12h, 3600s)")
    return float(number) * known[unit]


__all__ = ["Clock", "Sky", "Unit", "configuration_of", "read_time", "sky_of"]
