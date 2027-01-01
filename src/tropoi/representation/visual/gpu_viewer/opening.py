"""The selection ``tropoi viewer`` opens on, from its command line (no CuPy).

One option per role button of the panel: ``--x``, ``--y``, ``--slice``, ``--mean``, ``--min``, ``--max``, and
``--sum`` for the degree n and order m of a spectrum, whose "mean" button is a sum. Each names a coordinate
as the selection model does (``tropoi.representation.visual.selection``) and gives it that role through
:meth:`State.set_role`, the method the button calls, so a selection is refused here exactly when the panel
refuses it, for the same reason.

``--slice C=VALUE`` says where the slice is; ``C=FIRST:LAST`` gives a reduction, or a time axis, its range.
Naming an axis states the whole plot: every coordinate left unnamed is a slice, except time where frequency has a
role, which is then the range the frequencies are found in. Without ``--x`` or ``--y``
the axes of the usual opening view stay, except those given another role.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import periods
from .catalog import COORDINATES, COORDS, DOMAINS, NOT_SPECTRAL, QUANTITIES, SAME, SPECTRA, round_parallels, unavailable
from .clock import read_time
from .fewer import read_kept
from .overlays import CLOSED, OPEN, SIDES
from .state import State, here
from .surfaces import SURFACES

#: the options, in the order of the panel's buttons, and the button each one presses
ROLES = {"x": "x", "y": "y", "slice": "slice", "mean": "mean", "min": "min", "max": "max", "sum": "mean"}
#: units a pressure or a height can be given in, the longer names first; Pa or m without one
PRESSURES = dict(hPa=100.0, mbar=100.0, kPa=1000.0, bar=1.0e5, Pa=1.0)
HEIGHTS = dict(km=1000.0, m=1.0)
HORIZONTAL = DOMAINS["horizontal"]
SPECTRAL = HORIZONTAL["spectral"]
#: what the values of a spectrum or of oscillations are, by the name an option gives it
VALUES = dict(power="power", magnitude="amplitude", coherence="coherence", signal="signal")


def _sides(text) -> tuple:
    """``latitude=open,closed`` -> ("latitude", "open", "closed")."""
    c, _, ends = text.partition("=")
    ends = tuple(ends.split(","))
    if c not in SIDES or len(ends) != 2 or not set(ends) <= {OPEN, CLOSED}:
        raise ValueError(f"--sides {text}: write C=FIRST,LAST with longitude (west, east), latitude (south, north) or vertical (top, bottom), "
                         "each open or closed")
    return c, *ends


def coordinate(text: str) -> tuple[str, str | None]:
    """``C`` or ``C=VALUE`` -> (coordinate, value or None)."""
    name, eq, value = text.partition("=")
    if name not in COORDINATES:
        raise ValueError(f"no coordinate {name!r}: choose from {', '.join(COORDINATES)}")
    if eq and not value:
        raise ValueError(f"{text!r} has no value after '='")
    return name, value if eq else None


@dataclass(frozen=True)
class Opening:
    """A quantity (None: the run's usual one) and ``roles``: (coordinate, option, value or None), each once."""
    quantity: str | None = None
    roles: tuple = ()
    value: str | None = None         # one of VALUES
    window: str | None = None        # a length of time, or a number of saved states
    point: str | None = None         # LATITUDE,LONGITUDE of the point coherence is with
    detrend: bool = False            # windows less their mean and trend
    anomaly: bool = False            # the quantity less its mean round each parallel
    frequencies: str | None = None   # how many to keep, or a share of them (fewer.read_kept)
    sides: tuple = ()                # of the plane of a streamfunction: (coordinate, first, last)

    @classmethod
    def of(cls, quantity=None, value=None, window=None, point=None, detrend=False, anomaly=False, sides=None, frequencies=None, **options):
        """From the options by name, each a list of ``C[=VALUE]`` texts; None when nothing is asked for."""
        roles = []
        for option in ROLES:
            texts = options.get(option) or ()
            if option in ("x", "y") and len(texts) > 1:
                raise ValueError(f"--{option} takes one coordinate, not {len(texts)}")
            for text in texts:
                name, at = coordinate(text)
                roles.append((name, option, at))
        names = [c for c, _, _ in roles]
        for c in names:
            if names.count(c) > 1:
                raise ValueError(f"{c} has more than one role: {', '.join('--' + o for d, o, _ in roles if d == c)}")
        if len(set(names) & {"vertical", *SURFACES}) > 1:
            raise ValueError("pressure and height take the place of vertical (σ or depth): name one of them")
        if not any(set(names) & {*HORIZONTAL["grid"], *SPECTRAL} <= set(pair) for pair in HORIZONTAL.values()):
            raise ValueError("degree and order take the place of latitude and longitude: name one pair or the other, or latitude and order")
        for c, option, _ in roles:
            if option == "sum" and c not in (*SPECTRAL, "frequency"):
                raise ValueError(f"--sum is for degree and order and frequency, not {c}")
            if option == "mean" and c in (*SPECTRAL, "frequency"):
                raise ValueError(f"power is summed over {c}, not averaged: use --sum {c}")
        return cls(quantity, tuple(roles), value, window, point, detrend, anomaly, frequencies, tuple(map(_sides, sides or ()))) if (
            quantity or roles or value or window or point or detrend or anomaly or sides or frequencies) else None

    @property
    def surface(self) -> str:
        """The surfaces it opens on: "pressure", "height" or neither."""
        return next((c for c, _, _ in self.roles if c in SURFACES), "")

    def check(self, info) -> None:
        """What the run's metadata says against this selection, before any data is read; ValueError. Which
        pressures and heights have values is known only afterwards: here any has."""
        state = State(info)
        state.ps, state.heights = (1e-9, 1e12, 1e5), (-1e9, 1e9, tuple(np.linspace(1e9, -1e9, info.nlev)))
        self.apply(state)

    def apply(self, state: State) -> None:
        """Bring ``state``, as it opens, to this selection; ValueError says why the run cannot show it."""
        named = {c for c, _, _ in self.roles}
        domain = "grid" if not named & set(SPECTRAL) else "parallels" if "latitude" in named else "spectral"
        if self.quantity is not None:
            state.set_quantity(self._quantity(state, domain))
        if domain != "grid":
            state.set_domain(domain)
        if "frequency" in (c for c, _, _ in self.roles):
            if state.no_periods():
                raise ValueError(f"{state.q.name}: {state.no_periods()}")
            state.set_frequency(True)
        elif self.window or self.point or self.detrend:
            raise ValueError("--window, --point and --detrend are for oscillations: give frequency a role")
        state.detrend = self.detrend
        if self.value is not None:
            self._show(state)
        if self.anomaly:
            why = state.no_anomaly()
            if why:
                raise ValueError(f"--anomaly: {state.q.name}: {why}")
            state.set_anomaly(True)
        if self.frequencies:
            read_kept(self.frequencies)
            if why := state.no_fewer():
                raise ValueError(f"--frequencies: {state.q.name}: {why}")
        for c, *ends in self.sides:
            state.sides[c] = list(ends)
        kind = self.surface
        if kind:
            axis = next(option for c, option, _ in self.roles if c == kind)
            if state.q.plane and axis in ("x", "y"):         # its plane is the one asked for, not that of the map it opens with
                state.set_role("vertical", axis)
            why = state.not_on(kind) or ("" if state.knows(kind) else "the run has not been read for it")
            if why:
                raise ValueError(f"{state.q.name} has no {kind} coordinate: {why}")
            state.set_vertical(kind)
        slots = {**{state.coord(c): c for c in COORDS}, **dict.fromkeys(SURFACES, "vertical")}
        if any(option in ("x", "y") for _, option, _ in self.roles):
            named = {slots[c] for c, _, _ in self.roles}
            for c in state.coords():           # unnamed, time stays the range the frequencies are found in
                if c != "time" or not state.periodic or c in named and self.value != "coherence":
                    state.set_role(c, "slice")
        for name, option, _ in self.roles:
            ok, why = state.allowed(slots[name], ROLES[option])
            if not ok:
                raise ValueError(f"{state.q.name} has no {name} coordinate in this run"
                                 if state.role[slots[name]] == "none" else f"--{option} {name}: {why}")
            state.set_role(slots[name], ROLES[option])
        if self.point:
            if state.spec_value != "coherence":
                raise ValueError("--point is of coherence: add --value coherence")
            self._point(state)
        # time's range first, then the window in it, then the frequencies the window has
        for name, option, value in sorted(self.roles, key=lambda r: r[0] == "frequency"):
            if name == "frequency" and self.window:
                self._window(state)
            if value is not None:
                try:
                    self._place(state, slots[name], name, option, value)
                except ValueError as err:
                    raise ValueError(f"--{option} {name}={value}: {err}") from None

    def _show(self, state) -> None:
        """Bring the values, the window and the point to those asked for."""
        v = VALUES[self.value]
        if not state.waves and not state.periodic:
            raise ValueError(f"--value {self.value} is of a spectrum (degree, order) or of oscillations (frequency)")
        if state.directed and v == "signal":
            raise ValueError("a signal is of the field, not of its coefficients")
        if state.directed and (v == "coherence" or v == "amplitude" and state.quantity == "kinetic_energy"):
            raise ValueError("coherence with a point is of the field, not of its coefficients" if v == "coherence" else
                             "kinetic energy has no phase: it is a sum of squares")
        state.spec_value = v
        state.settle()

    def _window(self, state) -> None:
        text = self.window
        try:
            n = int(text) if text.isdigit() else round(read_time(text, state.clock) / state.dt)
        except ValueError as err:
            raise ValueError(f"--window {text}: {err}; a whole number alone is a number of saved states") from None
        if not periods.LEAST <= n <= state.span:
            raise ValueError(f"--window {text} is {n} saved states: it can have {periods.LEAST} to {state.span}")
        state.window = n

    def _point(self, state) -> None:
        try:
            lat, lon = (float(v) for v in self.point.split(","))
        except ValueError:
            raise ValueError(f"--point {self.point}: write LATITUDE,LONGITUDE") from None
        state.reference = dict(state.reference, latitude=_value(state, "latitude", "latitude", str(lat)),
                               longitude=_value(state, "longitude", "longitude", str(lon)))

    def _quantity(self, state, domain) -> str:
        q = QUANTITIES.get(self.quantity)
        if q is None or not q.listed:
            names = ["geopotential" if p.id in SAME else p.id for p in state.quantities()]
            raise ValueError(f"no quantity {self.quantity!r}; this run has {', '.join(names)}")
        qid = here(state.archive, q.id)
        why = unavailable(state.archive, qid) or (round_parallels(qid) if domain == "parallels" else
                                                  domain == "spectral" and qid not in SPECTRA and NOT_SPECTRAL.get(qid, "it has no spectrum"))
        if why:
            raise ValueError(f"{q.name}: {why}")
        return qid

    @staticmethod
    def _place(state, c, name, option, text) -> None:
        """Put slice ``c`` at the value ``text``, or give its axis or reduction the range ``text``."""
        if option == "slice":
            state.value[c] = _value(state, c, name, text)
            state.placed.add(name)
            return
        if name in SPECTRAL:
            raise ValueError("a sum over n or m takes no range here: it covers the band of coefficients")
        if not state.ranged(c):
            raise ValueError("these are values on a grid: an axis shows all of them")
        first, colon, last = text.partition(":")
        if not (colon and first and last):
            raise ValueError("a range is FIRST:LAST")
        if c == "frequency":
            state.rng[c] = sorted(_value(state, c, name, v) for v in (first, last))
            if state.range_count(c)[0] == 0:
                raise ValueError("no period of this window lies in it: a longer window has more")
            return
        ends = [_value(state, c, name, first, end=True), _value(state, c, name, last, end=True)]
        if c != "longitude" and ends[0] > ends[1]:
            raise ValueError("the first end is after the last")
        if c == "time":
            state.trange = [int(v) for v in ends]
            return
        if c == "longitude" and float(last) - float(first) == 360:
            ends = state.full_ranges()[c]
        state.rng[c] = ends
        if state.range_count(c)[0] == 0:
            raise ValueError("the run has no sample in it")


def _value(state, c, name, text, end=False) -> float:
    """``text`` as a value of the coordinate in slot ``c``; ``end``: of a range, which reaches the outer interfaces."""
    info = state.info
    if c == "time":
        return float(_saved_state(info.times, text, state.clock))
    if c == "frequency":
        return _frequency(state, text)
    if name in SURFACES:
        return _surface(name, info.full_levels, text)
    try:
        v = float(text)
    except ValueError:
        raise ValueError(f"{text!r} is not a number") from None
    if name in SPECTRAL:
        lo, hi = 0, info.l_max
        if not v.is_integer():
            raise ValueError(f"{name} is a whole number")
    elif c == "vertical":
        lo, hi = state.full_ranges()[c] if end else (float(info.full_levels[0]), float(info.full_levels[-1]))
    else:
        lo, hi = (-90, 90) if c == "latitude" else (-180, 360)
    if not lo <= v <= hi:
        what = {"σ": "σ here", "depth": "the depth here (m)", "level": "the mean pressure of the levels here (hPa)"}[info.vertical] if c == "vertical" else name
        raise ValueError(f"{what} runs from {lo:.4g} to {hi:.4g}")
    return v - 360 if c == "longitude" and v > 180 else v


def _frequency(state, text) -> float:
    """The frequency (1/s) of a period: 2.4T_sid or 6h; of coefficients -2.4T_sid is a wave to the west. ``mean`` is 0."""
    if text == "mean":
        if not state.has_mean:
            raise ValueError("--detrend removes the mean" if state.detrend else "a mean has no coherence")
        return 0.0
    west = text.startswith("-")
    try:
        P = read_time(text.removeprefix("-"), state.clock)
    except ValueError as err:
        raise ValueError(f"not a period: {err}; mean is the mean of the window") from None
    if P == 0:
        raise ValueError("a period is longer than nothing; the mean of the window is written mean")
    if west and not state.directed:
        raise ValueError("a wave has a sense, a minus sign for west, only by degree and order")
    longest = 1 / periods.slowest(state.span, state.dt, state.detrend)
    if not 2 * state.dt * (1 - 1e-9) <= P <= longest * (1 + 1e-9):
        raise ValueError(f"these states tell periods of {state.clock.length(2 * state.dt)} to {state.clock.length(longest)}")
    return (-1 if west else 1) / P


def _surface(kind, levels, text) -> float:
    """``250hPa``, ``0.25bar`` or ``25000`` (Pa) in Pa, or ``5km`` or ``5000`` (m) in m, where the run has values."""
    units, base, example = ((PRESSURES, "Pa", "250hPa, or 25000 for pascals") if kind == "pressure" else
                            (HEIGHTS, "m", "5km, or 5000 for metres"))
    unit = next((u for u in units if text.endswith(u)), "")
    try:
        v = float(text.removesuffix(unit)) * units.get(unit, 1.0)
    except ValueError:
        raise ValueError(f"{text!r} is not a {kind}: write {example}") from None
    if not levels[0] <= v <= levels[-1]:
        raise ValueError(f"this run has values from {levels[0]:.4g} to {levels[-1]:.6g} {base}")
    return v


def _saved_state(times, text, clock) -> int:
    """The index of a saved state, given as one (negative: from the end) or as its exact time
    (2.5T_sid, 12h, 3600s)."""
    n = len(times)
    try:
        i = int(text)
    except ValueError:
        t = read_time(text, clock)
        near = int(np.argmin(np.abs(times - t)))
        if not np.isclose(times[near], t, rtol=0.0, atol=max(1e-6, 1e-12 * abs(t))):
            raise ValueError(f"no saved state at that time; the nearest is {near}, at {clock.text(times[near], 4)} = {times[near]:.10g} s") from None
        return near
    if not -n <= i < n:
        raise ValueError(f"the run has {n} saved states")
    return i % n


__all__ = ["Opening", "ROLES", "VALUES", "coordinate"]
