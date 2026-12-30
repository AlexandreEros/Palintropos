"""The eight coordinates of the window: four dimensions, each with a physical and a spectral view (no CuPy).

    longitude   order m      latitude   degree n      σ, pressure, height   mode j      time   frequency

One view of a dimension is on the plot at a time; its partner is at rest, which means that all of it enters. The
functions here say what each of the eight does in a state (:func:`part`), whether it can take a role and why not
(:func:`allowed`), and give it one (:func:`assign`), through the state's own methods (state.State). Time is the
exception: while frequency has a role, time says where the window lies that the frequencies are found in.

An order may take longitude's place alone: round each parallel a field is a Fourier series. A degree may not take latitude's
alone, since the Legendre function of a degree is another one for each order: it brings the order along, and longitude, when it
returns, brings latitude. What cannot be drawn is refused with the reason, never replaced by something else.
"""
from __future__ import annotations

from .catalog import DOMAINS, has_vertical

#: physical -> spectral, in the order of the panel
PARTNERS = dict(longitude="order", latitude="degree", vertical="mode", time="frequency")
PHYSICAL, SPECTRAL = tuple(PARTNERS), tuple(PARTNERS.values())
EIGHT = PHYSICAL + SPECTRAL
OTHER = {**PARTNERS, **{b: a for a, b in PARTNERS.items()}}
#: the slot of state.State that holds each of the horizontal ones and the vertical mode
SLOTS = dict(latitude="latitude", longitude="longitude", degree="latitude", order="longitude", mode="vertical")
#: what a coordinate can be besides an axis, a slice and a reduction
REST, OVER, FILTER, WINDOW, NONE = "rest", "over", "filter", "window", "none"
AXES, REDUCTIONS = ("x", "y"), ("mean", "min", "max")
SQUARES = "shown as power: a sum over the vertical modes is of their squares"
NAMES = dict(longitude="longitude", latitude="latitude", time="time", order="order m", degree="degree n", mode="mode j",
             frequency="frequency")


def name(s, c) -> str:
    """What the window calls it: the vertical by what it is in."""
    return s.info.vertical if c == "vertical" else NAMES[c]


def capital(text) -> str:
    """``text`` with a capital letter, unless it starts with a symbol: σ is not Σ."""
    return text[:1].upper() + text[1:] if text[:1].isascii() else text


def slot(s, c) -> str | None:
    """Where the state holds ``c`` now, or None while its partner is in its place."""
    at = SLOTS.get(c, c)
    return at if s.coord(at) == c else None


def part(s, c) -> str:
    """What ``c`` does: x, y, slice, mean, min, max or sum; "rest" for a spectral one all of which enters, "filter" for a
    frequency of which only a range does, "over" for a physical one whose partner has the dimension, "window" for a
    time that is the range frequencies are found in, or "none" where there is no such dimension."""
    if c in ("vertical", "mode") and not has_vertical(s.info, s.q):
        return NONE
    at = slot(s, c)
    if at is None:
        return REST if c in SPECTRAL else OVER
    if c == "frequency":
        if not s.periodic:
            return REST
        if s.signal:
            return FILTER
    role = s.role[at]
    if c == "time" and s.periodic and role == "reduce" and s.op[at] == "mean":
        return WINDOW
    if role == "reduce":
        return "sum" if c in SPECTRAL and s.op[at] == "mean" else s.op[at]
    return role


def button(role) -> str:
    """The state's button for a role: over a spectral coordinate a sum is its "mean"."""
    return "mean" if role == "sum" else role


def allowed(s, c, role) -> tuple:
    """(whether ``c`` can take ``role``, why not)."""
    if part(s, c) == NONE:
        return False, "this quantity has no vertical coordinate" if s.archive.nlev else "this run has no vertical coordinate"
    if c == "mode" and role != REST and s.no_modes():
        return False, s.no_modes()
    if c == "frequency" and role == REST:
        return True, ""
    if c == "frequency" and s.no_periods():
        return False, s.no_periods()
    if c == "frequency" and role == FILTER:
        return not s.directed, "coefficients of a filtered field are not computed: filter it on the grid" if s.directed else ""
    if role == REST:
        return c in SPECTRAL, "" if c in SPECTRAL else "a physical coordinate has a role, or its spectral partner has"
    if c == "mode" and button(role) in REDUCTIONS:
        return True, ""                            # of their squares, which it then shows
    if slot(s, c) is None and c in ("vertical", "mode"):
        after = s.copy()
        after.set_modes(c == "mode")
        return after.allowed("vertical", role)
    if slot(s, c) is None:
        if c in SPECTRAL and not s.archive.fields:
            return False, "these are values on a grid: there are no coefficients to show"
        after = s.copy()
        after.set_domain(_domain(s, c))
        return after.allowed(SLOTS[c], button(role))
    if c == "frequency" and (s.signal or button(role) in REDUCTIONS and s.spec_value != "power"):
        return True, ""                            # of its power, which it then shows
    return s.allowed(slot(s, c), button(role))


def _domain(s, c) -> str:
    """The domain that has ``c``, and beside it the coordinate that is there now where the two go together."""
    slots = tuple(c if SLOTS[c] == h else s.coord(h) for h in ("latitude", "longitude"))
    return next((d for d, pair in DOMAINS["horizontal"].items() if pair == slots), "spectral" if c in SPECTRAL else "grid")


def assign(s, c, role) -> str:
    """Give ``c`` a role, or send a spectral one to rest; returns a message when refused or worth knowing. A degree or an
    order that has to leave its axis becomes a sum over all, unless a place in it has been chosen before."""
    before = parts(s)
    said = _assign(s, c, role)
    for d in ("degree", "order", "mode"):
        if d != c and before[d] != "slice" and part(s, d) == "slice" and d not in s.placed and s.allowed(SLOTS[d], "mean")[0]:
            s.chosen[SLOTS[d]], s.op[SLOTS[d]] = "reduce", "mean"
            said = "; ".join(filter(None, (said, f"{name(s, d)}: the sum over all of them")))
    return said


def _assign(s, c, role) -> str:
    ok, why = allowed(s, c, role)
    if not ok:
        return f"{name(s, c)}: {why}"
    if role == REST:
        return exchange(s, c) if part(s, c) != REST else ""
    if c == "frequency":
        if role == FILTER:
            if not s.periodic:
                s.set_frequency(True)
            s.spec_value = "signal"
            s.settle()
            return ""
        said = ""
        if not s.periodic:
            s.set_frequency(True)
        if s.signal or button(role) in REDUCTIONS and s.spec_value != "power":
            said = "" if s.signal else "shown as power: a sum over periods is of power, not of magnitudes or coherence"
            s.spec_value = "power"
        return s.set_role(c, button(role)) or said
    if c == "mode" or c == "vertical" and s.modal:
        return _upright(s, c, button(role))
    if slot(s, c) is not None:
        return s.set_role(slot(s, c), button(role))
    return _enter(s, c, button(role))


def _upright(s, c, role) -> str:
    """Give the vertical ``role`` and show it as ``c``, by its levels or by its modes. A reduction over modes is of their squares."""
    was, power = s.playing, s.spec_value == "power" and (s.waves or s.periodic)
    if role in REDUCTIONS:                         # another one on each side: it is not carried over
        s.chosen["vertical"], s.op["vertical"] = "reduce", role
        said = s.set_modes(c == "mode")
        s._phaseless()
        return s.handover(was) or said or SQUARES * (c == "mode" and not power)
    said = s.set_role("vertical", role)
    return s.set_modes(c == "mode") or said


def _enter(s, c, role) -> str:
    """Show the horizontal dimensions in the domain of ``c``, with ``c`` in ``role``. The other dimensions keep their
    roles; a coordinate that has to come with ``c`` takes what its partner had: an axis, or a slice where a place in it has been
    chosen before, else all of it."""
    was, op, here = dict(s.chosen), dict(s.op), SLOTS[c]
    mate = "longitude" if here == "latitude" else "latitude"
    beside = s.coord(mate)
    said = s.set_domain(_domain(s, c))
    for k in ("time", "frequency", "vertical"):
        s.chosen[k], s.op[k] = was[k], op[k]
    other = s.coord(mate)
    if other == beside:
        s.chosen[mate], s.op[mate] = was[mate], op[mate]
    else:
        keep = was[mate] in AXES or was[mate] == "slice" and (other not in SPECTRAL or other in s.placed)
        s.chosen[mate], s.op[mate] = was[mate] if keep else "reduce", "mean"
    given = was[here]
    if role in AXES:
        holder = next((k for k in s.chosen if k != here and s.chosen[k] == role), None)
        if holder is not None:                     # the two change places, as in State.set_role
            taken = [v for k, v in s.chosen.items() if k not in (here, holder)]
            free = given in AXES and given not in taken
            s.chosen[holder] = given if free else "reduce" if given == "reduce" and s.allowed(holder, "mean")[0] else "slice"
            if s.chosen[holder] == "reduce":
                s.op[holder] = "mean"
    if role in REDUCTIONS:
        s.chosen[here], s.op[here] = "reduce", role
    else:
        s.chosen[here] = role
    s.settle()
    s.pause()
    if s.selected not in s.coords():
        s.selected = "time"
    with_it = f"{name(s, other)} comes with it: a degree has another Legendre function for each order" if other != beside else ""
    return "; ".join(filter(None, (said, with_it)))


def exchange(s, c) -> str:
    """Show the dimension of ``c`` in its other view, which takes over its role. A slice becomes one only where a place in the
    new view has been chosen before; otherwise all of it enters, so that nothing is selected unasked."""
    a = c if c in PHYSICAL else OTHER[c]
    b = PARTNERS[a]
    if a == "time":
        return s.set_frequency(not s.periodic)
    new = a if part(s, a) == OVER else b
    role = part(s, OTHER[new])
    if role == "slice" and new in SPECTRAL and new not in s.placed:
        role = "sum"
    return _refused_or(s, new, "sum" if role in ("mean", "min", "max") and new in SPECTRAL else "mean" if role == "sum" else role)


def _refused_or(s, c, role) -> str:
    ok, why = allowed(s, c, role)
    if not ok and role in ("mean", "sum", "min", "max"):       # a grid without weights has no means
        role = "slice"
    return assign(s, c, role)


def first_places(s, before) -> str:
    """What to say of spectral slices that have just appeared, and at values nobody has chosen: a mode is never picked in
    silence. ``before``: the parts of the eight before the change."""
    out = []
    for c in ("degree", "order", "mode", "frequency"):
        if part(s, c) != "slice" or before.get(c) == "slice" or c in s.placed:
            continue
        s.placed.add(c)
        if c == "frequency":
            f = s.frequency()
            at = f"a period of {s.clock.length(1 / abs(f))}, the middle of its range" if f else "the mean"
        else:
            at = f"{dict(degree='n', order='m', mode='j')[c]} = {s.number(SLOTS[c])}" + ", the mean of the column" * (c == "mode" and not s.number("vertical"))
        out.append(f"{name(s, c)} starts at {at}")
    return "; ".join(out) + (": drag its slider to choose" if out else "")


def parts(s) -> dict:
    return {c: part(s, c) for c in EIGHT}


__all__ = ["EIGHT", "FILTER", "NONE", "OTHER", "OVER", "PARTNERS", "PHYSICAL", "REST", "SPECTRAL", "WINDOW", "allowed", "assign",
           "button", "capital", "exchange", "first_places", "name", "part", "parts", "slot"]
