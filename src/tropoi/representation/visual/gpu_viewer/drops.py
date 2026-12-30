"""What dropping a coordinate's label on a place does, as clicks that already exist (no window, no GPU).

A place is an axis ("x", "y"), the rows of the slices ("slices"), the timeline ("track") or the label of a coordinate
in a row ("on:latitude"). An occupied place swaps the two coordinates' roles, and between two slices which of them
plays; the rows make a slice. A coordinate that is at rest, its partner having the dimension, takes the role of the
place instead (dimensions.assign). There are no rules here beyond that: a drop is a list of buttons, and it
is tried on a copy of the state first, so one that would be refused half-way changes nothing.
"""
from __future__ import annotations

from . import dimensions as dim

AXES = ("x", "y")


def clicks(s, c, place) -> list:
    """The buttons that do what dropping ``c`` on ``place`` does; none when that changes nothing."""
    role = s.role
    if role.get(c, "none") == "none":          # at rest: one of the eight
        return [f"e:{c}:{place if place in AXES else 'slice'}"]
    if place in AXES:
        return [f"r:{c}:{place}"] if role[c] != place else []
    other = s.base if place == "track" else place.partition(":")[2] or None
    if other == c:
        return []
    if other is None:                          # the row, or a track without a slice
        return [f"r:{c}:slice"] if role[c] != "slice" else []
    if role[c] in AXES:                        # the grid's own swap, places on the track included
        return [f"r:{other}:{role[c]}"]
    return _swap(s, c, other)


def _swap(s, c, d) -> list:
    """Swap two coordinates that are slices or reductions, which takes one click for each, and their
    places: the track goes to the other one, paused, and otherwise stays where it is."""
    was = {k: s.op[k] if s.role[k] == "reduce" else "slice" for k in (c, d)}
    out = [f"r:{k}:{new}" for k, new in ((c, was[d]), (d, was[c])) if new != was[k]]
    out.sort(key=lambda k: not k.endswith(":slice"))       # the new slice first: the track is never empty
    owner = {c: d, d: c}.get(s.track, s.track)
    playing = owner if s.playing == owner else None
    after = s.copy()
    if not follow(after, out)[0]:
        return out                             # refused: the caller finds out why
    if after.track != owner:                   # play it, and pause it again unless it was playing
        out += ["play:" + owner] * (1 if playing else 2)
    elif after.playing != playing:
        out.append("play:" + owner)
    return out


def follow(s, buttons) -> tuple:
    """Press ``buttons`` on ``s``: (done, message). A refusal stops there, with its reason."""
    was = s.playing
    for button in buttons:
        kind, c, role = (button + ":").split(":")[:3]
        if kind == "play":
            s.toggle_play(c)
            continue
        if kind == "e":
            before, said = dim.parts(s), dim.assign(s, c, role)
            if dim.parts(s) == before:
                return False, said
            return True, "; ".join(filter(None, (said, dim.first_places(s, before))))
        ok, why = s.allowed(c, role)
        if not ok:
            return False, why
        s.set_role(c, role)
    return True, s.handover(was)


def rehearse(s, c, place) -> tuple:
    """(the state after the drop, or None when nothing would change; why it is refused)."""
    buttons, after = clicks(s, c, place), s.copy()
    done, why = follow(after, buttons)
    return (after, "") if buttons and done else (None, "" if done else why)


__all__ = ["clicks", "follow", "rehearse"]
