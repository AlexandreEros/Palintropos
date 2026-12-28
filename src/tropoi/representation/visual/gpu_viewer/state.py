"""What the window shows, as a value: the quantity, one role per coordinate, and the track (no CuPy).

Each coordinate is the ``x`` or ``y`` axis, a ``slice`` (held at a value) or reduced (``mean``, ``min``,
``max``). Playing is something done to a slice, not a role: one slice has the playback *track*, the one
played last. The owner is never stored, only worked out (:attr:`State.track`), so while any coordinate
is sliced one of them has it, whatever took the previous owner away. The window calls the methods here and
draws the result; :meth:`State.selection` is the engine's language, where a slice is ``fixed``.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from . import surfaces
from .archive import fmt_time, grid_nodes, sigma_label
from .catalog import (COORDINATES, COORDS, DOMAINS, NO_INTERFACE_MEAN, NO_LEVEL_MEAN, NO_SURFACE_MEAN, NO_QUADRATURE, NO_VERTICAL_MEAN,
                      QUANTITIES, SAME, SPECTRA, SURFACE_PRESSURE, available, has_vertical, in_range,
                      layer_weights, unavailable)
from .surfaces import SURFACES

ROLE_BUTTONS = ("x", "y", "slice", "mean", "min", "max")
REDUCTIONS = ("mean", "min", "max")
NO_SLICE = "nothing to play: no coordinate is a slice"
#: the panel's quantities, which is also the order Q steps through: what the model stores, the
#: ground, what follows from them, and the fluxes with the arrow each one gets
STORED = ("zeta", "delta", "temperature", "phi", "ln_ps")
SURFACE = ("terrain", "surface_temperature", "ground_temperature")
DERIVED = ("geopotential", "layer_depth", "wind_speed", "u", "v", "kinetic_energy", "surface_pressure", "pressure",
           "density")
FLUXES = (("lw_up", "↑"), ("lw_down", "↓"), ("net_down", "Net ↓"), ("sw_up", "↑"), ("sw_down", "↓"),
          ("sw_down_direct", "Direct ↓"))
PANEL_ORDER = {q: i for i, q in enumerate((*STORED, *SURFACE, *DERIVED, *(q for q, _ in FLUXES)))}


def here(info, qid):
    """``qid``, or the quantity that shares its button in this archive (Φ of a PE or SWE run)."""
    other = SAME.get(qid)
    return other if other and unavailable(info, qid) and not unavailable(info, other) else qid


class State:
    """Roles and remembered values of the four coordinates for one archive."""

    def __init__(self, info, quantity=None):
        self.archive = info
        #: what the vertical is where the quantity has a choice (``vertical_choices``); ``ps``: the least,
        #: greatest and typical surface pressure of the run (Pa), and ``heights``: the least and greatest height
        #: with a value and the typical one of each level (m); pressure and height need them (:meth:`learn`)
        self.vertical, self.ps, self.heights = "σ", None, None
        qs, quantity = [q.id for q in available(info)], here(info, quantity)
        self.quantity = quantity if quantity in qs else next(q for q in (here(info, "temperature"), "zeta", *qs) if q in qs)
        info = self.info
        S = info.times.size
        #: the role chosen for each coordinate; ``role`` is what the quantity can use of it
        self.chosen = dict(time="slice", vertical="slice", latitude="y", longitude="x")
        #: the coordinates, the last played first: the first of them that is a slice has the track
        self.played = list(COORDS)
        self._running = None            # the coordinate set playing, until paused or off the track
        self.op = dict(time="mean", vertical="max", latitude="mean", longitude="mean")
        self.value = dict(time=float(S - 1),
                          vertical=float(info.full_levels[info.nlev // 2]) if info.nlev else 1.0,
                          latitude=0.0, longitude=0.0)
        self.trange = [0, S - 1]
        #: ranges of the other reductions (sigma, degrees); a longitude range runs eastward from
        #: its first value and wraps past 180° when the second is smaller
        self.rng = self.full_ranges()
        self.snap = False
        #: horizontal domain: grid (latitude, longitude) or spectral (degree n, order m) in the two
        #: horizontal slots; each domain keeps its own roles (time and sigma values are shared)
        self.domain = "grid"
        self.spec_value = "power"       # or amplitude: magnitude (opacity) and phase (hue)
        self.spec_log = True            # power or magnitude in log10
        self._mem = dict(spectral=dict(chosen=dict(time="slice", vertical="slice", latitude="x", longitude="reduce"),
                                       played=list(COORDS),
                                       op=dict(time="mean", vertical="mean", latitude="mean", longitude="mean"),
                                       value=dict(latitude=0.0, longitude=0.0)))
        self.mass = False               # horizontal means weighted by surface pressure (P)
        #: spherical-harmonic coefficients kept (inclusive degree and order ranges), for synthesis
        #: and for the spectrum alike
        self.band = self.full_band()
        self.sigma_scale = "linear"
        self.selected = "time"          # keyboard and wheel target; never the playback's
        self._tpos = None
        self._wpos = {}                          # fractional playback position per wavenumber

    @property
    def info(self):
        """The archive on the axes the current quantity is shown on: those it is saved on, or pressure or
        height in place of σ where that is chosen and the quantity has it."""
        if self.knows(self.vertical) and self.vertical in self.vertical_choices():
            return self.archive.on_surfaces(self.vertical, self.heights if self.vertical == "height" else self.ps)
        return self.archive.on(self.q)

    def vertical_choices(self) -> tuple:
        """The vertical coordinates the current plot can have, the first one by default."""
        own = self.archive.on(self.q)
        if not has_vertical(own, self.q):
            return ()
        return (own.vertical,) + tuple(k for k in SURFACES if not self.not_on(k))

    def not_on(self, kind) -> str:
        """Why the current plot cannot have the vertical coordinate ``kind``; empty when it can."""
        if kind in SURFACES:
            return "coefficients belong to σ surfaces" if self.spectral else surfaces.refusal(self.archive, self.quantity, kind)
        own = self.archive.on(self.q)
        if not has_vertical(own, self.q):
            return "it has no vertical coordinate"
        if kind == own.vertical:
            return ""
        return "it is saved by depth in the ground" if own.vertical == "depth" else "only the ground has depths"

    def knows(self, kind) -> bool:
        """The run has been read for what surfaces of constant ``kind`` need."""
        return kind in SURFACES and self.ps is not None and (kind == "pressure" or self.heights is not None)

    def learn(self, kind, engine):
        """Take what surfaces of constant ``kind`` need from ``engine``: the extremes of ln pₛ and of the
        geopotential of the levels, in each of the run's saved states. Read once."""
        if kind in SURFACES and self.ps is None:
            self.ps = surfaces.typical_ps(*engine.log_ps()[:2])
        if kind == "height" and self.heights is None:
            self.heights = surfaces.typical_heights(*engine.level_geopotential()[:2], self.archive.gravity)

    def set_vertical(self, kind):
        """Make ``kind`` the vertical coordinate; a slice stays at about the same level. It holds for every
        quantity that has it; the others stay on their own and keep the choice for the next one."""
        if self.not_on(kind):
            return f"{self.q.name}: {self.not_on(kind)}"
        old, was = self.info, self.playing
        self.vertical = kind
        self._arrive(old)
        return self.handover(was)

    def _switch(self, qid):
        """Show ``qid``."""
        old = self.info
        self.quantity = qid
        self._arrive(old)

    def _arrive(self, old):
        """After a change from the axes ``old``: stay at the nearest time and, between σ, pressure and height, at
        the same level of the run's typical column; another vertical starts from its whole column."""
        times, new = [self.value["time"], *self.trange], self.info
        if new is old:
            return
        if not np.array_equal(new.times, old.times):
            whole = self.trange == [0, old.times.size - 1]
            at = np.interp(times, np.arange(old.times.size), old.times)
            near = [int(np.argmin(np.abs(new.times - t))) for t in at]
            self.value["time"], self._tpos = float(near[0]), None
            self.trange = [0, new.times.size - 1] if whole else near[1:]
        lv, was = new.full_levels, old.full_levels
        if lv is not None and not (was is not None and np.array_equal(lv, was)):
            if new.vertical != old.vertical and {new.vertical, old.vertical} <= {"σ", *SURFACES} and was is not None:
                at = surfaces.convert(self.archive, self.value["vertical"], old.vertical, new.vertical, self.ps, self.heights)
                self.value["vertical"] = float(np.clip(at, lv[0], lv[-1]))
            elif new.vertical == old.vertical and was is not None:
                self.value["vertical"] = float(np.clip(self.value["vertical"], lv[0], lv[-1]))
            else:
                self.value["vertical"] = float(lv[0 if new.vertical == "depth" else lv.size // 2])
            self.rng["vertical"] = self.full_ranges()["vertical"]
        if self.chosen["vertical"] == "reduce" and self.role["vertical"] != "none" \
                and not self.allowed("vertical", self.op["vertical"])[0]:
            self.chosen["vertical"] = "slice"

    @property
    def log(self):
        """The vertical is on a log scale (a height, or an axis that starts at zero, cannot be)."""
        return self.sigma_scale == "log" and self.info.vertical != "height" and self.info.full_levels[0] > 0

    def full_ranges(self):
        """Whole ranges: sigma from the top to the bottom interface (the whole column; the
        full levels when the archive records no interfaces), all latitudes, all longitudes."""
        lv, faces = self.info.full_levels, self.info.interfaces
        if faces is not None and self.info.nlev and faces.size == self.info.nlev + 1:
            col = [float(faces[0]), float(faces[-1])]
        else:
            col = [float(lv[0]), float(lv[-1])] if self.info.nlev else [0.0, 1.0]
        return dict(vertical=col,
                    latitude=[-90.0, 90.0], longitude=[-180.0, 180.0])

    def limited(self, c):
        """A reduction of ``c`` restricted to part of its range."""
        return c != "time" and self.rng[c] != self.full_ranges()[c]

    def range_count(self, c):
        """(native samples in the range, all native samples) of a spatial coordinate."""
        info, (a, b) = self.info, self.rng[c]
        if c == "vertical" and self.op[c] == "mean" and info.interfaces is not None:
            return int((layer_weights(info.interfaces, a, b) > 0).sum()), info.nlev
        if c == "vertical":
            nodes = info.full_levels
        elif not info.quadrature:
            return 0, 0
        else:
            lat, _, lon = grid_nodes(info)
            nodes = lat if c == "latitude" else lon
        return int(in_range(nodes, a, b, wrap=c == "longitude").sum()), int(len(nodes))

    def range_text(self, c, count=False):
        a, b = self.rng[c]
        n = ""
        if count:
            k, m = self.range_count(c)
            n = f" · {k} of {m} {dict(vertical='levels', latitude='rows', longitude='columns')[c]}"
        if c == "vertical" and self.op[c] == "mean" and self.info.interfaces is not None:
            if count:
                dsig = layer_weights(self.info.interfaces, a, b)
                cut = int(((dsig > 0) & (dsig < np.diff(self.info.interfaces) * (1 - 1e-9))).sum())
                n = f" · {int((dsig > 0).sum())} of {self.info.nlev} layers" + (f", {cut} cut" if cut else "")
            if self.info.vertical == "depth":
                return f"depth {a:.3g}–{b:.3g} m{n}"
            return f"σ {sigma_label(a)}–{sigma_label(b)}{n}"
        if c == "vertical":
            return f"{sigma_label(a)}–{sigma_label(b)}{n}"
        if c == "latitude":
            return f"{a:g}° to {b:g}° N{n}"
        return f"{a:g}° E east to {b:g}° E{n}"

    @property
    def q(self):
        return QUANTITIES[self.quantity]

    @property
    def role(self):
        """Effective roles: the vertical is absent for a quantity without one (its chosen
        role is kept for the next quantity that has one)."""
        out = dict(self.chosen)
        if not has_vertical(self.info, self.q):
            out["vertical"] = "none"
        return out

    def scalar(self, c):
        """The coordinate has one value: it is a slice."""
        return self.role[c] == "slice"

    # -- the track -------------------------------------------------------------------
    @property
    def track(self):
        """The slice that has the playback track, the one played last; None without a slice."""
        role = self.role
        return next((c for c in self.played if role[c] == "slice"), None)

    @property
    def playing(self):
        """The coordinate playback is moving now: the track's, unless it is paused."""
        return self._running if self._running is not None and self._running == self.track else None

    def play(self, c=None):
        """Play slice ``c``, which takes the track (default: the slice that has it); returns a
        message when there is nothing to play."""
        c = self.track if c is None else c
        if c is None:
            return NO_SLICE
        if not self.scalar(c):
            return f"{self.name(c)} is not a slice: only a slice plays"
        self.played.remove(c)
        self.played.insert(0, c)
        self._running = c
        return ""

    def pause(self):
        self._running = None

    def toggle_play(self, c=None):
        """Pause slice ``c`` (default: the track's) if it is playing, else play it."""
        if self.playing is not None and c in (None, self.playing):
            self.pause()
            return ""
        return self.play(c)

    def handover(self, was):
        """What to say when ``was``, playing before a change, has lost the track. The slice that takes the
        track over waits to be played."""
        if was is None or self.playing == was:
            return ""
        return (f"paused: {self.name(self.track)} has the track now" if self.track else
                "paused: no coordinate is a slice now")

    def copy(self):
        """Another state of the same archive: changing one leaves the other alone."""
        return copy.deepcopy(self, {id(self.archive): self.archive})

    def keep(self, old):
        """Take the perspective and playback of ``old``, the state of the run shown before."""
        self.chosen, self.op, self.played = dict(old.chosen), dict(old.op), list(old.played)
        self._running = old._running
        if not self.archive.quadrature:
            for c in ("latitude", "longitude"):
                if self.chosen[c] == "reduce":
                    self.chosen[c] = "slice"
        if self.knows(old.vertical):
            axes = self.info
            self.vertical = old.vertical
            self._arrive(axes)
        self.selected = old.selected if self.role[old.selected] != "none" else "time"

    # -- domains -------------------------------------------------------------------
    @property
    def spectral(self):
        return self.domain == "spectral"

    def coord(self, c):
        """The coordinate slot ``c`` holds in the current domain (engine name)."""
        if c in ("latitude", "longitude"):
            return DOMAINS["horizontal"][self.domain][("latitude", "longitude").index(c)]
        return c

    def name(self, c):
        return self.info.vertical if c == "vertical" else COORDINATES[self.coord(c)].short

    def quantities(self):
        """Quantities of the current domain (a spectrum needs stored coefficients)."""
        qs = sorted(available(self.archive), key=lambda q: PANEL_ORDER.get(q.id, PANEL_ORDER.get(SAME.get(q.id), 99)))
        return [q for q in qs if q.id in SPECTRA] if self.spectral else qs

    def set_domain(self, d):
        """Switch the horizontal domain; returns a message when the quantity has to change."""
        if d == self.domain:
            return ""
        if d == "spectral" and not self.archive.fields:
            return "these are values on a grid: there are no coefficients to show"
        h, was, old = ("latitude", "longitude"), self.playing, self.info
        moving = was and self.coord(was)
        self._mem[self.domain] = dict(chosen=dict(self.chosen), op=dict(self.op), played=list(self.played),
                                      value={c: self.value[c] for c in h})
        m = self._mem.get(d)
        if m is not None:
            self.chosen, self.op, self.played = dict(m["chosen"]), dict(m["op"]), list(m["played"])
            self.value.update(m["value"])
        self.domain = d
        msg = ""
        ids = [q.id for q in self.quantities()]
        if self.quantity not in ids:
            new = "kinetic_energy" if self.quantity in ("u", "v", "wind_speed") and "kinetic_energy" in ids \
                else "temperature" if "temperature" in ids else ids[0]
            msg = f"{self.q.name} has no spectrum here: showing {QUANTITIES[new].name}"
            self.quantity = new
        self._arrive(old)
        if self.role[self.selected] == "none":
            self.selected = "time"
        if was and (self.playing != was or self.coord(was) != moving):    # n and m are other coordinates
            self.pause()
        return msg

    def set_quantity(self, qid):
        """Show ``qid``. Without a vertical coordinate, a vertical slice's track goes to another slice. The
        vertical's role returns with the next quantity that has one, and so does its playback, unless
        another slice was played meanwhile."""
        was = self.playing
        self._switch(qid)
        if self.role[self.selected] == "none":
            self.selected = "time"
        return self.handover(was)

    def coords(self):
        role = self.role
        return [c for c in COORDS if role[c] != "none"]

    def allowed(self, c, button):
        if self.role[c] == "none":
            return False, "absent for this quantity"
        if self.spectral and button in REDUCTIONS:
            if c in ("latitude", "longitude") and self.spec_value != "power":
                return False, "sums, minima and maxima over n or m are of power, not of a complex coefficient"
            if c in ("time", "vertical") and button != "mean" and self.spec_value != "power":
                return False, f"a {button} of a complex coefficient is not defined (a mean is)"
            if c in ("latitude", "longitude"):
                return True, ""
        if button in REDUCTIONS and c == "vertical" and self.info.vertical in SURFACES:
            return False, NO_SURFACE_MEAN.format(self.info.vertical)
        if button == "mean" and c == "vertical" and (self.info.interfaces is None
                                                     or self.info.interfaces.size != self.info.nlev + 1):
            return False, (NO_LEVEL_MEAN if self.info.vertical == "level" else
                           NO_INTERFACE_MEAN if self.info.gridded else NO_VERTICAL_MEAN)
        if button in REDUCTIONS and c in ("latitude", "longitude") and not self.info.quadrature:
            return False, NO_QUADRATURE
        return True, ""

    def set_role(self, c, button):
        """Give ``c`` a role; returns a message when refused or worth knowing."""
        ok, why = self.allowed(c, button)
        if not ok:
            return why
        old, was = self.chosen[c], self.playing
        new = "reduce" if button in REDUCTIONS else button
        if new == "reduce":
            self.op[c] = button
        if new == old:
            return ""
        holder = next((d for d in COORDS if d != c and self.chosen[d] == new), None)
        if new in ("x", "y") and holder is not None:      # swap the two roles
            given = old
            if given == "reduce":
                if self.allowed(holder, self.op[c])[0]:
                    self.op[holder] = self.op[c]
                else:
                    given = "slice"
            elif given == "slice":                        # and their places in line for the track
                a, b = self.played.index(c), self.played.index(holder)
                self.played[a], self.played[b] = holder, c
            self.chosen[holder] = given
        self.chosen[c] = new
        msg = self.handover(was)
        if msg:
            self.pause()
        return msg

    def full_band(self):
        return dict(degree=[0, self.info.l_max], order=[0, self.info.l_max])

    def band_count(self):
        """(coefficients in the band, all coefficients) of the triangle m <= n <= L."""
        (n0, n1), (m0, m1), L = self.band["degree"], self.band["order"], self.info.l_max
        n = np.arange(L + 1)
        inside = sum(int(((n >= max(n0, m)) & (n <= n1)).sum()) for m in range(m0, m1 + 1))
        return inside, (L + 1) * (L + 2) // 2

    def set_band(self, c, which, f):
        L = self.info.l_max
        self.band[c][which] = int(round(min(max(f, 0.0), 1.0) * L))
        self.band[c].sort()

    def mass_applies(self):
        """p_s weights are on and mean something here: a sigma-level quantity of a PE archive
        with a latitude or longitude reduction."""
        return (self.mass and not self.spectral and self.info.vertical == "σ" and has_vertical(self.info, self.q) and not self.info.gridded
                and "ln_ps" in self.info.fields
                and any(self.role[c] == "reduce" for c in ("latitude", "longitude")))

    def selection(self):
        sel = {"quantity": self.quantity}
        if self.band != self.full_band():
            sel["band"] = {c: list(v) for c, v in self.band.items()}
        if self.mass_applies():
            sel["weighting"] = SURFACE_PRESSURE
        if self.spectral:
            sel.update(domain="spectral", value=self.spec_value, scale="log" if self.spec_log else "linear")
        S, role = self.info.times.size, self.role
        for c in COORDS:
            r = role[c]
            part = {"role": "fixed" if r == "slice" else r}
            if r == "reduce":
                part["op"] = self.op[c]
            if self.coord(c) != c:                        # degree n or order m
                if r == "slice":
                    part["value"] = int(round(self.value[c]))
                elif r == "reduce":
                    part["op"] = "sum" if self.op[c] == "mean" else self.op[c]
                sel[self.coord(c)] = part
                continue
            if c == "time" and r != "slice":
                part["first"], part["last"] = self.trange
            elif r == "reduce" and self.limited(c):
                part["first"], part["last"] = self.rng[c]
            elif c == "time":
                part["index"] = min(max(self.value["time"], 0.0), S - 1)
            elif c == "vertical" and self.info.vertical in SURFACES:
                kind = self.info.vertical
                part.update({kind: self.value["vertical"]} if r == "slice" else dict(along=kind))
            elif c == "vertical" and r == "slice":
                if self.info.gridded:              # native levels only, the nearest
                    part["level"] = int(np.argmin(np.abs(self.info.full_levels - self.value["vertical"])))
                elif self.snap:
                    part["level"] = int(np.argmin(np.abs(np.log(self.info.full_levels) - math.log(self.value["vertical"]))))
                else:
                    part["sigma"] = self.value["vertical"]
            elif c in ("latitude", "longitude") and r == "slice":
                part["value"] = self.value[c]
            sel[c] = part
        return sel

    # slider fraction <-> value
    def frac(self, c, v=None):
        v, info = self.value[c] if v is None else v, self.info
        if self.coord(c) != c:
            return v / max(info.l_max, 1)
        if c == "time":
            return v / max(info.times.size - 1, 1)
        if c == "vertical":
            lo, hi = float(info.full_levels[0]), float(info.full_levels[-1])
            v = min(max(v, lo), hi)          # a range end on the outer interfaces sits at the track's end
            if self.log:
                v, lo, hi = math.log(v), math.log(lo), math.log(hi)
            return (v - lo) / (hi - lo) if hi > lo else 0.0
        return (v + 90) / 180 if c == "latitude" else (v + 180) / 360

    def set_frac(self, c, f, interp=False):
        f = min(max(f, 0.0), 1.0)
        if c == "time":
            x = f * (self.info.times.size - 1)
            self.value[c] = self._tpos = x if interp else float(round(x))
        else:
            self.value[c] = self.at_frac(c, f)

    def at_frac(self, c, f):
        """The value of a spatial coordinate at slider fraction ``f``."""
        f, info = min(max(f, 0.0), 1.0), self.info
        if self.coord(c) != c:
            return float(round(f * info.l_max))
        if c == "vertical":
            lo, hi = float(info.full_levels[0]), float(info.full_levels[-1])
            v = lo * (hi / lo) ** f if self.log else lo + f * (hi - lo)
            return min(max(v, lo), hi)
        return -90 + 180 * f if c == "latitude" else -180 + 360 * f

    def set_range(self, c, which, f):
        """Move one end of a reduction's range to slider fraction ``f``. Time, sigma and
        latitude keep their ends in order; a longitude range may wrap."""
        if c == "time":
            n = self.info.times.size - 1
            self.trange[which] = int(round(min(max(f, 0), 1) * n))
            self.trange.sort()
            return
        v = self.at_frac(c, f)
        if c == "vertical":
            full = self.full_ranges()["vertical"]
            if f <= 0.005 or f >= 0.995:     # the track's ends: the outer interfaces (whole column)
                v = full[0] if f <= 0.005 else full[1]
            elif self.snap and self.info.interfaces is not None:     # N: whole layers
                faces = self.info.interfaces
                v = float(faces[np.argmin(np.abs(faces - v))])
        elif c == "latitude":
            v = round(v)
        elif c == "longitude":
            v = round(v / 5) * 5
        self.rng[c][which] = float(v)
        if c != "longitude":
            self.rng[c].sort()

    def range_fracs(self, c):
        if c == "time":
            n = max(self.info.times.size - 1, 1)
            return [x / n for x in self.trange]
        return [self.frac(c, v) for v in self.rng[c]]

    def step(self, c, n, interp=False):
        info = self.info
        if c == "time":
            S = info.times.size
            self.value[c] = self._tpos = float((round(self.value[c]) + n) % S)
        elif c == "vertical":
            k = int(np.argmin(np.abs(info.full_levels - self.value[c])))
            self.value[c] = float(info.full_levels[min(max(k + n, 0), info.nlev - 1)])
        elif self.coord(c) != c:
            self.value[c] = float(min(max(round(self.value[c]) + n, 0), info.l_max))
        elif c == "latitude":
            self.value[c] = min(max(self.value[c] + n, -90.0), 90.0)
        else:
            self.value[c] = (self.value[c] + n + 180) % 360 - 180

    def advance(self, c, dt, speed, interp):
        """Playback of one coordinate; wraps around. Time moves through
        saved states (speed in states per second) unless blending is on."""
        info = self.info
        if c == "time":
            S = info.times.size
            pos = self.value["time"] if self._tpos is None else self._tpos
            pos += speed * dt
            if pos >= S - (0 if not interp else 1):
                pos = 0.0
            self._tpos = pos
            self.value["time"] = min(pos, S - 1) if interp else float(min(math.floor(pos), S - 1))
        elif self.coord(c) != c:                   # wavenumbers: speed / 4 per second, wrapping
            pos = self._wpos.get(c, self.value[c])
            if min(round(pos), info.l_max) != self.value[c]:    # moved by hand since: go on from there
                pos = self.value[c]
            pos += dt * speed / 4.0
            if pos > info.l_max + 0.5:
                pos = 0.0
            self._wpos[c] = pos
            self.value[c] = float(min(round(pos), info.l_max))
        else:
            f = self.frac(c) + dt * speed / 200.0
            self.set_frac(c, f - math.floor(f) if f > 1 else f, interp)


__all__ = ["NO_SLICE", "PANEL_ORDER", "STORED", "SURFACE", "DERIVED", "FLUXES", "REDUCTIONS", "ROLE_BUTTONS", "State", "here"]
