"""What the window shows, as a value: the quantity, one role per coordinate, and the track (no CuPy).

Each coordinate is the ``x`` or ``y`` axis, a ``slice`` (held at a value) or reduced (``mean``, ``min``,
``max``). Playing is something done to a slice, not a role: one slice has the playback *track*, the one
played last. The owner is never stored, only worked out (:attr:`State.track`), so while any coordinate
is sliced one of them has it, whatever took the previous owner away. The window calls the methods here and
draws the result; :meth:`State.selection` is the engine's language, where a slice is ``fixed``.

Frequency is a coordinate that has no role until it is asked for (:meth:`State.set_frequency`). It then takes
the role time had, and time says where the window lies that the frequencies are found in: a slice is one
place of it, an axis all of them, a mean the whole range, in one window or in several (:attr:`State.window`).
Its range chooses the periods of an axis, of a sum of power and of the signal (:attr:`State.signal`), which is the quantity
itself with only those periods in it. The frequency 0 is the mean of the window, unless mean and trend are removed first (:attr:`State.detrend`).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from . import fewer, overlays, periods, surfaces
from .archive import grid_nodes, sigma_label
from .catalog import (ALONG_LEVELS, ZONAL, COORDINATES, COORDS, DOMAINS, NO_INTERFACE_MEAN, NO_LEVEL_MEAN, NO_SURFACE_MEAN, NO_QUADRATURE, NO_VERTICAL_MEAN,
                      NOT_SPECTRAL, QUANTITIES, SAME, SPECTRA, SURFACE_PRESSURE, available, has_vertical, in_range,
                      layer_weights, no_anomaly, round_parallels, unavailable)
from .clock import Clock
from .external import LEVEL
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
#: products of zonal anomalies
EDDIES = ("eddy_momentum_flux", "eddy_heat_flux", "eddy_kinetic_energy", "eddy_temperature_variance")
#: vertical motion, and the streamfunctions of the flow in a plane
MOTION = ("sigma_dot", "omega", "vertical_velocity", "mass_streamfunction", "flux_streamfunction", "wind_streamfunction")
FLUXES = (("lw_up", "↑"), ("lw_down", "↓"), ("net_down", "Net ↓"), ("sw_up", "↑"), ("sw_down", "↓"),
          ("sw_down_direct", "Direct ↓"))
PANEL_ORDER = {q: i for i, q in enumerate((*STORED, *SURFACE, *DERIVED, *MOTION, *EDDIES, *(q for q, _ in FLUXES)))}


def here(info, qid):
    """``qid``, or the quantity that shares its button in this archive (Φ of a PE or SWE run)."""
    other = SAME.get(qid)
    return other if other and unavailable(info, qid) and not unavailable(info, other) else qid


class State:
    """Roles and remembered values of the coordinates for one archive."""

    def __init__(self, info, quantity=None):
        self.archive = info
        self.clock = Clock(info.sky)    # the unit times are written in
        #: what the vertical is where the quantity has a choice (``vertical_choices``); ``ps``: the least,
        #: greatest and typical surface pressure of the run (Pa), and ``heights``: the least and greatest height
        #: with a value and the typical one of each level (m); pressure and height need them (:meth:`learn`)
        self.vertical, self.ps, self.heights = "σ", None, None
        qs, quantity = [q.id for q in available(info)], here(info, quantity)
        self.quantity = quantity if quantity in qs else next(q for q in (here(info, "temperature"), "zeta", *qs) if q in qs)
        self.domain = "grid"
        info = self.info
        S = info.times.size
        #: the role chosen for each coordinate; ``role`` is what the quantity can use of it
        self.chosen = dict(time="slice", frequency="none", vertical="slice", latitude="y", longitude="x")
        #: the coordinates, the last played first: the first of them that is a slice has the track
        self.played = list(COORDS)
        self._running = None            # the coordinate set playing, until paused or off the track
        self.op = dict(time="mean", frequency="mean", vertical="max", latitude="mean", longitude="mean")
        self.value = dict(time=float(S - 1),
                          vertical=float(info.full_levels[info.nlev // 2]) if info.nlev else 1.0,
                          latitude=0.0, longitude=0.0)
        self.value["frequency"] = 0.5 / self.dt / math.sqrt(max(S / 2, 1.0))      # half way on its log scale (1/s)
        #: saved states in a window; None: the whole range for a mean over time, else an eighth of it
        self.window = None
        self.detrend = False            # windows less their mean and line of best fit
        #: the point coherence is with: latitude, longitude, and the vertical (None: the level shown)
        self.reference = dict(latitude=0.0, longitude=0.0, vertical=None)
        self.trange = [0, S - 1]
        #: ranges of the other reductions (sigma, degrees); a longitude range runs eastward from
        #: its first value and wraps past 180° when the second is smaller
        self.rng = self.full_ranges()
        self.snap = False
        #: horizontal domain, what the two horizontal slots hold: grid (latitude, longitude), spectral (degree n, order m) or
        #: parallels (latitude, order m); each domain keeps its own roles, and each coordinate its value (``_at``)
        #: for each domain, the values where they are not the quantity's own (``waves``): power, amplitude
        #: (magnitude as opacity, phase as hue) or coherence; and for each of them, whether in log10
        #: (coefficients have one choice, whether by degree or by latitude)
        self._views = dict(grid="amplitude", spectral="power")
        self._logs = dict(grid=dict(power=True, amplitude=False, coherence=False), spectral=dict(power=True, amplitude=True))
        self._logs["grid"]["signal"] = False
        self._mem = {d: dict(chosen=dict(time="slice", frequency="none", vertical="slice", **roles), played=list(COORDS),
                             op=dict.fromkeys(COORDS, "mean"))
                     for d, roles in (("spectral", dict(latitude="x", longitude="reduce")), ("parallels", dict(latitude="y", longitude="x")))}
        self._at = {}
        self.mass = False               # horizontal means weighted by surface pressure (P)
        self.anomaly = False            # the quantity less its mean round each parallel, where it has one (X)
        #: spherical-harmonic coefficients kept (inclusive degree and order ranges), for synthesis
        #: and for the spectrum alike
        self.band = self.full_band()
        self.sigma_scale = "linear"
        self.wave_scale = "linear"      # of order and frequency together: "linear", or "log" for orders on a log axis and periods
        self.selected = "time"          # keyboard and wheel target; never the playback's
        self._even = None, ""           # the saved times last looked at, and why they give no frequencies
        #: the run rebuilt from its strongest frequencies (fewer.py): how many, None for the saved states; and their ranking, once it is made
        self.kept, self.ranking = None, None
        self._tpos = None
        self._fpos = None               # playback position of frequency, a fraction of its slider
        self._wpos = {}                          # fractional playback position per wavenumber
        #: spectral coordinates with a place somebody has chosen, or been told of (dimensions.first_places)
        self.placed = set()
        self._kept, self._landed = {}, None      # the places on axes shown before (:meth:`_arrive`)
        #: how the flow in a plane meets the sides of its range: "closed", "open" or None, the usual one (planes.sides_of)
        self.sides = {c: [None, None] for c in overlays.SPACE}
        self._before = None                      # (the roles a streamfunction took, those before)
        self._left = None                        # (the quantity a spectrum could not show, the one shown for it)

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
        if kind in SURFACES and self.q.plane and self.chosen["vertical"] not in ("x", "y"):
            return "a surface of constant pressure or height can meet the ground: on σ the plane is whole"
        if kind in SURFACES:
            return "coefficients belong to σ surfaces" if self.directed else ALONG_LEVELS if self.departs else surfaces.refusal(self.archive, self.quantity, kind)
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

    def pressure(self):
        """The pressure of the slice (Pa), a typical one of its level; None where it is not known."""
        kind, v = self.info.vertical, self.value["vertical"]
        if self.role["vertical"] == "none" or kind == "depth" or self.info.full_levels is None:
            return None
        if kind == LEVEL:
            return 100.0 * v
        return surfaces.convert(self.archive, v, kind, "pressure", self.ps, self.heights) if self.ps is not None else None

    def set_pressure(self, p):
        """Take the slice to the pressure ``p`` (Pa), where the vertical in use can tell which level that is."""
        info, kind = self.info, self.info.vertical
        if p is None or self.pressure() is None:
            return
        v = p / 100.0 if kind == LEVEL else surfaces.convert(self.archive, p, "pressure", kind, self.ps, self.heights)
        self.value["vertical"] = float(np.clip(v, *sorted((info.full_levels[0], info.full_levels[-1]))))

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
        self._phaseless()
        self._arrive(old)

    def _phaseless(self):
        """The energy of coefficients is a sum of squares: it is shown as power."""
        if self.directed and self.quantity == "kinetic_energy":
            self.spec_value = "power"

    def _arrive(self, old):
        """After a change from the axes ``old``: stay at the nearest time and, between σ, pressure and height, at
        the same level of the run's typical column; another vertical starts from its whole column."""
        times, new = [self.value["time"], *self.trange], self.info
        if new is old:
            return
        self._leave(old)
        if not np.array_equal(new.times, old.times):
            whole = self.trange == [0, old.times.size - 1]
            at = np.interp(times, np.arange(old.times.size), old.times)
            near = [int(np.argmin(np.abs(new.times - t))) for t in at]
            self.value["time"], self._tpos = float(near[0]), None
            self.trange = [0, new.times.size - 1] if whole else near[1:]
            was = periods.step(old.times)
            if self.window is not None:        # a window of the same length
                self.window = max(int(round(self.window * was / self.dt)), periods.LEAST)
            self.rng["frequency"] = self._clipped(self.rng["frequency"], 0.5 / was)
            if self.periodic:
                self._room()
        lv, was = new.full_levels, old.full_levels
        if lv is not None and not (was is not None and np.array_equal(lv, was)):
            if new.vertical != old.vertical and {new.vertical, old.vertical} <= {"σ", *SURFACES} and was is not None:
                at = surfaces.convert(self.archive, self.value["vertical"], old.vertical, new.vertical, self.ps, self.heights)
                self.value["vertical"] = float(np.clip(at, lv[0], lv[-1]))
            elif new.vertical == old.vertical and was is not None:
                self.value["vertical"] = float(np.clip(self.value["vertical"], lv[0], lv[-1]))
            else:
                self.value["vertical"] = float(lv[0 if new.vertical == "depth" else lv.size // 2])
            if not new.vertical == old.vertical == "σ" or new.gridded or old.gridded:
                self.rng["vertical"] = self.full_ranges()["vertical"]
            self.reference["vertical"] = None
        if self.chosen["vertical"] == "reduce" and self.role["vertical"] != "none" \
                and not self.allowed("vertical", self.op["vertical"])[0]:
            self.chosen["vertical"] = "slice"
        self._return(new)

    # Going to other axes and back gives the places left behind, unless they were moved meanwhile.
    @staticmethod
    def _axes(info):
        return (info.vertical, None if info.full_levels is None else info.full_levels.tobytes(), info.times.tobytes())

    def _places(self):
        return dict(time=self.value["time"], trange=tuple(self.trange), vertical=self.value["vertical"],
                    levels=tuple(self.rng["vertical"]), window=self.window, periods=tuple(self.rng["frequency"]))

    def _leave(self, old):
        now, key = self._places(), self._axes(old)
        if self._landed is not None and self._landed[0] == key:
            moved = [k for k, v in now.items() if self._landed[1][k] != v]
            for kept in self._kept.values():
                for k in moved:
                    kept.pop(k, None)
        self._kept[key] = now

    def _return(self, new):
        key = self._axes(new)
        kept = self._kept.get(key, {})
        if "time" in kept:
            self.value["time"], self._tpos = kept["time"], None
        if "trange" in kept:
            self.trange = list(kept["trange"])
        if "vertical" in kept:
            self.value["vertical"] = kept["vertical"]
        if "levels" in kept:
            self.rng["vertical"] = list(kept["levels"])
        if "periods" in kept:
            self.rng["frequency"] = list(kept["periods"])
        if "window" in kept:
            self.window = kept["window"]
        self._landed = key, self._places()

    def _clipped(self, ends, top):
        """A range of frequencies found where the highest was ``top``: all of them stay all, others what there is of them."""
        full = self.full_ranges()["frequency"]
        if ends[1] >= top * (1 - 1e-9) and ends[0] <= (-top * (1 - 1e-9) if self.directed else 0.0):
            return full
        a, b = (min(max(v, full[0]), full[1]) for v in ends)
        return [a, b] if a < b else full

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
        top = 0.5 / self.dt
        return dict(vertical=col, frequency=[-top if self.directed else 0.0, top],
                    latitude=[-90.0, 90.0], longitude=[-180.0, 180.0])

    def limited(self, c):
        """A reduction of ``c`` restricted to part of its range."""
        return c != "time" and self.rng[c] != self.full_ranges()[c]

    def cut(self, c):
        """The axis ``c`` shows part of its range."""
        return self.role[c] in ("x", "y") and self.ranged(c) and self.limited(c)

    def ranged(self, c):
        """A range can be set for ``c`` in its role; native values on a grid are shown whole on an axis."""
        r = self.role[c]
        return r not in ("none", "slice") and (c in ("time", "frequency") or r == "reduce" or self.coord(c) == c and not self.info.gridded
                                               and (c == "vertical" or self.archive.quadrature))

    def side(self, c, which) -> str:
        """What the flow in a plane does at a side of ``c``: as chosen, else closed at the ends of the column and open at a cut.
        A pole is always closed (planes.sides_of)."""
        whole = self.full_ranges()[c]
        end = c != "longitude" and abs(self.rng[c][which] - whole[which]) < 1e-9
        end = end or c == "vertical" and self.info.vertical in SURFACES         # a range of heights is one of the picture
        if end and c == "latitude":
            return overlays.CLOSED
        return self.sides[c][which] or (overlays.CLOSED if end else overlays.OPEN)

    def range_count(self, c):
        """(native samples in the range, all native samples) of a spatial coordinate."""
        info, (a, b) = self.info, self.rng[c]
        if c == "frequency":
            f = periods.grid(self.states, self.dt, self.selection())
            return int(periods.between(f, a, b).sum()), f.size
        if c == "vertical" and self.op[c] == "mean" and info.interfaces is not None:
            return int((layer_weights(info.interfaces, a, b) > 0).sum()), info.nlev - info.staggered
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
        if out["frequency"] != "none" and self.no_periods():
            out["frequency"] = "none"
        return out

    def scalar(self, c):
        """The coordinate has one value: it is a slice."""
        return self.role[c] == "slice"

    # -- frequency -------------------------------------------------------------------
    @property
    def dt(self):
        """The time between saved states (s): between those of the even sequence where some are off it."""
        return periods.step(self.info.times)

    def no_periods(self) -> str:
        """Why the quantity has no frequencies here; empty when it has."""
        if self.quantity == "terrain":
            return "elevation does not change"
        if self.q.plane or self.quantity == "mass_streamfunction":
            return "a streamfunction is of the flow at one time or its mean"
        key = self.archive.on(self.q).times.tobytes()
        if key != self._even[0]:
            try:
                periods.sequence(self.info.times)
                self._even = key, ""
            except periods.SelectionError as err:
                self._even = key, str(err)
        return self._even[1]

    @property
    def periodic(self):
        """The plot shows oscillations in time: frequency has a role."""
        return self.role["frequency"] != "none"

    @property
    def waves(self):
        """The values are power, magnitude or coherence, not those of the quantity."""
        return self.directed or self.periodic and not self.signal

    @property
    def signal(self):
        """The plot shows the quantity itself, with only the periods of the range in it."""
        return self.periodic and self.spec_value == "signal"

    def no_anomaly(self) -> str:
        """Why the plot has no zonal anomaly of the quantity; empty when it has."""
        if self.directed:
            return "the zonal mean is the order 0 here: use only the orders from 1"
        return no_anomaly(self.archive.on(self.q), self.quantity)

    @property
    def departs(self):
        """The values are the zonal anomaly of the quantity: each less the mean round its parallel at that time and level."""
        return self.anomaly and not self.no_anomaly()

    def set_anomaly(self, on) -> str:
        """Show the zonal anomaly, or the quantity itself; returns a message. On pressure or height surfaces it goes to σ."""
        old, was = self.info, self.playing
        self.anomaly = on
        self._arrive(old)
        moved = f"on {self.info.vertical}: {ALONG_LEVELS}" if self.info.vertical != old.vertical and self.departs else ""
        return "; ".join(filter(None, (moved, self.handover(was))))

    @property
    def signed(self):
        """The values lie about zero: those of the quantity do, or its mean is not in them."""
        return not self.waves and (self.q.signed or self.departs or self.signal and (self.detrend or self.rng["frequency"][0] > 0))

    @property
    def spec_value(self):
        return self._views[self._values]

    @spec_value.setter
    def spec_value(self, v):
        self._views[self._values] = v

    @property
    def _values(self):
        return "spectral" if self.directed else "grid"

    @property
    def spec_log(self):
        return self._logs[self._values][self.spec_value]

    @spec_log.setter
    def spec_log(self, on):
        self._logs[self._values][self.spec_value] = on and self.spec_value not in ("coherence", "signal")

    @property
    def span(self) -> int:
        """Saved states a window can lie in: all of them for a slice of time, else the range, less any off the even sequence."""
        return self.sampled(None if self.chosen["time"] == "slice" else self.trange).size

    def sampled(self, ends=None) -> np.ndarray:
        """The saved states frequencies are found from, of those from ``ends[0]`` to ``ends[1]``; all where there are no frequencies."""
        size = self.info.times.size
        out, (a, b) = np.arange(size) if self.no_periods() else periods.sequence(self.info.times), ends or (0, size - 1)
        return out[(out >= a) & (out <= b)]

    @property
    def states(self) -> int:
        """Saved states in the window."""
        N = self.span
        whole = self.chosen["time"] == "reduce" and self.spec_value != "coherence"
        n = self.window or (N if whole else max(N // 8, 2 * periods.LEAST))
        n = max(min(n, N if whole or self.chosen["time"] == "slice" else N // 2), min(periods.LEAST, N))
        return n - (self.spec_value == "signal" and 1 - n % 2)       # as periods.windows takes them

    # -- fewer frequencies -----------------------------------------------------------
    @property
    def fewer(self) -> int:
        """How many frequencies what is shown is rebuilt from; 0 where it is as saved."""
        if self.kept is None or self.ranking is None or self.kept >= self.ranking.most or self.no_fewer():
            return 0
        return self.kept

    def no_fewer(self) -> str:
        """Why the quantity shown is never rebuilt from fewer frequencies; empty where it is."""
        if why := fewer.refusal(self.archive):
            return why
        if self.quantity == "terrain":
            return "elevation does not change"
        times = self.archive.on(self.q).times
        if not np.array_equal(times, self.archive.times):
            return f"saved {times.size} times only, and shown as it was"
        return ""

    def set_kept(self, f):
        """Keep as many frequencies as the fraction ``f`` of the slider stands for."""
        if self.ranking is not None:
            self.kept = self.ranking.count(f)

    def set_window(self, f):
        """The window at the fraction ``f`` of its slider, whose scale is logarithmic."""
        self.window = int(round(periods.LEAST * (max(self.span, periods.LEAST) / periods.LEAST) ** min(max(f, 0.0), 1.0)))

    def window_frac(self) -> float:
        top = max(self.span, periods.LEAST + 1) / periods.LEAST
        return math.log(self.states / periods.LEAST) / math.log(top) if self.states > periods.LEAST else 0.0

    def slowest(self) -> float:
        """The lowest frequency looked for in the window (1/s)."""
        return periods.slowest(self.states, self.dt, self.detrend)

    @property
    def has_mean(self) -> bool:
        """Frequency has the value 0, the mean of the window."""
        return not self.detrend and self.spec_value != "coherence"

    def frequency(self) -> float:
        """The value of the slice, inside what the window can tell; negative (a wave to the west) only of coefficients;
        0 for the mean."""
        v = self.value["frequency"] if self.directed else abs(self.value["frequency"])
        if v == 0 and self.has_mean:
            return 0.0
        if self.snap:                          # N: what an axis has a cell for
            f = periods.frequencies(self.states, self.dt, self.directed, self.detrend)
            return float(f[np.abs(f - v).argmin()])
        size = min(max(abs(v), self.slowest()), 0.5 / self.dt)
        return math.copysign(size, v) if self.directed else size

    def set_frequency(self, on) -> str:
        """Give frequency the role time has, and time its mean, or take it back; returns a message."""
        if on == self.periodic:
            return ""
        if on and self.no_periods():
            return f"{self.q.name}: {self.no_periods()}"
        self.pause()
        self._unfold() if on else self._fold()
        self.selected = "frequency" if on else "time"
        return ""

    def _swap_places(self):
        a, b = self.played.index("time"), self.played.index("frequency")
        self.played[a], self.played[b] = "frequency", "time"

    def _unfold(self):
        if self.chosen["frequency"] == "none":
            t = self.chosen["time"]
            self.chosen.update(frequency="slice" if t == "reduce" else t, time="reduce")
            self._swap_places()
        self.op["time"] = "mean"
        self._room()
        self.settle()

    def _room(self):
        """Oscillations are found in the whole run where the range of time holds too few states for a window."""
        if self.sampled(self.trange).size < periods.LEAST:
            self.trange = [0, self.info.times.size - 1]

    def _fold(self):
        f, self.chosen["frequency"] = self.chosen["frequency"], "none"
        if self.chosen["time"] == "reduce":
            self.chosen["time"] = "slice" if f == "reduce" else f
            self._swap_places()

    def settle(self) -> bool:
        """Reductions the values shown cannot take become means, or slices; whether any did."""
        found = False
        if self.periodic and self.spec_value == "coherence" and (self.chosen["time"], self.op["time"]) != ("reduce", "mean"):
            if self.chosen["time"] in ("x", "y") and self.chosen["frequency"] == "slice":
                self.chosen["frequency"] = self.chosen["time"]
            self.chosen["time"], self.op["time"], found = "reduce", "mean", True
        if self.signal:                        # its periods are summed, and time takes the place they had
            f, t = self.chosen["frequency"], self.chosen["time"]
            if f in ("x", "y") or t == "reduce":
                self.chosen["time"] = f if f in ("x", "y") else "slice"
            self.chosen["frequency"], self.op["frequency"] = "reduce", "mean"
            found = found or f != "reduce"
        for c in COORDS:
            if self.role[c] == "reduce" and not self.allowed(c, self.op[c])[0]:
                found = True
                if self.allowed(c, "mean")[0]:
                    self.op[c] = "mean"
                else:
                    self.chosen[c] = "y" if c not in ("time", "frequency") and "y" not in self.chosen.values() else "slice"
        return found

    # -- the track -------------------------------------------------------------------
    @property
    def track(self):
        """The slice that has the playback track, the one played last; None without a slice."""
        role = self.role
        return next((c for c in self.played if role[c] == "slice"), None)

    @property
    def base(self):
        """The coordinate of the lowest row of the window: time, and where time is an axis the slice played last."""
        return "time" if self.role["time"] in ("slice", "reduce") else self.track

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
        """Take the perspective and playback of ``old``, the state of the run shown before, and stay at its place:
        the same latitude and longitude and, where both runs tell it, the same pressure."""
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
        elif self.archive.vertical == LEVEL:
            self.vertical = old.vertical       # it has its own levels: the choice waits for the next run
        self.set_pressure(old.pressure())
        for c in ("latitude", "longitude"):
            if self.coord(c) == old.coord(c):
                self.value[c] = old.value[c] if self.coord(c) == c else float(min(old.value[c], self.info.l_max))
            if self.archive.quadrature:
                self.rng[c] = list(old.rng[c])
        L, whole = self.info.l_max, old.full_band()
        self.band = {c: [0, L] if v == whole[c] else [min(k, L) for k in v] for c, v in old.band.items()}
        self.placed = set(old.placed)
        self._views, self._logs = dict(old._views), copy.deepcopy(old._logs)
        self.anomaly = old.anomaly
        self.detrend, self.clock = old.detrend, self.clock.using(old.clock.chosen)
        self.value["frequency"], self.reference = old.value["frequency"], {**old.reference, "vertical": None}
        self.selected = old.selected if self.role[old.selected] != "none" else "time"

    # -- domains -------------------------------------------------------------------
    @property
    def spectral(self):
        """Both horizontal coordinates are wavenumbers."""
        return self.domain == "spectral"

    @property
    def dispersion(self):
        """Order and frequency are the two axes: waves of one phase speed can lie on a line."""
        return self.directed and {self.coord(c) for c, r in self.role.items() if r in ("x", "y")} == {"order", "frequency"}

    @property
    def directed(self):
        """The values are complex coefficients of an order m, by degree or by latitude: their frequencies have a sense, east or
        west (catalog.directed)."""
        return self.domain != "grid"

    def coord(self, c):
        """The coordinate slot ``c`` holds in the current domain (engine name)."""
        if c in ("latitude", "longitude"):
            return DOMAINS["horizontal"][self.domain][("latitude", "longitude").index(c)]
        return c

    def name(self, c):
        return self.info.vertical if c == "vertical" else COORDINATES[self.coord(c)].short

    def quantities(self):
        """Quantities of the current domain: a spectrum by degree needs stored coefficients, waves round a parallel what is
        linear in them."""
        qs = sorted(available(self.archive), key=lambda q: PANEL_ORDER.get(q.id, PANEL_ORDER.get(SAME.get(q.id), 99)))
        return [q for q in qs if not self.without_waves(q.id)] if self.directed else qs

    def without_waves(self, qid) -> str:
        """Why a quantity has no coefficients in the domain, where it is one of coefficients; empty when it has."""
        return round_parallels(qid) if self.domain == "parallels" else "" if qid in SPECTRA else NOT_SPECTRAL.get(qid, "it has no spectrum")

    def set_domain(self, d):
        """Switch the horizontal domain; returns a message when the quantity has to change."""
        if d == self.domain:
            return ""
        if d != "grid" and not self.archive.fields:
            return "these are values on a grid: there are no coefficients to show"
        h, was, old = ("latitude", "longitude"), self.playing, self.info
        moving, senses = was and self.coord(was), self._values
        self._at.update({self.coord(c): self.value[c] for c in h})
        self._mem[self.domain] = dict(chosen=dict(self.chosen), op=dict(self.op), played=list(self.played))
        self._mem[senses + " periods"] = list(self.rng["frequency"]), 0.5 / self.dt
        on, m = self.chosen["frequency"] != "none", self._mem.get(d)
        if m is not None:
            self.chosen, self.op, self.played = dict(m["chosen"]), dict(m["op"]), list(m["played"])
        self.domain = d
        self.value.update({c: self._at.get(self.coord(c), 0.0) for c in h})
        if on != (self.chosen["frequency"] != "none"):       # it goes with the plot to the other domain
            self._unfold() if on else self._fold()
        if self._values != senses:              # its own range: only that of coefficients tells the two senses apart
            kept = self._mem.get(self._values + " periods")
            self.rng["frequency"] = self._clipped(*kept) if kept else self.full_ranges()["frequency"]
        msg = ""
        ids = [q.id for q in self.quantities()]
        if self._left is not None and self._left[1] == self.quantity and self._left[0] in ids:      # nobody has asked for the substitute
            self.quantity, self._left = self._left[0], None
            msg = f"back to {self.q.name}"
        elif self.quantity not in ids:
            new = "kinetic_energy" if self.quantity in ("u", "v", "wind_speed", "eddy_momentum_flux", "eddy_kinetic_energy") and "kinetic_energy" in ids \
                else "temperature" if "temperature" in ids else ids[0]
            msg = f"{self.q.name} has no {'spectrum' if self.spectral else 'waves round a parallel'} here: showing {QUANTITIES[new].name}"
            self._left = self.quantity, new
            self.quantity = new
        elif d == "grid":
            self._left = None
        self._phaseless()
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
        was, self._left = self.playing, None
        self._switch(qid)
        said = self._fit()
        if self.role[self.selected] == "none":
            self.selected = "time"
        return "; ".join(filter(None, (said, self.handover(was))))

    def coords(self):
        role = self.role
        return [c for c in COORDS if role[c] != "none"]

    def allowed(self, c, button):
        if self.role[c] == "none":
            why = self.no_periods() if c == "frequency" else "absent for this quantity"
            return not why, why
        if self.signal:
            if c == "frequency":
                return button == "mean", "" if button == "mean" else "a signal is the sum of a range of periods"
            if c == "time" and button in REDUCTIONS:
                return False, "a signal is at one time or along it: a slice or an axis"
            if button in ("min", "max"):
                return False, "of a signal only the means are taken, before it is filtered"
        elif self.periodic and self.spec_value != "power":
            if c == "time" and self.spec_value == "coherence" and button != "mean":
                return False, "coherence compares windows over the range of time: that is its mean"
            if button in REDUCTIONS and (c == "frequency" or button != "mean"):
                what = "sum" if button == "mean" else button
                return False, f"a {what} is taken of power, not of a {'coherence' if self.spec_value == 'coherence' else 'magnitude with its phase'}"
        if c == "frequency":
            return True, ""
        if self.directed and button in REDUCTIONS:
            if self.coord(c) != c and self.spec_value != "power":
                return False, "sums, minima and maxima over n or m are of power, not of a complex coefficient"
            if self.coord(c) == c and button != "mean" and self.spec_value != "power":
                return False, f"a {button} of a complex coefficient is not defined (a mean is)"
            if self.coord(c) != c:
                return True, ""
        if button in REDUCTIONS and c == "vertical" and self.info.vertical in SURFACES:
            return False, NO_SURFACE_MEAN.format(self.info.vertical)
        if why := self._own_plane(c, button):
            return False, why
        if button == "mean" and c == "vertical" and not self.info.staggered and (self.info.interfaces is None
                                                     or self.info.interfaces.size != self.info.nlev + 1):
            return False, (NO_LEVEL_MEAN if self.info.vertical == "level" else
                           NO_INTERFACE_MEAN if self.info.gridded else NO_VERTICAL_MEAN)
        if button in REDUCTIONS and c in ("latitude", "longitude") and not self.info.quadrature:
            return False, NO_QUADRATURE
        return True, ""

    def _own_plane(self, c, button) -> str:
        """Why a streamfunction cannot have ``c`` in this role: it is of a mean, or of a plane."""
        zonal = self.quantity == "mass_streamfunction"
        if zonal and c == "longitude" and button != "mean":
            return "Ψ is of the mean over the whole circle of longitude"
        if not self.q.plane:
            return ""
        if button in ("min", "max") or c == "time" and button in ("x", "y"):
            return "ψ is of the flow at one time or its mean" if c == "time" else "ψ is of a slice or a mean across its plane"
        if c in overlays.SPACE and self.chosen[c] in ("x", "y") and button not in ("x", "y"):
            other = next(d for d in overlays.SPACE if self.chosen[d] not in ("x", "y"))
            return f"ψ belongs to a plane: give this axis to {self.name(other)} instead"
        return ""

    def _fit(self) -> str:
        """Give the coordinates roles that a streamfunction can have; returns what has changed. The roles before come back with the
        next quantity, unless they are changed meanwhile."""
        if self._before is not None:
            taken, before = self._before
            if (self.chosen, self.op, self.rng["longitude"]) == taken:
                self.chosen, self.op, self.rng["longitude"] = (copy.deepcopy(v) for v in before)
            self._before = None
        zonal = self.quantity == "mass_streamfunction"
        if not zonal and not self.q.plane or self.directed:
            return ""
        before = copy.deepcopy((self.chosen, self.op, self.rng["longitude"]))
        if self.chosen["frequency"] != "none":
            self.set_frequency(False)
        ch = self.chosen
        if zonal:
            if ch["longitude"] in ("x", "y"):       # a map or a parallel becomes a section
                free = ch["longitude"]
                other = next((d for d in ("vertical", "latitude") if ch[d] not in ("x", "y")), None)
                if other is not None:
                    ch[other] = free
            ch["longitude"], self.op["longitude"], self.rng["longitude"] = "reduce", "mean", self.full_ranges()["longitude"]
            if ch["latitude"] == "y" and ch["vertical"] == "x":
                ch["latitude"], ch["vertical"] = "x", "y"
        else:
            if ch["time"] in ("x", "y"):
                ch["time"] = "slice"
            while (axes := [c for c in overlays.SPACE if ch[c] in ("x", "y")]) and len(axes) == 1 or not axes:
                free = next(a for a in ("x", "y") if a not in [ch[c] for c in axes])
                ch[next(c for c in ("latitude", "vertical", "longitude") if c not in axes)] = free
        for c in COORDS:
            if ch[c] == "reduce" and self.op[c] != "mean" and (self.q.plane or c == "longitude"):
                self.op[c] = "mean"
        now = copy.deepcopy((self.chosen, self.op, self.rng["longitude"]))
        if now == before:
            return ""
        self._before = now, before
        if self.role[self.selected] == "none":
            self.selected = "time"
        what = "Ψ is of the mean round each parallel" if zonal else "ψ is of the mean flow, or that at one time, in a plane"
        axes = {ch[c]: self.name(c) for c in overlays.SPACE if ch[c] in ("x", "y")}
        return f"{what}: now {axes['y']} × {axes['x']}" if len(axes) == 2 else what

    def set_role(self, c, button):
        """Give ``c`` a role; returns a message when refused or worth knowing."""
        ok, why = self.allowed(c, button)
        if not ok:
            return why
        if c == "frequency" and self.role[c] == "none":
            self.set_frequency(True)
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
        return (self.mass and not self.waves and not self.periodic and self.info.vertical == "σ" and has_vertical(self.info, self.q) and not self.info.gridded
                and "ln_ps" in self.info.fields and not self.q.plane and self.quantity != "mass_streamfunction"
                and any(self.role[c] == "reduce" for c in ("latitude", "longitude")))

    def selection(self):
        sel = {"quantity": self.quantity}
        if self.band != self.full_band():
            sel["band"] = {c: list(v) for c, v in self.band.items()}
        if self.mass_applies():
            sel["weighting"] = SURFACE_PRESSURE
        if self.departs:
            sel["anomaly"] = ZONAL
        if self.fewer:
            sel["kept"] = self.fewer
        if any(any(v) for v in self.sides.values()):
            sel["sides"] = {c: tuple(v) for c, v in self.sides.items()}
        if self.directed:
            sel["domain"] = self.domain
        S, role = self.info.times.size, self.role
        if self.waves or self.periodic:
            sel.update(value=self.spec_value, scale="log" if self.spec_log else "linear")
        if self.periodic:
            if self.states < self.span:
                sel["window"] = self.states
            if self.detrend:
                sel["detrend"] = True
            if self.spec_value == "coherence":
                sel["reference"] = {c: dict(value=self.reference[c]) for c in ("latitude", "longitude")}
                if role["vertical"] != "none":
                    sel["reference"]["vertical"] = self._level(self.reference["vertical"])
        for c in COORDS:
            r = role[c]
            if c == "frequency" and r == "none":
                continue
            part = {"role": "fixed" if r == "slice" else r}
            if r == "reduce":
                part["op"] = self.op[c]
            if c == "frequency":
                if r == "slice":
                    part["value"] = self.frequency()
                else:
                    if r == "reduce":
                        part["op"] = "sum" if self.op[c] == "mean" else self.op[c]
                    if self.limited(c):
                        part["first"], part["last"] = self.rng[c]
                        if r in ("x", "y") and self.spec_value == "power":
                            part["beyond"] = True          # what the range leaves out, summed
                sel[c] = part
                continue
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
            elif c == "vertical" and r == "slice":
                part.update(self._level())
            elif c == "vertical" and self.info.vertical in SURFACES:
                part["along"] = self.info.vertical
                if self.cut(c):
                    part["first"], part["last"] = self.rng[c]
            elif c != "time" and r in ("x", "y") and self.cut(c):
                part["first"], part["last"] = self.rng[c]
            elif c in ("latitude", "longitude") and r == "slice":
                part["value"] = self.value[c]
            sel[c] = part
        return sel

    def _level(self, v=None) -> dict:
        """Where a slice of the vertical at ``v`` (None: the one shown) is, for the engine."""
        v, info = self.value["vertical"] if v is None else v, self.info
        if info.vertical in SURFACES:
            return {info.vertical: v}
        if info.gridded:                       # native levels only, the nearest
            return dict(level=int(np.argmin(np.abs(info.full_levels - v))))
        if info.staggered:                     # between the interfaces, or on the nearest
            return dict(sigma=float(info.full_levels[np.argmin(np.abs(info.full_levels - v))]) if self.snap else v)
        if self.snap:
            return dict(level=int(np.argmin(np.abs(np.log(info.full_levels) - math.log(v)))))
        return dict(sigma=v)

    # slider fraction <-> value
    def frac(self, c, v=None):
        v, info = self.value[c] if v is None else v, self.info
        if c == "frequency" and not self.directed:       # its sense waits for the coefficients
            v = abs(v)
        if self.coord(c) != c:
            return v / max(info.l_max, 1)
        if c == "time":
            return v / max(info.times.size - 1, 1)
        if c == "frequency":                   # logarithmic after the mean; of coefficients linear, west to east
            lo, hi = self.slowest(), 0.5 / self.dt
            if self.directed:
                return min(max((v / hi + 1) / 2, 0.0), 1.0)
            if v == 0 and self.has_mean:
                return 0.0
            f0 = periods.MEAN * self.has_mean
            return f0 + (1 - f0) * math.log(min(max(v, lo), hi) / lo) / math.log(hi / lo) if hi > lo else f0
        if c == "vertical":
            lo, hi = float(info.full_levels[0]), float(info.full_levels[-1])
            v = min(max(v, lo), hi)          # a range end on the outer interfaces sits at the track's end
            if self.log:
                v, lo, hi = math.log(v), math.log(lo), math.log(hi)
            return (v - lo) / (hi - lo) if hi > lo else 0.0
        return (v + 90) / 180 if c == "latitude" else (v + 180) / 360

    def set_frac(self, c, f, interp=False):
        f = min(max(f, 0.0), 1.0)
        self.placed.add(self.coord(c))
        if c == "time":
            x = f * (self.info.times.size - 1)
            self.value[c] = self._tpos = x if interp else float(round(x))
        else:
            self.value[c] = self.at_frac(c, f)

    def at_frac(self, c, f, mean=True):
        """The value of a spatial coordinate or of frequency at slider fraction ``f``; without ``mean``, the slowest
        frequency stands where the mean does."""
        f, info = min(max(f, 0.0), 1.0), self.info
        if self.coord(c) != c:
            return float(round(f * info.l_max))
        if c == "frequency":
            lo, hi = self.slowest(), 0.5 / self.dt
            mean = mean and self.has_mean
            if self.directed:
                v = (2 * f - 1) * hi
                return 0.0 if mean and abs(v) < lo / 2 else math.copysign(max(abs(v), lo), v)
            f0 = periods.MEAN * self.has_mean
            return 0.0 if mean and f < f0 / 2 else lo * (hi / lo) ** (max(f - f0, 0.0) / (1 - f0))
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
            new = list(self.trange)
            new[which] = int(round(min(max(f, 0), 1) * n))
            if not self.periodic or self.sampled(sorted(new)).size > 2 * periods.LEAST:      # room for a window
                self.trange = sorted(new)
            return
        v = self.at_frac(c, f)
        if c == "frequency":
            v = self.full_ranges()[c][f > 0.5] if f <= 0.005 or f >= 0.995 else v
        elif c == "vertical":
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
        self.placed.add(self.coord(c))
        if c == "time":
            S = info.times.size
            self.value[c] = self._tpos = float((round(self.value[c]) + n) % S)
        elif c == "vertical":
            k = int(np.argmin(np.abs(info.full_levels - self.value[c])))
            self.value[c] = float(info.full_levels[min(max(k + n, 0), info.nlev - 1)])
        elif c == "frequency":                 # to the next frequency of the window
            f = periods.frequencies(self.states, self.dt, self.directed, self.detrend, self.has_mean)
            self.value[c] = float(f[min(max(int(np.abs(f - self.frequency()).argmin()) + n, 0), f.size - 1)])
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
        elif c == "frequency":                     # through the periods; the mean is no part of them
            pos, low = self._fpos, 0.0 if self.directed else periods.MEAN * self.has_mean
            if pos is None or self.at_frac(c, pos, mean=False) != self.value[c]:      # moved by hand since
                pos = self.frac(c)
            pos = max(pos, low) + dt * speed / 200.0
            self._fpos = low + (pos - 1.0) % 1.0 if pos > 1 else pos
            self.value[c] = self.at_frac(c, self._fpos, mean=False)
        else:
            f = self.frac(c) + dt * speed / 200.0
            self.set_frac(c, f - math.floor(f) if f > 1 else f, interp)


__all__ = ["NO_SLICE", "PANEL_ORDER", "STORED", "SURFACE", "DERIVED", "EDDIES", "FLUXES", "MOTION", "REDUCTIONS", "ROLE_BUTTONS", "State", "here"]
