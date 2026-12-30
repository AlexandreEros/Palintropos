"""Temporal frequency in the live window: its keys, sliders and clicks, the values on screen against the engine's, and
no text cut off or on another for every quantity and kind of plot (``run.sh waves``)."""
from __future__ import annotations

import numpy as np

from check_window import Drive, Texts
from tropoi.representation.visual.gpu_viewer import display, periods, wording
from tropoi.representation.visual.gpu_viewer.catalog import TWINS
from tropoi.representation.visual.gpu_viewer.external import SOLVER


class Waves(Texts):
    def every(self, st, s, key):
        self.interact(st, s, key)
        self.modes(st, s, key)
        self.views_of(st, s, key)

    # -- what a user does ----------------------------------------------------------------
    def interact(self, st, s, key):
        external = not s.info.fields               # another model's output: no coefficients
        s.set_quantity(TWINS["u"] if external else "zeta")
        assert bool(s.set_domain("spectral")) == external
        for value in () if external else ("power", "amplitude"):      # without frequency: limits are those of the scale
            self.click("value:" + value)
            for log in (True, False):
                s.spec_log = log
                self.draw(2)
                lo, hi = st["sweep"]
                assert lo < hi and (hi < 0) == log, (value, log, lo, hi)
            s.spec_log = True
        s.set_domain("grid")
        self.draw(3)
        before = s.role
        self.press(key.F)
        self.draw(3)
        assert s.periodic and s.track == "frequency" and s.role["time"] == "reduce", s.role
        assert st["lay"]["phase"] and st["dial"] is not None, "a map of amplitude and phase, and a spectrum on the track"

        f, v = st["dial"]                          # the spectrum on the track is that of the map
        k = int(np.argmax(v))
        s.value["frequency"] = float(f[k])
        s.spec_value = "power"
        s.spec_log = False
        self.draw(3)
        power = st["eng"].fetch(st["eng"].evaluate(s.selection(), st["lay"]["points"])[0]).astype(float)
        w = np.cos(np.radians(np.linspace(90, -90, power.shape[0])))
        mean = float((np.nanmean(power, 1) * w).sum() / w.sum()) * f[k]
        assert abs(mean / v[k] - 1) < 0.01, (mean, v[k])       # pixels against quadrature: a diagnostic of the same thing
        self.log(f"the spectrum on the track peaks at {s.clock.length(1 / f[k])}; the map there has {mean / v[k]:.4f} of it")

        for f0, f1 in ((0.2, 0.8), (0.9, 0.5)):    # the track follows the pointer
            self.slide("slider:frequency", f0, f1)
            self.draw(1)
            assert abs(s.frac("frequency") - f1) < 0.02
        self.play("frequency")
        at = s.frequency()
        self.draw(6, dt=0.05)
        assert s.playing == "frequency" and s.frequency() != at
        self.press(key.SPACE)
        assert s.playing is None

        self.slide("slider:frequency", 0.5, 0.0)              # the mean, at the end of the track, against the time mean
        self.draw(3)
        assert s.frequency() == 0 and st["msg"] == ""
        sel = s.selection()
        got = st["eng"].fetch(st["eng"].evaluate({**sel, "scale": "linear"}, st["lay"]["points"])[0]).astype(float)
        plain = {k: v for k, v in sel.items() if k not in ("frequency", "value", "scale")}
        want = st["eng"].fetch(st["eng"].evaluate(plain, st["lay"]["points"])[0]).astype(float) ** 2
        self.log(f"the mean at the end of the track: its power is the time mean's square to {np.nanmax(np.abs(got - want)) / np.nanmax(want):.2g}")
        self.press(key.T)
        self.draw(3)
        assert s.detrend and s.frequency() == s.slowest() and s.selection()["detrend"]
        assert "less mean and trend" in self.text("about", "about")
        gone = st["dial"]
        self.look("detrended")
        self.click("detrend")
        self.draw(3)
        s.spec_value = "amplitude"
        shared = []
        for cycles in (9, 0, 9, 0.5, 1.3, 9):      # limits of its own below two cycles; above, those of the periods told apart
            s.value["frequency"] = cycles / (s.states * s.dt)
            self.draw(3)
            self.look(f"{cycles} cycles")
            top = float(np.nanmax(st["eng"].fetch(st["eng"].evaluate(s.selection(), st["lay"]["points"])[0])[0]))
            self.log(f"  {cycles} cycles in the window: largest magnitude {top:.3g}, upper limit {st['sweep'][1]:.3g}")
            shared += [st["sweep"]] * (cycles == 9)
            assert cycles >= 2 or 0.8 < st["sweep"][1] / top < 1.01, (cycles, top, st["sweep"])     # a coarser sample of the map
        assert shared[0] == shared[1] == shared[2], shared       # none kept from the mean or a slow one
        s.set_role("frequency", "x")               # a range with the mean alone
        for last in (0.0, 0.4 * s.slowest()):
            for mode in ("sweep", "frame"):
                s.rng["frequency"], self.disp()["mode"] = [0.0, last], mode
                self.draw(3)
                assert not st["msg"] and st["lay"]["x"]["positions"].tolist() == [0], (last, mode, st["msg"])
        self.disp()["mode"] = "sweep"
        s.rng["frequency"] = s.full_ranges()["frequency"]
        s.set_role("frequency", "slice")
        s.chosen.update(latitude="y", longitude="x")
        self.draw(3)
        assert not s.detrend and st["dial"][0].size == gone[0].size + 1
        s.set_frac("frequency", 0.5)

        self.slide("window", 0.9, 0.3)             # a shorter window: several of them, or one that slides
        self.draw(2)
        n = s.states
        assert s.window == n < s.info.times.size
        self.click("r:time:slice")
        self.draw(2)
        assert s.role["time"] == "slice" and s.selection()["window"] == n
        self.play("time")
        self.draw(5, dt=0.05)
        self.press(key.SPACE)

        self.click("r:time:mean")                  # coherence with a point that follows a click
        self.click("value:coherence")
        self.draw(2)
        assert s.spec_value == "coherence" and not st["msg"].startswith("no"), st["msg"]
        p = self.at.plot
        self.mouse("on_mouse_press", p.x + 0.75 * p.w, p.y + p.h / 4)
        self.mouse("on_mouse_release", p.x + 0.75 * p.w, p.y + p.h / 4)
        self.draw(2)
        self.click("value:amplitude")
        self.statuses(st, s, key)
        self.beyond(st, s, key)
        if not external:
            self.senses(st, s, key)
        self.signal(st, s, key)
        s.window, s.spec_value = n, "coherence"
        s.chosen.update(time="reduce", frequency="slice", latitude="y", longitude="x")
        s.settle()
        self.draw(2)
        assert abs(s.reference["longitude"] - 90) < 0.5 and abs(s.reference["latitude"] - 45) < 0.5, s.reference
        got = st["eng"].fetch(st["eng"].evaluate(s.selection(), st["lay"]["points"])[0]).astype(float)
        share, phase = got
        j, i = (int(np.abs(st["lay"]["points"][c] - s.reference[c]).argmin()) for c in ("longitude", "latitude"))
        assert share[i, j] > 0.99 and abs(phase[i, j]) < 5, (share[i, j], phase[i, j])     # a pixel from it: diagnostic
        assert np.nanmin(share) > -1e-4 and np.nanmax(share) < 1 + 1e-4

        self.press(key.F)
        self.draw(2)
        assert not s.periodic and s.role == before and "frequency" not in s.selection()
        self.log("keys, track, playing, windows and the point of coherence work in the window")

    def values(self, st, s, **change):
        return st["eng"].fetch(st["eng"].evaluate({**s.selection(), "scale": "linear", **change}, st["lay"]["points"])[0]).astype(float)

    def gap(self):
        item = self.canvas.items.get(("track", "own"))
        return item is not None and item[2].visible

    def statuses(self, st, s, key):
        """The gap in the track at the length of the window, what the readout calls a period, and Snap."""
        s.window = None
        s.play("frequency")
        self.press(key.SPACE)
        self.draw(2)
        one = 1 / (s.states * s.dt)
        assert self.gap() and "fitted" in self.canvas.words().values(), sorted(k for k in self.canvas.words().items() if k[0][0] == "track")
        for cycles, text in ((0.7, "fitted"), (2.4, "between native 2 and 3"), (3, "native 3 of")):
            s.value["frequency"] = cycles * one
            self.draw(2)
            assert text in wording.value_text(s, "frequency")[1] and any(text in t for t in self.canvas.words().values()), (cycles, text)
        s.value["frequency"] = 2.4 * one
        self.press(key.N)
        self.draw(2)
        assert s.snap and abs(s.selection()["frequency"]["value"] / one - 2) < 1e-6
        self.press(key.N)
        self.draw(1)
        assert not s.snap and abs(s.frequency() / one - 2.4) < 1e-6
        self.click("detrend")
        self.draw(2)
        assert not self.gap(), "without the fit the track begins at the length of the window"
        self.click("detrend")

    def beyond(self, st, s, key):
        """The cells of what a range leaves out, against the sums over the periods and the shares in the line above the plot."""
        one = 1 / (s.states * s.dt)
        s.spec_value = "power"
        s.chosen.update(time="reduce", frequency="x", latitude="y", longitude="reduce")
        s.settle()
        limits = []
        for ends in ((1.5 * one, 3.5 * one), (2.5 * one, 3.5 * one)):
            s.rng["frequency"] = list(ends)
            self.draw(3)
            assert np.isnan(st["lay"]["x"]["positions"][[0, -1]]).all() and len(st["unseen"]) == 2, st["unseen"]
            v = self.values(st, s)
            total = self.values(st, s, frequency=dict(role="reduce", op="sum"))
            self.log(f"{v.shape[1]} cells with those beyond add up to the sum of every period within "
                     f"{np.nanmax(np.abs(v.sum(axis=1) - total.ravel())) / np.nanmax(total):.2g} of the largest; shares {st['unseen']}")
            assert "not shown" in self.text("about", "about") and {"slower", "faster"} <= {t for _, t in display.ticks(st["lay"]["x"], 948)}
            limits.append(st["sweep"])
        for s.detrend in (False, True):            # the limits of one frame are of the range too, with a mean or without
            self.disp()["mode"], st["frame_lims"] = "frame", None
            self.draw(3)
            top = np.nanmax(self.values(st, s)[:, 1:-1])
            assert st["frame_lims"] and 0.8 < st["frame_lims"][1] / top < 1.01, (s.detrend, st["frame_lims"], top)
            self.disp()["mode"] = "sweep"
        s.detrend = False
        s.rng["frequency"] = s.full_ranges()["frequency"]
        self.draw(2)
        assert not st["unseen"] and "not shown" not in self.text("about", "about")
        s.rng["frequency"] = list(ends)            # back to a range: its shares again; and while limits wait, no old ones
        self.draw(3)
        assert len(st["unseen"]) == 2 and all(u[3] is not None for u in st["unseen"]), st["unseen"]
        s.rng["frequency"], st["sweep_due"] = [1.5 * one, 2.5 * one], float("inf")
        self.draw(2)
        assert [u[0] for u in st["unseen"]] == [1, s.states // 2 - 2] and st["unseen"][0][3] is None, st["unseen"]
        st["sweep_due"] = 0.0
        self.draw(3)
        assert st["unseen"][0][3] is not None
        s.rng["frequency"] = s.full_ranges()["frequency"]
        self.draw(2)

    def modes(self, st, s, key):
        """With mode j on an axis, the spectrum on the track and the shares of what a range leaves out are those with σ there: the
        squares of a column's modes add up to the mean of its square."""
        s.set_domain("grid")
        s.set_quantity("temperature" if s.info.fields else s.quantity)
        if s.no_modes():
            return
        one, found = 1 / (s.states * s.dt), []
        s.set_frequency(True)
        s.window, s.spec_value = None, "power"
        for modal in (False, True):
            s.set_modes(modal)
            s.chosen.update(time="reduce", frequency="slice", longitude="slice", latitude="x", vertical="y")
            s.settle()
            s.play("frequency")                    # it takes the track
            self.press(key.SPACE)
            assert s.track == "frequency" and s.playing is None
            st["dial"] = st["dial_key"] = None     # none left from the view before, and no wait for the next
            st["sweep_due"] = 0.0
            self.draw(4)
            assert st["dial"] is not None, f"no spectrum on the track, by {'mode' if modal else 'σ'}"
            v = st["dial"][1]
            s.chosen.update(frequency="x", latitude="slice")
            s.settle()
            s.rng["frequency"] = [1.5 * one, 3.5 * one]
            self.draw(4)
            assert len(st["unseen"]) == 2 and all(u[3] is not None for u in st["unseen"]), (modal, st["unseen"])
            found.append((v, np.array([u[3] for u in st["unseen"]])))
            s.rng["frequency"] = s.full_ranges()["frequency"]
        (level, left), (mode, gone) = found
        self.log(f"by mode against by σ: the spectrum on the track differs by {np.abs(mode - level).max() / level.max():.2g} of its largest, "
                 f"the shares {gone} of what a range leaves out by {np.abs(gone - left).max():.2g}")
        s.set_modes(False)
        s.set_frequency(False)
        self.draw(2)

    def senses(self, st, s, key):
        """East and west: what lies beyond a range of one sense and of both, and Snap to a period that travels west."""
        s.window = None
        s.set_domain("spectral")
        one = 1 / (s.states * s.dt)
        s.spec_value = "power"
        s.chosen.update(time="reduce", frequency="y", latitude="reduce", longitude="x")
        s.settle()
        for name, ends in (("both", (-3.5 * one, 3.5 * one)), ("east", (1.5 * one, 3.5 * one)), ("west", (-3.5 * one, -1.5 * one))):
            s.rng["frequency"] = list(ends)
            self.draw(4)
            assert np.isnan(st["lay"]["y"]["positions"][[0, -1]]).all() and not st["msg"], st["msg"]
            v, total, part = self.values(st, s), *(self.values(st, s, frequency=dict(role="reduce", op="sum", **sides)).ravel()
                                                   for sides in ({}, dict(first=ends[0], last=ends[1])))
            self.log(f"{name}: with what lies beyond, the sum of every period within {np.abs(v[0] + v[-1] + part - total).max() / total.max():.2g}; "
                     f"{wording.unseen_text(s, st['unseen'])}")
            self.look(f"beyond, {name}")
            self.shot(f"beyond-{name}")
        s.rng["frequency"] = s.full_ranges()["frequency"]
        s.chosen.update(frequency="slice", latitude="y")
        s.settle()
        s.value["frequency"], s.snap = -2.4 * one, True
        self.draw(2)
        assert abs(s.selection()["frequency"]["value"] / one + 2) < 1e-6, s.selection()["frequency"]
        s.snap = False
        s.set_domain("grid")
        s.value["frequency"] = 3 * one

    def signal(self, st, s, key):
        """The signal of a range: chosen with its button, against the saved state, played, along time, and back."""
        s.window = max(s.info.times.size // 4, 9)
        one = 1 / (s.states * s.dt)
        self.click("value:signal")             # time takes the place of frequency: here an axis, on a map the slice that plays
        self.draw(3)
        assert s.signal and s.role["time"] == "x" and s.role["frequency"] == "reduce", s.role
        self.click("value:amplitude")
        s.chosen.update(time="reduce", frequency="slice", latitude="y", longitude="x")
        s.settle()
        s.play("frequency")
        self.press(key.SPACE)
        self.click("value:signal")
        self.draw(3)
        assert s.signal and s.role["frequency"] == "reduce" and s.role["time"] == "slice" and s.track == "time", s.role
        s.chosen.update(latitude="y", longitude="x")
        s.value["time"] = s.info.times.size // 2
        s.settle()
        self.draw(3)
        plain = {k: v for k, v in s.selection().items() if k not in ("frequency", "value", "scale", "window")}
        want = st["eng"].fetch(st["eng"].evaluate(plain, st["lay"]["points"])[0]).astype(float)
        self.log(f"every period and the mean: the saved state within {np.nanmax(np.abs(self.values(st, s) - want)) / np.nanmax(np.abs(want)):.2g}")
        s.rng["frequency"] = [1.5 * one, 3.5 * one]
        self.draw(3)
        assert st["sweep"][0] < 0 < st["sweep"][1] and wording.range_text(s, "frequency") in self.text("header", "shown"), (st["sweep"], self.text("header", "shown"))
        self.look("signal, a map")
        self.play("time")
        self.draw(6, dt=0.05)
        self.press(key.SPACE)
        for t in (0, s.info.times.size - 1):       # a moment without a whole window about it: the nearest that has one, by its own day
            s.value["time"] = t
            self.draw(2)
            w = periods.windows(s.info.times, s.selection())
            assert wording.value_text(s, "time")[0] == s.clock.text(w.centres[0]), (wording.value_text(s, "time"), w.centres)
        self.click("r:time:x")
        self.draw(3)
        self.look("signal along time")
        assert not st["msg"], st["msg"]
        self.press(key.E, key.MOD_SHIFT)
        self.draw(2)
        assert s.spec_value == "amplitude", s.spec_value
        s.rng["frequency"] = s.full_ranges()["frequency"]

    # -- what it looks like --------------------------------------------------------------
    def views_of(self, st, s, key):
        point = dict(vertical="slice", latitude="slice", longitude="slice")
        flat = dict(vertical="slice", latitude="y", longitude="x")
        views = dict(map=dict(time="reduce", frequency="slice", **flat), sliding=dict(time="slice", frequency="slice", **flat),
                     band=dict(time="reduce", frequency="x", vertical="slice", latitude="y", longitude="reduce"),
                     spectrogram=dict(point, time="x", frequency="y"), history=dict(point, time="x", frequency="slice", latitude="y"),
                     series=dict(point, time="reduce", frequency="x"), value=dict(point, time="reduce", frequency="slice"))
        waves = dict(rows=dict(time="reduce", frequency="y", vertical="slice", latitude="reduce", longitude="x"),
                     degrees=dict(time="reduce", frequency="slice", vertical="slice", latitude="x", longitude="reduce"))
        external = not s.info.fields
        s.set_domain("spectral")
        spectral = set() if external else {q.id for q in s.quantities()}
        s.set_domain("grid")
        long, short = None, max(s.info.times.size // 4, 8)
        for k in self.quantities():
            self.click(k)
            if st["msg"]:
                continue
            s.set_frequency(True)
            if not s.periodic:
                self.look(f"{k} has no frequencies")
                assert s.no_periods(), k
                continue
            if not external or k[2:] == TWINS["u"]:      # a range, with what it leaves out and as a signal
                for name, roles, value in (("band", views["band"], "power"), ("series", views["series"], "power"),
                                           ("signal", dict(flat, time="slice", frequency="reduce"), "signal"),
                                           ("signal in time", dict(point, time="x", frequency="reduce"), "signal")):
                    s.spec_value, s.window = value, None if value == "power" else short
                    s.chosen.update(roles)
                    s.settle()
                    f = periods.frequencies(s.states, s.dt, detrend=True)
                    s.rng["frequency"] = [f[1], f[2]]
                    self.press(key.F1)
                    self.look(f"{k} {name} {value} of a range")
                    assert value != "signal" or s.signal and not st["msg"], (k, name, s.role, st["msg"])
                s.rng["frequency"], s.spec_value = s.full_ranges()["frequency"], "amplitude"
            for domain, some, values in (("grid", views, ("amplitude", "power", "coherence")),
                                         ("spectral", waves, ("power", "amplitude")), ("parallels", waves, ("power", "amplitude"))):
                if domain == "spectral" and k[2:] not in spectral or domain == "parallels" and k[2:] not in ("zeta", "u", "kinetic_energy")[:3 * bool(s.archive.fields)]:
                    continue
                assert not s.set_domain(domain)
                for name, roles in some.items():
                    if name in ("spectrogram", "history", "sliding") and k[2:] not in ("zeta", "kinetic_energy", "surface_temperature", "u"[:external]):
                        continue                   # their limits take many transforms, their texts are the same
                    for n, value in enumerate(values):       # each value once, with one or several windows
                        s.chosen.update(roles)
                        s.op.update(longitude="mean", vertical="mean", latitude="mean")
                        s.window, s.spec_value = (long, short)[n % 2], value
                        s.settle()
                        self.press(key.F1)
                        self.look(f"{k} {domain} {name} {value} window {s.window}")
            s.set_domain("grid")
            if k[2:] in ("temperature", "u") and not s.no_modes():     # by vertical mode
                s.set_modes(True)
                for name, roles in (("map", views["map"]), ("mode x frequency", dict(point, vertical="y", frequency="x", time="reduce")),
                                    ("latitude x mode", dict(flat, longitude="slice", latitude="x", vertical="y", frequency="slice", time="reduce"))):
                    for value in ("amplitude", "power", "coherence", "signal"):
                        s.chosen.update(roles)
                        s.op.update(longitude="mean", vertical="mean", latitude="mean")
                        s.window, s.spec_value = None if value in ("amplitude", "power") else short, value
                        s.settle()
                        self.press(key.F1)
                        self.look(f"{k} modes {name} {value}")
                s.set_modes(False)
                s.set_frequency(True)
            for kind in s.vertical_choices()[1:] if k[2:] in ("temperature", "u") else ():
                self.draw(2, dt=0.05)              # it is not taken while a frame is late
                self.click("vertical:" + kind)
                assert s.info.vertical == kind, st["msg"]
                for n, name in enumerate(("map", "band", "series")):
                    for value in ("amplitude", "power", "coherence"):
                        s.chosen.update(views[name])
                        s.op.update(longitude="mean", latitude="mean")
                        s.window, s.spec_value = None if value != "coherence" else short, value
                        s.settle()
                        self.press(key.F1)
                        self.look(f"{k} on {kind} {name} {value}")
                self.click("vertical:σ")
            s.set_frequency(False)
        s.set_quantity(TWINS["u"] if external else "zeta")
        s.set_frequency(True)
        self.menus("frequency")
        for tag in (True, False):
            self.press(key.H)
            self.look(f"shortcuts {tag}")
        for c in s.role:
            for b in ("mean", "sum", "min", "x", "slice"):
                if s.role[c] != "none" and (b != "sum" or c == "frequency"):
                    self.click(f"r:{c}:{b}")
                    self.look(f"r:{c}:{b}")
        for k in (key.E, key.E, key.E, key.W, key.P, key.K, key.O):
            self.press(k)
            self.look(f"key {k}")


class Beside(Drive):
    """Several runs one after the other, as with the arrow buttons: the spectrum of the zonal wind by latitude and the map
    at one period. Each opens at the pressure, place and period of the one before; what it shows is printed."""
    def checks(self, st, s, key):
        external, count = s.archive.solver == SOLVER, len(self.infos)
        s.set_quantity(TWINS["u"] if external else "u")
        self.draw(2)
        if not external:
            self.click("vertical:pressure")
        want = 25000.0
        s.set_pressure(want)
        self.press(key.F)
        for n in range(count + 1):            # once round, back to the first
            if n:
                self.click("arch_next")
            s = st["state"]
            self.draw(3)
            lv = s.info.full_levels * (100.0 if s.info.vertical == "level" else 1.0)
            taken = s.pressure() if s.info.vertical != "level" else lv[np.abs(lv - s.pressure()).argmin()]
            assert s.periodic and abs(s.pressure() / want - 1) < 1e-3, (s.archive.label, s.pressure())
            f, v = st["dial"]
            self.log(f"{s.archive.label}: {s.q.name} near {taken / 100:.0f} hPa, period on the track {s.clock.length(1 / s.frequency())}; "
                     f"most variance per octave at {s.clock.length(1 / f[v.argmax()])}")
            for name, roles in (("band", dict(frequency="x", latitude="y", longitude="reduce")),
                                ("map", dict(frequency="slice", latitude="y", longitude="x"))):
                s.chosen.update(time="reduce", vertical="slice", **roles)
                s.settle()
                s.spec_value = "power" if name == "band" else "amplitude"
                self.draw(3)
                self.shot(f"{n}-{s.archive.root.stem}-{name}")

    def lines(self, *_):
        """Only the runs in turn."""

    drags = focus = late = switch = lines


def run(infos, options, log=print, shots=None, part=""):
    from tropoi.representation.visual.gpu_viewer import window
    if len(infos) > 1:
        beside = Beside(log, shots)
        beside.infos = infos
        window.run(infos, options, drive=beside)
    else:
        window.run(infos, options, drive=Waves(log, shots, part))
