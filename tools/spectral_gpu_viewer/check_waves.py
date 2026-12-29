"""Temporal frequency in the live window: its keys, sliders and clicks, the values on screen against the engine's, and
no text cut off or on another for every quantity and kind of plot (``run.sh waves``)."""
from __future__ import annotations

import numpy as np

from check_window import Drive, Texts
from tropoi.representation.visual.gpu_viewer.catalog import QUANTITIES, TWINS
from tropoi.representation.visual.gpu_viewer.external import SOLVER
from tropoi.representation.visual.gpu_viewer.pieces import brief

DAY = 86400.0


class Waves(Texts):
    def every(self, st, s, key):
        self.interact(st, s, key)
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
        for q in QUANTITIES.values():              # titles, also of what this run has not saved
            for tail in ("power of its oscillations", "amplitude of its oscillations", "coherence with 89.5°S 179°W"):
                self.canvas.text("probe", 0, 0, f"{q.name}: {tail}", 13, bold=True, room=self.at.controls(s)["lines"].x
                                 - self.at.plot.x - 60, brief=brief(f"{q.name}: {tail}"))
                cut = {k: v for k, v in self.canvas.cut.items() if k[1] == "probe"}
                assert not cut, cut
        self.canvas.text("probe", 0, 0, "")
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
        self.log(f"the spectrum on the track peaks at {1 / f[k] / 86400:.3g} days; the map there has {mean / v[k]:.4f} of it")

        for f0, f1 in ((0.2, 0.8), (0.9, 0.5)):    # the track follows the pointer
            self.slide("track", f0, f1)
            self.draw(1)
            assert abs(s.frac("frequency") - f1) < 0.02
        self.play("frequency")
        at = s.frequency()
        self.draw(6, dt=0.05)
        assert s.playing == "frequency" and s.frequency() != at
        self.press(key.SPACE)
        assert s.playing is None

        self.slide("track", 0.5, 0.0)              # the mean, at the end of the track, against the time mean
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
        for k in [k for k in self.at.controls(s) if k.startswith("q:")]:
            self.click(k)
            if st["msg"]:
                continue
            s.set_frequency(True)
            if not s.periodic:
                self.look(f"{k} has no frequencies")
                assert s.no_periods(), k
                continue
            for domain, some, values in (("grid", views, ("amplitude", "power", "coherence")),
                                         ("spectral", waves, ("power", "amplitude"))):
                if domain == "spectral" and k[2:] not in spectral:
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
        for tag in (True, False):
            self.press(key.H)
            self.look(f"shortcuts {tag}")
        for c in s.role:
            for b in ("mean", "sum", "min", "x", "slice"):
                if f"r:{c}:{b}" in self.at.controls(s):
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
            self.log(f"{s.archive.label}: {s.q.name} near {taken / 100:.0f} hPa, period on the track {1 / s.frequency() / DAY:.3g} days; "
                     f"most variance per octave at {1 / f[v.argmax()] / DAY:.3g} days")
            for name, roles in (("band", dict(frequency="x", latitude="y", longitude="reduce")),
                                ("map", dict(frequency="slice", latitude="y", longitude="x"))):
                s.chosen.update(time="reduce", vertical="slice", **roles)
                s.settle()
                s.spec_value = "power" if name == "band" else "amplitude"
                self.draw(3)
                self.shot(f"{n}-{s.archive.root.stem}-{name}")

    def lines(self, *_):
        """Only the runs in turn."""

    drags = late = switch = lines


def run(infos, options, log=print, shots=None):
    from tropoi.representation.visual.gpu_viewer import window
    if len(infos) > 1:
        beside = Beside(log, shots)
        beside.infos = infos
        window.run(infos, options, drive=beside)
    else:
        window.run(infos, options, drive=Waves(log))
