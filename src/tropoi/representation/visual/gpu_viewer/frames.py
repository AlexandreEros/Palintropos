"""The frames of the window: what the selection shows, computed on the GPU into host buffers.

``submit`` starts a frame and returns at once; its pixels, limits and label anchors arrive in one of
two page-locked host buffers when its event completes (CUDA-OpenGL interop is unavailable under
WSL2). Frame N + 1 is computed while frame N is drawn.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import cupy as cp
import numpy as np

from . import cascade, contours, display, overlays, periods, theme
from .archive import GpuArchive
from .catalog import COORDINATES, QUANTITIES, SelectionError, coordinates, waves
from .engine import Engine, fmax_reduce, fmin_reduce, write_png
from .surfaces import SURFACES, surface, typical_heights, typical_ps
from .theme import ACCENT, BACKGROUND, DIVERGENT, FAINT, GROUND, MAPS, MASKED, PALE, PAPER, PLOT, VOID, colour_map, pixel

DECADES = 5                    # of power or amplitude shown on a log scale of frequencies or of waves round parallels, below the largest
SWEEP_SAMPLES = 16_000_000     # samples a line's exact sweep may evaluate at once


def options(sel):
    """What a selection holds besides the quantity and its coordinates (weighting, band, ...):
    part of every cache key that depends on the selection."""
    return tuple(sorted((k, repr(v)) for k, v in sel.items() if k != "quantity" and k not in COORDINATES))


def colours(quantity, signed, spectral=False) -> str:
    """The map of a quantity's values (theme.colour_map): of power, of values about zero, or its own."""
    return "power" if spectral else "signed" if signed else QUANTITIES[quantity].colours


def alone(sel, s):
    """A slice of frequency whose limits are its own: the mean, and a magnitude slower than two cycles in the window, which is what
    the amplitude would be at that period. Either can be far larger than the oscillations the window tells apart."""
    f = sel["frequency"].get("value") if "frequency" in sel else None
    return f is not None and (f == 0 or sel["value"] == "amplitude" and not s.detrend and abs(f) * s.states * s.dt < 2 - 1e-9)


class Frames:
    """Frames of ``pw`` x ``ph`` pixels of the session ``st`` (its state, engine and line layer)."""

    def __init__(self, st, controls, pw, ph):
        self.st, self.controls, self.pw, self.ph = st, controls, pw, ph
        self.luts = {}                         # (theme, map) -> its table on the GPU
        for name in {theme.current(), PAPER}:
            with theme.using(name):
                self.luts.update({(name, k): cp.asarray(colour_map(k)) for k in MAPS})
        self.plot = None                       # what tidy last ran for
        self.resize(pw, ph)

    def resize(self, pw, ph):
        """Frames of another size from now on; none may be under way."""
        self.pw, self.ph = pw, ph
        self.kept = {}                         # the last picture of the flux through the run
        self.rgba = cp.empty((ph, pw), dtype=cp.uint32)
        self.sheet = cp.empty(contours.sheet_shape(pw, ph), dtype=cp.int32)      # the contour labels
        px = ph * pw * 4
        self.pinned = [cp.cuda.alloc_pinned_memory(px + 16 + self.sheet.nbytes) for _ in range(2)]

        def view(dtype, shape, offset):
            return [np.frombuffer(p, dtype, int(np.prod(shape)), offset=offset).reshape(shape) for p in self.pinned]

        self.hosts = view(np.uint32, (ph, pw), 0)
        self.host_lims = view(np.float32, (4,), px)
        self.host_sheets = view(np.int32, self.sheet.shape, px + 16)

    def layout_for(self, sel):
        st, pw, ph = self.st, self.pw, self.ph
        scale = dict(sigma_scale=st["state"].sigma_scale, wave_scale=st["state"].wave_scale)
        key = (sel["quantity"], pw, ph, *scale.values(), options(sel), st["state"].info.vertical) + tuple(
            (c, sel[c]["role"], sel[c].get("first"), sel[c].get("last"), sel[c].get("op")) for c in coordinates(sel))
        if key != st["layout_key"]:
            lay = display.build(st["state"].info, sel, pw, ph, **scale)
            for k in ("ix", "iy"):
                if k in lay:
                    lay[k + "_d"] = cp.asarray(lay[k])
            for k in ("bx", "by", "line"):
                if k in lay:
                    lay[k + "_d"] = [cp.asarray(a) for a in lay[k]]
            if "smooth" in lay:
                lay["smooth_d"] = [[cp.asarray(a) for a in b] for b in lay["smooth"]]
            cp.cuda.get_current_stream().synchronize()          # the engine's stream, which reads them, does not wait for this one
            why = display.crowded(st["state"].info, sel, lay, pw, ph)
            if why:
                raise SelectionError(why)
            lay["panels"] = cascade.panels(sel, ph)
            lay["nowhere"] = self.nowhere(lay)
            lay["cascade"] = "flux" in lay["panels"]
            if lay["cascade"]:
                lay["cells"] = display.pixel_map(lay["x"], pw)
            st["lay"], st["layout_key"] = lay, key
            plot = (sel["quantity"], st["state"].info.vertical, tuple((c, sel[c]["role"]) for c in coordinates(sel)))
            if plot != self.plot:              # not while a range or the band is dragged
                self.plot = plot
                self.tidy()
        return st["lay"]

    def tidy(self):
        """At a change of quantity, roles or vertical coordinate: give the card back what the last plots
        no longer use. CuPy's pool keeps every freed block, and other plots seldom ask for the same sizes.
        On a card short of memory the engine's intermediates go too: computing them again takes milliseconds, moving them seconds."""
        if self.st["card"].short():
            self.st["eng"].memo.clear()
        cp.get_default_memory_pool().free_all_blocks()

    def sweep_limits(self, sel, active):
        """Limits over the moving coordinate's range, host sync: a coarse sample of its values for
        a field; for a line every saved state or level (or pixel samples), where affordable."""
        eng, s = self.st["eng"], self.st["state"]
        info = s.info
        if sel.get("value") == "coherence":
            return 0.0, 1.0
        if "frequency" in sel:                 # nor is a sum of many periods an oscillation
            sel = {**sel, "frequency": {k: v for k, v in sel["frequency"].items() if k != "beyond"}}
        cs = coordinates(sel)
        mean = "frequency" in sel and sel["frequency"].get("value") == 0
        if "frequency" in sel and periods.windows(info.times, sel).f.any():      # limits are those of the oscillations: a
            # mean can be far larger, and has them only where it is alone
            sel = {**sel, "frequency": {**sel["frequency"], "least": 0.5}}
        least = 2 if sel.get("value") == "amplitude" and not s.detrend else 0.5        # see alone
        active = None if active is None or active == "frequency" and alone(sel, s) else s.coord(active)
        roles = [sel[c]["role"] for c in cs]
        free = next((a for a in ("y", "x") if a not in roles), None)
        runs = None
        if active is not None and free is not None and not (active == "time" and s.periodic and s.states >= s.span):
            ss = dict(sel)
            ss[active] = dict(role=free, first=0, last=info.times.size - 1) if active == "time" else dict(role=free)
            if active == "frequency":
                ss[active]["least"] = least
            if active == "vertical" and info.vertical in SURFACES:
                ss[active] = dict(role=free, along=info.vertical)
            lay = display.build(info, ss, 240, 240, budget=2_000_000)
            n = 1
            for c in cs:
                if ss[c]["role"] == "reduce" and c != "frequency":
                    n *= display.expanded_count(info, ss, c, s.q)
            for a in ("x", "y"):
                n *= lay[a]["positions"].size if lay[a] is not None else 1
            if n <= SWEEP_SAMPLES:
                runs = [ss]
        if runs is None:
            lay = display.build(info, sel, 96, 64, budget=2_000_000)
            runs = [sel]
            if active is not None:
                k = 48 if active == "frequency" else 12       # a resonance is narrow
                f = (np.arange(k) + 0.5) / k
                part = dict(time=lambda: [dict(index=float(round(x * (info.times.size - 1)))) for x in f],
                            vertical=lambda: [{info.vertical: s.at_frac("vertical", x)} for x in f]
                            if info.vertical in SURFACES else
                            [dict(sigma=float(info.full_levels[int(k)])) if info.staggered else dict(level=int(k))
                             for k in np.unique(np.linspace(0, info.nlev - 1, 12).round())],
                            frequency=lambda: [dict(value=s.at_frac("frequency", x, mean=False)) for x in f],
                            latitude=lambda: [dict(value=-90 + 180 * x) for x in f],
                            longitude=lambda: [dict(value=-180 + 360 * x) for x in f],
                            degree=lambda: [dict(value=int(k)) for k in range(info.l_max + 1)],
                            order=lambda: [dict(value=int(k)) for k in range(info.l_max + 1)])[active]()
                if active == "frequency":
                    part = [v for v in part if abs(v["value"]) * s.states * s.dt >= least]
                runs = [{**sel, active: dict(role="fixed", **v)} for v in part]
        vals = []
        for ss in runs:
            v, _ = eng.evaluate(ss, lay["points"])
            if waves(ss) and ss.get("value") == "amplitude":
                v = v[0]                       # magnitude: what the limits scale
            part = ss["order"] if s.domain == "parallels" else dict(role="")    # the waves m > 0: a mean round the parallel, of a
            moving = v[..., 1:] if part["role"] == "x" else v[1:] if part["role"] == "y" else v      # temperature, can be far larger
            if active == "order" and part.get("value") == 0:
                moving = v * cp.nan
            with eng.stream:                   # same stream as the values (non-blocking)
                vals.append(cp.stack([fmin_reduce(v), fmax_reduce(v), fmax_reduce(moving)]))
        with eng.stream:
            mm = cp.stack(vals)
        mm = eng.fetch(mm)
        if np.isnan(mm).all():
            return None
        lo, hi = float(np.nanmin(mm[:, 0])), float(np.nanmax(mm[:, 1]))
        if s.spec_log and (s.periodic or s.domain == "parallels"):      # the slow drift and the fastest noise are many
            # decades apart, and so are an order at the equator and near a pole, where it goes as the cosine to the power m
            most = float(np.nanmax(mm[:, 2])) if np.isfinite(mm[:, 2]).any() else hi
            lo = max(lo, (most if most > -30 else hi) - DECADES)
        elif s.periodic and s.waves and not mean:  # magnitudes and shares: from none
            lo = 0.0
        if s.signed and free is None:              # colours: zero at the centre
            a = max(abs(lo), abs(hi))
            lo, hi = -a, a
        return (lo, hi) if np.isfinite(lo) and np.isfinite(hi) else None

    def limits_for(self, sel, now):
        """Those of the saved states where the run is rebuilt from fewer frequencies, so the two compare, but for a frame's own. sweep: limits over the whole range of the slice on the track, recomputed when the
        perspective changes (at once) or another slice's value changes (debounced)."""
        st = self.st
        s, d = st["state"], self.controls.disp()
        if d["mode"] == "frame":                   # of the oscillations shown, where the mean or hidden power has a cell beside them
            f = sel.get("frequency", {})
            beside = f.get("role") in ("x", "y") and (periods.has_mean(sel) or "beyond" in f) or s.domain == "parallels" and s.spec_log
            if not beside:
                return None
            key = repr((st["archive"], s.info.vertical, sorted((k, repr(v)) for k, v in sel.items())))
            if key != st.get("frame_key"):
                st["frame_lims"], st["frame_key"] = self.sweep_limits(sel, None), key
            return st["frame_lims"]
        if d["mode"] == "manual":
            return d["manual"]
        sel = {k: v for k, v in sel.items() if k != "kept"}
        active = s.track
        if active is None and not s.waves and not s.periodic:       # nothing moves: the frame is the whole range, and exact
            return None
        cs = coordinates(sel)
        persp = (st["archive"], sel["quantity"], active, options(sel), s.info.vertical) + tuple(
            (c, sel[c]["role"], sel[c].get("op"), sel[c].get("first"), sel[c].get("last"),
             repr(sel[c]["value"]) if c == "frequency" == active and alone(sel, s) else "") for c in cs)
        vals = tuple((sel[c].get("index"), sel[c].get("sigma"), sel[c].get("level"), sel[c].get("pressure"),
                      sel[c].get("height"), sel[c].get("value"))
                     for c in cs if c != (None if active is None else s.coord(active)))
        if persp != st["sweep_key"] or (vals != st.get("sweep_vals") and now >= st["sweep_due"]):
            st["sweep"] = self.sweep_limits(sel, active)
            st["sweep_key"], st["sweep_vals"] = persp, vals
        return st["sweep"]

    def dial(self, sel, now):
        """Leave in ``st["dial"]`` the spectrum of what is plotted, (frequencies, power times frequency), for the
        track of a slice of frequency; None where there is none. Coordinates on the plot are averaged or summed,
        slices stay. Over a logarithmic scale of frequency, equal areas are equal variances, up to periods of half a window."""
        st, s = self.st, self.st["state"]
        if s.track != "frequency":
            return

        ss = {**{k: v for k, v in sel.items() if k != "reference"}, **{c: self.summed(sel[c], c) for c in coordinates(sel)},
              "value": "power", "scale": "linear", "frequency": dict(role="x", least=0.5)}
        key = repr((st["archive"], s.info.vertical, sorted((k, repr(v)) for k, v in ss.items())))
        if key != st.get("dial_key") and now >= st["sweep_due"]:
            st["dial_key"], st["dial"] = key, None
            samples = math.prod(display.expanded_count(s.info, ss, c, s.q) for c in coordinates(ss)[2:])
            if not s.q.linear and samples * s.info.times.size > SWEEP_SAMPLES:
                return
            try:
                v, plan = st["eng"].evaluate(ss)
                st["dial"] = plan.windows.f, st["eng"].fetch(v).astype(np.float64) * np.abs(plan.windows.f)
            except SelectionError:             # no mean over a surface, or a grid without weights
                pass

    def unseen(self, sel, now):
        """Leave in ``st["unseen"]`` what the range of an axis of frequency leaves out of the power: for the periods below and
        above it, (their number, the furthest from the range, "slower" or "faster", share of the variance); None where nothing is."""
        st, s = self.st, self.st["state"]
        if "beyond" not in sel.get("frequency", ()):
            st["unseen"] = st["unseen_key"] = None
            return
        ss = {**{c: self.summed(sel[c], c) if c in coordinates(sel) else sel[c] for c in sel}, "scale": "linear"}
        key = repr((st["archive"], s.info.vertical, sorted((k, repr(v)) for k, v in ss.items())))
        if key == st.get("unseen_key"):
            return
        hidden = periods.windows(s.info.times, sel).hidden
        found = [(p, end, side) for p, end, side in zip(hidden, (0, -1), ("slower", "faster")) if p.size]
        st["unseen"] = [(p.size, p[end], side, None) for p, end, side in found]
        if now < st["sweep_due"]:              # the shares wait, and none of the range before stay meanwhile
            return
        st["unseen_key"] = key
        samples = math.prod(display.expanded_count(s.info, ss, c, s.q) for c in coordinates(ss)[2:])
        if not st["unseen"] or not s.q.linear and samples * s.info.times.size > SWEEP_SAMPLES:
            return
        try:
            total, *part = (float(st["eng"].fetch(st["eng"].evaluate({**ss, "frequency": dict(role="reduce", op="sum", **ends)})[0]).ravel()[0])
                            for ends in ({}, *(dict(first=p[0], last=p[-1]) for p, *_ in found)))
        except SelectionError:                 # no mean over a surface, or a grid without weights
            return
        if total > 0:
            st["unseen"] = [(p.size, p[end], side, v / total) for (p, end, side), v in zip(found, part)]

    @staticmethod
    def summed(part, c):
        """The coordinate ``c`` of a selection of power without its axis: its mean, or its sum over degree or order."""
        if part["role"] in ("x", "y"):
            return dict(role="reduce", op="mean" if c not in ("degree", "order") else "sum",
                        **{k: v for k, v in part.items() if k in ("first", "last")})
        return part

    def nowhere(self, lay):
        """The pixels of a picture by degree and order where m > n: no coefficient, masked or not."""
        n, m = (next((a for a in ("x", "y") if lay[a] and lay[a]["coordinate"] == c), None) for c in ("degree", "order"))
        if n is None or m is None or lay["phase"]:
            return None
        shape = dict(x=(None, slice(None)), y=(slice(None), None))
        return cp.asarray(lay["i" + m][shape[m]] > lay["i" + n][shape[n]])

    def earlier(self, sel) -> list:
        """The saved states of each earlier line behind the energy of the selection."""
        s, info = self.st["state"], self.st["state"].info
        if sel["time"]["role"] != "fixed":
            return []
        spec = self.st["earlier"]
        return spec.groups(info.times, int(round(sel["time"]["index"])), spec.spacing(s.clock, s.dt))

    def behind(self, sel, lay):
        """The lines behind the energy by degree: those of earlier times, and the divergent part."""
        eng, info, out = self.st["eng"], self.st["state"].info, []
        if not lay["cascade"]:
            return out
        groups = self.earlier(sel)
        if groups:
            first, last = groups[0][0], groups[-1][-1]
            mean, log = self.st["earlier"].mean, lay["log"]
            part = {**sel, "time": dict(role="y", first=first, last=last)}
            table, _ = eng.evaluate({**part, "scale": "linear"} if mean else part, {})
            with eng.stream:
                for group in groups:           # the mean of the energies, not of their logarithms
                    line = table[group[0] - first:group[-1] - first + 1].mean(axis=0) if mean else table[group[0] - first]
                    out.append((cp.log10(line) if mean and log else line, pixel(FAINT)))
        if "delta" in info.fields:
            part, _ = eng.evaluate({**sel, "spectrum": "divergent_energy"}, {},
                                   interpolate_time=self.controls.blending())
            out.append((part, pixel(DIVERGENT)))
        return out

    def submit(self, slot, now):
        """Start computing the selection shown and its copy into host buffer ``slot``; None when the
        engine refuses it (``msg`` says why)."""
        st, rgba, disp = self.st, self.rgba, self.controls.disp
        blend = self.controls.blending()
        s, eng = st["state"], st["eng"]
        sel = s.selection()
        try:
            lay = self.layout_for(sel)
            lims = self.limits_for(sel, now)
            self.dial(sel, now)
            self.unseen(sel, now)
            vals, plan = eng.evaluate(sel, lay["points"], interpolate_time=blend)
            phase = lay["phase"]
            which = st["line_of"]
            lined = st["lines"] and not overlays.refusal(s.quantity, sel, which, s.archive)
            if s.waves and s.spec_value != "power" and not phase:
                vals = vals[0]                 # a line or a value: the magnitude
            contour = st["style"] == "contours" and lay["kind"] == "field" and not phase
            signed = s.signed
            name = colours(s.quantity, signed, s.waves)
            lut, lut_h = self.luts[theme.current(), name], colour_map(name)
            if signed and lims is not None and lims[0] != -lims[1] and lay["kind"] == "field":
                if st.get("centred", (None,))[0] != (theme.current(), *lims):
                    h = contours.centred(lut_h, *lims)
                    st["centred"] = ((theme.current(), *lims), h, cp.asarray(h))
                _, lut_h, lut = st["centred"]
            if phase:
                eng.present_phase(vals, lay["ix_d"], lay["iy_d"], rgba, self.luts[theme.current(), "argument"], pixel(PALE), limits=lims, nan_rgba=pixel(MASKED))
            elif contour:
                eng.present_contours(vals, lay["bx_d"], lay["by_d"], rgba, None if lined else self.sheet, lut=lut,
                                     limits=lims, signed=signed, interval=disp()["step"], nan_rgba=pixel(MASKED))
            elif lay["kind"] == "field" and st["smooth"] and "smooth" in lay:
                eng.present_smooth(vals, *lay["smooth_d"], rgba, lut=lut, limits=lims, signed=signed, nan_rgba=pixel(MASKED))
            elif lay["kind"] == "field":
                eng.present(vals, lay["ix_d"], lay["iy_d"], rgba, lut=lut, limits=lims, signed=signed, nan_rgba=pixel(MASKED))
            elif lay["kind"] == "line":
                part, behind, earlier = rgba, self.behind(sel, lay), len(self.earlier(sel)) if lay["cascade"] else 0
                if lay["panels"]:
                    top, h = lay["panels"]["values"]
                    part = rgba[self.ph - top - h:self.ph - top]
                    with eng.stream:
                        rgba[...] = pixel(BACKGROUND)
                eng.present_line(vals, lay["line_d"], part, profile=lay["y"] is not None, dots=lay["dots"],
                                 limits=lims, signed=signed, exact_limits=disp()["mode"] == "manual",
                                 back=pixel(PLOT), ink=pixel(ACCENT), behind=behind, apart=lay["apart"], rest=lay["rest"])
            else:
                eng.present_value(vals, rgba, back=pixel(PLOT))
            if surface(sel) and lay["kind"] == "field" and not s.waves and not s.periodic:
                eng.present_ground(vals, lay["ix_d"], lay["iy_d"], rgba, pixel(GROUND))
            if lay["nowhere"] is not None:
                with eng.stream:
                    cp.putmask(rgba, lay["nowhere"], cp.uint32(pixel(VOID)))
            earlier = earlier if lay["kind"] == "line" else 0
            legend, line_step = "", None
            if lined:                          # one set of labels: the lines', where they have them
                legend, line_step = st["layer"].draw(sel, lay, vals, rgba, self.sheet, blend, st["dt"], which)
            if line_step or contour and not lined:
                self.sheet.get(stream=eng.stream, out=self.host_sheets[slot], blocking=False)
            rgba.get(stream=eng.stream, out=self.hosts[slot], blocking=False)
            eng.lim.get(stream=eng.stream, out=self.host_lims[slot], blocking=False)
            ev = eng.stream.record()
            flux = st["flux"].at(plan, s.fewer, s.ranking) if lay["cascade"] else None
        except SelectionError as err:
            st["msg"] = str(err)
            return None
        return dict(ev=ev, slot=slot, plan=plan, lay=lay, sel=sel, submitted=time.perf_counter(),
                    contour=contour, lut=lut_h, step=disp()["step"], legend=legend, line_step=line_step, lined=lined,
                    flux=flux, earlier=earlier)

    def label(self, fr, lims, e):
        """Write the contour labels of the finished frame ``fr`` into its host buffer; the bands' are
        in units of 10^e, the lines' in the unit of their legend."""
        if fr["line_step"]:
            contours.stamp(self.hosts[fr["slot"]], self.host_sheets[fr["slot"]], fr["line_step"])
        elif fr["contour"] and not fr["lined"]:
            contours.stamp(self.hosts[fr["slot"]], self.host_sheets[fr["slot"]], lims[2], e)
        elif fr["flux"]:
            cascade.paint(self.hosts[fr["slot"]], fr, lims, self.st["state"].info, self.kept)


@theme.using(PAPER)
def render_png(info, sel, out, layout="strided", size=(948, 474), sigma_scale="linear", contour=False,
               limits=None, interval=None, smooth=False):
    """Headless: one selection to a PNG in the colours of saved images (plot area only, no axes or colour bar)."""
    arch = GpuArchive(info)
    eng = Engine(arch, layout=layout)
    pw, ph = size
    view = info.on(QUANTITIES[sel["quantity"]])
    if kind := surface(sel):
        view = info.on_surfaces(kind, typical_ps(*eng.log_ps()[:2]) if kind == "pressure" else
                                typical_heights(*eng.level_geopotential()[:2], info.gravity))
    lay = display.build(view, sel, pw, ph, sigma_scale=sigma_scale)
    vals, plan = eng.evaluate(sel, lay["points"])
    signed, dev = plan.q.signed or "anomaly" in sel, lambda k: [cp.asarray(a) for a in lay[k]]
    rgba = cp.empty((ph, pw), dtype=cp.uint32)
    sheet = cp.empty(contours.sheet_shape(pw, ph), dtype=cp.int32)
    lut_h = colour_map(colours(sel["quantity"], signed, waves(sel)))
    if signed and not waves(sel) and limits is not None:
        lut_h = contours.centred(lut_h, *limits)
    lut = cp.asarray(lut_h)
    contour = contour and lay["kind"] == "field" and not lay["phase"]
    signed = signed and not waves(sel)
    if waves(sel) and sel.get("value", "power") != "power" and not lay["phase"]:
        vals = vals[0]
    if lay["phase"]:
        eng.present_phase(vals, cp.asarray(lay["ix"]), cp.asarray(lay["iy"]), rgba, cp.asarray(colour_map("argument")), pixel(PALE), limits=limits, nan_rgba=pixel(MASKED))
    elif contour:
        eng.present_contours(vals, dev("bx"), dev("by"), rgba, sheet, lut=lut, limits=limits, signed=signed,
                             interval=interval, nan_rgba=pixel(MASKED))
    elif lay["kind"] == "field" and smooth and "smooth" in lay:
        eng.present_smooth(vals, *[[cp.asarray(a) for a in b] for b in lay["smooth"]], rgba, lut=lut, limits=limits,
                           signed=signed, nan_rgba=pixel(MASKED))
    elif lay["kind"] == "field":
        eng.present(vals, cp.asarray(lay["ix"]), cp.asarray(lay["iy"]), rgba, lut=lut, limits=limits, signed=signed, nan_rgba=pixel(MASKED))
    elif lay["kind"] == "line":
        eng.present_line(vals, dev("line"), rgba, profile=lay["y"] is not None, dots=lay["dots"], limits=limits,
                         signed=signed, exact_limits=limits is not None, back=pixel(PLOT), ink=pixel(ACCENT),
                         apart=lay["apart"], rest=lay["rest"])
    else:
        eng.present_value(vals, rgba, back=pixel(PLOT))
    if kind and lay["kind"] == "field":
        eng.present_ground(vals, cp.asarray(lay["ix"]), cp.asarray(lay["iy"]), rgba, pixel(GROUND))
    host, lims = eng.fetch(rgba), eng.fetch(eng.lim)
    if lay["kind"] == "value":
        print(f"value {float(lims[0]):.7g} {plan.q.units} (no plot axis: nothing drawn)")
        return None
    if contour:
        contours.stamp(host, eng.fetch(sheet), lims[2])
    name = Path(out) / f"png-{sel['quantity']}-{time.time_ns() // 1_000_000}.png"
    write_png(name, host)
    print("wrote", name, "limits", [float(v) for v in lims[:2]],
          *(["interval", float(f"{lims[2]:.6g}")] if contour else []))
    return name


__all__ = ["Frames", "render_png", "colours", "options", "SWEEP_SAMPLES"]
