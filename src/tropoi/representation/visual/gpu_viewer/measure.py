"""Frame times of the window: ``--measure`` plays a list of perspectives and times each."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .state import here

#: Perspectives the window measurement plays through (role assignments + what moves).
WINDOW_PERSPECTIVES = {
    "map_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"), "temperature", "time"),
    "vorticity_map_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"), "zeta", "time"),
    "divergence_map_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"), "delta", "time"),
    "wind_speed_map_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"), "wind_speed", "time"),
    "wind_speed_map_play_sigma": (dict(time="slice", vertical="slice", latitude="y", longitude="x"),
                                  "wind_speed", "vertical"),
    "geopotential_map_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"),
                                   "geopotential", "time"),
    "ln_ps_map_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"), "ln_ps", "time"),
    "time_height_play_longitude": (dict(time="x", vertical="y", latitude="slice", longitude="slice"),
                                   "temperature", "longitude"),
    "hovmoller_play_latitude": (dict(time="y", vertical="slice", latitude="slice", longitude="x"),
                                "u", "latitude"),
    "zonal_mean_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"), "u", "time"),
    "time_lat_zonal_mean_play_sigma": (dict(time="x", vertical="slice", latitude="y", longitude="reduce"),
                                       "temperature", "vertical"),
    "meridional_section_play_longitude": (dict(time="slice", vertical="y", latitude="x", longitude="slice"),
                                          "wind_speed", "longitude"),
    "profile_play_time": (dict(time="slice", vertical="y", latitude="slice", longitude="slice"),
                          "temperature", "time"),
    "latitude_line_play_time": (dict(time="slice", vertical="slice", latitude="x", longitude="reduce"),
                                "u", "time"),
    "time_series_play_longitude": (dict(time="x", vertical="slice", latitude="slice", longitude="slice"),
                                   "temperature", "longitude"),
    # fourth entry, options: rng (ranges; 90 -> -90 E is a night side), op (reductions), smooth
    "time_lat_night_mean_play_sigma": (dict(time="x", vertical="slice", latitude="y", longitude="reduce"),
                                       "temperature", "vertical", dict(rng=dict(longitude=[90.0, -90.0]))),
    "night_mean_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"), "u", "time",
                             dict(rng=dict(longitude=[90.0, -90.0]))),
    "zonal_mean_wind_speed_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"),
                                        "wind_speed", "time"),
    "night_mean_wind_speed_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"),
                                        "wind_speed", "time", dict(rng=dict(longitude=[90.0, -90.0]))),
    # formed column by column, and streamfunctions
    "sigma_dot_map_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"), "sigma_dot", "time"),
    "vertical_velocity_section_play_time": (dict(time="slice", vertical="y", latitude="slice", longitude="x"), "vertical_velocity", "time",
                                            dict(vertical="height")),
    "vertical_velocity_section_play_latitude": (dict(time="slice", vertical="y", latitude="slice", longitude="x"), "vertical_velocity", "latitude"),
    "overturning_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"), "mass_streamfunction", "time"),
    "plane_streamfunction_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="slice"), "flux_streamfunction", "time"),
    "plane_streamfunction_play_longitude": (dict(time="slice", vertical="y", latitude="x", longitude="slice"), "flux_streamfunction", "longitude"),
    # vertical means (delta sigma) and the smooth colour map
    "column_mean_map_play_time": (dict(time="slice", vertical="reduce", latitude="y", longitude="x"),
                                  "temperature", "time", dict(op=dict(vertical="mean"))),
    "upper_mean_wind_speed_map_play_time": (dict(time="slice", vertical="reduce", latitude="y", longitude="x"),
                                            "wind_speed", "time",
                                            dict(op=dict(vertical="mean"), rng=dict(vertical=[0.0, 0.3]))),
    "zonal_mean_smooth_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"), "u", "time",
                                    dict(smooth=True)),
    # surface-pressure-weighted horizontal means
    "zonal_mean_ps_weighted_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"),
                                         "u", "time", dict(mass=True)),
    "night_mean_ps_weighted_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"),
                                         "temperature", "time", dict(mass=True, rng=dict(longitude=[90.0, -90.0]))),
    # spectra: slots latitude/longitude hold degree n / order m
    "power_vs_degree_play_time": (dict(time="slice", vertical="slice", latitude="x", longitude="reduce"),
                                  "temperature", "time", dict(domain="spectral")),
    "power_triangle_play_sigma": (dict(time="slice", vertical="slice", latitude="x", longitude="y"),
                                  "temperature", "vertical", dict(domain="spectral")),
    "phase_triangle_play_time": (dict(time="slice", vertical="slice", latitude="x", longitude="y"),
                                 "temperature", "time", dict(domain="spectral", value="amplitude")),
    "ke_degree_vs_time_play_sigma": (dict(time="x", vertical="slice", latitude="y", longitude="reduce"),
                                     "kinetic_energy", "vertical", dict(domain="spectral")),
    "ke_degree_vs_sigma_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"),
                                     "kinetic_energy", "time", dict(domain="spectral")),
    # with its divergent part, the days before and the flux below
    "energy_by_degree_play_time": (dict(time="slice", vertical="slice", latitude="x", longitude="reduce"),
                                   "kinetic_energy", "time", dict(domain="spectral")),
    "energy_by_degree_play_sigma": (dict(time="slice", vertical="slice", latitude="x", longitude="reduce"),
                                    "kinetic_energy", "vertical", dict(domain="spectral")),
    # surfaces of constant pressure
    "map_on_pressure_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"),
                                  "temperature", "time", dict(vertical="pressure")),
    "map_on_pressure_play_pressure": (dict(time="slice", vertical="slice", latitude="y", longitude="x"),
                                      "temperature", "vertical", dict(vertical="pressure")),
    "wind_speed_on_pressure_play_pressure": (dict(time="slice", vertical="slice", latitude="y", longitude="x"),
                                             "wind_speed", "vertical", dict(vertical="pressure")),
    "geopotential_on_pressure_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"),
                                           "geopotential", "time", dict(vertical="pressure")),
    "zonal_mean_on_pressure_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"),
                                         "u", "time", dict(vertical="pressure")),
    "map_on_height_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"),
                                "temperature", "time", dict(vertical="height")),
    "map_on_height_play_height": (dict(time="slice", vertical="slice", latitude="y", longitude="x"),
                                  "temperature", "vertical", dict(vertical="height")),
    "wind_speed_on_height_play_height": (dict(time="slice", vertical="slice", latitude="y", longitude="x"),
                                         "wind_speed", "vertical", dict(vertical="height")),
    "pressure_on_height_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"),
                                     "pressure", "time", dict(vertical="height")),
    "zonal_mean_on_height_play_time": (dict(time="slice", vertical="y", latitude="x", longitude="reduce"),
                                       "u", "time", dict(vertical="height")),
    "time_mean_on_height_play_height": (dict(time="reduce", vertical="slice", latitude="y", longitude="x"),
                                        "temperature", "vertical", dict(vertical="height")),
    "time_mean_on_pressure_play_pressure": (dict(time="reduce", vertical="slice", latitude="y", longitude="x"),
                                            "temperature", "vertical", dict(vertical="pressure")),
    # frequencies: every saved state in one window, or windows of a quarter of them
    "waves_map_play_frequency": (dict(time="reduce", frequency="slice", vertical="slice", latitude="y", longitude="x"),
                                 "zeta", "frequency", dict(value="amplitude")),
    "waves_map_play_window": (dict(time="slice", frequency="slice", vertical="slice", latitude="y", longitude="x"),
                              "zeta", "time", dict(value="amplitude", window=4)),
    "waves_map_kinetic_energy_play_frequency": (dict(time="reduce", frequency="slice", vertical="slice", latitude="y", longitude="x"),
                                                "kinetic_energy", "frequency", dict(value="amplitude")),
    "coherence_map_play_frequency": (dict(time="reduce", frequency="slice", vertical="slice", latitude="y", longitude="x"),
                                     "zeta", "frequency", dict(value="coherence", window=4)),
    "latitude_vs_frequency_play_longitude": (dict(time="reduce", frequency="x", vertical="slice", latitude="y", longitude="slice"),
                                             "zeta", "longitude"),
    "zonal_mean_power_vs_frequency_play_sigma": (dict(time="reduce", frequency="x", vertical="slice", latitude="y", longitude="reduce"),
                                                 "zeta", "vertical"),
    "spectrogram_play_latitude": (dict(time="x", frequency="y", vertical="slice", latitude="slice", longitude="slice"),
                                  "zeta", "latitude", dict(window=4)),
    "latitude_vs_time_play_frequency": (dict(time="x", frequency="slice", vertical="slice", latitude="y", longitude="slice"),
                                        "zeta", "frequency", dict(value="amplitude", window=4)),
    "order_vs_frequency_play_sigma": (dict(time="reduce", frequency="y", vertical="slice", latitude="reduce", longitude="x"),
                                      "zeta", "vertical", dict(domain="spectral")),
    # waves round each parallel
    "latitude_vs_order_play_time": (dict(time="slice", vertical="slice", latitude="y", longitude="x"),
                                    "u", "time", dict(domain="parallels")),
    "latitude_vs_order_play_sigma": (dict(time="slice", vertical="slice", latitude="y", longitude="x"),
                                     "u", "vertical", dict(domain="parallels", value="amplitude")),
    "order_vs_frequency_play_latitude": (dict(time="reduce", frequency="y", vertical="slice", latitude="slice", longitude="x"),
                                         "u", "latitude", dict(domain="parallels")),
}


def _stats(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return None
    return dict(median=float(np.median(x)), p90=float(np.percentile(x, 90)),
                p99=float(np.percentile(x, 99)), max=float(x.max()), n=int(x.size))


class Measure:
    """Plays each requested perspective for N frames and records frame times."""

    def __init__(self, args, st, open_archive, win, pyglet):
        names = list(WINDOW_PERSPECTIVES) if args.measure == "all" else args.measure.split(",")
        names = [m for n in names for m in ([x + n[3:] for x in WINDOW_PERSPECTIVES] if n.split("+")[0] == "all" else [n])]
        unknown = [n for n in names if n.split("+")[0] not in WINDOW_PERSPECTIVES or not set(n.split("+")[1:]) <= {"contours", "lines"}]
        if unknown:
            raise SystemExit(f"unknown perspectives {unknown}; choose from {list(WINDOW_PERSPECTIVES)} or all")
        self.names = names
        self.n = args.measure_frames
        self.shot = args.screenshot
        self.st, self.win, self.pyglet = st, win, pyglet
        self.out = Path(args.out)
        self.i, self.count, self.times, self.parts = -1, 0, [], []
        self.results = dict(perspectives=[])
        self.next()

    def next(self):
        st = self.st
        if self.i >= 0:
            self.finish()
        self.i += 1
        if self.i >= len(self.names):
            self.pyglet.app.exit()
            return
        name, *more = self.names[self.i].split("+")
        roles, q, play, *opt = WINDOW_PERSPECTIVES[name]
        opt = opt[0] if opt else {}
        s = st["state"]
        s.learn(opt.get("vertical"), st["eng"])
        s.set_vertical("σ")
        s.set_frequency(False)
        s.set_domain(opt.get("domain", "grid"))
        s.quantity = q = here(s.archive, q)
        s.set_vertical(opt.get("vertical", "σ"))
        s.rng = s.full_ranges()
        s.set_frequency("frequency" in roles)
        s.window = s.info.times.size // opt["window"] if "window" in opt else None
        s.rng.update({c: list(v) for c, v in opt.get("rng", {}).items()})
        s.chosen.update(roles)
        s.op.update(dict(longitude="mean", latitude="mean", vertical="max"), **opt.get("op", {}))
        st["smooth"] = bool(opt.get("smooth"))
        s.mass = bool(opt.get("mass"))
        s.spec_value = opt.get("value", "power")
        s.settle()
        s.selected = play
        s.play(play)
        self.play, self.seen = play, set()
        st["disp"].clear()
        lines = "lines" in more
        st.update(style="contours" if "contours" in more else "map", pending=None, lines=lines)
        st["flip_ms"].clear()
        st["draw_ms"].clear()
        self.count, self.times, self.parts = 0, [], []

    def tick(self, dt):
        pass

    def record(self, now, split):
        self.times.append(now)
        self.parts.append(list(split[:4]) + [0] * (4 - len(split[:4])))
        self.count += 1
        self.seen.add(self.st["state"].value[self.play])
        if self.count == self.n:
            if self.shot:
                buf = self.pyglet.image.get_buffer_manager().get_color_buffer()
                buf.save(str(self.out / f"{self.shot}-{self.names[self.i]}.png"))
            self.next()

    def finish(self):
        t = np.array(self.times)
        dt = np.diff(t)[10:] * 1e3
        sp = np.array(self.parts)[10:]
        st = self.st
        self.results["perspectives"].append(dict(
            name=self.names[self.i], frames=int(dt.size), played=self.play, distinct_values=len(self.seen), presented_frame_ms=_stats(dt),
            fps_at_median=float(1e3 / np.median(dt)), frac_over_16_7ms=float((dt > 1e3 / 60).mean()),
            parts_ms=dict(wait_for_gpu=_stats(sp[:, 0]), texture_upload=_stats(sp[:, 1]),
                          submit_to_ready=_stats(sp[:, 2]), ui_update=_stats(sp[:, 3]),
                          gl_draw=_stats(st["draw_ms"][10:]), flip_and_event_loop=_stats(st["flip_ms"][10:]))))
        from pyglet import gl
        self.results.update(sigma_scale=st["state"].sigma_scale, gl_renderer=gl.gl_info.get_renderer(), window=[self.win.width, self.win.height],
                            plot=st["plot"], archive=st["state"].info.label, layout=st["layout"])
        r = self.results["perspectives"][-1]
        print(f"{r['name']:38s} median {r['presented_frame_ms']['median']:.2f} ms ({r['fps_at_median']:.0f} FPS) "
              f"p99 {r['presented_frame_ms']['p99']:.2f} ms  over 16.7 ms: {100 * r['frac_over_16_7ms']:.1f}%",
              flush=True)


__all__ = ["WINDOW_PERSPECTIVES", "Measure"]
