"""Measure saved shallow-water runs against the Williamson et al. (1992) suite.

    python -m tools.williamson.validate CAPSULE.trop [...] [--reference data.nc] [--json OUT]

Reads each capsule's configuration to learn which flow it holds, so any
parameters, resolution and cadence work. CPU only. Everything it prints is a
measurement: the suite defines error norms, not tolerances. Equation numbers
are the paper's.

``--reference`` compares a run that has no analytic solution with another
model's netCDF output (variables ``time`` in hours, ``lat``, ``lon``, ``h``
(free surface), ``u``, ``v``), at the times both have.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import zipfile

import numpy as np

from tools.williamson.sphere import Grid, turned
from tropoi.spatial.environment import Sphere
from tropoi.spatial.williamson_flows import FLOWS, coriolis

DAY = 86400.0


class Run:
    """One capsule: ``zeta``, ``delta`` and ``h`` coefficients at ``times`` (s)."""

    def __init__(self, path):
        with zipfile.ZipFile(path) as z:
            head = json.loads(z.read("trop.json"))
            c = json.loads(z.read("run/config.json"))
            state = np.load(io.BytesIO(z.read("atmosphere.npy")))[:, :, 0]
            times = next(n for n in z.namelist() if n.endswith("swe_snapshot_times.npy")) \
                if any(n.endswith("swe_snapshot_times.npy") for n in z.namelist()) else None
            self.times = (np.load(io.BytesIO(z.read(times))) if times
                          else np.asarray(c["snapshot_times"], float))
            rows = list(csv.DictReader(io.StringIO(
                z.read("run/diagnostics/timeseries.csv").decode())))
        if len(self.times) != len(state):
            raise SystemExit(f"{path}: {len(state)} states but {len(self.times)} times")
        self.path, self.config, self.commit = path, c, head["code"]["commit"]
        self.l_max, self.cut = c["lmax"], 2 * c["lmax"] // 3
        from tropoi.spatial.specification import PlanetSpec
        if "planet" in c:
            planet = PlanetSpec.from_dict(c["planet"])
        elif c["scenario"] == "williamson5":       # the scenario implies the paper's sphere
            from tropoi.spatial.williamson5 import W5_RADIUS_M
            planet = PlanetSpec.ideal_sphere(c["radius_earth_units"] * W5_RADIUS_M,
                                             c["day_hours"] * 3600.0)
        else:
            planet = PlanetSpec.earth_like(c["day_hours"], c["radius_earth_units"])
        self.sphere = Sphere(planet.dynamical_radius_m, planet.angular_velocity_rad_s,
                             c["gravity"], math.radians(c.get("axis_angle_deg", 0.0)))
        self.zeta, self.delta = state[:, 0], state[:, 1]
        self.h = state[:, 2] / c["gravity"]
        self.h[:, 0, 0] += c["mean_depth_m"] * math.sqrt(4 * math.pi)
        # ``h`` is the depth of the layer; the free surface stands on the terrain.
        self.terrain = np.zeros_like(self.h[0])
        if c.get("topography") == "williamson5_cone":
            from tropoi.representation.visual.viewer_fields import cone_coefficients
            self.terrain = cone_coefficients(c, c, self.l_max)
        elif c.get("topography", "flat") != "flat":
            raise SystemExit(f"{path}: terrain {c['topography']!r} is not supported")
        self.scenario = c["scenario"]
        self.parameters = c.get("initial_parameters")
        self.step_time = np.array([float(r["time_s"]) for r in rows])
        self.grid = Grid(self.l_max, 3 * (self.l_max + 1) // 2, 3 * (self.l_max + 1))
        self.lon, self.lat = np.meshgrid(self.grid.lon, self.grid.lat)

    def analytic(self, t):
        return FLOWS[self.scenario].fields(self.lon, self.lat, t, self.parameters, self.sphere)

    def fields(self, k):
        u, v = self.grid.wind(self.zeta[k], self.delta[k], self.sphere.radius)
        return u, v, self.grid.field(self.h[k])


def norms(mean, error, reference):
    """Relative l1, l2 and l_inf errors (eqs. 82-84; 95-97 for a vector)."""
    e, r = np.sqrt(sum(x * x for x in error)), np.sqrt(sum(x * x for x in reference))
    return [float(mean(e) / mean(r)), float(np.sqrt(mean(e * e) / mean(r * r))),
            float(e.max() / r.max())]


def errors(run, background=None):
    """Error norms of height and wind at every saved time, against the exact fields.

    ``background`` is subtracted from the reference that normalizes them (case 4).
    """
    height, wind, moments = [], [], []
    mean = run.grid.mean
    for k, t in enumerate(run.times):
        u, v, h = run.fields(k)
        ue, ve, he = run.analytic(t)
        ub, hb = background if background else (0.0, 0.0)
        height.append(norms(mean, [h - he], [he - hb]))
        wind.append(norms(mean, [u - ue, v - ve], [ue - ub, ve]))
        if k == 0:
            span = he.max() - he.min()
            mean0, var0 = mean(he), mean((he - mean(he)) ** 2)
        moments.append([(mean(h) - mean(he)) / mean0,               # eqs. 86-89
                        (mean((h - mean(h)) ** 2) - mean((he - mean(he)) ** 2)) / var0,
                        (h.max() - he.max()) / span, (h.min() - he.min()) / span])
    return np.array(height), np.array(wind), np.array(moments)


def invariants(run):
    """Relative change of mass, energy and potential enstrophy (eqs. 144-146) and the
    global means of vorticity and divergence (147-148), at every saved time."""
    out = []
    f, g = coriolis(run.lon, run.lat, run.sphere), run.sphere.gravity
    ground = run.grid.field(run.terrain)
    for k in range(len(run.times)):
        u, v, h = run.fields(k)
        z = run.grid.field(run.zeta[k])
        m = run.grid.mean
        out.append([m(h), m(0.5 * h * (u * u + v * v) + g * h * (0.5 * h + ground)),
                    m(0.5 * (z + f) ** 2 / h)])
    out = np.array(out)
    return out / out[0] - 1.0


def _worst_and_last(x):
    return {"last": np.asarray(x[-1]).tolist(), "largest": np.abs(x).max(axis=0).tolist()}


def rotation_spectrum(run):
    """How each harmonic of the advected height turns (case 1).

    About the axis of the flow, coefficient (l, m) must turn at exactly
    ``-m u0 / a`` whatever its degree. RK4 turns it slightly less: one step of
    length dt multiplies it by ``G = sum_{k<=4} (-i m w dt)^k / k!``. The product
    of G over the recorded steps is therefore the method's own prediction for a
    solver that has no other error, and both are compared here.
    """
    alpha, w = run.sphere.alpha, run.parameters["u0"] / run.sphere.radius
    n = run.cut + 1
    h = run.h[:, :n, :n]
    if alpha:
        h = turned(run.cut, alpha)(h)
    m = np.arange(n)
    dt = np.diff(run.step_time)
    z = -1j * w * np.outer(dt, m)
    factor = 1 + z + z ** 2 / 2 + z ** 3 / 6 + z ** 4 / 24
    log = np.vstack([np.zeros(n), np.cumsum(np.log(np.abs(factor)) + 1j * np.angle(factor), axis=0)])
    at = np.searchsorted(run.step_time, run.times - 1e-6)
    log = log[at]
    start = np.abs(h[0])
    l, k = np.nonzero(np.tril(start > 1e-6 * start.max()))
    keep = k > 0
    l, k = l[keep], k[keep]
    ratio = h[:, l, k] / h[0, l, k]
    # Phase relative to the exact rotation is small, so it needs no unwrapping beyond this.
    lag = np.unwrap(np.angle(ratio * np.exp(1j * w * np.outer(run.times, k))), axis=0)
    predicted = log.imag[:, k] + w * np.outer(run.times, k)
    t = run.times - run.times.mean()
    slope = -w * k + (t @ lag) / (t @ t)                       # fitted angular frequency
    slope_rk4 = -w * k + (t @ predicted) / (t @ t)
    order, table = np.unique(k), []
    for j in order:
        s = slope[k == j]
        table.append([int(j), float(-j * w), float(s.mean()), float(np.ptp(s)),
                      float(slope_rk4[k == j][0]), int((k == j).sum())])
    e = np.abs(h[:, :, 0]) ** 2 + 2 * np.sum(np.abs(h[:, :, 1:]) ** 2, axis=2)
    return {
        "angular_speed_rad_s": w, "harmonics": int(k.size), "highest_order": int(k.max()),
        "largest_relative_frequency_error": float(np.abs(slope / (-w * k) - 1).max()),
        "largest_relative_frequency_error_rk4": float(np.abs(slope_rk4 / (-w * k) - 1).max()),
        "largest_spread_over_degree": float(max(abs(r[3] / r[1]) for r in table)),
        "largest_phase_error_rad": float(np.abs(lag).max()),
        "largest_phase_minus_rk4_rad": float(np.abs(lag - predicted).max()),
        "largest_amplitude_change": float(np.abs(np.abs(ratio[-1]) - 1).max()),
        "largest_amplitude_minus_rk4": float(np.abs(np.abs(ratio) - np.exp(log.real[:, k])).max()),
        "largest_change_of_power_in_a_degree": float(np.abs(e[-1, 1:] - e[0, 1:]).max() / e[0, 1:].sum()),
        "columns": ["m", "exact_rad_s", "fitted_rad_s", "spread_over_degree_rad_s",
                    "rk4_rad_s", "harmonics"],
        "table": table}


def variability(run):
    """What moves in a flow that should be steady (cases 2 and 3).

    The departure from the first state, its size against the state itself, and
    the frequencies it holds, beside the free gravity wave of its degree,
    ``w^2 = g H l (l + 1) / a^2`` (no rotation).
    """
    t = run.times
    speed = math.sqrt(run.sphere.gravity * run.config["mean_depth_m"])
    out = {"interval_s": float(t[1] - t[0]), "states": len(t)}
    wide = np.ones(run.l_max + 1) * 2
    wide[0] = 1
    l = np.arange(run.l_max + 1)
    for name, a in (("height", run.h), ("vorticity", run.zeta), ("divergence", run.delta)):
        d = a - a[0]
        power = np.einsum("tlm,m->tl", np.abs(d) ** 2, wide)
        size = np.sqrt(power.sum(axis=1))
        scale = np.sqrt(np.sum(np.abs((run.h if name == "height" else run.zeta)[0]) ** 2 * wide))
        out[name] = {"rms_over_state_last": float(size[-1] / scale),
                     "rms_over_state_largest": float(size.max() / scale),
                     "rms_over_state_first_saved": float(size[1] / scale)}
        if len(t) < 64:
            continue
        # A linear drift is taken out, and a Hann window keeps it from leaking.
        x = t - t.mean()
        flat = d - d.mean(axis=0) - np.tensordot(x, np.tensordot(x, d, 1), 0) / (x @ x)
        window = np.hanning(len(t))[:, None, None]
        spectrum = np.einsum("wlm,m->wl", np.abs(np.fft.fft(flat * window, axis=0)) ** 2, wide)
        f = np.abs(np.fft.fftfreq(len(t), t[1] - t[0]))
        half = np.array([spectrum[f == q].sum(axis=0) for q in np.unique(f)])
        q = np.unique(f)
        total = half.sum()
        drift = power[1:].sum() - np.einsum("tlm,m->", np.abs(flat[1:]) ** 2, wide)
        out[name]["share_of_mean_and_drift"] = float(drift / power[1:].sum())
        out[name]["share_under_12h"] = float(half[q > 1 / (DAY / 2)].sum() / total)
        strongest = np.argsort(half.sum(axis=0))[::-1][:6]
        out[name]["degrees"] = [
            {"l": int(j), "share": float(half[:, j].sum() / total),
             "peak_period_h": float(1 / q[1:][np.argmax(half[1:, j])] / 3600),
             "gravity_wave_period_h": float(2 * math.pi * run.sphere.radius
                                            / (speed * math.sqrt(j * (j + 1))) / 3600)}
            for j in strongest if j > 0]
        out[name]["degree_of_largest_departure"] = int(l[np.argmax(power[-1])])
    return out


def against_reference(run, path):
    """Differences from another model's output at the common times."""
    import netCDF4
    with netCDF4.Dataset(path) as d:
        hours = np.asarray(d["time"][:], float)
        times = (hours - hours[0]) * 3600.0
        row, col = max(1, len(d["lat"]) // 240), max(1, len(d["lon"]) // 480)
        lat, lon = np.radians(d["lat"][::row]), np.radians(d["lon"][::col])
        # Every row-th latitude of a Gauss grid; weights from the spacing.
        edge = np.sin(np.concatenate([[-np.pi / 2], 0.5 * (lat[1:] + lat[:-1]), [np.pi / 2]]))
        grid = Grid(run.l_max, 0, lat=lat, weights=np.diff(edge), lon=lon)
        rows = []
        for i, t in enumerate(times):
            k = int(np.argmin(np.abs(run.times - t)))
            if abs(run.times[k] - t) > 1.0:
                continue
            h, u, v = (np.asarray(d[n][i, ::row, ::col], float) for n in "huv")
            hm = grid.field(run.h[k] + run.terrain)
            um, vm = grid.wind(run.zeta[k], run.delta[k], run.sphere.radius)
            rows.append([t / DAY, *norms(grid.mean, [hm - h], [h]),
                         *norms(grid.mean, [um - u, vm - v], [u, v]),
                         float(np.sqrt(grid.mean((hm - h) ** 2)))])
    return {"file": str(path), "columns": ["day", "h_l1", "h_l2", "h_linf", "wind_l1", "wind_l2",
                                           "wind_linf", "h_rms_m"], "table": rows}


def wave_motion(run):
    """Speed and purity of a Rossby-Haurwitz wave (case 6)."""
    p, s = run.parameters, run.sphere
    r = int(p["R"])
    # The streamfunction's only wave harmonic is (R + 1, R).
    phase = np.unwrap(np.angle(run.zeta[:, r + 1, r]))
    east = -(phase - phase[0]) / r
    exact = (r * (3 + r) * p["omega"] - 2 * s.omega) / ((1 + r) * (2 + r))     # eq. 137
    other = np.arange(run.l_max + 1) % r != 0
    z2 = np.abs(run.zeta) ** 2 * np.where(np.arange(run.l_max + 1), 2.0, 1.0)
    return {"nondivergent_speed_deg_day": math.degrees(exact) * DAY,
            "mean_speed_deg_day": math.degrees(np.polyfit(run.times, east, 1)[0]) * DAY,
            "vorticity_share_outside_multiples_of_R":
                [float(np.sqrt(z2[k][:, other].sum() / z2[k].sum())) for k in (0, len(z2) // 2, -1)]}


def measure(path, reference=None):
    run = Run(path)
    out = {"run": run.config["run_id"], "experiment": run.config.get("experiment"),
           "commit": run.commit, "scenario": run.scenario, "l_max": run.l_max,
           "retained_degree": run.cut, "days": float(run.times[-1] / DAY),
           "states": len(run.times), "steps": len(run.step_time) - 1,
           "axis_angle_deg": run.config.get("axis_angle_deg", 0.0)}
    exact = (run.scenario in FLOWS and run.scenario != "rossby_haurwitz"
             and not run.terrain.any())
    if exact:
        background = None
        if run.scenario == "translating_low":
            jet = dict(run.parameters, depth=0.0)
            u, _, h = FLOWS["translating_low"].fields(run.lon, run.lat, 0.0, jet, run.sphere)
            background = (u, h)
        height, wind, moments = errors(run, background)
        out["height_l1_l2_linf"] = _worst_and_last(height)
        out["height_first"] = height[0].tolist()
        out["wind_l1_l2_linf"] = _worst_and_last(wind)
        out["wind_first"] = wind[0].tolist()
        out["mean_variance_max_min"] = _worst_and_last(moments)
    if run.scenario == "cosine_bell":
        out["rotation"] = rotation_spectrum(run)
    else:
        out["mass_energy_enstrophy"] = _worst_and_last(invariants(run))
    if run.scenario in ("solid_body", "compact_jet") and not run.terrain.any():
        out["variability"] = variability(run)
    if run.scenario == "rossby_haurwitz":
        out["wave"] = wave_motion(run)
    if reference:
        out["reference"] = against_reference(run, reference)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capsules", nargs="+")
    parser.add_argument("--reference", help="another model's netCDF output")
    parser.add_argument("--json", help="also write the results here")
    args = parser.parse_args(argv)
    results = [measure(p, args.reference) for p in args.capsules]
    text = json.dumps(results, indent=1)
    if args.json:
        with open(args.json, "w") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
