"""Every number in this directory's README, from the recorded files.

    python analyse.py EVIDENCE_DIR [FULL_DIR]

EVIDENCE_DIR is this directory. FULL_DIR, if given, holds the files that
were brought back from the runtime but not committed (``compare.npz`` and
each run's ``probe/skin.npz``; ``uncommitted-sha256.json`` identifies them);
from them this script writes the reduced, committed files
``compare/zonal-u-T-ke.npz``, ``compare/skin-probe-*.npz`` and
``compare/skin-probe-summary.json``. Without FULL_DIR it reads those reduced
files back and prints the same tables.
"""
import json
import pathlib
import sys

import numpy as np

E = pathlib.Path(sys.argv[1])
FULL = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None
RUNS = {"dt600": 600.0, "dt900": 900.0, "dt1200": 1200.0}
SIGMA_SB = 5.670374419e-8
S = {n: json.loads((E / n / "series.json").read_text()) for n in RUNS}


def series(n, k):
    s = S[n]
    v = np.array(s[k], dtype=float)
    return np.array(s["day"][len(s["day"]) - len(v):]), v


def window(n, k, a, b):
    d, v = series(n, k)
    return v[(d >= a) & (d <= b)]


print("== stability: daily comp_mode (raw, and times 1200/dt), max|u|, t_min, t_max")
for day in (1, 2, 3, 4, 5, 6, 10, 20, 30):
    row = []
    for n, dt in RUNS.items():
        d = S[n]["day"]
        if day in d:
            i = d.index(day)
            row.append(f"{n} {S[n]['comp_mode'][i]:.4f} ({S[n]['comp_mode'][i] * 1200 / dt:.4f}) "
                       f"{S[n]['max_abs_u'][i]:.1f} {S[n]['t_min'][i]:.1f} {S[n]['t_max'][i]:.1f}")
    print(day, " | ".join(row))
for n, dt in RUNS.items():
    d, c = series(n, "comp_mode")
    m = (d >= 7) & (d <= 30)
    if m.any():
        x = c[m] * 1200 / dt
        print(f"{n}: comp_mode x 1200/dt over days 7-30: mean {x.mean():.4f}, min {x.min():.4f}, "
              f"max {x.max():.4f}; trend {np.polyfit(d[m], x, 1)[0]:+.5f}/day")
    d, u = series(n, "max_abs_u")
    m = d >= 7
    if m.any():
        print(f"{n}: max|u| days 7-30 {u[m].min():.1f}-{u[m].max():.1f} m/s; "
              f"t_min {window(n, 't_min', 7, 30).min():.1f} K; t_max {window(n, 't_max', 7, 30).max():.1f} K")

print("== energy")
for n in RUNS:
    for k in ("energy_residual", "system_energy_residual", "substrate_energy_residual"):
        d, v = series(n, k)
        print(f"{n} {k}: day 1 {v[0]:+.4g}, max|.| {np.abs(v).max():.3g}, last {v[-1]:+.4g}"
              + (f", days 16-30 mean {window(n, k, 16, 30).mean():+.4g}" if d[-1] >= 30 else ""))
    print(f"{n} Newton: max iterations {max(S[n]['substrate_max_iterations'][1:])}, "
          f"max residual ratio {max(S[n]['substrate_max_residual_ratio'][1:]):.3g}")
for k in ("toa_net_down", "olr", "absorbed_stellar", "surface_net", "sensible",
          "mean_surface_temperature", "substrate_skin_min", "substrate_skin_max", "bl_kinetic_sink"):
    a, b = window("dt600", k, 16, 30), window("dt900", k, 16, 30)
    print(f"days 16-30 {k}: 600 {a.mean():.4f}  900 {b.mean():.4f}  (900-600 {b.mean() - a.mean():+.4f}; "
          f"std of daily values {a.std():.3f}, {b.std():.3f})")
d, toa = series("dt600", "toa_net_down")
m = (d >= 10) & (d <= 30)
print(f"600: TOA net day 30 {toa[d == 30][0]:.2f} W/m2; e-folding of the imbalance over days 10-30 "
      f"(fit to log|net|) {-1 / np.polyfit(d[m], np.log(-toa[m]), 1)[0]:.1f} d")

print("== throughput (runner's cumulative s/step; wall time of the run)")
status = json.loads((E / "job" / "status.json").read_text())
for n, rec in status["runs"].items():
    print(f"{n}: {rec['state']}, wall {rec['wall_seconds']:.1f} s, return code {rec['returncode']}")

print("== circulation: 600 s vs 900 s")
c = json.loads((E / "compare" / "compare.json").read_text())
p, dd = c["pairs"]["dt600~dt900"], c["day_to_day"]["dt600"]
for day in (1, 3, 5, 8, 10, 15, 20, 25, 30):
    i = p["days"].index(day)
    j = dd["days"].index(day) if day in dd["days"] else None
    print(f"day {day}: RMS diff T {p['T_rms'][i]:.3f} K, wind {p['wind_rms'][i]:.3f} m/s, "
          f"ps {p['ps_rms'][i]:.2f} Pa, skin {p['skin_rms'][i]:.3f} K"
          + (f" | 600's own day-to-day change T {dd['T_rms'][j]:.3f} K, wind {dd['wind_rms'][j]:.3f} m/s"
             if j is not None else ""))
for key in ("dt1200~dt600", "dt1200~dt900"):
    q = c["pairs"][key]
    print(key, [(d, round(t, 3), round(w, 3)) for d, t, w in zip(q["days"], q["T_rms"], q["wind_rms"])])

if FULL is not None:
    z = np.load(FULL / "compare.npz")
    keep = {k: z[k] for k in z.files if k.split("/")[-1] in
            ("days", "u", "T", "ke_spectrum", "lat", "sigma", "dsig", "gauss_weights")}
    np.savez_compressed(E / "compare" / "zonal-u-T-ke.npz", **keep)
z = np.load(E / "compare" / "zonal-u-T-ke.npz")
w, dsig, sig = z["gauss_weights"], z["dsig"], z["sigma"]


def win(name, f, a, b):
    d = z[f"{name}/days"]
    return z[f"{name}/{f}"][(d >= a) & (d <= b)]


for f, unit in (("u", "m/s"), ("T", "K")):
    D = win("dt600", f, 16, 30) - win("dt900", f, 16, 30)
    m = D.mean(0)
    x = D - m
    r1 = np.clip((x[1:] * x[:-1]).sum(0) / np.maximum((x * x).sum(0), 1e-30), 0, 0.95)
    se = D.std(0, ddof=1) / np.sqrt(D.shape[0] * (1 - r1) / (1 + r1))
    wt = w[:, None] * dsig[None, :]
    wt = wt / wt.sum()
    print(f"15-day (16-30) zonal-mean {f}, 600-900: mass-weighted RMS {np.sqrt((m ** 2 * wt).sum()):.3f} {unit}, "
          f"paired standard error {np.sqrt((se ** 2 * wt).sum()):.3f}; points beyond 2 se {(np.abs(m) > 2 * se).mean():.3f}")
    lev, levse = np.sqrt((m ** 2 * w[:, None]).sum(0)), np.sqrt((se ** 2 * w[:, None]).sum(0))
    for k in (0, 1, 4, 6, 10, 15, 20, 25, 30, 35, 39):
        print(f"   level {k:2d} sigma {sig[k]:.2e}: {lev[k]:.3f} (se {levse[k]:.3f})")
for n in RUNS:
    d, ke = z[f"{n}/days"], z[f"{n}/ke_spectrum"]
    print(f"{n} KE in l>=17: " + " ".join(f"d{int(a)} {b:.3g}" for a, b in zip(d, ke[:, 17:].sum(1))
                                         if a in (1, 5, 6, 10, 20, 30)))

print("== skin probe (day 29 -> 30, every step)")
summary = {}
for n in ("dt600", "dt900"):
    if FULL is not None:
        s = np.load(FULL / n / "skin.npz")
        sk, calls, ri, dt, wts = s["skin"], s["calls"], int(s["radiation_interval"]), float(s["dt"]), s["weights"]
        wts = wts / wts.sum()
        cols = np.linspace(0, sk.shape[1] - 1, 16).astype(int)
        np.savez_compressed(E / "compare" / f"skin-probe-{n}.npz", calls=calls, radiation_interval=ri,
                            dt=dt, area_mean=(sk * wts).sum(1), columns=cols, skin_columns=sk[:, cols],
                            column_range=sk.max(0) - sk.min(0))
        N = sk.shape[0] - 1
        held, last = np.zeros(N, int), -1
        for i in range(N):
            if calls[i] % ri == 0:
                last = i
            held[i] = last
        ok = held >= 0
        lag = SIGMA_SB * (sk[:N][ok] ** 4 - sk[held[ok]] ** 4)
        dsk = np.diff(sk, axis=0)
        phase = calls[:N] % ri
        t = np.arange(N + 1)
        A = np.vstack([t, np.ones_like(t)]).T
        X = sk - A @ np.linalg.lstsq(A, sk, rcond=None)[0]
        P = (np.abs(np.fft.rfft(X, axis=0)) ** 2 * wts).sum(1)
        k = (N + 1) // ri
        nb = [P[j] for j in range(max(1, k - 4), k + 5) if j != k]
        H = np.diff(sk[::ri], axis=0)
        r = (H[1:] * H[:-1]).sum(0) / np.maximum((H * H).sum(0), 1e-30)
        summary[n] = {
            "steps": int(N), "radiation_interval": ri, "dt": dt,
            "emission_lag_area_rms_w_m2": float(np.sqrt((lag ** 2 * wts).sum(1).mean())),
            "emission_lag_max_abs_w_m2": float(np.abs(lag).max()),
            "emission_lag_area_mean_w_m2": float((lag * wts).sum(1).mean()),
            "rms_step_change_by_phase_k": [float(np.sqrt((dsk[phase == q] ** 2 * wts).sum(1).mean()))
                                           for q in range(ri)],
            "power_at_radiation_period_over_neighbour_median": float(P[k] / np.median(nb)),
            "hourly_increment_lag1_autocorrelation_area_mean": float((r * wts).sum()),
            "columns_with_negative_hourly_autocorrelation": float((r < 0).mean()),
            "skin_area_mean_k": float((sk * wts).sum(1).mean()),
            "column_range_mean_k": float((sk.max(0) - sk.min(0)).mean()),
            "column_range_max_k": float((sk.max(0) - sk.min(0)).max()),
        }
if FULL is not None:
    (E / "compare" / "skin-probe-summary.json").write_text(json.dumps(summary, indent=1))
for n, rec in json.loads((E / "compare" / "skin-probe-summary.json").read_text()).items():
    print(n, json.dumps(rec))
r = json.loads((E / "compare" / "replay-dt1200.json").read_text())
print("1200 s failure replay:", r["failure"])
for row in r["rows"]:
    if row["step"] in (433, 449, 465, 469, 473, 477, 481, 485, 487, 488, 489):
        print(f"  step {row['step']} day {row['day']:.3f} comp_mode {row['comp_mode']:.4f} "
              f"max|u| {row['max_abs_u']:.1f} t_min {row['t_min']:.1f}")
