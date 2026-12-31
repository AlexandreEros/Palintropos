"""figure.py RUN_DIR OUT.png: zonal-mean surface temperature through the seasons, and the zonal-mean wind at the solstices."""
import glob, json, sys
import numpy as np
from numpy.polynomial import legendre as Leg
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
D, OUT = sys.argv[1].rstrip("/") + "/", sys.argv[2]
c = json.load(open(D + "config.json"))["config"]; dt, a, o = c["dt"], c["radius"], c["insolation"]; m = np.load(D + "means.npz")
lat, sig = m["lat"], m["sigma"]; lat = np.degrees(lat) if abs(lat).max() < 2 else lat; mu = np.sin(np.radians(lat))
P, e, wp, T0 = o["period"], o["eccentricity"], np.radians(o["perihelion_longitude_deg"]), o["time_of_perihelion"]
def Ls(t):                                                  # degrees, unwrapped: 360 per orbit
    M = 2 * np.pi * (np.asarray(t, float) - T0) / P; E = M.copy()
    for _ in range(30): E = M + e * np.sin(E)
    nu = E + 2 * np.arctan2(e * np.sin(E) / (1 + np.sqrt(1 - e * e)), 1 - e * np.cos(E) / (1 + np.sqrt(1 - e * e)))
    return np.degrees(nu + wp)
S = sorted(glob.glob(D + "states/surface-s*.npy")); st = np.array([int(p[-11:-4]) for p in S]); L = Ls(st * dt); L -= 360 * np.floor(L[0] / 360)
Tz = np.array([np.load(p).reshape(64, 128).mean(1) for p in S]); k = 24          # 24 samples 19 h apart: every local time once
Ts = np.apply_along_axis(lambda x: np.convolve(x, np.ones(k) / k, "valid"), 0, Tz); Lx = L[k // 2: k // 2 + len(Ts)]
l = np.arange(44); norm = np.sqrt((2 * l + 1) / (4 * np.pi)); dP = np.array([Leg.legval(mu, Leg.legder(np.eye(44)[n])) if n else 0 * mu for n in l])
def ubar(p):                                                # zonal-mean u from the m = 0 vorticity
    z = np.load(p)[:25, :, 0].real; psi = np.zeros_like(z); psi[:, 1:] = -a * a * z[:, 1:] / (l[1:] * (l[1:] + 1))
    return -(np.cos(np.radians(lat)) / a) * ((psi * norm) @ dP)
def season(target): return np.mean([ubar(D + f"states/state-s{s:07d}.npy") for s in st[abs(L - target) < 7.5]], 0), int((abs(L - target) < 7.5).sum())
chk = np.mean([ubar(D + f"states/state-s{s:07d}.npy") for s in st[1:]], 0); print("check: mean of snapshots against the run's own time mean of u: rms %.3f m/s of %.1f" % (np.sqrt(((chk.T - m["u"]) ** 2).mean()), np.sqrt((m["u"] ** 2).mean())))
seq = LinearSegmentedColormap.from_list("s", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"][::-1])
div = LinearSegmentedColormap.from_list("d", ["#0e3d7e", "#2370cd", "#84b9f3", "#efefef", "#f0a3a3", "#dc3c3d", "#7e1a1b"])
ink, mut = "#222222", "#666666"; plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": mut, "xtick.color": mut, "ytick.color": mut, "axes.titlesize": 11, "axes.titlelocation": "left"})
f = plt.figure(figsize=(12, 8.2), layout="constrained"); g = f.add_gridspec(2, 2); A = f.add_subplot(g[0, :])
h = A.pcolormesh(Lx, lat, Ts.T, cmap=seq, shading="nearest", vmin=np.floor(Ts.min() / 10) * 10, vmax=np.ceil(Ts.max() / 10) * 10, rasterized=True)
q = A.contour(Lx, lat, Ts.T, [160, 180, 200, 220, 240], colors=ink, linewidths=.6); A.clabel(q, fmt="%d", fontsize=8)
f.colorbar(h, ax=A, pad=.01, label="K", aspect=14).outline.set_visible(False)
tick = np.arange(90 * np.ceil(L[0] / 90), L[-1] + 1, 90); A.set_xticks(tick, [f"{int(x) % 360}°" + ("\nyear 2" if 360 <= x - 0 < 361 else "") for x in tick]); A.set_yticks([-90, -60, -30, 0, 30, 60, 90]); A.set_ylim(-88, 88)
A.set_xlabel("Season, solar longitude Ls (0° northern spring equinox, 90° northern summer solstice)"); A.set_ylabel("Latitude"); A.set_title("Surface temperature, averaged round each parallel and over the day")
p = sig * c["reference_pressure"]; W = [(90, "Northern summer solstice (Ls 90°)"), (270, "Southern summer solstice (Ls 270°)")]; U = []
for x, name in W:
    n = [y for y in (x, x + 360) if L[0] + 7 < y < L[-1] - 7]; r = [season(y) for y in n]; U.append((np.mean([v[0] for v in r], 0), n, sum(v[1] for v in r)))
top = np.ceil(max(abs(u).max() for u, *_ in U) / 10) * 10
for i, ((u, n, cnt), (x, name)) in enumerate(zip(U, W)):
    B = f.add_subplot(g[1, i]); h = B.contourf(lat, sig, u, np.linspace(-top, top, 25), cmap=div); q = B.contour(lat, sig, u, np.arange(-200, 201, 20), colors=ink, linewidths=.5); B.clabel(q, fmt="%d", fontsize=7)
    B.set_yscale("log"); B.set_ylim(1, .003); B.set_yticks([1, .3, .1, .03, .01], ["1", "0.3", "0.1", "0.03", "0.01"]); B.minorticks_off(); B.set_xticks([-90, -60, -30, 0, 30, 60, 90]); B.set_xlim(-88, 88)
    B.set_xlabel("Latitude"); B.set_title(f"Eastward wind, {name}"); print(name, "years", len(n), "snapshots", cnt, "max %.0f min %.0f m/s" % (u.max(), u.min()))
    if i == 0: B.set_ylabel("Pressure / surface pressure")
f.colorbar(h, ax=f.axes[-2:], pad=.01, ticks=range(-150, 151, 50), label="m/s", aspect=18).outline.set_visible(False)
f.suptitle("Gray Mars, T42L25: two Martian years", x=.01, ha="left", fontsize=14, weight="bold"); f.savefig(OUT, dpi=130); print("Ls first/last", L[0], L[-1], "Ts range", Ts.min(), Ts.max())
