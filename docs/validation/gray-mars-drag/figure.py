"""figure.py RUN_DIR OUT.png: seasons (surface temperature, solstice winds) and days (spectrum of surface pressure, daily and twice-daily lines)."""
import glob, json, sys
import numpy as np
from numpy.polynomial import legendre as Leg
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
D, OUT = sys.argv[1].rstrip("/") + "/", sys.argv[2]
c = json.load(open(D + "config.json"))["config"]; dt, a, o = c["dt"], c["radius"], c["insolation"]
P, e, wp, T0 = o["period"], o["eccentricity"], np.radians(o["perihelion_longitude_deg"]), o["time_of_perihelion"]
SOL, EVERY, NLAT, NLON, N = 480, 80, 32, 64, 23
def Ls(t):                                                  # degrees, unwrapped: 360 per orbit
    M = 2 * np.pi * (np.asarray(t, float) - T0) / P; E = M.copy()
    for _ in range(30): E = M + e * np.sin(E)
    nu = E + 2 * np.arctan2(e * np.sin(E) / (1 + np.sqrt(1 - e * e)), 1 - e * np.cos(E) / (1 + np.sqrt(1 - e * e)))
    return np.degrees(nu + wp)
steps = sorted(int(p[-11:-4]) for p in glob.glob(D + "states/state-s*.npy")); st = np.array([s for s in steps if s % EVERY == 0])
assert (np.diff(st) == EVERY).all(), "gap in the states"
L = Ls(st * dt); L -= 360 * np.floor(L[0] / 360); sol = st / SOL
mu = Leg.leggauss(NLAT)[0]; lat = np.degrees(np.arcsin(mu))
sig = np.load(D + "means.npz")["sigma"]
l = np.arange(N); norm = np.sqrt((2 * l + 1) / (4 * np.pi)); dP = np.array([Leg.legval(mu, Leg.legder(np.eye(N)[n])) if n else 0 * mu for n in l])
share = np.where(l == 0, 1, 2) / (4 * np.pi)                # of orders m, in the mean square over the sphere
lnp, z0, Tz = np.empty((len(st), N, N), complex), np.empty((len(st), 25, N)), np.empty((len(st), NLAT))
for i, s in enumerate(st):
    x = np.load(D + f"states/state-s{s:07d}.npy", mmap_mode="r"); lnp[i] = x[75]; z0[i] = x[:25, :, 0].real
    Tz[i] = np.load(D + f"states/surface-s{s:07d}.npy").reshape(NLAT, NLON).mean(1)
if np.load(D + "means.npz")["lat"][0] > 0: Tz = Tz[:, ::-1]   # rows are stored north first
psi = np.zeros_like(z0); psi[..., 1:] = -a * a * z0[..., 1:] / (l[1:] * (l[1:] + 1)); U = -(np.cos(np.radians(lat)) / a) * ((psi * norm) @ dP)
k = 6; Ts = np.apply_along_axis(lambda x: np.convolve(x, np.ones(k) / k, "valid"), 0, Tz); Lx = L[k // 2: k // 2 + len(Ts)]
m = np.load(D + "means.npz")
if "u" in m.files:                                          # the run's own time mean, over the steps of its averaging window
    own = m["u"] if m["lat"][0] < 0 else m["u"][::-1]; late = U[len(U) // 2:].mean(0).T
    print("check: mean of the second year's states against the run's own time mean of u: rms %.3f of %.1f m/s" % (np.sqrt(((late - own) ** 2).mean()), np.sqrt((own ** 2).mean())))

# spectrum of ln p_s: mean square over the sphere at each frequency, Hann window, whole even run
n = len(st) // 6 * 6; h = np.hanning(n); X = lnp[-n:] - (h[:, None, None] * lnp[-n:]).sum(0) / h.sum()
F = np.fft.fft(X * h[:, None, None], axis=0); f = np.fft.fftfreq(n, 1 / 6); pw = (np.abs(F) ** 2 * share).sum((1, 2)) / (n * (h ** 2).sum())
fr = f[1:n // 2]; S = (pw[1:n // 2] + pw[:n // 2:-1]) * n / 6      # variance per (1/sol)
b = np.unique(np.round(np.geomspace(1, len(fr), 90)).astype(int)); near = lambda q: np.abs(fr - q) < 4 / (n / 6)
# lines through the seasons: Hann windows of 20 sols
w = 120; hw = np.hanning(w); hw /= hw.sum(); t = np.arange(w) / 6; at = np.arange(0, len(st) - w + 1, 18); Lc = L[at + w // 2]
def line(q):
    A = np.stack([[np.tensordot(hw * np.exp(s * 2j * np.pi * q * t), lnp[i:i + w] - lnp[i:i + w].mean(0), (0, 0)) for s in (-1, 1)] for i in at])
    return 100 * np.sqrt((np.abs(A) ** 2 * share).sum((1, 2, 3)))
one, two, off = line(1), line(2), line(.5)

seq = LinearSegmentedColormap.from_list("s", ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"])
div = LinearSegmentedColormap.from_list("d", ["#0e3d7e", "#2370cd", "#84b9f3", "#efefef", "#f0a3a3", "#dc3c3d", "#7e1a1b"])
ink, mut, blue, orange = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": mut, "xtick.color": mut, "ytick.color": mut, "axes.titlesize": 11, "axes.titlelocation": "left"})
fig = plt.figure(figsize=(12, 12), layout="constrained"); g = fig.add_gridspec(3, 2)
tick = np.arange(90 * np.ceil(L[0] / 90), L[-1] + 1, 90); names = [f"{int(x) % 360}°" + ("\nyear 2" if 360 <= x < 361 else "") for x in tick]
A = fig.add_subplot(g[0, :]); q = A.pcolormesh(Lx, lat, Ts.T, cmap=seq, shading="nearest", vmin=np.floor(Ts.min() / 10) * 10, vmax=np.ceil(Ts.max() / 10) * 10, rasterized=True)
C = A.contour(Lx[::6], lat, Ts[::6].T, range(120, 280, 20), colors=ink, linewidths=.6); A.clabel(C, fmt="%d", fontsize=8); fig.colorbar(q, ax=A, pad=.01, label="K", aspect=14).outline.set_visible(False)
A.set_xticks(tick, names); A.set_yticks([-90, -60, -30, 0, 30, 60, 90]); A.set_ylim(-86, 86); A.set_ylabel("Latitude")
A.set_xlabel("Season, solar longitude Ls (0° northern spring equinox, 90° northern summer solstice)"); A.set_title("Seasons: surface temperature, averaged round each parallel and over the sol")
W = []
for x, name in ((90, "northern summer solstice (Ls 90°)"), (270, "southern summer solstice (Ls 270°)")):
    y = [v for v in (x, x + 360) if L[0] + 7 < v < L[-1] - 7]; y = y[-1:]; M = abs(L - y[0]) < 7.5 if y else np.zeros(len(L), bool); W.append((name, M, U[M].mean(0) if M.any() else None))
top = np.ceil(max([abs(u).max() for *_, u in W if u is not None] + [10]) / 10) * 10; ax = []
for i, (name, M, u) in enumerate(W):
    B = fig.add_subplot(g[1, i]); ax.append(B); B.set_title(f"Eastward wind, {name}")
    if u is not None:
        q = B.contourf(lat, sig, u, np.linspace(-top, top, 25), cmap=div); C = B.contour(lat, sig, u, np.arange(-240, 241, 20), colors=ink, linewidths=.5); B.clabel(C, fmt="%d", fontsize=7)
        print(name, "states", M.sum(), "max %.0f min %.0f m/s" % (u.max(), u.min()))
    B.set_yscale("log"); B.set_ylim(1, sig.min()); B.set_yticks([v for v in (1, .3, .1, .03, .01) if v >= sig.min()], [str(v) for v in (1, .3, .1, .03, .01) if v >= sig.min()]); B.minorticks_off(); B.set_xticks([-90, -60, -30, 0, 30, 60, 90]); B.set_xlim(-86, 86); B.set_xlabel("Latitude")
    if i == 0: B.set_ylabel("Pressure / surface pressure")
if any(u is not None for *_, u in W): fig.colorbar(q, ax=ax, pad=.01, label="m/s", aspect=18, ticks=np.arange(-240, 241, 40)[np.abs(np.arange(-240, 241, 40)) <= top]).outline.set_visible(False)
B = fig.add_subplot(g[2, 0]); B.loglog(fr, 1e4 * S, color=blue, lw=.7); B.set_xlim(fr[0], 3); B.grid(True, color="#e6e6e6", lw=.6); B.set_axisbelow(True)
for v, s in ((1, "1 per sol"), (2, "2 per sol")): B.annotate(s, (v, 1e4 * S[near(v)].max()), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)
B.set_ylim(top=1e4 * S.max() * 8); B.set_xlabel("Cycles per sol"); B.set_ylabel("Variance, %² per (cycle per sol)"); B.set_title("Days to years: spectrum of ln(surface pressure)")
B = fig.add_subplot(g[2, 1]); B.plot(Lc, one, color=blue, lw=2, label="1 per sol"); B.plot(Lc, two, color=orange, lw=2, label="2 per sol"); B.plot(Lc, off, color="#9c9c9c", lw=1, label="0.5 per sol, for scale")
B.set_xticks(tick, names); B.set_xlim(L[0], L[-1]); B.set_ylim(0); B.grid(True, color="#e6e6e6", lw=.6); B.set_axisbelow(True); B.legend(frameon=False, fontsize=9, ncols=3, loc="upper left"); B.set_ylim(top=1.18 * max(one.max(), two.max()))
B.set_xlabel("Season, solar longitude Ls"); B.set_ylabel("rms over the planet, % of surface pressure"); B.set_title("Tides in surface pressure through the seasons")
for v in fig.axes: v.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"Gray Mars without a boundary-layer scheme, T21L25: {sol[-1]:.0f} sols, six states a sol", x=.01, ha="left", fontsize=14, weight="bold"); fig.savefig(OUT, dpi=130)
print(f"states {len(st)} Ls {L[0]:.1f} to {L[-1]:.1f}; Ts {Ts.min():.1f} to {Ts.max():.1f} K; 1/sol {one.min():.2f}-{one.max():.2f} %, 2/sol {two.min():.2f}-{two.max():.2f} %, between {off.min():.3f}-{off.max():.3f} %")
