"""THAI Ben 2 comparison figures: Palintropos window means against the four THAI GCMs.

    python thai_figs.py WINDOW.npz OUTDIR [LABEL]

WINDOW.npz is analyze.py's output (time means of the snapshots in the window).
GCM time means are the THAI archive files in thai/ (gcm.load). Every field is
interpolated to pressure from its own time-mean pressure, as the GCM files provide it.
"""
import json, pathlib, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from gcm import load, norm

B = pathlib.Path(__file__).resolve().parent
win, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
label = sys.argv[3] if len(sys.argv) > 3 else "Palintropos"
P = np.exp(np.linspace(np.log(30.0), np.log(9.0e4), 48))           # Pa, common pressure axis
PTICKS = [0.3, 1, 3, 10, 30, 100, 300, 900]
def paxis(ax):
    ax.set_yscale("log"); ax.set_ylim(900, 0.3); ax.set_yticks(PTICKS); ax.set_yticklabels([f"{t:g}" for t in PTICKS]); ax.minorticks_off()

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d9"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # validated slots 1-5, fixed order
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
                                                "#2370cd", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#2370cd", "#84b9f3", "#efefef",
                                                "#f5a3a3", "#ec4647", "#8f1d1e"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.titlesize": 10, "figure.dpi": 150})

def to_p(field, pres):
    """(K, ny, nx) on model levels with pressure ``pres`` -> (len(P), ny, nx), log-p
    linear, NaN outside each column's range."""
    o = np.full((P.size,) + field.shape[1:], np.nan)
    for j in range(field.shape[1]):
        for i in range(field.shape[2]):
            x, y = np.log(pres[:, j, i]), field[:, j, i]; s = np.argsort(x); x, y = x[s], y[s]
            g = np.isfinite(x + y)
            if g.sum() > 2:
                o[:, j, i] = np.interp(np.log(P), x[g], y[g], left=np.nan, right=np.nan)
    return o

# -- models: (lat ascending, lon in [-180, 180), Ts, p, u, T) ---------------------------
z = np.load(win)
pres = z["sigma"][:, None, None] * z["mean_ps"][None]
lat, lon, (ts, p, u, T) = norm(z["lat"], z["lon"], z["mean_skin"], pres, z["mean_u"], z["mean_T"])
models = {label: (lat, lon, ts, p, u, T)}
for name, (la, lo, s, pp, uu, vv, tt, isr) in load().items():
    if name == "760-d slab":
        continue
    la, lo, (s, pp, uu, tt) = norm(la, lo, s, pp, uu, tt)
    models[name] = (la, lo, s, pp, uu, tt)
names = list(models)
days = z["t"]
window = f"days {days[0]:.2f}-{days[-1]:.2f}, {days.size} snapshots"

# -- 1. surface temperature maps --------------------------------------------------------
lo_, hi_ = min(np.nanmin(m[2]) for m in models.values()), max(np.nanmax(m[2]) for m in models.values())
levels = np.arange(np.floor(lo_ / 10) * 10, np.ceil(hi_ / 10) * 10 + 1, 10)
fig, axs = plt.subplots(2, 3, figsize=(11, 5.6), constrained_layout=True)
for ax, n in zip(axs.flat, names):
    la, lo, s = models[n][:3]
    cf = ax.contourf(lo, la, s, levels=levels, cmap=SEQ)
    cs = ax.contour(lo, la, s, levels=levels[::3], colors="white", linewidths=0.5)
    ax.clabel(cs, fmt="%d", fontsize=6)
    ax.set_title(f"{n}   mean {np.nansum(s * np.cos(np.radians(la))[:, None]) / np.nansum(np.isfinite(s) * np.cos(np.radians(la))[:, None]):.1f} K")
    ax.set_xticks(range(-180, 181, 90)); ax.set_yticks(range(-90, 91, 45))
axs.flat[-1].axis("off")
fig.colorbar(cf, ax=axs, shrink=0.8, label="time-mean surface temperature (K)")
fig.suptitle(f"THAI Ben 2: surface temperature (substellar point at 0°, 0°). {label}: {window}")
fig.supxlabel("longitude (°)"); fig.supylabel("latitude (°)")
fig.savefig(out / "ben2-surface-temperature.png"); plt.close(fig)

# -- 2. zonal-mean zonal wind -----------------------------------------------------------
with np.errstate(all="ignore"):
    import warnings; warnings.simplefilter("ignore", RuntimeWarning)
    zm = {n: np.nanmean(to_p(m[4], m[3]), axis=2) for n, m in models.items()}
lim = 100.0                                         # m/s; stronger winds are shown as the end colour
fig, axs = plt.subplots(2, 3, figsize=(11, 6), constrained_layout=True, sharey=True)
for ax, n in zip(axs.flat, names):
    la = models[n][0]
    cf = ax.contourf(la, P / 100, zm[n], levels=np.linspace(-lim, lim, 21), cmap=DIV,
                     norm=TwoSlopeNorm(0, -lim, lim), extend="both")
    cs = ax.contour(la, P / 100, zm[n], levels=np.arange(-100, 101, 10), colors=INK, linewidths=0.4)
    ax.clabel(cs, fmt="%d", fontsize=6)
    paxis(ax); ax.set_title(f"{n}   max {np.nanmax(zm[n]):.0f} m/s")
    ax.set_xticks(range(-90, 91, 45))
axs.flat[-1].axis("off")
fig.colorbar(cf, ax=axs, shrink=0.8, ticks=range(-100, 101, 20), label="zonal-mean zonal wind (m s⁻¹)")
fig.suptitle(f"THAI Ben 2: zonal-mean zonal wind. {label}: {window}")
fig.supxlabel("latitude (°)"); fig.supylabel("pressure (hPa)")
fig.savefig(out / "ben2-zonal-wind.png"); plt.close(fig)

# -- 3. temperature profiles ------------------------------------------------------------
def column(m, kind):
    la, lo, _, p, _, T = m; Tp = to_p(T, p)
    if kind == "global":
        w = np.cos(np.radians(la))[None, :, None] * np.isfinite(Tp)
        return np.nansum(np.nan_to_num(Tp) * w, (1, 2)) / np.where(w.sum((1, 2)) > 0, w.sum((1, 2)), np.nan)
    j = np.abs(la).argmin(); i = np.abs(((lo - (0 if kind == "substellar" else 180)) + 180) % 360 - 180).argmin()
    return Tp[:, j, i]
fig, axs = plt.subplots(1, 3, figsize=(11, 4.4), constrained_layout=True, sharey=True)
for ax, kind in zip(axs, ("global", "substellar", "antistellar")):
    for c, n in zip(SERIES, names):
        prof = column(models[n], kind)
        ax.plot(prof, P / 100, color=c, lw=2 if n == label else 1.4, label=n)
    paxis(ax); ax.grid(color=GRID, lw=0.5)
    ax.set_title({"global": "global mean", "substellar": "substellar point",
                  "antistellar": "antistellar point"}[kind])
    ax.set_xlabel("temperature (K)")
axs[0].set_ylabel("pressure (hPa)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="outside lower center", ncols=len(names))
fig.suptitle(f"THAI Ben 2: time-mean temperature profiles. {label}: {window}")
fig.savefig(out / "ben2-temperature-profiles.png"); plt.close(fig)
print("wrote", sorted(p.name for p in out.glob("*.png")))
