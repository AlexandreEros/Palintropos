"""THAI Ben 2: top-of-atmosphere fluxes, their provenance, and temporal variability.

    python thai_flux_figs.py FLUXES.npz FIELDS_DIR RUN_DIR OUTDIR [LABEL]

FLUXES.npz is radflux.py's output, FIELDS_DIR fields.py's per-snapshot grid
fields, RUN_DIR the run directory (for series.json). GCM time means are the
THAI archive files in thai/.

Palintropos flux maps here are RECOMPUTED from the saved snapshots (radflux.py):
the integration held radiation computed every 5 steps from the RAW-filtered
previous level, and stored flux maps only in its checkpoints. The fluxes the
integration actually used appear as global means in series.json (daily) and as
maps in the 14 checkpoints; figure ben2-flux-provenance.png sets the three
side by side.
"""
import json, pathlib, sys, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
from matplotlib.colors import LinearSegmentedColormap
from gcm import A, norm

B = pathlib.Path(__file__).resolve().parent
fx, fields, rd, out = (pathlib.Path(a) for a in sys.argv[1:5]); out.mkdir(parents=True, exist_ok=True)
label = sys.argv[5] if len(sys.argv) > 5 else "Palintropos"
warnings.simplefilter("ignore", RuntimeWarning)

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d9"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
                                                "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.titlesize": 10, "figure.dpi": 150})
P = np.exp(np.linspace(np.log(30.0), np.log(9.0e4), 48))
PTICKS = [0.3, 1, 3, 10, 30, 100, 300, 900]
def paxis(ax):
    ax.set_yscale("log"); ax.set_ylim(900, 0.3); ax.set_yticks(PTICKS); ax.set_yticklabels([f"{t:g}" for t in PTICKS]); ax.minorticks_off()
def gmean(lat, f):
    w = np.cos(np.radians(lat))[:, None] * np.isfinite(f); return np.nansum(f * w) / w.sum()

# -- Palintropos: recomputed snapshot fluxes on the (lat, lon) grid ------------------------------
z = np.load(fx); ny, nx = int(z["nlat"]), int(z["nlon"])
plat, plon = z["lat"].reshape(ny, nx)[:, 0], z["lon"].reshape(ny, nx)[0]
grid = lambda a: a.reshape(a.shape[:-1] + (ny, nx))
snap = {k: grid(z[f"recomputed_snapshot_{k}"]) for k in ("olr", "absorbed_stellar", "toa_net_down")}
sdays = z["snapshot_step"] * float(z["dt"]) / 86400
G = np.load(fields / "grid.npz")
assert np.allclose(G["lat"], plat) and np.allclose((G["lon"] + 180) % 360 - 180, (plon + 180) % 360 - 180), "grid orders differ"
gw = np.repeat(G["w"][:, None] / G["lon"].size, G["lon"].size, 1)
gm = lambda a: (a * gw).sum((-2, -1))          # Gauss-weighted global mean, as the model's own

# -- the GCMs' time-mean TOA fluxes (W m-2): OLR, absorbed stellar -------------------------------
def gcms():
    o = {}
    d = netCDF4.Dataset(B / "thai/Ben2_time_mean_LMDG.nc"); o["LMD-G"] = (d["latitude"][:], d["longitude"][:], A(d["OLR"]), A(d["ASR"]))
    d = netCDF4.Dataset(B / "thai/Ben2_time_mean_ExoCAM.nc"); o["ExoCAM"] = (d["latitude"][:], d["longitude"][:], A(d["FLNT"]), A(d["FSNT"]))
    # ROCKE-3D: both fields are DERIVED here, not taken from a variable of that meaning (see DERIVED).
    d = netCDF4.Dataset(B / "thai/Ben2_time_mean_ROCKE3D.nc")
    o["ROCKE-3D"] = (d["latitude"][:], d["longitude"][:], A(d["olrcs"]) - A(d["lwcrf_toa"]), A(d["incsw_toa"]) - A(d["swup_toa_clrsky"]))
    d = netCDF4.Dataset(B / "thai/Ben2_time_mean_UM.nc"); s = lambda k: A(d["STASH_m01s" + k])
    o["UM"] = (d["latitude"][:], d["longitude"][:], s("02i205"), s("01i207") - s("01i205"))
    return o
DERIVED = {"ROCKE-3D": {
    "olr": "derived: olrcs - lwcrf_toa (clear-sky OLR minus LW cloud forcing; lwcrf_toa is 0 everywhere in the file, so this equals olrcs)",
    "absorbed-stellar": "derived: incsw_toa - swup_toa_clrsky (incident minus CLEAR-SKY outgoing shortwave; the file has no all-sky outgoing shortwave). "
                        "Not the supplied srnf_toa ('NET SOLAR RADIATION, TOA'), whose cos-latitude mean is 288 W m-2, above the incident 225 W m-2; "
                        "the two are not equivalent and srnf_toa is not used"}}
models = {label: norm(plat, plon, snap["olr"].mean(0), snap["absorbed_stellar"].mean(0))}
for n, (la, lo, olr, asr) in gcms().items():
    models[n] = norm(la, lo, olr, asr)
names = list(models)
window = f"days {sdays[0]:.2f}-{sdays[-1]:.2f}, {sdays.size} snapshots"
summary = {"window": window, "global_mean": {}, "derived_gcm_fields": DERIVED}

for idx, (key, what, fname) in enumerate(((0, "outgoing longwave radiation", "ben2-olr.png"),
                                          (1, "absorbed stellar radiation", "ben2-absorbed-stellar.png"))):
    fs = {n: m[2][key] for n, m in models.items()}
    hi = max(np.nanmax(f) for f in fs.values()); levels = np.arange(0, np.ceil(hi / 20) * 20 + 1, 20)
    fig, axs = plt.subplots(2, 3, figsize=(11, 5.6), constrained_layout=True)
    for ax, n in zip(axs.flat, names):
        la, lo = models[n][0], models[n][1]; f = fs[n]; g = gmean(la, f)
        summary["global_mean"].setdefault(n, {})[fname.split(".")[0][5:]] = round(float(g), 2)
        cf = ax.contourf(lo, la, f, levels=levels, cmap=SEQ)
        cs = ax.contour(lo, la, f, levels=levels[::3], colors="white", linewidths=0.5); ax.clabel(cs, fmt="%d", fontsize=6)
        tag = " (recomputed)" if n == label else (" (derived)" if n in DERIVED else "")
        ax.set_title(f"{n}{tag}   mean {g:.1f}")
        ax.set_xticks(range(-180, 181, 90)); ax.set_yticks(range(-90, 91, 45))
    axs.flat[-1].axis("off")
    fig.colorbar(cf, ax=axs, shrink=0.8, label=f"time-mean {what} at the top (W m⁻²)")
    fig.suptitle(f"THAI Ben 2: time-mean {what} at the top. {label} recomputed from its snapshots, {window}")
    fig.supxlabel("longitude (°)"); fig.supylabel("latitude (°)")
    fig.savefig(out / fname); plt.close(fig)

# -- provenance: what the integration used vs what is recomputed ---------------------------------
s = json.loads((rd / "series.json").read_text()); day = np.array(s["day"], float)
cdays = z["checkpoint_step"] * float(z["dt"]) / 86400
fig, axs = plt.subplots(2, 1, figsize=(11, 5.6), constrained_layout=True, sharex=True)
for ax, k, what in zip(axs, ("olr", "absorbed_stellar"), ("outgoing longwave", "absorbed stellar")):
    m = (day > 915) & (day <= 976)
    ax.step(day[m], np.array(s[k])[m], where="pre", color=SERIES[0], lw=2,
            label="used by the integration (daily means, series.json)")
    ax.plot(sdays, gm(snap[k]), color=SERIES[1], lw=1, marker="o", ms=2,
            label="recomputed from each snapshot (radflux.py)")
    ax.plot(cdays, gm(grid(z[f"held_checkpoint_{k}"])), ls="none", marker="D", ms=5, color=SERIES[2],
            label="held at each checkpoint")
    ax.set_ylabel(f"global-mean {what}\n(W m⁻²)"); ax.grid(color=GRID, lw=0.5); ax.ticklabel_format(axis="y", useOffset=False)
axs[1].set_xlabel("model day")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, loc="outside lower center", ncols=3)
fig.suptitle("THAI Ben 2: provenance of the Palintropos top-of-atmosphere fluxes, days 915-976")
fig.savefig(out / "ben2-flux-provenance.png"); plt.close(fig)

# -- temporal variability over the snapshots (Palintropos only: the THAI files hold time means) --
files = sorted(f for f in fields.glob("*.npz") if f.stem != "grid")
assert [int(f.stem) for f in files] == list(z["snapshot_step"]), "fields and fluxes cover different snapshots"
sig = G["sigma"]
def to_p(field, pres):
    o = np.full((P.size,) + field.shape[1:], np.nan)
    for j in range(field.shape[1]):
        for i in range(field.shape[2]):
            x, y = np.log(pres[:, j, i]), field[:, j, i]
            o[:, j, i] = np.interp(np.log(P), x, y, left=np.nan, right=np.nan)
    return o
skin, uz, tp = [], [], []
for f in files:
    q = np.load(f); pres = sig[:, None, None] * q["ps"].astype(float)
    skin.append(q["skin"].astype(float)); uz.append(np.nanmean(to_p(q["u"].astype(float), pres), 2)); tp.append(to_p(q["T"].astype(float), pres))
skin, uz, tp = np.array(skin), np.array(uz), np.array(tp)
sd_skin, sd_olr = skin.std(0, ddof=1), snap["olr"].std(0, ddof=1)
mlat, mlon, (msd_skin, msd_olr) = norm(plat, plon, sd_skin, sd_olr)
sd_uz, sd_T = uz.std(0, ddof=1), np.nanmean(tp.std(0, ddof=1), 2)
fig, axs = plt.subplots(2, 2, figsize=(11, 7.2), constrained_layout=True)
for ax, f, t, u in ((axs[0, 0], msd_skin, "surface (skin) temperature", "K"), (axs[0, 1], msd_olr, "outgoing longwave (recomputed)", "W m⁻²")):
    cf = ax.contourf(mlon, mlat, f, levels=12, cmap=SEQ)
    ax.set_title(f"{t}: temporal standard deviation"); ax.set_xticks(range(-180, 181, 90)); ax.set_yticks(range(-90, 91, 45))
    ax.set_xlabel("longitude (°)"); ax.set_ylabel("latitude (°)"); fig.colorbar(cf, ax=ax, label=u)
for ax, f, t, u in ((axs[1, 0], sd_uz, "zonal-mean zonal wind: temporal standard deviation", "m s⁻¹"),
                    (axs[1, 1], sd_T, "temperature: zonal mean of the local temporal standard deviation", "K")):
    cf = ax.contourf(plat, P / 100, f, levels=12, cmap=SEQ); paxis(ax)
    ax.set_title(t); ax.set_xticks(range(-90, 91, 45)); ax.set_xlabel("latitude (°)"); ax.set_ylabel("pressure (hPa)"); fig.colorbar(cf, ax=ax, label=u)
fig.suptitle(f"THAI Ben 2: temporal standard deviation over the snapshots. {label}, {window}")
fig.savefig(out / "ben2-variability.png"); plt.close(fig)

lon2 = np.broadcast_to(plon, sd_skin.shape)
summary["variability"] = {
    "estimator": "sample standard deviation (ddof=1) over the 244 six-hourly snapshots; successive snapshots are correlated, so this describes variability, not an uncertainty",
    "skin_temperature_K": {"area_mean": round(float(gm(sd_skin)), 3), "max": round(float(sd_skin.max()), 2),
                           "dayside_area_mean": round(float((sd_skin * gw)[abs(lon2) <= 90].sum() / gw[abs(lon2) <= 90].sum()), 3),
                           "nightside_area_mean": round(float((sd_skin * gw)[abs(lon2) > 90].sum() / gw[abs(lon2) > 90].sum()), 3)},
    "olr_recomputed_W_m2": {"area_mean": round(float(gm(sd_olr)), 3), "max": round(float(sd_olr.max()), 2)},
    "global_mean_series_std": {"olr_recomputed_W_m2": round(float(gm(snap["olr"]).std(ddof=1)), 4),
                               "absorbed_stellar_recomputed_W_m2": round(float(gm(snap["absorbed_stellar"]).std(ddof=1)), 4),
                               "skin_temperature_K": round(float(gm(skin).std(ddof=1)), 4)},
    "zonal_mean_u_m_s": {"max": round(float(np.nanmax(sd_uz)), 2), "at_hPa": round(float(P[np.unravel_index(np.nanargmax(sd_uz), sd_uz.shape)[0]] / 100), 2),
                         "at_lat": round(float(plat[np.unravel_index(np.nanargmax(sd_uz), sd_uz.shape)[1]]), 1)},
    "temperature_K": {"max_zonal_mean_of_local_std": round(float(np.nanmax(sd_T)), 2)}}
(out / "flux-variability-summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps(summary, indent=1))
