"""Run C's approach to radiative equilibrium over 976 days (160 orbits).

    python spinup_fig.py [SERIES_JSON] [OUTDIR]

Defaults: ../capsule/series.json and ../figures. Writes ben2-spinup.png
(300 dpi) and ben2-spinup.pdf. It reads only the run's daily global means
(the fluxes the integration used); nothing is recomputed.

Panels: (a) global-mean surface temperature, with the four THAI GCMs'
Ben 2 values (Turbet et al. 2022, Table 4) marked at the right; (b) OLR and
absorbed stellar flux; (c) their difference, the net downward flux at the
top. The shaded band is the last ten orbits (days 915-976), the THAI
averaging window, which the replay (#136) re-ran with 6-hourly snapshots.
"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

here = pathlib.Path(__file__).resolve().parent
series = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / "capsule/series.json"
out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else here.parent / "figures"
out.mkdir(parents=True, exist_ok=True)

S = json.loads(series.read_text())
# day 0 is the initial state, before any radiation call: its fluxes are 0
first = 1
day = S["day"][first:]
col = {k: v[first:] for k, v in S.items() if isinstance(v, list) and len(v) == len(S["day"])}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d9"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
THAI = {"ExoCAM": (245, 179), "LMD-G": (242, 174), "ROCKE-3D": (242, 184), "UM": (239, 182)}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.titlesize": 10, "axes.spines.top": False,
                     "axes.spines.right": False})

fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.0), sharex=True,
                         gridspec_kw={"height_ratios": [1.2, 1.2, 0.8]})
for ax in axes:
    ax.axvspan(915, 976, color=GRID, alpha=0.6, lw=0)
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)

a, b, c = axes
a.plot(day, col["mean_surface_temperature"], color=BLUE, lw=1.6)
a.set_ylabel("surface temperature (K)")
a.set_title("THAI Ben 2 in Palintropos (run C): global means over 976 days", loc="left")
for name, (ts, _) in THAI.items():
    a.plot(992, ts, marker="_", ms=9, mew=1.8, color=MUTED, clip_on=False)
a.text(1004, 242, "THAI GCMs\n239–245 K", va="center", fontsize=8, color=MUTED,
       clip_on=False)
a.text(945.5, 1.0, "last 10\norbits", ha="center", va="bottom", fontsize=8, color=MUTED,
       transform=a.get_xaxis_transform())

b.plot(day, col["olr"], color=ORANGE, lw=1.6, label="outgoing longwave")
b.plot(day, col["absorbed_stellar"], color=BLUE, lw=1.6, label="absorbed stellar")
for name, (_, olr) in THAI.items():
    b.plot(992, olr, marker="_", ms=9, mew=1.8, color=MUTED, clip_on=False)
b.text(1004, 179, "THAI OLR\n174–184", va="center", fontsize=8, color=MUTED,
       clip_on=False)
b.set_ylabel("flux at the top (W m$^{-2}$)")
b.legend(frameon=False, loc="upper right")

c.plot(day, col["toa_net_down"], color=GREEN, lw=1.2)
c.axhline(0, color=MUTED, lw=0.8)
c.set_yscale("symlog", linthresh=1.0)
c.set_yticks([-100, -10, -1, 0, 1])
c.set_yticklabels(["−100", "−10", "−1", "0", "1"])
c.set_ylabel("net down (W m$^{-2}$)\nsymmetric log")
c.set_xlabel("time (Earth days; one orbit = 6.1 days)")
c.set_xlim(0, 976)
c.set_ylim(-300, 3)
fig.align_ylabels(axes)
fig.subplots_adjust(right=0.84, hspace=0.14)
for ext in ("png", "pdf"):
    fig.savefig(out / f"ben2-spinup.{ext}", dpi=300)
print("wrote", sorted(p.name for p in out.glob("ben2-spinup.*")))
