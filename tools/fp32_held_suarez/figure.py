"""The figure of docs/validation/fp32-held-suarez/README.md, from its evidence.

    python -m tools.fp32_held_suarez.figure docs/validation/fp32-held-suarez/t4
"""
from __future__ import annotations

import json
import pathlib
import sys

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = (("64-64-profile", "production", "FP64", "#257de0"),
          ("cast32", "cast32", "FP32, full fields", "#f47230"),
          ("32-32-profile", "32/32/profile", "FP32 anomalies", "#00b894"))


def main(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = pathlib.Path(folder)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": SOFT, "text.color": INK,
                         "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)
    for name, _, label, color in SERIES:
        s = json.loads((folder / f"climate-{name}" / "series.json").read_text())
        p = [abs(x / s["mean_ps"][0] - 1) for x in s["mean_ps"]]
        a.plot(s["day"][1:], p[1:], color=color, lw=2 if name != "64-64-profile" else 4,
               alpha=0.55 if name == "64-64-profile" else 1, label=label)
    a.set(yscale="log", xlabel="Day", title="Global-mean surface pressure, |relative change|")
    d = json.loads((folder / "divergence.json").read_text())
    days = [h / 24 for h in d["hours"]]
    for _, name, label, color in SERIES[1:]:
        b.plot(days, [x["T"] for x in d["distance"][name]], color=color, lw=2, label=label)
    b.plot(days, [x["T"] for x in d["distance"]["64/64 from the rounded state"]], color="#257de0",
           lw=2, label="FP64 from an FP32-rounded start")
    b.set(yscale="log", xlabel="Day", title="RMS temperature distance from FP64 (K)")
    for ax in (a, b):
        ax.title.set(fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK)
    fig.savefig(folder.parent / "fp32-held-suarez.png", dpi=160)


if __name__ == "__main__":
    main(sys.argv[1])
