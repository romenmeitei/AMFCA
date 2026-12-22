from pathlib import Path
import csv, numpy as np, matplotlib.pyplot as plt

D = Path(__file__).resolve().parent
data = list(csv.DictReader(open(D / "paired.csv")))
plt.rcParams.update(
    {
        "font.size": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#8799a5",
        "text.color": "#163341",
    }
)
fig, axs = plt.subplots(1, 4, figsize=(7.05, 2.65), sharey=True)
fig.subplots_adjust(left=0.222, right=0.98, top=0.82, bottom=0.17, wspace=0.24)
for ax, name, title, lim, ticks in zip(
    axs,
    ["dNDVI", "dMNDWI", "dNBR", "RMS"],
    ["a   ΔNDVI", "b   ΔMNDWI", "c   ΔNBR", "d   RMS"],
    [(-1, 0), (0, 0.51), (-0.8, 0), (0.069, 0.135)],
    [[-1, -0.5, 0], [0, 0.2, 0.4], [-0.8, -0.4, 0], [0.08, 0.1, 0.12]],
):
    ax.set_title(title, loc="left", weight="bold", fontsize=9, pad=8)
    ax.set_xlim(lim)
    ax.set_xticks(ticks)
    ax.set_ylim(4.6, -0.6)
    ax.set_yticks(range(5), [r["patch"] + "  (" + r["n"] + ")" for r in data])
    ax.tick_params(axis="y", length=0, pad=6)
    ax.grid(axis="y", color="#dae3e6", lw=0.6)
    if name == "RMS":
        ax.axvline(0.08, ls="--", color="#af4819", lw=1)
    for j, r in enumerate(data):
        lo, m, hi = [float(r[name + "_p" + k]) for k in ["25", "50", "75"]]
        ax.plot([lo, hi], [j, j], lw=2, color="#007572")
        ax.scatter(
            m, j, s=32, edgecolor="white", linewidth=0.6, color="#14384e", zorder=4
        )
for ext in ["pdf", "svg", "tif", "png"]:
    fig.savefig(
        D / ("AMFCA_Paired_Change." + ext),
        dpi=600 if ext == "tif" else 150,
        **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tif" else {})
    )
