import csv, numpy as np, matplotlib.pyplot as plt
from pathlib import Path

D = Path(__file__).resolve().parent


def read(f):
    with (D / (f + ".csv")).open() as h:
        return list(csv.DictReader(h))


a = read("benchmark")
s = read("sensitivity")
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#a9b2bb",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "text.color": "#182c3a",
        "xtick.color": "#314858",
        "ytick.color": "#182c3a",
    }
)
fig, (ax, bx) = plt.subplots(
    1, 2, figsize=(174 / 25.4, 94 / 25.4), gridspec_kw={"width_ratios": [1.5, 1]}
)
fig.subplots_adjust(left=0.205, right=0.982, bottom=0.16, top=0.78, wspace=0.26)
for ax0, t in zip([ax, bx], ["a   Area flagged (%)", "b   Patch count"]):
    ax0.set_title(t, loc="left", weight="bold", fontsize=9, pad=9)
    ax0.tick_params(axis="y", length=0, pad=6)
    ax0.tick_params(axis="x", length=3)
    ax0.set_ylim(4.65, -0.65)
    ax0.set_axisbelow(True)
    ax0.grid(axis="x", color="#dfe6ea", lw=0.55)
ax.set_xlim(0, 47)
ax.set_xticks([0, 10, 20, 30, 40])
bx.set_xlim(0, 3500)
bx.set_xticks([0, 1000, 2000, 3000])
ax.set_yticks(
    range(5),
    ["SAR Class 3", "Optical RMS", "NDVI decline", "SAR or RMS", "SAR and RMS"],
)
bx.set_yticks([])
for i, c in enumerate(["#006d70", "#a34821"]):
    v = a[i * 5 : i * 5 + 5]
    y = np.arange(5) + 0.185 * (2 * i - 1)
    for f, key in [(ax, "pct_common"), (bx, "patches")]:
        vals = [float(r[key]) for r in v]
        bars = f.barh(
            y,
            vals,
            height=0.32,
            color=c,
            label=["R05   (63,857 cells)", "R06   (29,996 cells)"][i],
        )
        f.bar_label(
            bars,
            labels=[format(k, ".1f" if f == ax else ",.0f") for k in vals],
            padding=2,
            fontsize=7.5,
        )
fig.legend(
    *ax.get_legend_handles_labels(),
    loc="upper center",
    ncol=2,
    frameon=False,
    bbox_to_anchor=(0.54, 0.995)
)
ax.set_xlabel("Share of jointly observed area")
bx.set_xlabel("Four-neighbour components")
for fmt in ("pdf", "svg", "png", "tif"):
    fig.savefig(
        D / ("Rule_comparison." + fmt),
        dpi=600 if fmt == "tif" else 200,
        **({"pil_kwargs": {"compression": "tiff_lzw"}} if fmt == "tif" else {})
    )
