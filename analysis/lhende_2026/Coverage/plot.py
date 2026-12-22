import numpy as np, csv, matplotlib.pyplot as plt
from pathlib import Path

D = Path(__file__).resolve().parent


def read(f, **kw):
    return [
        r
        for r in csv.DictReader(open(D / (f + ".csv")))
        if float(r["RMS"]) == 0.08 and all(float(r[k]) == v for k, v in kw.items())
    ]


a, b = read("bounds")
s = read("standardized", side_m=1000, offset_e=0, offset_n=0, width_pct=10)[0]
h = read("support_filter", side_m=1000, offset_e=0, offset_n=0, min_coverage=0.9)[0]
c = read("bootstrap_pp", offset_e=0, offset_n=0)
plt.rcParams.update(
    {
        "font.size": 8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#697b86",
        "text.color": "#1c3344",
        "xtick.color": "#1c3344",
        "ytick.color": "#1c3344",
    }
)
fig = plt.figure(figsize=(174 / 25.4, 127 / 25.4))
ax = fig.add_axes([0.21, 0.64, 0.75, 0.245])
bx = fig.add_axes([0.21, 0.335, 0.75, 0.19])
cx = fig.add_axes([0.21, 0.083, 0.75, 0.135])
teal = "#006f70"
red = "#b64d1e"
navy = "#244662"
for m, title, xmax in [
    (ax, "a   Concurrence among observed SAR candidates (%)", 50),
    (bx, "b   R05 minus R06 in block resamples (percentage points)", 35),
    (cx, "c   Possible concurrence across all SAR candidates (%)", 70),
]:
    m.set_title(title, loc="left", pad=8, fontsize=8.6, weight="bold")
    m.set_xlim(0, xmax)
    m.grid(axis="x", lw=0.5, color="#d9e3e6")
    m.set_axisbelow(True)
    m.tick_params(axis="y", length=0)
    m.tick_params(axis="x", length=2)
for j, (v, col) in enumerate(
    [
        ([a["observed_pct"], s["pct05"], h["R05_pct"]], teal),
        ([b["observed_pct"], s["pct06"], h["R06_pct"]], red),
    ]
):
    bars = ax.barh(
        np.arange(3) + 0.18 * (2 * j - 1),
        np.array(v, float),
        height=0.295,
        color=col,
        label="R0" + str(j + 5),
    )
    ax.bar_label(bars, fmt="%.2f", padding=3, size=7)
ax.set_yticks(range(3), ["Observed", "Standardized", "≥90% coverage"])
ax.invert_yaxis()
ax.legend(loc="upper right", bbox_to_anchor=(1.01, 1.43), ncol=2, frameon=False)
for k, row in enumerate(c):
    l, v, u = [float(row[x]) for x in ["p025", "median", "p975"]]
    bx.plot([l, u], [k, k], lw=2.3, color=navy)
    bx.scatter(v, k, c=navy, s=24)
    for x, pad, al in [(l, -0.6, "right"), (u, 0.6, "left")]:
        bx.text(x + pad, k, f"{x:.2f}", ha=al, va="center", fontsize=7.3)
bx.set_yticks(range(3), ["500 m", "1,000 m", "2,000 m"])
bx.set_ylim(2.5, -0.5)
for j, (row, col) in enumerate([(a, teal), (b, red)]):
    l, v, u = [float(row[x]) for x in ["lower_pct", "observed_pct", "upper_pct"]]
    cx.plot([l, u], [j, j], lw=4, c=col, alpha=0.6, solid_capstyle="butt")
    cx.scatter(v, j, c=col, s=22)
    for x, pad, al in [(l, -1, "right"), (u, 1, "left")]:
        cx.text(x + pad, j, f"{x:.2f}", ha=al, va="center", size=7.3)
cx.set_yticks([0, 1], ["R05", "R06"])
cx.set_ylim(1.5, -0.5)
for ext in ["pdf", "svg", "png", "tif"]:
    fig.savefig(
        D / ("Coverage." + ext),
        dpi=600 if ext == "tif" else 180,
        **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tif" else {}),
    )
