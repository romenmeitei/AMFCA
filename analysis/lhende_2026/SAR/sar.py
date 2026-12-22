from pathlib import Path
import sys, csv
import numpy as np
from scipy.ndimage import label

D = Path(__file__).resolve().parent
with np.load(D.parent / "Benchmark" / "inputs.npz") as u:
    a, z, r, p, t = [u[k] for k in ("a", "z", "r", "p", "t")]


def write(name, rows):
    with (D / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summary(i, cl, T, control):
    h = (z == i) & (a != 255)
    v = np.isfinite(r) & h
    q = h & (cl == 3)
    b = v & (r >= 0.08) & q
    base = v & (r >= 0.08) & (a == 3)
    ids, n = label(b)
    sizes = np.bincount(ids.ravel())[1:]
    return dict(
        reach="R0" + str(i),
        threshold_db=T,
        controls=control,
        SAR_cells=int(q.sum()),
        SAR_km2=round(0.0004 * q.sum(), 4),
        assessable=int((q & v).sum()),
        both=int(b.sum()),
        both_km2=round(0.0004 * b.sum(), 4),
        patches=n,
        singletons=int((sizes == 1).sum()),
        median_px=np.median(sizes) if n else "",
        largest_px=max(sizes, default=0),
        IoU_vs_original=(b & base).sum() / (b | base).sum(),
        retained_original_fraction=(b & base).sum() / base.sum(),
    )


base = []
for i in [5, 6]:
    h = z == i
    assert np.isin(a[h], [0, 1, 2, 3]).all()
    for name, c in [("none", np.where(a == 2, 3, a)), ("both", a)]:
        base.append(summary(i, c, 2.5, name))
    assert base[-1]["patches"] == [935, 357][i - 5]
write("baseline.csv", base)
if len(sys.argv) < 2:
    sys.exit(
        "Baseline complete. Pass S02_sar_control_metrics.tif as the first argument for sensitivity."
    )
import rasterio as rio

with rio.open(sys.argv[1]) as s:
    assert (
        s.crs.to_epsg() == 32645
        and s.transform == rio.Affine(*t)
        and s.shape == a.shape
        and s.count == 10
    )
    print(s.descriptions)
    e, c1, c2, contrast, dvv, dvh, count = (
        s.read([1, 2, 3, 4, 5, 6, 10], masked=True).astype(float).filled(np.nan)
    )
h = (z > 0) & (a != 255)
for val in [e, c1, c2]:
    assert np.all(np.isfinite(val[h]) & (val[h] >= 0))
assert np.allclose(e[h], np.maximum(abs(dvv[h]), abs(dvh[h])), atol=1e-4)
assert np.allclose(contrast[h], (e - np.maximum(c1, c2))[h], atol=1e-4)


def classify(T, c):
    return np.where(e > T, np.where(c > T, 2, 3), np.where(c > T, 1, 0))


control = np.maximum(c1, c2)
bad = h & (classify(2.5, control) != a)
print("S01 mismatches", bad.sum())
if bad.any() or not np.array_equal(count[h], ((c1 > 2.5).astype(int) + (c2 > 2.5))[h]):
    raise ValueError("Review export precision or masks before interpreting sensitivity")
rows = []
ret = []
for T in (1.5, 2.0, 2.5, 3.0, 3.5):
    for name, c in [("both", control), ("first_only", c1), ("second_only", c2)]:
        cl = classify(T, c)
        for i in [5, 6]:
            rows.append(summary(i, cl, T, name))
            inside = (z == i) & (p > 0)
            ids = p[inside]
            k = np.bincount(ids)
            kept = np.bincount(ids[cl[inside] == 3], minlength=len(k))
            for id in np.flatnonzero(k):
                ret.append(
                    dict(
                        reach="R0" + str(i),
                        threshold_db=T,
                        controls=name,
                        raster_id=id,
                        original_px=k[id],
                        retained_px=kept[id],
                        fraction=kept[id] / k[id],
                    )
                )
write("sensitivity.csv", rows)
write("patch_retention.csv", ret)
import matplotlib.pyplot as plt

Ts = [1.5, 2.0, 2.5, 3.0, 3.5]
names = {
    1: "R05_P0001",
    3: "R05_P0003",
    8: "R05_P0008",
    9: "R05_P0009",
    945: "R06_P0010",
}
write(
    "priority.csv",
    [dict(patch=names[f["raster_id"]], **f) for f in ret if f["raster_id"] in names],
)
joint = []
stable = []
summary_rows = []
with rio.open(
    D / "concurrence.tif",
    "w",
    driver="GTiff",
    height=a.shape[0],
    width=a.shape[1],
    count=5,
    crs="EPSG:32645",
    transform=rio.Affine(*t),
    dtype="uint8",
    nodata=255,
    compress="deflate",
) as dst:
    for j, T in enumerate(Ts):
        mask = (e > T) & (control <= T)
        dst.write(
            np.where(h & np.isfinite(r), mask & (r >= 0.08), 255).astype("uint8"), j + 1
        )
        dst.set_band_description(j + 1, f"{T:.1f} dB both controls RMS >= 0.08")
        for i in (5, 6):
            area = h & (z == i)
            sel = area & mask & np.isfinite(r)
            for opt in [0.06, 0.08, 0.10]:
                flag = sel & (r >= opt)
                ids, num = label(flag)
                sizes = np.bincount(ids.ravel())[1:]
                joint.append(
                    dict(
                        reach="R0" + str(i),
                        SAR_db=T,
                        RMS=opt,
                        assessable=sel.sum(),
                        both=flag.sum(),
                        km2=round(flag.sum() * 0.0004, 4),
                        conditional_pct=flag.sum() * 100 / sel.sum(),
                        patches=num,
                        largest_px=max(sizes, default=0),
                        p90_px=np.percentile(sizes, 90),
                    )
                )
with rio.open(D / "concurrence.tif") as src:
    maps = src.read() == 1
assert np.array_equal(maps[2], p > 0)
for id in [5, 6, *names]:
    q = (p == id) if id in names else ((p > 0) & (z == id))
    for start, end in [(0, 5), (1, 4)]:
        n = int(np.all(maps[start:end, q], axis=0).sum())
        stable.append(
            dict(
                region=names.get(id, "R0" + str(id)),
                low_db=Ts[start],
                high_db=Ts[end - 1],
                original=q.sum(),
                common=n,
                pct=100 * n / q.sum(),
            )
        )
write("joint.csv", joint)
write("persistence.csv", stable)
assert len(ret) == 19380 and len(rows) == 30
plt.rcParams.update(
    {
        "font.size": 8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#78888e",
        "text.color": "#17364a",
        "xtick.color": "#17364a",
        "ytick.color": "#17364a",
    }
)
fig, axes = plt.subplots(2, 2, figsize=(174 / 25.4, 124 / 25.4))
fig.subplots_adjust(
    left=0.08, right=0.97, bottom=0.12, top=0.875, hspace=0.58, wspace=0.28
)
for ax, key, title in zip(
    axes.flat,
    ["SAR_km2", "both_km2", "patches", "IoU_vs_original"],
    [
        "a   Event-only SAR area (km²)",
        "b   Concurrence area (km²)",
        "c   Four-neighbour patch count",
        "d   Overlap with 2.5 dB map (IoU)",
    ],
):
    ax.set_title(title, loc="left", weight="bold", size=9, pad=6)
    ax.set_xticks(Ts)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#d5dfe2", lw=0.5)
    ax.axvline(2.5, c="#85919b", ls=":", lw=1)
    for reach, color, marker in [("R05", "#00776e", "o"), ("R06", "#b4471c", "s")]:
        y = [v[key] for v in rows if v["controls"] == "both" and v["reach"] == reach]
        ax.plot(
            Ts,
            y,
            marker=marker,
            c=color,
            label=reach,
            lw=1.6,
            ms=4,
            ls="-" if reach == "R05" else "--",
        )
    ax.set_ylim(0, max(line.get_ydata().max() for line in ax.lines[1:]) * 1.12)
for ax in axes[1]:
    ax.set_xlabel("SAR threshold (dB)")
fig.legend(
    *axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False
)
for ext in ["png", "pdf", "svg", "tif"]:
    fig.savefig(
        D / ("SAR_sensitivity." + ext),
        dpi=600 if ext == "tif" else 190,
        **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tif" else {}),
    )
lookup = {(j["SAR_db"], j["RMS"], j["reach"]): j["conditional_pct"] for j in joint}
write(
    "paired_differences.csv",
    [
        dict(
            SAR_db=T,
            RMS=o,
            R05_pct=lookup[T, o, "R05"],
            R06_pct=lookup[T, o, "R06"],
            difference_pp=lookup[T, o, "R05"] - lookup[T, o, "R06"],
        )
        for T in Ts
        for o in [0.06, 0.08, 0.10]
    ],
)
