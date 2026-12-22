from pathlib import Path
import numpy as np, rasterio as rio, json, csv, itertools
from rasterio.windows import Window
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from scipy.ndimage import label

D = Path(__file__).resolve().parent
U = D.parent / "upload"


def save(name, rows):
    with (D / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def build():
    with rio.open(U / "S01_sar_control_pattern.tif") as s, rio.open(
        U / "R03_optical_change_metrics_RETRY.tif"
    ) as o:
        assert s.crs == o.crs == rio.CRS.from_epsg(32645) and s.res == (20, 20)
        t = s.transform
        x, y = (~o.transform) * (t.c, t.f)
        win = Window(round(x), round(y), s.width, s.height)
        assert o.window_transform(win) == t and [
            o.descriptions[i - 1] for i in [7, 13]
        ] == ["dNDVI", "spectral_rms"]
        a = s.read(1, masked=True).filled(255)
        n, r = o.read([7, 13], window=win, masked=True).filled(np.nan)

        def burn(file, field):
            feats = json.load(open(U / file))["features"]
            return rasterize(
                [
                    (transform_geom(4326, 32645, f["geometry"]), field(f["properties"]))
                    for f in reversed(feats)
                ],
                out_shape=s.shape,
                transform=t,
                dtype="int32",
            )

        z = burn(
            "river_reference_buffers_500m.geojson", lambda d: int(d["zone_id"][1:])
        )
        p = burn("candidate_patches_4n_WGS84.geojson", lambda d: d["raster_id"])
        a[z == 0] = 255
        n[z == 0] = np.nan
        r[z == 0] = np.nan
        np.savez_compressed(
            D / "inputs.npz", a=a, n=n, r=r, z=z, p=p, t=np.array(t)[:6]
        )


build()
with np.load(D / "inputs.npz") as inp:
    a, n, r, z, p, t = [inp[k] for k in "anrzpt"]
primary = []
pairs = []
checks = []
sens = []
parts = []
out = np.full((6, *a.shape), 255, dtype="uint8")
for i, reach in [(5, "R05"), (6, "R06")]:
    h = z == i
    heart = h & (a != 255) & np.isfinite(r)
    v = heart & np.isfinite(n)
    sar = a == 3
    opt = r >= 0.08
    assert np.array_equal(h & (p > 0), heart & sar & opt)
    out[0, h] = i

    def stats(q, rule):
        ids, count = label(q)
        b = np.bincount(ids.ravel())[1:]
        k = int(q.sum())
        return dict(
            reach=reach,
            rule=rule,
            cells=k,
            km2=round(k * 0.0004, 4),
            pct_common=round(100 * k / v.sum(), 4),
            patches=count,
            singletons=int((b == 1).sum()),
            median_cells=np.median(b),
            largest_cells=max(b),
            km2_min4=round(b[b >= 4].sum() * 0.0004, 4),
            patches_min4=(b >= 4).sum(),
        )

    ids, count = label(heart & sar & opt)
    un = np.unique(np.stack([p[ids > 0], ids[ids > 0]], 1), axis=0)
    assert count == len(un) == len(set(un[:, 0])) == [935, 357][i - 5]
    checks.append(
        dict(
            reach=reach,
            corridor=h.sum(),
            SAR_RMS=heart.sum(),
            common=v.sum(),
            excluded_for_NDVI=(heart & ~v).sum(),
            original_patches=count,
            mismatch_px=((h & (p > 0)) ^ (heart & sar & opt)).sum(),
        )
    )
    for cut in [0.06, 0.08, 0.10]:
        F = v & (r >= cut)
        S = v & sar
        for key, q in [("M2", F), ("M4", S | F), ("M5", S & F)]:
            sens.append(dict(cutoff=cut, **stats(q, key)))
    sens.append(dict(cutoff="<=-0.30", **stats(v & (n <= -0.30), "M3")))
    masks = {
        "M1": S,
        "M2": v & opt,
        "M3": v & (n < -0.15),
        "M4": v & (sar | opt),
        "M5": v & sar & opt,
    }
    for j, (key, q) in enumerate(masks.items(), 1):
        primary.append(stats(q, key))
        out[j, v] = q[v]
    for l, u in itertools.combinations(masks, 2):
        L = masks[l]
        B = masks[u]
        k = int((L & B).sum())
        b = int((L | B).sum())
        pairs.append(
            dict(
                reach=reach,
                left=l,
                right=u,
                intersection_cells=k,
                union_cells=b,
                IoU=k / b,
                Dice=2 * k / (k + b),
                intersection_over_left=k / L.sum(),
                intersection_over_right=k / B.sum(),
            )
        )
    for name, q in [
        ("both", v & sar & opt),
        ("SAR_only", v & sar & ~opt),
        ("RMS_only", v & ~sar & opt),
        ("neither", v & ~sar & ~opt),
    ]:
        parts.append(
            dict(
                reach=reach,
                group=name,
                cells=q.sum(),
                area_km2=round(0.0004 * q.sum(), 4),
                median_dNDVI=np.median(n[q]),
                strong_decline_cells=(n[q] <= -0.30).sum(),
            )
        )
    assert masks["M4"].sum() + masks["M5"].sum() == S.sum() + masks["M2"].sum()
for name, rows in [
    ("benchmark", primary),
    ("overlap", pairs),
    ("screening", parts),
    ("checks", checks),
    ("sensitivity", sens),
]:
    save(name, rows)
with rio.open(
    D / "rules.tif",
    "w",
    driver="GTiff",
    width=a.shape[1],
    height=a.shape[0],
    crs="EPSG:32645",
    transform=rio.Affine(*t),
    dtype="uint8",
    count=6,
    nodata=255,
    compress="deflate",
) as d:
    d.write(out)
    d.descriptions = (
        "Reach",
        "M1 SAR class 3",
        "M2 RMS >= 0.08",
        "M3 dNDVI < -0.15",
        "M4 M1 OR M2",
        "M5 M1 AND M2",
    )
with rio.open(D / "rules.tif") as d:
    assert np.array_equal(d.read(), out)
