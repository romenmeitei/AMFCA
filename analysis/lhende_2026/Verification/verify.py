from pathlib import Path
import csv, json, sys
import rasterio as rio, numpy as np
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt
from itertools import product

D = Path(__file__).resolve().parent


def rows(f):
    return list(csv.DictReader(open(D / f, encoding="utf-8-sig")))


def save(f, r):
    with open(D / (f + ".csv"), "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=r[0])
        w.writeheader()
        w.writerows(r)


meta = {r["scene_key"]: r for r in rows("scenes.csv")}
ids = {r["patch_id"] for r in rows("priority_patch_selection.csv")}
F = json.load(open(D.parent / "upload" / "TOP20_PATCH_REVIEW_WGS84.geojson"))["features"]
daily = []
tiles = []
results = []
pixels = []
checks = []
days = ["0812", "0822", "0824", "0827", "0901"]


def nd(x, y):
    return np.divide(x - y, x + y, out=np.full_like(x, np.nan), where=x + y != 0)


def indices(v):
    return np.array([nd(v[3], v[2]), nd(v[1], v[4]), nd(v[3], v[5])])


for zone in ["R05", "R06"]:
    root = Path(sys.argv[1]) / zone
    with rio.open(root / "terrain_reference.tif") as s:
        t = s.transform
        sh = s.shape
        crs = s.crs
        assert crs.to_epsg() == 32645 and s.res == (20, 20)
        slope, aspect = np.deg2rad(
            s.read([2, 3], masked=True).filled(np.nan).astype(float)
        )
    with rio.open(sys.argv[2]) as s:
        x, y = (~s.transform) * (t.c, t.f)
        w = Window(round(x), round(y), sh[1], sh[0])
        assert s.crs == crs and s.window_transform(w) == t
        target = s.read([1, 2, 3, 4, 5, 6, 7, 9, 11, 13], window=w, masked=True).filled(
            np.nan
        )
    scenes = {}
    for path in sorted(root.glob("P*.tif")):
        key = path.stem.split("_", 1)[1]
        m = meta[key]
        day = key[4:8]
        tile = key[-5:]
        with rio.open(path) as s:
            assert s.shape == sh and s.transform == t and s.crs == crs
            assert s.descriptions == (
                "B2",
                "B3",
                "B4",
                "B8",
                "B11",
                "B12",
                "SCL",
                "edge_valid",
                "cloud_probability",
                "cs_cdf",
            )
            v = s.read(masked=True).filled(np.nan)
        scl, edge, cp, cs = v[6:]
        z, a = np.deg2rad(
            [float(m["MEAN_SOLAR_" + k + "_ANGLE"]) for k in ["ZENITH", "AZIMUTH"]]
        )
        illum = np.cos(slope) * np.cos(z) + np.sin(slope) * np.sin(z) * np.cos(
            a - aspect
        )
        native = np.isfinite(v[:6]).all(0) & (edge > 0.5)
        seed = np.isin(scl, [3, 8, 9, 10]) | ((cp >= 55) & (cp <= 100))
        far = distance_transform_edt(~seed, sampling=20) > 60 if seed.any() else True
        ok = (
            native
            & (v[:6] >= 0).all(0)
            & np.isin(scl, [4, 5, 6])
            & (illum > 0.15)
            & (np.rad2deg(z) <= 70)
            & far
            & (cp >= 0)
            & (cp < 55)
            & (cs >= 0.6)
            & (cs <= 1)
        )
        scenes[day, tile] = v[:6], native, ok, scl
    assert len(scenes) == 10
    for f in F:
        p = f["properties"]
        pid = p["patch_id"]
        if not pid.startswith(zone):
            continue
        mask = rasterize(
            [(transform_geom("EPSG:4326", crs, f["geometry"]), 1)],
            out_shape=sh,
            transform=t,
        ).astype(bool)
        n = mask.sum()
        assert n == p["pixel_count"]
        ref = target[:, mask]
        r, c = np.where(mask)
        A = {}
        Q = {}
        coverage = {}
        valid27 = scenes["0827", "45RTL"][2][mask] | scenes["0827", "45RUL"][2][mask]
        for day in days:
            union = np.zeros(n, bool)
            for tile in ["45RTL", "45RUL"]:
                v, native, ok, scl = scenes[day, tile]
                u = ok[mask]
                union |= u
                A[day, tile] = v[:, mask].astype(float)
                Q[day, tile] = u
                med = (
                    np.median(indices(A[day, tile][:, u]), axis=1)
                    if u.any()
                    else [""] * 3
                )
                tiles.append(
                    dict(
                        patch=pid,
                        date="2026" + day,
                        tile=tile,
                        n=n,
                        native=native[mask].sum(),
                        strict=u.sum(),
                        cloud9=((scl[mask] == 9) & native[mask]).sum(),
                        NDVI=med[0],
                        MNDWI=med[1],
                        NBR=med[2],
                    )
                )
            coverage[day] = union
            daily.append(
                dict(
                    patch=pid,
                    priority=int(pid in ids),
                    date="2026" + day,
                    n=n,
                    strict_union=union.sum(),
                    pct=100 * union.mean(),
                    paired27=(union & valid27).sum(),
                )
            )
        if pid not in ids:
            continue
        for tile in ["45RTL", "45RUL"]:
            u = Q["0812", tile] & Q["0827", tile]
            if not u.any():
                continue
            a = A["0812", tile][:, u]
            b = A["0827", tile][:, u]
            rms = np.sqrt(np.mean((b - a) ** 2, axis=0))
            v = np.median(indices(b) - indices(a), axis=1)
            checks.append(
                dict(
                    patch=pid,
                    tile=tile,
                    n=n,
                    paired=u.sum(),
                    retained=(rms >= 0.08).sum(),
                    dNDVI=v[0],
                    dMNDWI=v[1],
                    dNBR=v[2],
                    RMS=np.median(rms),
                )
            )
        matches = []
        pairs = []
        for i, j in product(["45RTL", "45RUL"], repeat=2):
            a = A["0812", i]
            b = A["0827", j]
            d = b - a
            e = np.max(np.abs(d - ref[:6]), axis=0)
            matches.append((e <= 2e-6) & Q["0812", i] & Q["0827", j])
            pairs.append((i, j))
        count = np.sum(matches, axis=0)
        print(
            pid, [coverage[k].sum() for k in days], np.unique(count, return_counts=True)
        )
        assert (count == 1).all()
        pre, post = np.array(pairs)[np.argmax(matches, axis=0)].T
        for phase, arr in [("PRE", pre), ("POST", post)]:
            for tile in set(arr):
                expected = sum(
                    int(h["strict_QA_match_pixels"])
                    for h in rows("contributors.csv")
                    if h["patch_id"] == pid
                    and h["phase"] == phase
                    and h["mgrs_tile"] == tile
                )
                assert (arr == tile).sum() == expected
        a, b = [
            np.stack([A[day, tile][:, k] for k, tile in enumerate(arr)], axis=1)
            for day, arr in [("0812", pre), ("0827", post)]
        ]
        delta = indices(b) - indices(a)
        rms = np.sqrt(np.mean((b - a) ** 2, axis=0))
        err = np.abs(np.vstack([b - a, delta, rms]) - ref)
        assert err.max() < 2e-6
        row = dict(
            patch=pid, n=n, max_abs_error=err.max(), rms_ge_008=(rms >= 0.08).sum()
        )
        for name, vals in zip(["dNDVI", "dMNDWI", "dNBR", "RMS"], [*delta, rms]):
            for q in [25, 50, 75]:
                row[name + "_p" + str(q)] = np.percentile(vals, q)
        results.append(row)
        for k in range(n):
            X, Y = t * (c[k] + 0.5, r[k] + 0.5)
            pixels.append(
                dict(
                    patch=pid,
                    E=X,
                    N=Y,
                    aug12=pre[k],
                    aug27=post[k],
                    dNDVI=delta[0, k],
                    dMNDWI=delta[1, k],
                    dNBR=delta[2, k],
                    RMS=rms[k],
                    max_abs_error=err[:, k].max(),
                )
            )
assert len(pixels) == 721 and len(results) == 5
for name, data in [
    ("same_tile", checks),
    ("daily", daily),
    ("tiles", tiles),
    ("paired", results),
    ("pixels", pixels),
]:
    save(name, data)
