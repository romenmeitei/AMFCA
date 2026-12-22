from pathlib import Path
import numpy as np, pandas as pd, rasterio as rio, sys, zipfile, json

D = Path(__file__).resolve().parent
with zipfile.ZipFile(sys.argv[1]) as f:
    assert f.testzip() is None
    df, m, pairs, stats = [
        pd.read_csv(f.open(k + ".csv")) for k in ["cells", "lookup", "pairs", "summary"]
    ]
    run = json.loads(f.read("run.json"))
assert (
    len(df) == 93853
    and df.status.eq("reconciled").all()
    and df.max_error.between(0, 2e-6).all()
)
assert (
    pd.to_datetime(m.utc_ms, unit="ms", utc=True)
    .dt.strftime("%Y-%m-%d")
    .eq(m.date)
    .all()
)
m["source"] = m.scene.str.extract(r"(\d{8}T\d{6}_\d{8}T\d{6}_T45R..)$")
for k in ["PRE", "POST"]:
    a = df.filter(regex="^" + k + "_B").values
    assert a.shape == (len(df), 6) and (a == a[:, 0, None]).all()
    l = m[m.phase == k].set_index("code")
    assert l.index.is_unique and df[k + "_B2"].map(l.date).eq(df[k]).all()
    df[k + "_source"] = df[k + "_B2"].map(l.source)
    assert not df[k + "_source"].isna().any()
    assert not set(df[k + "_source"]) & set(l.source[l.source.duplicated(False)])
assert (pd.to_datetime(df.POST) - pd.to_datetime(df.PRE)).dt.days.eq(df.days).all()
with rio.open(sys.argv[2]) as s:
    z, rad, _, _, _, q = s.read()
    assert s.transform == rio.Affine(*run["transform"]) and s.crs.to_epsg() == 32645
    r, c = np.where(q != 255)
    for k, v in [
        ("row", r),
        ("col", c),
        ("reach", z[r, c]),
        ("SAR3", rad[r, c]),
        ("concurrent", q[r, c]),
    ]:
        assert df[k].eq(v).all()
    t = s.transform
    out = np.zeros(z.shape, dtype="uint8")
    out[r, c] = df.days
    with rio.open(
        D / "gap_days.tif",
        "w",
        driver="GTiff",
        height=s.height,
        width=s.width,
        count=1,
        dtype="uint8",
        crs=s.crs,
        transform=t,
        nodata=0,
        compress="deflate",
    ) as o:
        o.write(out, 1)
for row in stats.itertuples():
    a = df[df.reach == row.reach]
    g = a.loc[
        {"joint": a.days > 0, "SAR3": a.SAR3 == 1, "concurrence": a.concurrent == 1}[
            row.subset
        ],
        "days",
    ]
    assert len(g) == row.total == row.reconciled and np.allclose(
        g.quantile([0.25, 0.5, 0.75, 1]), [row.q25, row.median, row.q75, row.maximum]
    )
tab = (
    df.groupby(["reach", "PRE", "POST", "days"])
    .agg(cells=("days", "size"), SAR3=("SAR3", "sum"), both=("concurrent", "sum"))
    .reset_index()
)
pd.testing.assert_frame_equal(tab[pairs.columns], pairs, check_dtype=False)
tab["pct"] = 100 * tab.both / tab.SAR3
print(tab.to_string(index=False), df.max_error.max())
tab.to_csv(D / "date_pairs.csv", index=False)
df.groupby(["reach", "PRE_source", "POST_source"]).size().rename("cells").to_csv(
    D / "sources.csv"
)
for k in ["R05", "R06"]:
    root = Path(sys.argv[3]) / k
    with rio.open(root / "terrain_reference.tif") as f:
        x, y = (~t) * (f.transform.c, f.transform.f)
        assert t * rio.Affine.translation(round(x), round(y)) == f.transform
        a = df[
            (df.reach == int(k[-1]))
            & df.row.between(y, y + f.height - 1)
            & df.col.between(x, x + f.width - 1)
        ]
        assert len(a) == {"R05": 48215, "R06": 20015}[k]
    with rio.open(sys.argv[4]) as o:
        x0, y0 = (~o.transform) * (t.c, t.f)
        w = rio.windows.Window(round(x0), round(y0), z.shape[1], z.shape[0])
        assert o.window_transform(w) == t
        v = o.read([1, 2, 3, 4, 5, 6], window=w, masked=True).filled(np.nan)
    cache = {}
    errors = []
    for (pre, post), b in a.groupby(["PRE_source", "POST_source"]):

        def get(phase, src):
            if src not in cache:
                with rio.open(root / (phase + "_" + src + ".tif")) as u:
                    assert u.transform == f.transform
                    cache[src] = u.read([1, 2, 3, 4, 5, 6], masked=True).filled(np.nan)
            return cache[src][
                :, b.row.values - round(y), b.col.values - round(x)
            ].astype(float)

        errors.extend(
            np.max(
                abs(
                    get("POST", post)
                    - get("PRE", pre)
                    - v[:, b.row.values, b.col.values]
                ),
                axis=0,
            )
        )
    assert len(errors) == len(a) and np.all(np.array(errors) <= 2e-6)
    print(k, len(errors), np.max(errors))
