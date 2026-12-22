"""Python 3. Run with numpy and matplotlib. Inputs created by Benchmark/compare.py."""

from pathlib import Path
import numpy as np, csv

D = Path(__file__).resolve().parent
rng = np.random.default_rng(20261222)
N = 10000
with np.load(D.parent / "Benchmark" / "inputs.npz") as u:
    a, r, z, t = (u[k] for k in ["a", "r", "z", "t"])
assert (t[[0, 1, 3, 4]] == [20, 0, 0, -20]).all()
i, j = np.where((a == 3) & np.isin(z, [5, 6]))
X = t[2] + 20 * j + 10
Y = t[5] - 20 * i - 10
Z = z[i, j]
R = r[i, j]
V = np.isfinite(R)
cuts = [0.06, 0.08, 0.10]
cols = np.column_stack([np.ones(len(i)), V] + [V & (R >= c) for c in cuts])


def save(file, rows):
    with open(D / (file + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stats(x):
    return dict(zip(("p025", "median", "p975"), np.percentile(x, [2.5, 50, 97.5])))


def rate(b):
    return b[..., 2:] / b[..., 1, None] * 100


pop = np.array([cols[Z == k].sum(0) for k in (5, 6)])
assert pop.tolist() == [[12400, 12127, 6649, 4850, 2943], [8333, 3845, 1513, 708, 314]]
obs = rate(pop)
lost = pop[:, 0] - pop[:, 1]
lo = 100 * pop[:, 2:] / pop[:, 0, None]
hi = lo + 100 * lost[:, None] / pop[:, 0, None]
bounds = []
tipping = []
blocks = []
boot = []
matched = []
sub = []
influence = []
for g, c in enumerate(cuts):
    for k in range(2):
        bounds.append(
            dict(
                reach="R0" + str(5 + k),
                RMS=c,
                SAR3=int(pop[k, 0]),
                observed=int(pop[k, 1]),
                missing=int(lost[k]),
                both=int(pop[k, g + 2]),
                observed_pct=obs[k, g],
                lower_pct=lo[k, g],
                upper_pct=hi[k, g],
            )
        )
    for name, p5 in [("none", 0), ("observed_rate", obs[0, g]), ("all", 100)]:
        target = (pop[0, g + 2] + p5 / 100 * lost[0]) / pop[0, 0]
        need = target * pop[1, 0] - pop[1, g + 2]
        tipping.append(
            dict(
                RMS=c,
                R05_scenario=name,
                R05_missing_pct=p5,
                R05_full_pct=target * 100,
                R06_missing_pct_for_equality=100 * need / lost[1],
                R06_min_cells_to_exceed=int(np.floor(need)) + 1,
            )
        )
for L in [500, 1000, 2000]:
    for dx, dy in [(0, 0), (L // 2, 0), (0, L // 2), (L // 2, L // 2)]:
        setting = dict(side_m=L, offset_e=dx, offset_n=dy)
        pts, idx = np.unique(
            np.c_[(X - dx) // L, (Y - dy) // L], axis=0, return_inverse=True
        )
        idx = idx.ravel()
        B = np.zeros((len(pts), 2, 5))
        np.add.at(B, (idx, Z - 5), cols)
        assert np.array_equal(B.sum(0), pop)
        for k in [0, 1]:
            b = B[:, k]
            keep = b[:, 0] > 0
            for l in np.where(keep)[0]:
                blocks.append(
                    dict(
                        **setting,
                        reach="R0" + str(k + 5),
                        west_m=int(pts[l, 0] * L + dx),
                        south_m=int(pts[l, 1] * L + dy),
                        class3=int(b[l, 0]),
                        observed=int(b[l, 1]),
                        both06=int(b[l, 2]),
                        both08=int(b[l, 3]),
                        both10=int(b[l, 4])
                    )
                )
        # Draw whole occupied squares with replacement, retaining both reaches together at their boundary.
        weights = rng.multinomial(len(B), np.ones(len(B)) / len(B), N)
        res = (weights @ B.reshape(len(B), -1)).reshape(N, 2, 5)
        good = (res[:, :, 1] > 0).all(1)
        delta = rate(res[good, 0]) - rate(res[good, 1])
        leave = pop - B
        ld = rate(leave[:, 0]) - rate(leave[:, 1])
        # Downsample R05 in random block order. Fractional final block keeps its mean unchanged.
        src = B[B[:, 0, 1] > 0, 0, 1:]
        target = pop[1, 1]
        draws = []
        for _ in range(N // 500):
            arr = src[np.argsort(rng.random((500, len(src))), axis=1)]
            size = arr[:, :, 0]
            take = np.clip(target - size.cumsum(1) + size, 0, size)
            assert np.allclose(take.sum(1), target)
            draws.append(
                np.einsum("ij,ijk->ik", take / size, arr[:, :, 1:]) * 100 / target
            )
        draws = np.vstack(draws)
        for g, c in enumerate(cuts):
            info = dict(**setting, RMS=c)
            boot.append(
                dict(
                    **info,
                    occupied=len(B),
                    obs_blocks_05=sum(B[:, 0, 1] > 0),
                    obs_blocks_06=sum(B[:, 1, 1] > 0),
                    valid_draws=int(good.sum()),
                    difference_pp=obs[0, g] - obs[1, g],
                    **stats(delta[:, g])
                )
            )
            influence.append(
                dict(
                    **info,
                    leave_one_out_min_pp=ld[:, g].min(),
                    leave_one_out_max_pp=ld[:, g].max()
                )
            )
            sub.append(
                dict(
                    **info,
                    effective_cells=int(target),
                    R06_fixed_pct=obs[1, g],
                    **stats(draws[:, g])
                )
            )
        for threshold in [0.80, 0.90, 0.95]:
            # Comparable local support for the SAR3 target population.
            yes = (B[:, :, 0] >= 50) & (B[:, :, 1] >= threshold * B[:, :, 0])
            H = (B * yes[:, :, None]).sum(0)
            for g, c in enumerate(cuts):
                row = dict(**setting, RMS=c, min_coverage=threshold)
                for k, h in enumerate(["R05", "R06"]):
                    row[h + "_blocks"] = int(yes[:, k].sum())
                    row[h + "_observed"] = int(H[k, 1])
                    row[h + "_pct"] = 100 * H[k, g + 2] / H[k, 1] if H[k, 1] else np.nan
                row["difference_pp"] = row["R05_pct"] - row["R06_pct"]
                matched.append(row)
for key, table in [
    ("bounds", bounds),
    ("tipping", tipping),
    ("blocks", blocks),
    ("bootstrap_pp", boot),
    ("equal_count_R05_pct", sub),
    ("support_filter", matched),
    ("influence", influence),
]:
    save(key, table)
# Direct standardization to common local coverage bins, overlap weights
standard = []
strata = []
for L in [500, 1000, 2000]:
    for dx, dy in [(0, 0), (L // 2, 0), (0, L // 2), (L // 2, L // 2)]:
        settings = dict(side_m=L, offset_e=dx, offset_n=dy)
        for step in [10, 20]:
            totals = np.zeros((100 // step, 2, 5))
            for item in blocks:
                if (
                    any(item[k] != v for k, v in settings.items())
                    or item["class3"] < 50
                ):
                    continue
                k = int(item["reach"][-1]) - 5
                b = min(
                    len(totals) - 1, (100 * item["observed"]) // (step * item["class3"])
                )
                totals[b, k] += [
                    item[m]
                    for m in ["class3", "observed", "both06", "both08", "both10"]
                ]
            weights = totals[:, :, 1].min(axis=1)
            assert weights.sum() > 0
            for b, w in enumerate(weights):
                strata.append(
                    dict(
                        **settings,
                        width_pct=step,
                        lower_pct=b * step,
                        observed05=totals[b, 0, 1],
                        observed06=totals[b, 1, 1],
                        weight=w / weights.sum()
                    )
                )
            keep = weights > 0
            rates = np.average(rate(totals[keep]), axis=0, weights=weights[keep])
            for g, c in enumerate(cuts):
                standard.append(
                    dict(
                        **settings,
                        width_pct=step,
                        RMS=c,
                        common_bins=keep.sum(),
                        overlap_mass=weights.sum(),
                        pct05=rates[0, g],
                        pct06=rates[1, g],
                        delta_pp=rates[0, g] - rates[1, g]
                    )
                )
save("standardized", standard)
save("strata", strata)
