# Downstream sensitivity and source verification

This optional analysis starts from archived exports for R05 and R06. It leaves the frozen workflows and v1.0.0 unchanged. The outputs describe screening behaviour and source consistency. They do not estimate flood classification accuracy.

## Reproduce the case study

Use Python 3.11 or 3.12 with the pinned dependencies. Run these commands in this directory. The raster and vector inputs are external. Use the original exports with the exact names in [inputs.sha256](inputs.sha256).

1. Place the three TIFFs (S01 classes, S02 interval metrics and R03 optical changes) and three GeoJSONs (500 m corridors, four-neighbour inventory and top 20) in `upload/`.
2. Extract the reach scene cache so that `raw/R05/` and `raw/R06/` each contain ten Sentinel-2 TIFFs and terrain_reference.tif. The five dates are 12, 22, 24 and 27 August and 1 September 2026.
3. Run the commands below. Generated files in the four module folders are overwritten on rerun. Keep originals outside those folders.

```bash
python -m pip install -r requirements.txt
sha256sum -c inputs.sha256
python run.py
```

## Interpretation and checks

* **Benchmark** rebuilds aligned arrays and compares event-only SAR, six-band RMS ≥ 0.08, ΔNDVI < −0.15, the SAR/RMS union and their intersection. It verifies that the intersection matches the original inventory. M1–M5 denote those rules in order.
* **SAR** checks the archived classes against continuous metrics, varies the cutoff from 1.5 to 3.5 dB and tests each control separately. The two-control grid uses three RMS cutoffs. The event and both controls share a four-date observation mask.
* **Coverage** uses 10,000 block resamples per grid with seed 20261222, coverage standardization and missing-data bounds. Observed concurrence is conditional on optical availability among Class 3 cells. Block ranges are descriptive.
* **Verification** rasterizes fixed footprints, screens overlapping tiles and matches six-band differences to the archived raster. It computes paired index changes for five priority patches and repeats the screen within tiles. Do not sum overlapping tile counts. The small input tables retain solar angles from the dated scene summary, source counts from the top-20 audit and five identifiers from the priority selection. The 4 August image from the separate dated audit is outside this cache.

The runner checks five regenerated CSVs against [reference](reference) with absolute tolerance 1e-7 and relative tolerance 1e-6. It requires assertions enabled. All 721 priority cells contribute to the 12–27 August comparison. Zero passed strict screening on 24 August. The same-tile check tests retention within selected polygons only. Reference outputs and figures contain modified Copernicus Sentinel data (2026).
