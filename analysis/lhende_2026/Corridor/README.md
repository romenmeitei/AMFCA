# Source-date audit of R05 and R06

Run from analysis/lhende_2026 after the benchmark step. Install pandas in addition to the parent requirements. Supply the ZIP produced by the AMFCA corridor provenance notebook as an external input.

```bash
python Corridor/audit.py upload/AMFCA_R05_R06_provenance.zip Benchmark/rules.tif raw upload/R03_optical_change_metrics_RETRY.tif
```

The ZIP must contain cells.csv, lookup.csv, pairs.csv, summary.csv and run.json. The checker compares row and column indices, reach codes and flags to the benchmark raster. It verifies that all six source codes agree within each phase and checks timestamps, duplicate source aliases, reported errors and date summaries. It recomputes the six reflectance differences directly from the cached scenes for 68,230 cells. The remaining 25,623 cells rely on the replay error field. Assertions reject missing and mismatched observations in this specific reference run. The script replaces date_pairs.csv and sources.csv and creates gap_days.tif (calendar days, zero outside the jointly observed domain).

The replay used SCL fallback for both periods. It does not imply that all cells pass the separate strict quality screen or that original scene identity is unique. Date groups contain different locations. In date_pairs.csv, SAR3 counts optically observed event-only radar cells, both counts the intersection at RMS ≥ 0.08 and pct is 100 × both / SAR3. Contains modified Copernicus Sentinel data (2026).
