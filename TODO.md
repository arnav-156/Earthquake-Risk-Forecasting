# To do

The project meets its completion criteria. These are extensions, in order of expected value.

1. **January 2028: score the 2027 forecast** in `data/processed/forecast.csv` against the final 2027 catalog. It is the only prospective test.
2. **Consistent magnitudes.** Merge moment magnitudes from Global CMT or ISC-GEM, then repeat the backtest.
3. **Strain rate** (GSRM v2.1) as a feature. The recall ceiling suggests new information is worth more than new models.
4. **Real-time data quality.** Repeat a few test years with the catalog as first published, to measure the optimism of revised data.
5. **Refresh 2026** after its last five days are catalogued: `python -m src.ingestion.usgs --refresh`, then retrain. Keep the current forecast file.
