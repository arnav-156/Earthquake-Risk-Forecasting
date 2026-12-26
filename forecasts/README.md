# Prospective forecasts

`2027/` was issued on 26 December 2026, before its window (1 January to 31 December 2027 UTC). It will never be edited or replaced.

| File | Content |
|---|---|
| `forecast.csv` | One row per 2 degree cell, one probability column per model |
| `models.joblib` | The fitted models that produced it |
| `map.png` | Map of the reference forecast `p1` |
| `record.json` | Issue time, data cutoff, commit, settings, versions and SHA-256 of catalog, strain data, features, models, forecast and map |

Models, fitted on target years 1990-2026:

| Column | Model |
|---|---|
| `p1` | **The recommended forecast.** Phase 1 final model: LightGBM (150 trees, 16 leaves) correcting calibrated smoothed seismicity. Equal to `data/processed/forecast.csv` to its six stored decimals |
| `hist_freq` | Calibrated count of past M5.5+ earthquakes |
| `smooth` | Calibrated adaptive smoothed seismicity |
| `smooth_strain_linear` | Logistic regression on smoothed seismicity and seven strain terms |
| `p1_strain` | The Phase 2 candidate: Phase 1 model plus six strain features. Not better than `p1` in the backtests |

```
python -m src.phase2.prospective verify        # files still match the record
python -m src.phase2.prospective score 2027    # from 31 January 2028; needs the finished 2027 catalog
python -m src.phase2.prospective issue 2028 p1 hist_freq smooth smooth_strain_linear p1_strain    # in the last days of 2027
```

Limits of this record:

- A checksum shows that a file did not change. It does not show when it was made. That needs the commit to be public before 1 January 2027.
- The catalog ends on 26 December 2026, so events of the last five days of 2026 are not in the features.
- One year cannot separate `p1` and `p1_strain`. With the difference seen in the backtest it would take about 30 years. The comparison with
  `smooth` and `hist_freq` is the one that a few years can decide.
