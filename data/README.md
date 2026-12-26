# Data

| Path | What | Source |
|---|---|---|
| `raw/usgs/YYYY.csv.gz` | All M4.5+ events of one UTC calendar year, every event type, as returned by the API | USGS FDSN Event API |
| `raw/usgs/manifest.json` | Query, extraction time, row count and SHA-256 per file | written by `src.ingestion.usgs` |
| `external/pb2002_steps.csv` | 5,824 plate boundary steps with class and relative speed | PB2002, Bird (2003) |
| `external/gear1_m595.npy` | GEAR1 rate density, M5.95+, 0.5 x 2 degrees | Zenodo 7086053 |
| `external/countries_110m.geojson` | Country outlines for the globe | Natural Earth |
| `processed/catalog.parquet` | Validated earthquakes, with a near-duplicate flag | `src.preprocessing.clean` |
| `processed/rejected_events.csv` | Every rejected record and the reason | `src.preprocessing.clean` |
| `processed/forecast.csv` | Forecast per cell for the next window | `src.models.pipeline` |
| `cache/` | Feature cubes, rebuilt when missing (not in git) | `src.features.build` |

Raw files are never edited. A damaged or missing year is detected by checksum and downloaded again.

GEAR1 is sampled: one 0.1 degree longitude column in every 2 degrees, because the host serves the 4.7 GB file slowly. The file
gives no unit. Read as events per square metre per year it totals 116 events per year, in line with the catalog.

`forecast.csv` columns: cell bounds, `probability` (final model), `fit_p05` and `fit_p95` (range over 20 refits on resampled
years, fitting uncertainty only), `history_only` (baseline probability from the cell's own past count).
