# Earthquake Risk Forecasting

Estimates the probability that each 2 degree cell on Earth has at least one M5.5+ earthquake in the next 12 months, and
tests honestly how much machine learning adds to simply counting past earthquakes.

**This does not predict earthquakes.** It gives regional probabilities over a year. It is not a hazard map and must not be
used for safety, building or insurance decisions. See [SCIENTIFIC_LIMITATIONS.md](SCIENTIFIC_LIMITATIONS.md).

## Result

**Partially successful.** Test years 2018-2025, each forecast without any later data:

| | Active cells found in top 5% | PR AUC | Log loss |
|---|---|---|---|
| Count of past earthquakes | 80.3% | 0.486 | 0.0416 |
| Smoothed seismicity | 79.8% | 0.486 | 0.0405 |
| Final model | 82.1% | 0.520 | 0.0381 |

The model gives clearly better probabilities and a slightly better ranking. Almost all of its skill is a sharper long-term
map; it hardly knows which years will be more active. Full account: [reports/final_report.md](reports/final_report.md).

![2027 forecast](reports/figures/forecast_map.png)

## Phase 2: does measured strain rate help?

**No, not beyond this model.** GPS strain rate adds 0.006 nats per active cell, 95% interval -0.005 to 0.019. It is largely contained in plate boundaries and past seismicity.
The results also hold on other magnitude scales and on the catalog as it stood at the time. A comparison forecast for 2027 is on file in [forecasts](forecasts/README.md).
Full account: [reports/phase2_final_report.md](reports/phase2_final_report.md). The strain data are licensed for non-commercial use only; the final model does not use them.

## See the globe

Open `frontend/index.html` in a browser. No server or network is needed.

## Install

Python 3.13 (the version it was tested on). From the repository root:

```
python -m venv .venv
.venv\Scripts\activate          (Linux or macOS: source .venv/bin/activate)
pip install -r requirements.txt      (requirements-lock.txt has the exact versions used)
```

## Reproduce

The catalog snapshot is in the repository, because USGS revises its catalog and a new download would differ slightly.

```
python -m pytest  # run the tests
python -m src.ingestion.usgs  # fetch missing years (--refresh updates the current year)
python -m src.ingestion.external  # plate boundaries and GEAR1 benchmark (slow host)
python -m src.preprocessing.clean  # validated catalog and list of rejected records
python -m src.preprocessing.audit  # reports/data_audit.md
python -m src.evaluation.tune residual  # settings, development years only (also: hgb, logreg)
python -m src.evaluation.backtest --models hist_freq smooth55_adapt logreg hgb residual --years 2008 2025  # rolling forecasts
python -m src.evaluation.summarise test  # result tables (also: dev)
python -m src.evaluation.robustness  # all robustness studies (or name one, e.g. ablation)
python -m src.models.pipeline train  # models/final.joblib
python -m src.models.pipeline predict  # data/processed/forecast.csv
python -m src.visualization.figures  # reports/figures
python -m src.visualization.export  # frontend/data/data.js
```

The other methods in the report are listed in `src/models/zoo.py`; pass their names to `backtest`. `summarise` rewrites the tables
with whichever methods have been run.

`python -m src.evaluation.final` scores the 2026 lockbox and refuses to run a second time while its result file exists.

Everything runs on a CPU. The main pipeline peaked at 1.15 GB of memory. Each process uses one thread, which is faster on a busy
laptop; run several model groups side by side for speed.

## Layout

| Path | Content |
|---|---|
| `configs/default.yaml` | Every setting, including the evaluation periods |
| `src/ingestion` | USGS download with cache, checksums and count checks; external data |
| `src/preprocessing` | Validation, declustering, audit report |
| `src/spatial` | Grids (uniform and equal-area), radius counts, smoothing kernels |
| `src/features` | Features cut off strictly before the forecast window |
| `src/models` | Model definitions, training and inference |
| `src/evaluation` | Metrics, rolling backtest, tuning, robustness studies, lockbox |
| `src/visualization`, `frontend` | Figures, data export, globe |
| `reports` | Final report, data audit, figures, result tables |

Data flow: raw yearly files -> validated catalog -> cube of counts and kernels per cell and year -> features for year T from
columns before T -> model -> probabilities -> metrics, forecast file and globe.

Project records: [PROJECT_STATE.md](PROJECT_STATE.md), [DECISIONS.md](DECISIONS.md), [RESEARCH_LOG.md](RESEARCH_LOG.md),
[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), [TODO.md](TODO.md), [data/README.md](data/README.md).

## Credits

Earthquake data: USGS ComCat (public domain). Plate boundaries: Bird (2003), PB2002, via
[fraxen/tectonicplates](https://github.com/fraxen/tectonicplates). Benchmark: GEAR1, Bird et al. (2015), via
[Zenodo](https://zenodo.org/record/7086053), CC BY 4.0. Country outlines: Natural Earth (public domain). Globe:
[globe.gl](https://github.com/vasturiano/globe.gl), MIT.
