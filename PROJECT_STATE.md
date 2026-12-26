# Project state

**Updated:** 2026-12-26. **Status:** complete. **Classification:** B, partially successful.

| Part | State |
|---|---|
| Research and problem definition | Done, `RESEARCH_LOG.md` |
| Data 1973-2026, validation and audit | Done, `reports/data_audit.md` |
| Features, models, rolling backtest | Done, frozen at commit `d658d2d` |
| Test 2018-2025 and lockbox 2026 | Done. The lockbox is spent and must not be used for tuning |
| Ablation, robustness, GEAR1 benchmark | Done, `reports/results/` |
| 2027 forecast | Done, `data/processed/forecast.csv` |
| Interactive globe | Done, `frontend/index.html` |
| Final report | Done, `reports/final_report.md` |
| Published to GitHub | **No.** Commits are local until the owner approves |

## To continue this work

- Read `DECISIONS.md` before changing the protocol. Any new model must be chosen on 2008-2017 only.
- 2018-2026 has now been seen. A new claim of improvement needs new years or another catalog.
- Caches rebuild themselves. Delete `data/cache/` after changing `src/features/build.py` if results look stale.
- Open items are in `TODO.md`.
