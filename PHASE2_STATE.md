# Phase 2 state

**Finished on 26 December 2026. Verdict C: no meaningful extension.** Report: [reports/phase2_final_report.md](reports/phase2_final_report.md).
Branch `phase2`, local commits only.

| Part | State |
|---|---|
| Data acquisition, checksums, licences | Done, `src/phase2/acquire.py`, `data/external/phase2/` |
| Protocol, fixed before scoring | Done, `PHASE2_DECISIONS.md` |
| Strain features | Done, `src/phase2/strain.py` |
| Catalog matching and Mw labels | Done, `src/phase2/catalogs.py` |
| 16 models on development and test years | Done, `src/phase2/experiments.py` |
| Seeds, regions, labels, history, M7+, mainshocks, slices | Done, `src/phase2/studies.py` |
| Catalog as it stood on past dates | Done, `src/phase2/vintage.py` |
| 2027 comparison forecast | Issued, `forecasts/2027/`. Not yet public |
| Globe | Not changed, on purpose |

**Disproven here:** strain improves Phase 1; the 1930-1972 record improves Phase 1; strain helps M7+; the Phase 1 result depends on the magnitude scale or on later catalog
revisions.

**Frozen:** the 157 files in `configs/phase1_freeze.sha256` and `forecasts/2027/`.

**To resume:** `git status`, this file, `git log --oneline -10`, then `python -m pytest tests/test_phase2.py` and `python -m src.phase2.prospective verify`. Next task: [PHASE2_TODO.md](PHASE2_TODO.md).
