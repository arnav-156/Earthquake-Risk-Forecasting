# Phase 2 experiment log

Gain = information gain in nats per active cell with 95% interval (bootstrap over years x 15 degree blocks). "P1" is the frozen Phase 1 model. Every
table is in `reports/phase2/`. Test years are 2018-2025, 2,114 active cells.

| # | Question | Result | File |
|---|---|---|---|
| 0 | Does the Phase 2 code reproduce Phase 1? | Yes, largest difference 0 in dev and test years | `*_scores.csv` |
| 1 | Development years 2008-2017, 16 models | Strain adds 0.006 [-0.003, 0.018] to P1; candidate `p1_strain` fixed before test years were read | `dev_scores.csv` |
| 2 | **H1** strain + P1 against P1 | 0.006 [-0.005, 0.019]. **Not supported** | `test_scores.csv` |
| 3 | **H2** strain + smoothed against smoothed | 0.056 [0.024, 0.090] logistic, 0.081 [0.049, 0.116] trees. **Supported** | `test_scores.csv` |
| 4 | Strain alone against the count of past events | -0.18 [-0.33, -0.04] at best. Worse | `test_scores.csv` |
| 5 | Strain v2.2 in place of v2.1 | 0.007 [-0.003, 0.019]. Same | `test_scores.csv` |
| 6 | Strain in place of plate features | 0.007 [-0.004, 0.021]; without either -0.005 [-0.015, 0.004] | `test_scores.csv` |
| 7 | **H6** ISC-GEM record 1930-1972 + P1 | -0.001 [-0.007, 0.005]. **Not supported** | `test_scores.csv` |
| 8 | Five seeds of H1 | 0.0035 to 0.0061, mean model 0.005 [-0.005, 0.016] | `seeds.csv` |
| 9 | **H3** first-time cells, 2018-2025, 105 cells | 0.107 [-0.015, 0.250]. **Not supported** | `slices.csv` |
| 10 | First-time cells 2008-2025, 251 cells (exploratory, added after 9) | 0.107 [0.020, 0.202] | `why.csv` |
| 11 | **H4** M7+: strain + seismicity against seismicity, 104 cells | 0.001 [-0.019, 0.019]. **Not supported** | `m7.csv` |
| 12 | **H5** other labels: P1 against smoothed | ComCat 0.148, GCMT Mw 0.145, GCMT 0.141, ISC-GEM 0.151, all intervals above 0. **Conclusions do not change** | `labels.csv` |
| 13 | H1 on those labels | 0.004, 0.003, 0.007, 0.009; all intervals include 0 | `labels.csv` |
| 14 | History on consistent Mw against ComCat history | Count 0.021 [0.003, 0.040], smoothed 0.024 [0.013, 0.036], P1 0.002 [-0.008, 0.012] | `history.csv` |
| 15 | Mainshocks only | P1 against smoothed 0.166 [0.117, 0.222]; strain 0.005 [-0.009, 0.019] | `mainshocks.csv` |
| 16 | Regions and tectonic settings, 18 slices | No slice where strain's interval excludes 0 | `slices.csv` |
| 17 | Can P1 features predict strain in regions left out? | R2 0.70-0.77 for the strain amounts, 0.46 for style | `why.csv` |
| 18 | Held-out regions | P1 against smoothed 0.138 [0.098, 0.182]; strain against P1 0.005 [-0.006, 0.017] | `heldout.csv` |
| 19 | How much does ComCat change after the issue date? | See report, section 14 | `vintage_changes.csv` |
| 20 | Backtest on the catalog as it stood on 1 January | P1 loses 0.0015 [-0.0012, 0.0047]; still 0.213 [0.161, 0.281] above the count | `vintage_backtest.csv` |

## Mistakes found and fixed on the way

- **Rounding.** ComCat rounds to 0.1, the other catalogs do not, so Mw 5.45-5.49 counted as M5.5 in one and not in the others. All are now rounded alike. Without
  this, part of the "disagreement" between catalogs was arithmetic.
- **ComCat label practice.** From about 2011 many events near M5.4 carry a preferred mb although Global CMT has a larger Mw.
- **Fixed-width CMT lines** were first split at spaces, which fails when fields touch.
- **Two downloads at once** drew 503 errors from ComCat. They now run one after another in small cached parts.
- **Checksums of text files** were first taken from the working copy, where line endings differ from a fresh clone. The list is now made from the Phase 1 commit.
