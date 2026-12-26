# Experiment log

All runs: 2026-12-26, Intel i5-11400H, Windows 11, Python 3.13.5, seed 20260101. Result files are in `reports/results/`.
Recall means recall in the top 5% of cells. IG is information gain in nats per active cell.

| # | Experiment | Question | Result | Decision |
|---|---|---|---|---|
| 1 | Rolling backtest, 2008-2017, 22 methods (`dev_scores.csv`) | Which methods are worth keeping? | Learned models: log loss .0383-.0406. Best baseline .0405. Default HGB gives a worse PR AUC than tuned | Keep all for the test table, tune three |
| 2 | Tuning on even development years (`tune_*.csv`) | Do settings matter? | Flat: the leading settings differ by under 0.5% in log loss | Take the cheaper of near-equal settings |
| 3 | Freeze (commit `d658d2d`) | | `residual`, 16 leaves, 150 rounds | No change after this point |
| 4 | Test, 2018-2025 (`test_*.csv`) | Does it beat the baselines? | IG +0.215 over the count, recall .821 against .803 | Hypothesis partly supported |
| 5 | Original split (`original_split.csv`) | Is "79%" reproducible? | Count .799, default HGB .798 | The number is real; it is not evidence for machine learning |
| 6 | Ablation (`ablation.csv`) | Which features matter? | Space, then small events, then plates. Recency: nothing | Recency kept in the frozen model, reported as unhelpful |
| 7 | Shuffled history (`placebo.csv`) | Is there skill in timing? | +.014 to +.018 nats, about 7% of the gain | Describe the model as a map |
| 8 | Grids and windows (`grid.csv`) | Does the grid drive the result? | Recall .567 to .903; sign of the gain unchanged | Never compare recall across grids |
| 9 | Mainshocks only (`mainshocks.csv`) | Is it only aftershocks? | Gain over smoothed stays at +.166 | No |
| 10 | GEAR1 on its own target (`gear1_target.csv`) | Is it better than a published model? | IG +.184; recall gain not significant | Report with caveats |
| 11 | Held-out regions (`spatial_blocks.csv`) | Does it memorise regions? | IG over the count .205 against .216 | No |
| 12 | Slices (`slices.csv`) | Where does it work? | Gain mostly on ocean ridges; zero first-time cells found | Report as a main limitation |
| 13 | Stability and ceiling (`stability.csv`) | Is more recall available? | Observed .821; self-consistent expectation .810 [.795, .826] | Little left without new information |
| 14 | Lockbox, 2026 (`lockbox*.csv`), opened 11:53 UTC | Does it hold in an untouched year? | IG +.224; recall .813 against .797 | Confirms the probability gain only |

## Failures

- **PB2002 from the author's server** arrived truncated. Replaced by a mirror, with a check on the number of segments.
- **GEAR1 sampler** first assumed the wrong axis order. Found by comparing coordinates; rewritten. The unit was inferred from the global total.
- **Gradient boosting stalled** with several threads on a busy CPU. Fixed with one thread per process and thinning of quiet cells.
- **Thinning test** first failed because data and thinning shared a random seed. The test was wrong, not the method.
- **Fresh clones could not export the globe**, because the lockbox predictions were in an ignored folder. They are now tracked.
