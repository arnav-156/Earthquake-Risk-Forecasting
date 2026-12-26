# Decisions

Each entry: choice, reason, what it rejects. All choices were made on 2008-2017 unless marked.

1. **Keep every cell on Earth in the evaluation.** Restricting to "ever active" cells would use future knowledge. The cost is
   that easy negatives inflate ROC AUC, so PR AUC, top-k metrics and information gain carry the argument.
2. **2 degree grid as reference**, because the brief needs comparability. Cell area shrinks with cos(latitude), so
   area-based recall is reported next to cell-based recall and an equal-area grid is tested.
3. **History starts in 1973, not 1990.** Tested as a separate experiment (`original_split.csv`, designs C and E).
4. **2008-2017 for development, 2018-2025 for test, 2026 as lockbox.** The brief's unexplained 2015-2017 gap wastes the most
   recent training data. Here those years are development years, then training data for the test period.
5. **Rolling origin with yearly refits.** A forecast for year T trains on labels up to T-1 and uses features up to T-1.
6. **Baselines get a two-parameter probability fit.** Their ranking is unchanged. Without it, any model would win on log loss
   just because raw frequencies assign zero to unseen cells.
7. **Ties are shared, not broken by array order.** Count baselines have many ties at the top-k threshold.
8. **Uncertainty from a two-way bootstrap** over years and 15 degree blocks. Cells in one year or region are not independent.
9. **Quiet inactive cells are thinned 10:1 with compensating weights** in training only. Evaluation always uses all cells.
10. **No conversion between magnitude types.** Conversion relations add their own error. Recorded as a limitation.
11. **No deep learning.** See `RESEARCH_LOG.md`, finding 2.
12. **GEAR1 is a benchmark, never a feature** (leakage through its calibration period).
13. **Final model: `residual`, frozen before any test year was read.** LightGBM (16 leaves, 150 rounds, learning rate 0.03)
    starting from the smoothed-seismicity baseline. On development years its log loss is within 0.00003 of the best setting
    tried, with the highest recall@5 and half the training cost. HGB and logistic regression are within about 0.5%, so the
    choice of learner hardly matters. Grids: `reports/results/tune_*.csv`.
