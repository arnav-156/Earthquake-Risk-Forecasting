# Forecasting where M5.5+ earthquakes will occur in the next 12 months

**Classification: B, partially successful.** The model gives clearly better probabilities than counting past earthquakes, and a
small gain in ranking. Almost all of its skill is a sharper long-term map. It does not know which years will be more active,
and it did not find a single active cell that had no earlier M5.5+ earthquake.

Nothing here predicts an individual earthquake. All tables come from files in `reports/results/`; the file is named with each.

## Answers in brief

| Question | Answer | Evidence |
|---|---|---|
| Does the model beat historical baselines? | **Yes for probabilities, slightly for ranking.** Information gain over a count of past events +0.215 nats per active cell [0.162, 0.282]. Recall in the top 5% of cells +1.8 points [0.1, 3.6]. In the top 1%, no measurable gain. | Section 12 |
| Does it generalise to future years? | **Yes, for the years tested.** It wins on both measures in all 8 test years. In 2026, scored once at the end, the probability gain holds (+0.224); the ranking gain has the same sign but is not significant alone. | Sections 11, 12 |
| Does it rank regions usefully? | **Yes, but so does a simple count.** The top 5% of cells holds 82% of active cells; the count holds 80%. | Section 11 |
| Is the "top 5% captures 79%" result reproducible? | **Yes, and machine learning is not needed for it.** With the original split, a count of past events gives 79.9% and default boosted trees give 79.8%. | Section 12 |
| How sensitive are results to the grid? | **The headline number is very sensitive, the conclusion is not.** Recall runs from 57% (5 degrees) to 90% (1 degree). The model beats both baselines on probabilities on every grid. | Section 14 |
| Does spatial information add value? | **Yes, it is the largest useful addition.** Using only a cell's own M5.5+ history costs 0.13 to 0.14 nats. | Section 13 |
| Are the probabilities calibrated? | **Yes, closely.** Forecast to observed ratio 1.05, calibration slope 1.02. | Section 11 |
| What can and cannot be claimed? | See section 17. | |

## 1. Problem formulation

For each cell of a global grid and each 12-month window, estimate the probability that the catalog will contain at least one
earthquake of M5.5 or more whose epicentre is in the cell. The reference design has 16,200 cells of 2 by 2 degrees and calendar-year
windows. On average 264 cells (1.6%) are active per year in 2018-2025.

This is **earthquake occurrence probability**. It is not long-term seismic hazard (ground shaking at a site), short-term
seismicity forecasting (aftershocks over days), or prediction of an event's time, place and size.

The starting guide proposed a 2 degree grid, boosted trees, training on 2000-2014, testing on 2018-2025, and "the top 5% of cells
captures 79%". It was treated as a hypothesis, not as a result.

## 2. Motivation

Earthquakes cluster strongly on plate boundaries, so any map of past activity looks impressive. The useful question is how much
a learned model adds to that map. Studies that skip this comparison can report high scores with no added knowledge.

## 3. Related research

Details and links are in [RESEARCH_LOG.md](../RESEARCH_LOG.md). Abstracts and documentation were read, not full papers.

- **Smoothed seismicity is the baseline to beat.** [GEAR1](https://pubs.usgs.gov/publication/70197947) blends it with strain rate. A
  [two-year prospective test](https://research-information.bris.ac.uk/en/publications/prospective-evaluation-of-global-earthquake-forecast-models-two-y/)
  found observations consistent with it.
- **Complex models often add nothing.** A deep network for aftershock patterns was
  [matched by a two-parameter logistic regression](https://arxiv.org/abs/1904.01983). Hence no deep learning here.
- **Small earthquakes help locate larger ones** in [California](https://arxiv.org/pdf/0910.4981). Tested globally here.
- **Completeness near M5.5 is not certain.** For the separate ISC-GEM catalog,
  [completeness is about M5.7-5.8](https://pubs.usgs.gov/publication/70137462) after 1976.

No study with this exact design was found, but the search was short. This is not a claim of novelty.

## 4. Datasets

| Data | Use | Size |
|---|---|---|
| USGS ComCat, M4.5+, 1973 to 2026-12-26 08:58 UTC | Features and labels | 295,703 records |
| PB2002 plate boundaries (Bird 2003) | Static features | 5,824 segments |
| GEAR1 forecast (2015) | Benchmark only, never a feature | sampled at 0.5 by 2 degrees |

The download is cached by year, resumable, and checked against the USGS count service. Query, time, row count and SHA-256 are in
`data/raw/usgs/manifest.json`. 2026 lacks its last five days, so its label could change for a few cells.

## 5. Data preprocessing

- 295,057 records accepted, 646 rejected. All are listed with a reason in `data/processed/rejected_events.csv`.
- 245 rejected records are M5.5+; 237 of those are nuclear tests. Left in, they would have marked test sites as seismic regions.
- No duplicate ids. 879 possible duplicates (within 30 s and 150 km) are flagged and kept, because most are likely real aftershocks.
- 25,182 accepted M5.5+ earthquakes, 18,157 since 1990.

Two properties of the catalog limit the study ([data_audit.md](data_audit.md)):

- **Magnitude types change.** About 1% of M5.5+ events before 1980 have a moment magnitude, about 90% after 1985. No conversion was applied.
- **Reporting of smaller events changes.** Yearly M5.0+ counts in 1997-2003 are 69% of the 2005-2025 mean; M5.5+ counts are 93%.
  The target is steadier than the small-event features.

![Catalog audit](figures/data_audit.png)

## 6. Spatial-grid methodology

The reference grid is 2 by 2 degrees. All cells on Earth stay in the evaluation; restricting it to "active" cells would need
knowledge of the future. Two consequences are handled openly:

- **Easy negatives inflate ROC AUC.** Every method that uses the full history scores above 0.95, so it is not used as evidence.
- **Cells shrink towards the poles.** `area_recall@5` selects cells up to 5% of Earth's *area*. An equal-area grid is tested in section 14.

## 7. Feature engineering

38 features in 10 groups (`src/features/build.py`). Features for year T are computed from arrays cut to end at T-1.

| Group | Content |
|---|---|
| own_long, own_recent | M5.5+ counts and rates in the cell: all history, and the last 1, 3, 5, 10 years |
| spatial_long, spatial_recent | Neighbour cells, rates within 250 and 700 km, kernel-smoothed rates |
| small_mag, small_mag_recent | The same ideas with M4.5+ and M5.0+ events |
| temporal | Years since the last event, acceleration, recent rate against long rate |
| large_events | M6.5+ rates and largest magnitude within 250 km |
| tectonic | Distance to plate boundary and subduction, plate speed, share of deep events |
| geometry | Cell area, absolute latitude |

Smoothing uses a power-law kernel with a width set by the distance to the fifth-nearest earlier event. **Leakage test:** rewriting or deleting
all data from year T onward leaves the features for T unchanged, including the kernel widths.

## 8. Model architectures

**Baselines**

- `hist_freq`: count of past M5.5+ events in the cell.
- `recent5`, `recent10`: the same over 5 or 10 years.
- `smooth55_adapt`: adaptive smoothed seismicity, M5.5+. The other `smooth*` variants change magnitude or width.
- `gear1`: the published model.

Each baseline is turned into a probability by a one-variable logistic fit. This keeps its ranking and prevents a trivial win on log loss.

**Learned models:** logistic regression, Poisson regression, histogram gradient boosting (HGB, tuned and default), Poisson boosting,
random forest, extra trees, a blend, and `residual`.

**Final model, `residual`:** LightGBM boosting that starts from the log-odds of smoothed seismicity and learns only corrections.
16 leaves, 150 rounds, learning rate 0.03, at least 300 rows per leaf.

## 9. Training methodology

- Training labels start in 1990, so every row has at least 17 years of history from 1973.
- Quiet inactive cells are thinned 10 to 1 and given weight 10, in training only. Evaluation always uses every cell.
- Settings were tuned on even development years. The grids in `tune_*.csv` are flat: the top choices differ by under 0.5% in log loss.
- Seeds are fixed and the boosting runs in deterministic mode.

## 10. Chronological evaluation design

| Period | Years | Use |
|---|---|---|
| Development | 2008-2017 | All choices of features, models and settings |
| Test | 2018-2025 | Scored after the final model was fixed (commit `d658d2d`) |
| Lockbox | 2026 | Scored once, at the end. The code refuses a second run |

**Rolling origin:** the forecast for year T uses a model trained on labels up to T-1 and features up to T-1, then moves on a year.

**Disclosure:** the backtest job computed predictions for 2008-2025 in one pass, so test-year predictions existed on disk before the
model was fixed. Only development scores were read until then.

**Metrics.** Three quantities are easily confused and are kept apart:

- **Cell-year recall:** share of *active cells* inside the selected cells.
- **Event coverage:** share of *earthquakes* inside the selected cells. Higher, because busy cells hold many events.
- **Geographic concentration:** how much area the selection covers.

Probabilities are judged by log loss, Brier score, calibration, and **information gain**: the mean log-likelihood gain per active cell, in nats.
A gain of 0.215 means a likelihood 1.24 times higher per active cell. Ties at the top-k edge are shared. Intervals are 95%, from a bootstrap over years and 15 degree blocks.

## 11. Quantitative results

Mean of eight yearly scores, 2018-2025 (`test_scores.csv`). The top 5% is 810 cells, the top 1% is 162.

| Model | Precision @1% | Recall @1% | Precision @5% | Recall @5% | Event coverage @5% | Recall @5% of area | PR AUC | ROC AUC | Brier | Log loss |
|---|---|---|---|---|---|---|---|---|---|---|
| **Final model (`residual`)** | .609 | .374 | .267 | **.821** | .872 | .737 | **.520** | .977 | **.0106** | **.0381** |
| HGB, tuned | .608 | .373 | .266 | .817 | .871 | .733 | .517 | .977 | .0107 | .0381 |
| Extra trees | .606 | .373 | .267 | .818 | .874 | .743 | .517 | .976 | .0107 | .0383 |
| Logistic regression | .610 | .375 | .268 | .821 | .871 | .728 | .514 | .976 | .0107 | .0384 |
| Random forest | .606 | .373 | .265 | .815 | .867 | .741 | .517 | .975 | .0107 | .0387 |
| HGB, default settings | .597 | .367 | .266 | .818 | .870 | .725 | .497 | .975 | .0109 | .0393 |
| Poisson regression | .593 | .364 | .265 | .814 | .871 | .733 | .501 | .976 | .0113 | .0404 |
| Smoothed seismicity | .592 | .364 | .260 | .798 | .858 | .714 | .486 | .972 | .0111 | .0405 |
| Count of past events | .598 | .368 | .262 | .803 | .861 | .734 | .486 | .956 | .0110 | .0416 |
| GEAR1 (built for a different target) | .480 | .295 | .232 | .713 | .784 | .631 | .382 | .963 | .0123 | .0458 |

The best learners are nearly equal. Logistic regression matches the final model on ranking, so the features matter more than the learner.

![Scores by year](figures/by_year.png)
![Capture curve](figures/concentration.png)

**Calibration.** The final model expects 5% more active cells than occurred (ratio 1.05), with slope 1.02. In ten bins of equal
event count, nine are within two standard errors; the lowest forecasts 0.18% against 0.15% observed. The plain count is worse: cells it rates 73% were active 63% of the time.

![Calibration](figures/calibration.png)

**Lockbox, 2026** (273 active cells; `lockbox.csv`):

| | Recall @5% | PR AUC | Log loss |
|---|---|---|---|
| Final model | .813 | .487 | .0402 |
| Smoothed seismicity | .780 | .468 | .0422 |
| Count of past events | .797 | .466 | .0440 |

Information gain over the count is +0.224 [0.139, 0.319] and over smoothed seismicity +0.117 [0.062, 0.171]. Recall gain over the count is +1.6 points
[-1.4, 4.4], which one year cannot confirm.

## 12. Baseline comparison

Final model minus baseline, 2018-2025 (`test_compare.csv`):

| Against | Information gain, nats | Recall @5%, points | Recall @1%, points | Years won (gain and recall @5%) |
|---|---|---|---|---|
| Count of past events | +0.215 [0.162, 0.282] | +1.8 [0.1, 3.6] | +0.7 [-1.8, 3.2] | 8 of 8 |
| Smoothed seismicity | +0.147 [0.106, 0.192] | +2.2 [0.1, 4.9] | +1.0 [-1.7, 4.0] | 8 of 8 |

The recall intervals barely exclude zero. The gain is about five more active cells found per year, out of 264.

**Reproducing the original claim** (`original_split.csv`, recall @5%):

| Design | Count | HGB, default | Final model |
|---|---|---|---|
| A. Original: history from 1990, train 2000-2014 | .799 | .798 | .816 |
| B. As A, train to 2017 | .799 | .793 | .815 |
| C. As A, refit every year | .799 | .799 | .818 |
| D. As A, features also frozen in 2014 | .791 | .796 | .813 |
| E. Refit every year, history from 1973 | .803 | .818 | .821 |

The 79% figure is real, but a lookup table of past earthquakes reaches it. Under the original design, default boosting gives better probabilities
(log loss .0407 against .0423) and no better ranking. Longer history helped default boosting more than newer training labels did.

**GEAR1 on its own target** (`gear1_target.csv`; depth to 70 km, M5.95+): GEAR1 .804, count .806, smoothed .803, final model .839. The final model gains
+0.184 nats [0.083, 0.280] over GEAR1; its recall gain, +3.3 points [-0.8, 8.6], is not significant. The comparison favours our model: GEAR1 was fixed about 2015 while ours is
updated yearly, and GEAR1 was sampled rather than integrated in full.

## 13. Ablation study

One fit on data to 2017 per variant. Values are the change in nats per active cell against all features (`ablation.csv`); "ns" means the interval includes zero.

| Variant | Logistic | Boosted trees |
|---|---|---|
| Own cell's M5.5+ history only | -.129 | -.143 |
| Own cell + spatial | -.068 | -.043 |
| Own cell + spatial + small events | -.018 | -.016 ns |
| The original guide's features | -.051 | -.039 |
| Without any neighbour or kernel feature | -.039 | -.014 ns |
| Without long-term small-event features | -.027 | -.017 |
| Without tectonic features | -.010 | -.015 |
| **Without any recency feature** | -.001 ns | -.007 ns |

- **Space matters most**, then small events, then plate boundaries. Boosted trees can partly rebuild location from other features, which probably explains why removing neighbours alone hurts them less.
- **Recent activity adds nothing measurable** at this scale.

![Ablation](figures/ablation.png)

**Placebo test** (`placebo.csv`). The order of history years was shuffled, which keeps long-term rates and destroys timing. The real order is worth only
+.014, +.015 and +.018 nats in three repeats, about 7% of the gain over the count. The rest is a better map, not foresight.

## 14. Robustness experiments

**Grid and window** (`grid.csv`; model frozen on data to 2017):

| Variant | Recall @5%: count | Smoothed | Final | Gain over smoothed, nats | Gain over count, nats |
|---|---|---|---|---|---|
| 1 degree | .862 | .867 | .903 | .180 | .471 |
| 2 degrees (reference) | .803 | .798 | .823 | .148 | .216 |
| 5 degrees | .563 | .556 | .567 | .091 | .067 |
| Equal-area cells | .722 | .702 | .732 | .138 | .161 |
| Windows starting in July | .800 | .794 | .820 | .146 | .211 |
| History from 1990 | .799 | .786 | .815 | .175 | .245 |

All gains over smoothed seismicity have intervals above zero. **Recall @5% must never be compared across grids:** 5% of cells is a different area and a different number of
active cells each time. Finer cells leave more for a model to add.

**Regions never seen in training** (`spatial_blocks.csv`). Whole 30 degree blocks were held out. Gain over the count falls only from .216 to .205 and recall stays at .821. The model learned
general rules rather than memorising regions. It still uses each held-out region's own past earthquakes as inputs.

**Mainshocks only** (`mainshocks.csv`). After removing aftershocks from labels (13,296 of 25,182 events kept), recall is .774 for the count, .768 smoothed and .799 final.
Gain over smoothed is .166 [.115, .219]. The skill is not only aftershock persistence.

**By region** (`slices.csv`; no intervals, small regions are noisy):

| Region | Active cell-years | Recall: count | Recall: final | Gain over count, nats |
|---|---|---|---|---|
| Ridges, oceans, stable interiors | 484 | .587 | .659 | +.54 |
| Philippines, Indonesia, Papua New Guinea | 505 | .909 | .923 | +.09 |
| Latin America | 374 | .866 | .866 | +.10 |
| South-west Pacific | 344 | .968 | .986 | +.04 |
| Japan, Kuril, Kamchatka | 168 | .870 | .875 | +.26 |
| Mediterranean, Middle East | 76 | .528 | .500 | +.33 |
| Central and South Asia | 63 | .486 | .365 | +.31 |
| Aleutians, Alaska | 61 | .793 | .820 | +.14 |
| North America west | 39 | .765 | .692 | -.01 |

**The recall gain comes mostly from mid-ocean ridges and transform faults:** 33 of the net 38 extra active cells found in eight years, far from most people. In three mostly continental regions (Mediterranean and
Middle East, Central and South Asia, western North America) the final model captures *fewer* active cells than the count does, though numbers there are small.

**By history of the cell:**

| Earlier M5.5+ events in the cell | Active cell-years | Recall @5%: final model |
|---|---|---|
| None | 105 | **0** |
| 1-2 | 155 | .09 |
| 3-10 | 463 | .71 |
| More than 10 | 1,391 | .999 |

First-time cells get better probabilities than under the count, but none reached the top 5%.

**By magnitude.** For M7+ events (111), coverage is .829 against .846 for the count. There is no gain for the largest earthquakes.

**Stability** (`stability.csv`). Without the 20 busiest cells, recall is .816 against .796. The top 5% changes little between years (overlap .94, count .97). If the model's own probabilities were exactly
true, expected recall would be .810 [.795, .826]; the observed .821 lies inside that range. For probabilities of this kind there is little recall left to gain. Only sharper information, not a better learner, would raise it.

## 15. Visualization results

![2027 forecast](figures/forecast_map.png)

`frontend/index.html` is an interactive globe that works offline. It shows forecast probability as blue cells and recorded earthquakes as orange points, so the two cannot be confused. It filters by year, magnitude and probability,
lets the user pick any past test year to compare the forecast with what happened, and shows each cell's history, probability and model range. It was checked at desktop and phone width: no console errors, and clicks and filters returned correct cells and counts.

**2027 forecast** (`data/processed/forecast.csv`): about 274 active cells expected, highest probability 92%. Unshaded cells are below 1%, not zero.

## 16. Computational requirements

Measured on a laptop: Intel i5-11400H (6 cores), 24 GB RAM, no GPU, Windows 11. Other programs kept the CPU at 100% during all runs, so the times are pessimistic.

| Step | Time | Peak memory |
|---|---|---|
| Clean and validate the catalog | 1.3 min | 0.35 GB |
| Build all features from the catalog and run two baselines | 7.8 min | 1.15 GB |
| Yearly refits 2018-2025, final model | 4.8 min | 0.68 GB |
| Yearly refits 2018-2025, logistic regression and HGB | 5.8 min | 0.69 GB |
| Train the final model and 20 resampled copies | 10.4 min | 0.61 GB |
| Forecast one year | 14 s | in the same process |
| Export globe data | 2.4 min | 0.37 GB |
| All nine robustness studies, features already built | 23 min in total | not measured |

Downloading the catalog took under 2 minutes. Everything is free and runs without paid services.

## 17. Limitations

The full list is in [SCIENTIFIC_LIMITATIONS.md](../SCIENTIFIC_LIMITATIONS.md). The main ones:

- Backtests use today's revised catalog. A real forecast would have used preliminary values. The size of this optimism is unknown.
- 54 years of data cannot reveal faults that break once in centuries. A low probability does not mean a safe place.
- Magnitude types are mixed, and completeness at M5.5 is assumed.
- With 8 test years, intervals are approximate.
- All results are retrospective. Only the 2027 forecast can be tested prospectively.

**What can be claimed**

- Yearly M5.5+ probabilities per 2 degree cell that are well calibrated on 2018-2026.
- Better probabilities than a count, smoothed seismicity, and GEAR1 on its own target, with the caveats of section 12.
- A small ranking gain at the top 5%, concentrated on mid-ocean ridges.

**What cannot be claimed**

- Prediction of any earthquake, or of unusually active years.
- Discovery of new seismic regions.
- A better ranking of the most active 1% of cells, or of M7+ earthquakes.
- Any statement about shaking, damage or safety.
- That machine learning explains the 79% figure.

## 18. Failed experiments and lessons learned

- **Recency features** gave nothing. A one-year window over 2 degree cells averages out the short-term clustering that exists.
- **Poisson models** over-forecast by 26% and 33%, because aftershock sequences inflate counts.
- **Short histories** are poor: the last 5 years alone gives recall .720.
- **Fixed smoothing widths** lost to adaptive widths. Smoothing with M5.0+ events lost to M5.5+ when used alone, though small events helped inside the learned models.
- **Blending** logistic regression with trees did not beat its best member.
- **More complex settings** did not help. The tuning surface is flat.
- **Lesson:** the comparison with a lookup table changed the conclusion. Without it, 82% would have looked like a success of machine learning.
- **Lesson:** the unit of the GEAR1 file was undocumented, and one web summary gave a wrong declustering constant. Both were caught by checking totals or source code.

## 19. Reproducibility instructions

Install steps and all commands are in the [README](../README.md); exact package versions are in `requirements-lock.txt`.

**Checked on 2026-12-26:**

- A fresh clone was made and its processed catalog and globe data were deleted. Rebuilding from the raw files gave the same catalog, the same 2018-2025 forecasts for five methods
  (maximum difference 0.0), and an identical globe data file.
- All 54 raw files matched their checksums.
- Retraining the final model gave a 2027 forecast identical to the saved one.
- All 33 automated tests passed. They cover grid geometry, leakage, data checks, metrics and the training pipeline.

These checks used one computer. Other systems or library versions may differ in the last digits. USGS revises its catalog, so use the raw files in the repository, not a new download, to get these numbers.
The robustness tables, tuning and GEAR1 download were not repeated in the fresh clone.

## 20. Conclusions

**B. Partially successful.**

- **Meaningful:** calibrated probabilities that beat every baseline, in every test year, on every grid, for mainshocks, and in the 2026 lockbox.
- **Modest:** about two points of recall at the top 5%, mostly on ocean ridges.
- **Absent:** skill in timing, in first-time cells, in the top 1%, and for M7+ earthquakes.

The original hypothesis is confirmed as a number and rejected as evidence for machine learning. The practical use of this work is a calibrated, tested reference that any stronger claim should have to beat.
The best next steps are a consistent magnitude scale, strain-rate data, and scoring the 2027 forecast in January 2028.
