# Phase 2: does independent geophysical information improve the forecast?

**Verdict: C, no meaningful extension.** Measured strain rate and magnitude-consistent catalogs do not measurably improve the Phase 1 model.
The Phase 1 model stays the recommended forecast.

- **Strain rate adds 0.006 nats per active cell to Phase 1, 95% interval -0.005 to 0.019.** Phase 1 itself gains 0.215 over a simple count.
- **Strain is not useless, it is redundant.** It clearly improves plain smoothed seismicity (+0.056 to +0.081), but Phase 1 already gets that, and more, from
  plate boundaries and the wider pattern of past events.
- **Magnitude scale does not change any conclusion.** Phase 1 beats smoothed seismicity by 0.141 to 0.151 on four sets of labels.
- **Two things are better known than before:** later catalog revisions did not inflate the Phase 1 backtests, and a tamper-evident forecast for 2027 is on file.

The verdict differs from the letter of the rule fixed in advance; section 19 explains why.

"Gain" means information gain in nats per active cell. Brackets hold 95% intervals. Tables are in `reports/phase2/`. All results are backtests on years
that Phase 1 had already seen, not prospective tests.

## Answers to the eight questions

| Question | Answer |
|---|---|
| 1. Does strain improve log loss or information gain over Phase 1? | **No measurable improvement.** 0.006 [-0.005, 0.019]; log loss 0.0380 against 0.0381 |
| 2. Does it improve geographical ranking? | **No.** Recall in the top 5% changes by -0.2 points [-1.3, 0.8] |
| 3. Does it improve first-time cells? | **Not shown.** 0.107 [-0.015, 0.250] on 105 cells. Pooling 2008-2025 gives 0.107 [0.020, 0.202], an exploratory lead. None of the 105 cells reached the top 5% |
| 4. Does it improve M7+? | **No.** 0.001 [-0.019, 0.019] on 104 active cells |
| 5. Does magnitude harmonisation change the conclusions? | **No.** It does improve the two simplest methods by about 0.02 |
| 6. Does the improvement survive chronological evaluation? | **There is no clear improvement to survive.** The small gain is the same size in 2008-2017 (0.006) and 2018-2025 (0.006), and never separable from zero |
| 7. Does it survive regional and spatial-block evaluation? | **No.** 0.005 [-0.006, 0.017] in held-out regions; no region or setting where the interval excludes zero |
| 8. Is the added complexity worth it? | **No.** It adds a dataset with a non-commercial licence for a gain that cannot be told from zero |

## 1. Research objectives

Phase 1 learned from past earthquakes and plate boundaries. Phase 2 asks whether information that does not come from the earthquake catalog, and
a cleaner catalog, improve the probability of at least one M5.5+ earthquake per 2 degree cell in 12 months.

## 2. Scientific motivation

Earthquakes release strain that builds up through plate motion. GPS measures how fast it builds up, without needing past earthquakes. This could help most
where the 53-year catalog is short: quiet faults and cells without earlier events. Separately, a threshold of 5.5 means different things on different
magnitude scales, so a mixed catalog might teach a model the habits of agencies instead of the Earth.

## 3. Related literature

- **GEAR1** merges strain rate and smoothed seismicity. Prospective tests favoured the merged model over its parts [1].
- **Khairbek (preprint, November 2026)** [2] adds GSRM strain to boosted trees for M5.8+ in 5-year windows and reports +0.249 nats over smoothed seismicity, with
  no gain above about M6.5. The idea of Phase 2 is therefore not new. The reference is stricter here: a model that already holds plate boundaries.
- **Magnitude conversion** by ordinary least squares is biased when both magnitudes have errors [3, 4]. For this reason nothing was converted here.

More in [PHASE2_RESEARCH_LOG.md](../PHASE2_RESEARCH_LOG.md).

## 4. New data sources

| Source | Content | Available from | Used for |
|---|---|---|---|
| GSRM v2.1 [5] | Strain rate from GPS to the end of 2013; no earthquake data | March 2014 | Strain features |
| GSRM v2.2 | Update, no paper found | December 2015 | Sensitivity check |
| Global CMT | Measured Mw, 1976 to August 2026 | Continuous | Mw labels and history |
| ISC-GEM (ComCat copy) | Relocated events with Mw, 1904 to 2021 | Editions | Labels to 2021, record before 1973 |
| ComCat version histories | Every published state of 1,597 events | Continuous | Catalog as it stood on past dates |

Slab2 and the GEM fault map were left out. Both appeared during the test period. Licences are in [data/external/phase2/README.md](../data/external/phase2/README.md).

## 5. Data quality and completeness

**Strain covers 19% of the cells.** GSRM lets about 14% of the Earth deform and assumes the rest is rigid. That is not a measurement, so those cells
are missing, not zero. Of the cells with past M5.5+ events, 13.6% are fully rigid in GSRM. They hold 4.5% of the events.

![Strain input and its effect on the forecast](phase2/maps.png)

**The catalogs disagree at the threshold.** Share of M5.5+ events on which ComCat and the other catalog agree:

| | 1973-80 | 1981-90 | 1991-2000 | 2001-10 | 2011-17 | 2018-26 |
|---|---|---|---|---|---|---|
| Global CMT | 0.50 | 0.76 | 0.85 | 0.88 | 0.79 | 0.79 |
| ISC-GEM (to 2021) | 0.53 | 0.73 | 0.86 | 0.90 | 0.84 | 0.84 |

(`catalog_match.csv`. Global CMT starts in 1976, which lowers its first value.)

- Almost all disagreement is about size. Few events are missing altogether.
- Body-wave magnitudes scatter by about 0.2 to 0.3 around Mw; Mw values from two agencies by 0.04 to 0.08.
- **ComCat's practice changed around 2011.** Events that ComCat puts below 5.5 and Global CMT at 5.5 or more: 7 in 2001-10, 347 in 2011-17 and 517 in 2018-26.
  Many of these carry a preferred mb.

![Events per year by catalog](phase2/catalogs.png)

## 6. Geophysical feature construction

Six static features per cell (`src/phase2/strain.py`): share of the cell that deforms, mean strain rate, area-summed strain (the quantity that sets geodetic
moment), the same sum within 250 km, style (thrust to extension), and strain relative to its uncertainty. Signs were checked against known zones: Nepal
compresses, the Mid-Atlantic Ridge extends, the San Andreas fault shears. A seventh feature, the maximum strain, was dropped before any model was fitted
because it ranks cells almost exactly like the mean (rank correlation 0.98).

## 7. Magnitude consistency methodology

Events were matched one to one within 60 seconds and 200 km. All magnitudes were rounded to 0.1 as ComCat does; otherwise Mw 5.45 to 5.49 would
count as M5.5 in one catalog only. Four label sets were kept apart:

1. **ComCat**, the original.
2. **ComCat with Global CMT Mw** where a match exists. Unmatched events above the threshold are capped below it.
3. **Global CMT** alone.
4. **ISC-GEM** alone, to 2021.

Hypocentres are used in all sets, so labels differ in size and not in type of location. No conversion formula was applied.

## 8. Model development

| Name | Model |
|---|---|
| `p1` | Frozen Phase 1 model: boosted trees that correct smoothed seismicity |
| `strain_*` | Strain only: one variable, logistic, trees |
| `smooth_strain_*` | Smoothed seismicity and strain: logistic, trees |
| `logreg`, `logreg_strain` | Logistic regression on the Phase 1 features, without and with strain |
| **`p1_strain`** | Phase 1 plus the six strain features. **The Phase 2 candidate** |
| `p1_early`, `p1_strain_early` | Plus the ISC-GEM record of 1930-1972 |
| `p1_noplate`, `p1_noplate_strain` | Without plate features, and with strain in their place |

Settings were not retuned. The candidate was fixed on 2008-2017 and committed (`a4d5891`) before any test year was read. Training and inference for all
of them are in `src/phase2/experiments.py` and `src/phase2/prospective.py`; the fitted 2027 models are described in [forecasts/README.md](../forecasts/README.md).

## 9. Experimental design

Hypotheses, metric, thresholds and verdict rule were written down first in [PHASE2_DECISIONS.md](../PHASE2_DECISIONS.md). A gain counts only if its interval is
above zero **and** it is at least 0.01.

- Each year is forecast by a model trained on earlier years only.
- Intervals come from a bootstrap over years and 15 degree blocks.
- The Phase 2 code reproduces the saved Phase 1 predictions with a difference of exactly 0.
- Automated tests cover the frozen files, dataset checksums, release dates against test years, missing strain, catalog matching and the forecast record.

## 10. Results

2018-2025, 2,114 active cells (`test_scores.csv`):

| Model | Log loss | Brier | PR AUC | Recall top 1% | Recall top 5% | Precision top 5% | Calibration slope | Gain over Phase 1 |
|---|---|---|---|---|---|---|---|---|
| Count of past events | 0.0416 | 0.0110 | 0.486 | 36.8% | 80.3% | 26.2% | 1.01 | -0.215 [-0.282, -0.162] |
| Smoothed seismicity | 0.0405 | 0.0111 | 0.486 | 36.4% | 79.8% | 26.0% | 1.00 | -0.147 [-0.192, -0.106] |
| Strain only, trees | 0.0446 | 0.0120 | 0.403 | 30.6% | 74.4% | 24.3% | 1.06 | -0.398 [-0.528, -0.282] |
| Smoothed + strain, logistic | 0.0396 | 0.0111 | 0.486 | 36.5% | 80.5% | 26.2% | 1.00 | -0.092 [-0.124, -0.061] |
| Smoothed + strain, trees | 0.0392 | 0.0109 | 0.502 | 36.8% | 81.1% | 26.4% | 0.97 | -0.066 [-0.097, -0.039] |
| **Phase 1** | 0.0381 | 0.0106 | 0.519 | 37.4% | 82.1% | 26.7% | 1.02 | 0 |
| **Phase 1 + strain** | 0.0380 | 0.0106 | 0.521 | 37.5% | 81.9% | 26.7% | 1.02 | **0.006 [-0.005, 0.019]** |

![Gain over Phase 1](phase2/gains.png)

![Calibration and Molchan diagram](phase2/quality.png)

Five seeds give 0.004 to 0.006 for the last row, so the small gain is steady, not a lucky draw. It is still too small to separate from zero across years and places.

**Hypotheses**

| | Result | Supported |
|---|---|---|
| H1 strain adds to Phase 1 | 0.006 [-0.005, 0.019] | No |
| H2 strain adds to smoothed seismicity | 0.056 [0.024, 0.090] and 0.081 [0.049, 0.116] | **Yes** |
| H3 first-time cells | 0.107 [-0.015, 0.250] | No |
| H4 M7+ | 0.001 [-0.019, 0.019] | No |
| H5 Mw labels change conclusions | No change of sign or significance | No |
| H6 record of 1930-1972 adds to Phase 1 | -0.001 [-0.007, 0.005] | No |

## 11. Baseline comparisons

Against the weaker references strain looks good: smoothed seismicity plus strain beats the count of past events by 0.123 [0.073, 0.188] and wins all eight
years. Against Phase 1 the same model loses all eight. Strain alone finds 74% of active cells in the top 5%, although none of
its inputs is an earthquake. That is a real signal, and still a worse forecast than counting.

## 12. Ablations

**Why does strain add so little?** Because Phase 1 can nearly work it out. In regions left out of the fit, the Phase 1 features explain 70% to 77% of the variation in
strain amount and 46% of its style. Plate features alone explain 57% to 68% of the amount (`why.csv`).

| Plate features | Strain | Gain over Phase 1 |
|---|---|---|
| Yes | No | 0 (Phase 1) |
| Yes | Yes | 0.006 [-0.005, 0.019] |
| No | Yes | 0.007 [-0.004, 0.021] |
| No | No | -0.005 [-0.015, 0.004] |

Strain can replace the plate features. It does not add to them. GSRM v2.2 gives the same picture (0.007 [-0.003, 0.019]).

**Consistent magnitudes in the history** (`history.csv`, both histories from 1977, same labels): the count of past events gains 0.021 [0.003, 0.040] and smoothed
seismicity 0.024 [0.013, 0.036]. Phase 1 gains 0.002 [-0.008, 0.012]. Anyone who forecasts with a simple count should use Mw. Phase 1, which also uses
smaller events and neighbours, does not need it.

**Labels** (`labels.csv`, models trained once on data to 2017):

| Labels | Phase 1 over smoothed | Phase 1 over count | Strain over Phase 1 |
|---|---|---|---|
| ComCat | 0.148 [0.108, 0.192] | 0.216 [0.161, 0.281] | 0.004 [-0.007, 0.016] |
| ComCat with CMT Mw | 0.145 [0.106, 0.188] | 0.208 [0.157, 0.274] | 0.003 [-0.008, 0.016] |
| Global CMT | 0.141 [0.102, 0.183] | 0.202 [0.152, 0.268] | 0.007 [-0.006, 0.021] |
| ISC-GEM, 2018-2021 | 0.151 [0.099, 0.212] | 0.219 [0.156, 0.298] | 0.009 [-0.004, 0.027] |

**Mainshocks only:** Phase 1 over smoothed 0.166 [0.117, 0.222]; strain over Phase 1 0.005 [-0.009, 0.019].

## 13. Regional analysis

Gain of strain over Phase 1 (`slices.csv`):

| Setting | Active | Gain | | Region | Active | Gain |
|---|---|---|---|---|---|---|
| Subduction | 645 | -0.003 [-0.013, 0.008] | | Philippines, Indonesia, PNG | 505 | 0.000 [-0.012, 0.014] |
| Ocean transform | 360 | 0.006 [-0.021, 0.030] | | Latin America | 374 | 0.000 [-0.018, 0.020] |
| Ocean ridge | 310 | 0.016 [-0.011, 0.050] | | South-west Pacific | 344 | 0.000 [-0.015, 0.012] |
| Continental interior | 196 | 0.006 [-0.039, 0.055] | | Japan, Kuril, Kamchatka | 168 | 0.005 [-0.017, 0.045] |
| Continental rift | 166 | 0.012 [-0.018, 0.051] | | Mediterranean, Middle East | 76 | -0.022 [-0.115, 0.057] |
| Ocean interior | 145 | 0.017 [-0.030, 0.070] | | Central and South Asia | 63 | 0.064 [-0.043, 0.199] |
| Continental collision | 119 | -0.006 [-0.051, 0.031] | | Aleutians, Alaska | 61 | 0.014 [-0.073, 0.151] |
| Ocean convergence | 89 | 0.004 [-0.060, 0.048] | | Western North America | 39 | 0.006 [-0.116, 0.150] |
| Continental transform | 84 | 0.030 [-0.018, 0.118] | | | | |

No interval excludes zero. In regions held out of training strain gives 0.005 [-0.006, 0.017] over Phase 1, and Phase 1 keeps 0.138 [0.098, 0.182] over smoothed seismicity.

**By earlier events in the cell**

| Earlier M5.5+ | Active cells | Found in top 5%, Phase 1 | Gain of strain |
|---|---|---|---|
| None | 105 | 0% | 0.107 [-0.015, 0.250] |
| 1-2 | 155 | 9% | -0.010 [-0.062, 0.039] |
| 3-10 | 463 | 71% | -0.001 [-0.023, 0.024] |
| Over 10 | 1,391 | 99.9% | 0.003 [-0.003, 0.009] |

First-time cells are the one place where strain may help, which is also where physics says it should. After seeing 105 cells give no clear answer, all 251 cells of 2008-2025
were pooled: 0.107 [0.020, 0.202]. This was not planned, includes years used for selection and years before GSRM existed, and is one of dozens of comparisons. It is a lead for a
prospective test, not a finding. Even if real, it lifts such cells from a very small probability to a slightly larger one. Older records do not fill the gap either:
49 of the 105 had an M5.5+ event in 1904-1972, but adding the 1930-1972 record gives them only 0.018, with an interval that includes zero.

**M7+.** Only 398 active cells exist for training and 104 for testing, so models had two to four fitted numbers. Strain adds nothing (0.001 [-0.019, 0.019]). The Phase 1 method refitted
to M7+ beats smoothed M5.5+ seismicity by 0.134 [0.016, 0.296]. The data do not support anything finer, so this line was stopped.

## 14. Prospective validation limitations

**Backtests use today's catalog.** USGS keeps every version of an event, so the catalog of a past date can be partly rebuilt. This was done for all M5.2+ events of November and December
2017-2024, the ones least settled on 1 January, and for 300 random others.

| Catalog on 1 January | November-December events | Other events |
|---|---|---|
| Magnitude changed later | 17.9% | 0.3% |
| Crossed 5.5, up / down | 20 / 28 of 639 | 0 / 0 of 146 |
| Moved to another cell | 1.8% | 0% |
| M5.5+ not yet published | 5 | 0 |

With the reconstructed catalog Phase 1 loses 0.0015 [-0.0012, 0.0047] and still beats the count by 0.213 [0.161, 0.281]. **Revisions did not inflate the Phase 1 results.**
Smaller events and later re-analyses were not rebuilt, so this is close to a real-time test but not one.

**The 2027 record.** `forecasts/2027/` holds five models, issued on 26 December 2026 with data cutoff, commit, settings, models, map and checksums. The code refuses to
issue after the window starts, to replace a record, or to score before 31 January 2028. Its Phase 1 column equals the original 2027 forecast, which was not touched.

- A checksum does not prove a date. The commit must be public before 1 January 2027.
- One year can test Phase 1 against counting. It cannot test strain: a gain of 0.006 would need about 30 years.

## 15. Computational requirements

About one hour of one CPU core for everything, no GPU. One model over the eight test years takes 7 seconds (smoothed) to 2 minutes (Phase 1 + strain); processes were seen
at 0.4 to 0.6 GB of memory. Downloads are 37 MB, of which 1,599 version histories take about half an hour. All downloads are cached and can resume.

## 16. Failed experiments

- **Strain on top of Phase 1**, the main hope of Phase 2.
- **Strain alone**, in all three forms, loses to a count of past events.
- **The record of 1930-1972.** Its large events lie where later ones do.
- **Strain for M7+.**
- **Logistic regression with every feature and strain**: -0.015 [-0.038, 0.007]. The simpler model does not catch up with the trees.
- Technical mistakes and their fixes are in [PHASE2_EXPERIMENT_LOG.md](../PHASE2_EXPERIMENT_LOG.md).

## 17. Scientific limitations

The most important ones; the full list is in [PHASE2_LIMITATIONS.md](../PHASE2_LIMITATIONS.md).

- 2018-2025 had been seen in Phase 1. Fixing the comparisons first reduces this problem but does not remove it.
- "No measurable gain" is not "no gain". The data exclude a gain above about 0.02, not one of 0.005.
- GSRM is one static map. It is retrospective for years before 2014 and has no information in areas it calls rigid.
- Strain on oceanic boundaries comes from plate models, so there it was never fully independent of the Phase 1 plate features.
- The result holds for M5.5+, 2 degree cells and 12 months. Finer cells or longer windows may differ, as [2] suggests for 5 years.

## 18. Reproducibility instructions

```
python -m src.phase2.acquire                       # only if the files in data/external/phase2 are missing
python -m src.phase2.catalogs
python -m src.phase2.experiments run dev
python -m src.phase2.experiments score dev
python -m src.phase2.experiments run test
python -m src.phase2.experiments score test
python -m src.phase2.studies                       # or name some: seeds heldout labels history m7 mainshocks slices why
python -m src.phase2.vintage study
python -m src.phase2.vintage backtest
python -m src.phase2.figures
python -m src.phase2.prospective verify
python -m pytest tests/test_phase2.py
```

`configs/phase1_freeze.sha256` lists 157 Phase 1 files as committed in `e98a1ab`. A test fails if any of them changes.

## 19. Final conclusions

**C. No meaningful extension.** The Phase 1 model remains competitive and the new information gives insufficient benefit.

**About the verdict rule.** The rule fixed in advance says B if only H2, H3 or H4 is supported. H2 is, so its letter gives B. I report C, the less favourable verdict,
because H2 compares with smoothed seismicity, and a model that beats only a weaker baseline is not an improvement when Phase 1 beats it in all
eight years. The rule should have required a gain over Phase 1. The departure is stated here so that readers can judge it.

What Phase 2 established:

1. At this scale the map of long-term earthquake rate is close to saturated. Strain, plate boundaries and the wider pattern of seismicity are three views of the same map.
2. Phase 1 conclusions do not depend on the magnitude scale, the catalog, aftershocks, or later catalog revisions.
3. For methods that only count or smooth past events, both strain and consistent Mw are worth having.
4. The remaining weakness is unchanged: neither phase ranks a first-time cell among the top 5%, and neither knows which years will be more active.

The globe was not changed. A strain layer or a map of differences this small would suggest information that is not there; the static maps in section 5 show both.

## References

1. [Strader et al. 2018, prospective evaluation of GEAR1](https://consensus.app/papers/details/w:43d83805-89c7-4012-8b5a-cb5eb3ed7e73/?utm_source=claude_code)
2. [Khairbek 2026, preprint, Zenodo 24370810](https://zenodo.org/records/24370810)
3. [Das et al. 2011, magnitude conversion relations](https://consensus.app/papers/details/w:f44eaf36-bfc4-48e4-965b-79898a1038b2/?utm_source=claude_code)
4. [Wason et al. 2012, orthogonal regression for magnitudes](https://consensus.app/papers/details/w:c45a7ded-29b7-4581-aed1-55ada90b9e34/?utm_source=claude_code)
5. [Kreemer, Blewitt and Klein 2014, GSRM v2.1, doi:10.1002/2014GC005407](https://doi.org/10.1002/2014GC005407)
