# Phase 2 decisions

## Protocol, written 2026-12-26 before any Phase 2 model was fitted or scored

**Status of the evaluation years.** 2018-2025 and 2026 were already seen in Phase 1, by the same person and code. Phase 2 cannot
make them unseen again. What it can do is fix the comparisons and the selection rule first, then read those years once per
listed comparison. A positive result is therefore evidence for a prospective test, not a prospective result.

**Reference.** The Phase 1 `residual` model with its saved predictions in `reports/results/predictions/`. Phase 1 files are listed
with checksums in `configs/phase1_freeze.sha256`, and a test fails if one of them changes.

**Selection.** Anything that is chosen (which strain variant, which candidate) is chosen on 2008-2017 by log loss. A simpler model
within 0.5% of the best log loss is preferred. LightGBM settings stay as in Phase 1; they are not tuned again.

**Main metric.** Information gain in nats per active cell against the frozen Phase 1 model, with a 95% interval from the Phase 1
bootstrap (years x 15 degree blocks). Everything else is secondary.

| # | Hypothesis | Comparison on 2018-2025 | Supported if |
|---|---|---|---|
| H1 | Strain rate adds to the Phase 1 model | Phase 1 + strain against Phase 1 | interval above 0 **and** gain at least 0.01 |
| H2 | Strain rate adds to smoothed seismicity alone | smoothed + strain against smoothed | same |
| H3 | Strain improves probabilities of first-time cells | H1 model, cells without earlier M5.5+ | interval above 0 |
| H4 | Strain improves M7+ | M7+ target, seismicity + strain against seismicity | interval above 0 |
| H5 | Consistent Mw labels change the Phase 1 conclusions | Phase 1 comparisons repeated on Mw labels | sign or significance changes |
| H6 | An older record (ISC-GEM 1930-1972) adds to the Phase 1 model | Phase 1 + early record against Phase 1 | as H1 |

The 0.01 threshold is about 5% of the gain of Phase 1 over the simple count (0.215). A smaller gain would not justify another
dataset. Six hypotheses are tested, so one 95% interval just above zero is weak evidence; this is stated wherever it matters.

**Seeds.** LightGBM is random. H1 is repeated with five seeds, the same seed on both sides, to show whether the gain exceeds
seed noise.

**Verdict rule.** A: H1 supported and also holds on Mw labels and in held-out regions. B: H1 or H6 supported but one of those
checks fails, or only H2-H4 supported. C: none supported. D: data prevent the test.

## Data decisions

1. **GSRM v2.1 is the primary strain model.** Its file header says it was released on 2014-03-01, and its GPS data end in 2013. It was therefore
   available before every test year. It uses no seismicity and no focal mechanisms (section 1 of the paper), so it is
   independent of the catalog. v2.2 (header: 2015-12-31, no paper found) is a sensitivity check only.
2. **For target years up to 2014 the strain experiments are retrospective.** This includes most development years. The model did not
   exist yet, and its GPS velocities can carry deformation from earthquakes in those years.
3. **Cells outside the deforming zones are missing, not zero.** GSRM assumes 86% of the Earth is rigid. Coverage is a feature of its
   own, and means are undefined where nothing deforms.
4. **ISC-GEM comes from ComCat's contributed copy.** The ISC download page asks for personal details and a CAPTCHA. The copy
   ends in 2021, so it covers test years 2018-2021 only.
5. **No magnitude conversion by us.** Mw is taken from Global CMT, or from ISC-GEM, which publishes its own conversions with errors.
6. **Labels from another catalog use its hypocentre, not its centroid,** so that a change of label reflects magnitude and not location.
7. **The 2027 forecast is frozen.** Phase 2 never writes to `data/processed/forecast.csv`.
8. **Not used:** Slab2 (published August 2018, inside the test period; Phase 1 already has distance to subduction zones),
   GEM active faults (first public releases about 2018-2019, same problem), deep learning (Phase 1 evidence is against it).

## Choice on development years, written before Phase 2 read a test year

Results: `reports/phase2/dev_scores.csv`. Rerunning Phase 1 gave its saved predictions exactly (difference 0).

- Strain adds +0.061 to +0.074 nats to smoothed seismicity, but only +0.006 [-0.003, +0.018] to the Phase 1 model.
- Strain can replace the plate-boundary features (`p1_noplate_strain` +0.009 against `p1_noplate` -0.007), so they carry much of the same information.
- By the 0.5% rule no tree model is clearly better than Phase 1. The H1 comparison stays as listed. **Candidate for Phase 2: `p1_strain`.** It is
  not the best row by a hair (`p1_noplate_strain`, `p1_strain_v22` and `p1_strain_early` are 0.001-0.003 nats higher), and those differences are noise.
  Taking the listed model avoids picking the luckiest of six.
- The strongest *simple* candidate is `smooth_strain_linear`: smoothed seismicity plus strain in a logistic regression.
- Nothing is changed after this point in response to test scores.

## Decisions made during the work

- A seventh strain feature, the maximum strain in the cell, was dropped before any model was fitted: rank correlation 0.98 with the mean.
- All catalogs are rounded to 0.1 before the threshold is applied, because ComCat is.
- Study `why` (can Phase 1 features predict strain; first-time cells pooled over 2008-2025) was added **after** the test scores were seen. It is exploratory.
- The globe was not extended. The brief asks for it only if the new results are meaningful.

## Verdict, and a departure from the rule

Supported: H2 only. By the letter of the rule above that is B. **The reported verdict is C.** H2 compares with smoothed seismicity, which Phase 1
beats by 0.147. Improving a weaker baseline without improving on Phase 1 is not an extension of Phase 1, so the rule was badly written on this
point. The departure goes against the project, not in its favour, and is explained in section 19 of `reports/phase2_final_report.md`.
