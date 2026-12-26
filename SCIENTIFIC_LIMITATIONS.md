# Scientific limitations

**What a number from this project means:** the estimated chance that one or more M5.5+ earthquakes are catalogued in a
2 degree cell (up to about 220 km across) during a 12-month window. Nothing finer in time, place or size is supported.

## Do not use it for

- Predicting an earthquake, or its date, place or magnitude.
- Building, insurance, evacuation or safety decisions. It contains no ground shaking, soil, exposure or vulnerability.
- Declaring any area safe. Low-probability cells do have damaging earthquakes, and M5.5+ is not the only harmful size.

## Data

- **Revised catalog.** Backtests use today's ComCat, with corrected magnitudes and locations. A real forecast would have seen
  preliminary values. The size of this optimism is unknown.
- **Magnitude types are mixed.** mb and Ms dominate before 1980, Mw after 1985. No conversion is applied.
- **Reporting of M4.5-5.5 changed over time**, most visibly in 1997-2003.
- **Completeness at M5.5 is assumed, not proven.** For the separate ISC-GEM catalog, published completeness is about M5.7-5.8.
- **54 years is short.** Many large faults have recurrence times of centuries. A cell with no recorded event may still be
  capable of a very large one, and the model will rate it low.

## Method

- **The target is dominated by known active margins.** Most of the skill is knowing where earthquakes already happen.
- **Binary cells ignore counts.** One event and forty events in a cell are the same label.
- **Cell edges are arbitrary.** Moving the grid moves labels for events near an edge.
- **Aftershocks are included** in features and labels. A mainshock-only test is in the report.
- **Independence does not hold.** Intervals use a year-by-block bootstrap, but with 8 test years they remain approximate.
- **Fit ranges on the globe cover model fitting only**, not catalog error, model form or rate changes.
- **Development and test share one planet.** The same faults appear in both, so results say nothing about a new region.

## Prospective status

All results are retrospective. 2026 was held back until the end, but it had already happened. Only the 2027 forecast in
`data/processed/forecast.csv` is prospective, and it can be scored from January 2028.
