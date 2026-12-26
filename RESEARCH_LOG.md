# Research log

Sources were read as abstracts, documentation pages or search summaries on 2026-12-26 unless noted. Full papers were not
read, so claims here are limited to what those pages state.

## Terms used in this project

| Term | Meaning | Is it done here? |
|---|---|---|
| Long-term seismic hazard | Probability of a level of ground shaking at a site over decades. Needs source, path and site models. | No |
| Short-term seismicity forecasting | Rates over days to months, dominated by aftershock triggering (ETAS-type models). | No |
| Earthquake occurrence probability | Chance of one or more events above a magnitude in a region and time window. | **Yes: M5.5+, 2 degree cell, 12 months** |
| Earthquake magnitude prediction | Stating the size of a specific future event. | No, and no accepted method exists |

## Findings that shaped the design

1. **Smoothed seismicity is the baseline to beat, not raw counts.** GEAR1, a published global model, is a log-linear blend of
   smoothed seismicity (60%) and geodetic strain rate (40%); the blend beat both parents retrospectively for 2005-2012.
   [USGS record](https://pubs.usgs.gov/publication/70197947). A two-year prospective test found the data consistent with GEAR1.
   [Bristol record](https://research-information.bris.ac.uk/en/publications/prospective-evaluation-of-global-earthquake-forecast-models-two-y/)
2. **Complex models have often added nothing.** A deep network for aftershock patterns was matched by logistic regression with
   two free parameters. [Mignan and Broccardo 2019](https://arxiv.org/abs/1904.01983). Their review of 77 neural-network
   studies recommends simple, transparent models and baselines from statistical seismology.
   [arXiv:1910.01178](https://arxiv.org/pdf/1910.01178.pdf). Hence no deep learning here, and every model is compared with
   one-variable baselines.
3. **Small events help locate larger ones in some regions.** Shown for M2+ in California
   [arXiv:0910.4981](https://arxiv.org/pdf/0910.4981). We test the global analogue with M4.5+ and M5.0+.
4. **Adaptive kernels** (narrow where activity is dense) are standard for smoothed seismicity.
   [Werner et al., Italy](https://arxiv.org/pdf/1003.4374). We use an adaptive power-law kernel.
5. **Evaluation.** The area skill score comes from the Molchan diagram: 0.5 is no skill, 1 is perfect.
   [Zechar and Jordan](https://link.springer.com/doi/10.1007/s00024-010-0086-0). Information gain per earthquake is the usual
   likelihood comparison. [Rhoades et al. 2011](https://central.scec.org/node/4212). The matching T-test has a reported variance
   flaw, [arXiv:2405.10712](https://arxiv.org/pdf/2405.10712), so we bootstrap over years and spatial blocks instead.
6. **Completeness.** Michael (2014) puts the completeness magnitude of the ISC-GEM catalog at 5.8 for 1976-2003 and 5.7 for
   2004-2009. [USGS record](https://pubs.usgs.gov/publication/70137462). That is a different catalog from ComCat, but it is a
   warning that M5.5 may not be fully complete worldwide. Our own check is in `reports/data_audit.md`.
7. **Declustering is method-dependent.** Window methods can leave catalogs that still fail Poisson tests.
   [Luen and Stark](https://www.stat.berkeley.edu/~stark/Preprints/decluster11.pdf). We use Gardner-Knopoff windows only as a
   robustness check. Window constants were checked against the
   [OpenQuake source](https://docs.openquake.org/oq-engine/3.2/_modules/openquake/hmtk/seismicity/declusterer/distance_time_windows.html);
   a search summary had given a wrong time constant for M6.5+.

We found no published study with this exact design (global grid, 12 months, M5.5+, boosted trees against smoothed seismicity).
The search was short, so this is **not** a claim of novelty.

## Data sources examined

| Source | Decision | Reason |
|---|---|---|
| [USGS FDSN Event API](https://earthquake.usgs.gov/fdsnws/event/1/) | Used | Free, global, 20,000 events per query, count endpoint for checks |
| PB2002 plate boundaries (Bird 2003), [mirror](https://github.com/fraxen/tectonicplates) | Used as static features | Predates all test years. The author's own server truncated the file |
| [GEAR1 grid on Zenodo](https://zenodo.org/record/7086053) (CC BY 4.0) | Benchmark only | Frozen before 2015. Its training data overlaps our training years, so using it as a feature would leak |
| GSRM v2.1 strain rate | Not used | Download needs manual steps on the [GEM page](https://www.globalquakemodel.org/product/gsrm); its signal is inside GEAR1 |
| ISC-GEM, Global CMT | Not used | Would give homogeneous Mw; best next step for magnitude consistency |
