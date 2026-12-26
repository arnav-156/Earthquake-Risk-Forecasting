# Phase 2 research log

What was read, what it says, and what it changed here. All on 26 December 2026.

## Strain rate

- **GSRM v2.1**, Kreemer, Blewitt and Klein 2014, [doi:10.1002/2014GC005407](https://doi.org/10.1002/2014GC005407), files at
  [geodesy.unr.edu/GSRM](https://geodesy.unr.edu/GSRM/). Built from GPS velocities to the end of 2013, with no seismicity and no focal mechanisms. About 14% of
  the Earth is allowed to deform; the rest is rigid by assumption. Strain on ridges and transforms comes from plate motions along the Bird (2003)
  boundaries. **Consequence:** independent of the catalog, but on oceanic boundaries it repeats what the Phase 1 plate features already hold.
- 4.8% of its cells have standard deviation 0, which means no GPS information there. This became the missing value of `gs_snr`.
- **GEAR1** merges smoothed seismicity with GSRM strain. Prospective evidence favours the merger: [Strader et al. 2018](https://consensus.app/papers/details/w:43d83805-89c7-4012-8b5a-cb5eb3ed7e73/?utm_source=claude_code). It was the reason to test H2.
- **Khairbek, November 2026**, preprint, [Zenodo 24370810](https://zenodo.org/records/24370810). Boosted trees on 1 degree cells, M5.8+, 5-year windows: +0.249 nats over smoothed seismicity,
  of which +0.080 from seismicity features alone; no gain above about M6.5. **Phase 2 is therefore not the first test of this idea.** The difference is the
  reference: here strain is added to a model that already has plate boundaries.

## Catalogs

- **Global CMT** is the longest catalog of measured Mw; incomplete in 1976.
- **ISC-GEM**: relocated, Mw measured or converted with published relations and errors. Completeness from Di Giacomo et al. 2015: about Mw 5.6 from 1964.
  The ISC download page asks for personal details and a CAPTCHA; the ComCat copy (to 2021) was used instead.
- **mb and Ms to Mw**: [Das et al. 2011](https://consensus.app/papers/details/w:f44eaf36-bfc4-48e4-965b-79898a1038b2/?utm_source=claude_code) and
  [Wason et al. 2012](https://consensus.app/papers/details/w:c45a7ded-29b7-4581-aed1-55ada90b9e34/?utm_source=claude_code) show that ordinary least squares is biased when both magnitudes have errors. **Consequence:** no
  conversion of our own.
- **ComCat versions**: the event service returns every published version with its time, including deletions. This makes it possible to rebuild what the
  catalog said on a past date for sampled events.

## Not pursued, with reason

| Source | Reason |
|---|---|
| Slab2 | Published 2018, inside the test period. Phase 1 already has distance to subduction zones |
| GEM active faults | First global release about 2018-2019, inside the test period; coverage follows mapping effort |
| Heat flow, sediment, crustal thickness | No hypothesis strong enough to justify another round on the same test years |
| Short-term GPS or slow slip | No global archive of what was known on past dates |
