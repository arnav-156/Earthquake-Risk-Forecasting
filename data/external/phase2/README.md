# Phase 2 data

Checksums, sources and download times are in `manifest.json`. Rebuild with `python -m src.phase2.acquire`; a test checks every file
against its checksum. Raw downloads are cached in `raw/`, which is not in the repository.

| File | Content | Licence and source |
|---|---|---|
| `gsrm_v2.1.parquet`, `gsrm_v2.2.parquet` | Strain rate tensor on 0.25 x 0.2 degree cells of the deforming zones, 1e-9 per year | **CC BY-NC-SA 3.0**. Global Strain Rate Model, [geodesy.unr.edu/GSRM](https://geodesy.unr.edu/GSRM/); Kreemer, Blewitt and Klein 2014, [doi:10.1002/2014GC005407](https://doi.org/10.1002/2014GC005407) |
| `gcmt.parquet` | Global CMT solutions, January 1976 to August 2026 | Free for research with citation: Dziewonski et al. 1981; Ekström et al. 2012. [globalcmt.org](https://www.globalcmt.org) |
| `iscgem.parquet` | ISC-GEM events 1904-2021, from the copy in USGS ComCat | **CC BY-SA 3.0**. [ISC-GEM](https://www.isc.ac.uk/iscgem/); Storchak et al. 2013; Di Giacomo et al. 2018 |
| `vintage_versions.parquet`, `deleted_events.csv` | Every published version of 1,597 ComCat events, and deleted M5.5+ events | US public domain. [USGS ComCat](https://earthquake.usgs.gov/fdsnws/event/1/) |

The strain files may not be used commercially, and files derived from the first three must keep their attribution. Anything built with
strain (`p1_strain`, `smooth_strain_linear` and their forecasts) should be treated the same way. The Phase 1 model uses none of these files.

Known gaps:

- GSRM has values only where it assumes deformation. Everywhere else is rigid by assumption and is stored as missing, not zero.
- Global CMT is incomplete in 1976 and its 2026 file ended in August.
- The ComCat copy of ISC-GEM ends in 2021. The current edition on the ISC site needs a form with personal details and was not used.
- One of 1,599 requested version histories (`ci38457511`, the M7.1 Ridgecrest earthquake of July 2019) failed with a server error. It is in the
  January-October sample, so it does not enter the catalog reconstruction.
