# Phase 2 to do

Done: every item of the protocol in `PHASE2_DECISIONS.md`.

Open, in this order:

1. **Before 1 January 2027 UTC:** publish the commit that contains `forecasts/2027/`. Only this proves the issue time. Needs the owner's permission to push.
2. **From 31 January 2028:** refresh the catalog and run `python -m src.phase2.prospective score 2027`. Add the result to the report as a prospective test.
3. **Last days of each year:** issue the next forecast with the same five models, without changing them.

Worth doing only if new data appear:

- First-time cells: the pooled result (+0.107 [0.020, 0.202]) is the one lead. Test it on forecasts from 2027 on. Do not tune on 2008-2025 again.
- A strain model with time dependence, or one that measures the rigid areas.

Not worth doing on the present data: more static features, deep learning, retuning.
