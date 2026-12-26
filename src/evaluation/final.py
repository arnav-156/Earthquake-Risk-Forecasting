"""Score the lockbox year once, with every choice already frozen.

    python -m src.evaluation.final

Refuses to run twice. A second look would turn the lockbox into another tuning set.
"""
from __future__ import annotations

import datetime as dt
import sys

import pandas as pd

from src.common import RESULTS, get_logger, load_config
from src.evaluation.backtest import PRED, base_frame, rolling
from src.evaluation.metrics import compare, score_table
from src.features.build import build_table, get_cube
from src.models.zoo import zoo

log = get_logger("lockbox")


def main() -> None:
    out_file = RESULTS / "lockbox.csv"
    if out_file.exists():
        sys.exit(f"{out_file.name} exists: the lockbox was already opened. Results stand as recorded.")
    cfg = load_config()
    year, final = cfg["backtest"]["lockbox_year"], cfg["final_model"]
    names = list(dict.fromkeys(["hist_freq", "smooth55_adapt", "logreg", "hgb", final]))
    cube, z = get_cube(cfg), zoo(cfg["seed"])
    table = build_table(cube, range(cfg["backtest"]["first_target"], year + 1))
    pred = base_frame(cube, table, [year])
    for k, v in rolling(table, {n: z[n] for n in names}, [year]).items():
        pred[k] = v
    PRED.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(PRED / "lockbox.parquet", index=False)
    s = score_table(pred, names)
    s["opened_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    s.to_csv(out_file, index=False)
    pd.DataFrame([compare(pred, final, r) for r in names if r != final]).to_csv(RESULTS / "lockbox_compare.csv", index=False)
    log.info("\n%s", s.round(4).T.to_string())


if __name__ == "__main__":
    main()
