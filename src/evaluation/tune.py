"""Small hyperparameter grid scored on development years only (every second year, rolling origin).

    python -m src.evaluation.tune residual|logreg|hgb
"""
from __future__ import annotations

import sys

import pandas as pd

from src.common import RESULTS, load_config
from src.evaluation.backtest import base_frame, rolling
from src.evaluation.metrics import score_table
from src.features.build import build_table, get_cube
from src.models.zoo import Linear, Residual, hgb


def grids(seed: int) -> dict[str, dict]:
    return {
        "residual": {f"leaves={n} rounds={r}": lambda n=n, r=r: Residual(seed=seed, rounds=r, num_leaves=n)
                     for n in (4, 8, 16) for r in (75, 150, 300)},
        "logreg": {f"C={c}": lambda c=c: Linear(C=c) for c in (0.0003, 0.001, 0.01, 0.1, 1.0)},
        "hgb": {f"leaves={n} iter={i}": lambda n=n, i=i: hgb(seed, max_leaf_nodes=n, max_iter=i)
                for n in (4, 8, 16) for i in (50, 100)},
    }


def main(kind: str) -> None:
    cfg = load_config()
    lo, hi = cfg["backtest"]["dev_years"]
    years = list(range(lo, hi + 1, 2))
    cube = get_cube(cfg)
    table = build_table(cube, range(cfg["backtest"]["first_target"], hi + 1))
    out, g = base_frame(cube, table, years), grids(cfg["seed"])[kind]
    for k, v in rolling(table, g, years).items():
        out[k] = v
    s = score_table(out, list(g)).groupby("model")[["log_loss", "brier", "pr_auc", "recall@5"]].mean().sort_values("log_loss")
    s.insert(0, "kind", kind)
    s.to_csv(RESULTS / f"tune_{kind}.csv")
    print(s.round(5).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
