"""Forecast metrics. Three quantities that are easy to confuse are kept apart by name:

cell-year recall   share of ACTIVE CELLS (one or more events) that were in the top k cells
event coverage     share of EVENTS that fell in the top k cells (a busy cell counts many times)
area recall        share of active cells inside the top k percent of the EARTH'S AREA
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-7


def top_weights(score: np.ndarray, frac: float, size: np.ndarray | None = None) -> np.ndarray:
    """Selection weight in [0, 1] per cell for the top `frac` of cells (or of total `size`).

    Cells tied at the threshold share the remaining budget equally, i.e. the expected result
    of random tie-breaking. Without this, count baselines depend on array order.
    """
    size = np.ones(len(score)) if size is None else np.asarray(size, float)
    budget = np.ceil(frac * len(score) - 1e-9) if (size == 1).all() else frac * size.sum()
    values, inv = np.unique(-np.asarray(score, float), return_inverse=True)
    group = np.bincount(inv, size)
    before = np.concatenate([[0], np.cumsum(group)[:-1]])
    return np.clip((budget - before) / group, 0, 1)[inv]


def log_lik(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.where(np.asarray(y) > 0, np.log(p), np.log1p(-p))


def area_skill(score: np.ndarray, y: np.ndarray, area: np.ndarray) -> float:
    """Molchan area skill score with area as the reference measure (0.5 = no skill, 1 = perfect)."""
    order = np.argsort(-score, kind="stable")
    tau = np.concatenate([[0], np.cumsum(area[order]) / area.sum()])
    hit = np.concatenate([[0], np.cumsum(y[order]) / y.sum()])
    return float(np.trapezoid(hit, tau))


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Reliability table. Bins hold equal EXPECTED events, so the rare high-risk cells are resolved."""
    order = np.argsort(p, kind="stable")
    p, y = np.asarray(p, float)[order], np.asarray(y, float)[order]
    b = np.minimum((np.cumsum(p) / p.sum() * bins).astype(int), bins - 1)
    g = pd.DataFrame({"b": b, "p": p, "y": y}).groupby("b").agg(n=("y", "size"), forecast=("p", "mean"),
                                                                 observed=("y", "mean"), events=("y", "sum"))
    g["se"] = np.sqrt(g["forecast"] * (1 - g["forecast"]) / g["n"])
    return g.reset_index(drop=True)


def ece(y: np.ndarray, p: np.ndarray) -> float:
    c = calibration(y, p)
    return float((c["n"] * (c["forecast"] - c["observed"]).abs()).sum() / c["n"].sum())


def calibration_line(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """(intercept, slope) of logit(y) on logit(p). Perfect calibration is (0, 1)."""
    z = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS))).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=500).fit(z, y)
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def score_year(d: pd.DataFrame, p: np.ndarray) -> dict[str, float]:
    """Metrics for one forecast window. `d` has y, count and area columns."""
    y, c, area = d["y"].to_numpy(float), d["count"].to_numpy(float), d["area"].to_numpy(float)
    out = {"positives": y.sum(), "events": c.sum()}
    for frac in (0.01, 0.05):
        w, tag = top_weights(p, frac), f"{int(frac * 100)}"
        out[f"precision@{tag}"] = float((w * y).sum() / w.sum())
        out[f"recall@{tag}"] = float((w * y).sum() / y.sum())
        out[f"event_cov@{tag}"] = float((w * c).sum() / c.sum())
        out[f"area_recall@{tag}"] = float((top_weights(p, frac, area) * y).sum() / y.sum())
    out |= {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "area_skill": area_skill(p, y, area), "brier": float(np.mean((p - y) ** 2)),
            "log_loss": float(-log_lik(y, p).mean()), "forecast_over_observed": float(p.sum() / y.sum())}
    return out


def score_table(pred: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Per-year metrics in long form: model, year, metric columns."""
    return pd.DataFrame([{"model": m, "year": yr, **score_year(g, g[m].to_numpy(float))}
                         for yr, g in pred.groupby("year") for m in models])


def compare(pred: pd.DataFrame, a: str, b: str, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """Paired a-minus-b differences with 95% intervals.

    Resamples years and 15-degree spatial blocks independently, because neighbouring cells and
    cells in the same year are not independent. `igpc` is information gain per active cell (nats).
    """
    block = pd.factorize((pred["lat"] // 15).astype(int) * 100 + (pred["lon"] // 15).astype(int))[0]
    year = pd.factorize(pred["year"])[0]
    shape = (block.max() + 1, year.max() + 1)

    def grid_sum(v: np.ndarray) -> np.ndarray:
        return np.bincount(block * shape[1] + year, v, shape[0] * shape[1]).reshape(shape)

    y = pred["y"].to_numpy(float)
    num = {"igpc": grid_sum(log_lik(y, pred[a]) - log_lik(y, pred[b]))}
    for frac in (0.01, 0.05):
        sel = np.zeros(len(pred))
        for yr in range(shape[1]):
            m = year == yr
            sel[m] = top_weights(pred[a].to_numpy()[m], frac) - top_weights(pred[b].to_numpy()[m], frac)
        num[f"recall@{int(frac * 100)}"] = grid_sum(sel * y)
    den = grid_sum(y)
    rng = np.random.default_rng(seed)
    wb = rng.multinomial(shape[0], np.full(shape[0], 1 / shape[0]), n_boot)
    wy = rng.multinomial(shape[1], np.full(shape[1], 1 / shape[1]), n_boot)
    d = ((wb @ den) * wy).sum(1)
    out: dict[str, float] = {"a": a, "b": b}
    for k, v in num.items():
        boot = ((wb @ v) * wy).sum(1) / d
        out |= {k: v.sum() / den.sum(), f"{k}_lo": np.quantile(boot, .025), f"{k}_hi": np.quantile(boot, .975),
                f"{k}_years_won": int((v.sum(0) > 0).sum())}
    out["years"] = shape[1]
    return out
