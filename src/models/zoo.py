"""Forecast models. Each has fit(df) and predict(df) -> probability of one or more target events.

The baselines are one-variable logistic regressions on a log rate. That fit is monotone, so it
leaves the baseline's ranking untouched and only gives it fair probabilities. Without it, any
model would beat the baselines on log loss for a trivial reason.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.build import BRIEF, FEATURES

THREADS = 1
QUIET = 1.5e-2  # smoothed M5+ rate per cell-year below which a cell counts as quiet in thin()
ALREADY_LOG = {"accel", "recent_vs_long", "deep_frac", "abs_lat", "area", "frac_active_years", "maxmag_250", "maxmag_250_5y"}


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def design(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Log-transform heavy-tailed features for the linear models."""
    return np.column_stack([df[c] if c in ALREADY_LOG else np.log(df[c].to_numpy(float) + 1e-3) for c in cols])


def thin(df: pd.DataFrame, keep: int = 10, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Keep 1 in `keep` rows of quiet, inactive cells and weight them by `keep`.

    Most of the planet has almost no M5+ activity and carries little information per row. The
    weights keep every likelihood sum unbiased, so probabilities stay calibrated. All active
    rows are kept.
    """
    quiet = ((df["ka_m5"] < QUIET) & (df["y"] == 0)).to_numpy()
    take = ~quiet | (np.random.default_rng(seed).random(len(df)) < 1 / keep)
    return df[take], np.where(quiet, float(keep), 1.0)[take]


class LogRate:
    """P = sigmoid(a + b * log(rate + eps))."""

    def __init__(self, col: str, eps: float = 1e-4) -> None:
        self.col, self.eps = col, eps

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        return np.log(df[[self.col]].to_numpy(float) + self.eps)

    def fit(self, df: pd.DataFrame, w: np.ndarray | None = None) -> "LogRate":
        self.m = LogisticRegression(C=1e6, max_iter=200, solver="newton-cholesky").fit(self._x(df), df["y"], w)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.m.predict_proba(self._x(df))[:, 1]


class Linear:
    def __init__(self, cols: list[str] = FEATURES, C: float = 1.0, poisson: bool = False) -> None:
        self.cols, self.poisson = list(cols), poisson
        est = PoissonRegressor(alpha=1e-3, max_iter=500, solver="newton-cholesky") if poisson else LogisticRegression(C=C, max_iter=200, solver="newton-cholesky")
        self.m = make_pipeline(StandardScaler(), est)

    def fit(self, df: pd.DataFrame, w: np.ndarray | None = None) -> "Linear":
        self.m.fit(design(df, self.cols), df["count" if self.poisson else "y"], **{f"{self.m.steps[-1][0]}__sample_weight": w})
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        x = design(df, self.cols)
        return -np.expm1(-self.m.predict(x)) if self.poisson else self.m.predict_proba(x)[:, 1]


class Tree:
    """Any scikit-learn classifier on raw features."""

    def __init__(self, est: Any, cols: list[str] = FEATURES) -> None:
        self.est, self.cols = est, list(cols)

    def fit(self, df: pd.DataFrame, w: np.ndarray | None = None) -> "Tree":
        self.est.fit(df[self.cols].to_numpy(), df["y"].to_numpy(), w)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.est.predict_proba(df[self.cols].to_numpy())[:, 1]


class PoissonTree(Tree):
    """Boosted count model; P(one or more) = 1 - exp(-rate), i.e. it assumes no clustering."""

    def fit(self, df: pd.DataFrame, w: np.ndarray | None = None) -> "PoissonTree":
        self.est.fit(df[self.cols].to_numpy(), df["count"].to_numpy(), w)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return -np.expm1(-self.est.predict(df[self.cols].to_numpy()))


class Residual:
    """Boosting that starts from a smoothed-seismicity baseline and learns only corrections to it."""

    def __init__(self, base: str = "_ka_55", cols: list[str] = FEATURES, rounds: int = 150, seed: int = 0, **kw: Any) -> None:
        self.base, self.cols, self.rounds = LogRate(base), list(cols), rounds
        self.params = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 16, "min_data_in_leaf": 300,
                       "lambda_l2": 20.0, "feature_fraction": 0.5, "bagging_fraction": 0.7, "bagging_freq": 1,
                       "seed": seed, "deterministic": True, "force_row_wise": True, "verbose": -1,
                       "num_threads": THREADS, **kw}

    def fit(self, df: pd.DataFrame, w: np.ndarray | None = None) -> "Residual":
        self.base.fit(df, w)
        data = lgb.Dataset(df[self.cols].to_numpy(), df["y"].to_numpy(), weight=w, init_score=logit(self.base.predict(df)))
        self.m = lgb.train(self.params, data, self.rounds)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        z = logit(self.base.predict(df)) + self.m.predict(df[self.cols].to_numpy(), raw_score=True)
        return 1 / (1 + np.exp(-z))


class Blend:
    """Mean of member log-odds."""

    def __init__(self, members: list[Any]) -> None:
        self.members = members

    def fit(self, df: pd.DataFrame, w: np.ndarray | None = None) -> "Blend":
        for m in self.members:
            m.fit(df, w)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return 1 / (1 + np.exp(-np.mean([logit(m.predict(df)) for m in self.members], axis=0)))


def hgb(seed: int = 0, cols: list[str] = FEATURES, **kw: Any) -> Tree:
    p = {"max_iter": 100, "learning_rate": 0.08, "max_leaf_nodes": 16, "min_samples_leaf": 300,
         "l2_regularization": 20.0, "max_features": 0.5, "early_stopping": False, "random_state": seed} | kw
    return Tree(HistGradientBoostingClassifier(**p), cols)


def zoo(seed: int = 0) -> dict[str, Callable[[], Any]]:
    forest = dict(n_estimators=100, min_samples_leaf=20, max_features=0.33, max_samples=0.2, bootstrap=True,
                  n_jobs=THREADS, random_state=seed)
    return {
        "hist_freq": lambda: LogRate("rate_long", 0.01),
        "recent5": lambda: LogRate("roll5", 0.05),
        "recent10": lambda: LogRate("roll10", 0.05),
        "smooth55_h50": lambda: LogRate("_k55_h50"),
        "smooth55_h100": lambda: LogRate("_k55_h100"),
        "smooth55_adapt": lambda: LogRate("_ka_55"),
        "smooth5_h50": lambda: LogRate("k50_m5"),
        "smooth5_h100": lambda: LogRate("_k100_m5"),
        "smooth5_adapt": lambda: LogRate("ka_m5"),
        "smooth5_scaled": lambda: LogRate("share_m5"),
        "logreg": lambda: Linear(),
        "logreg_brief": lambda: Linear(BRIEF),
        "poisson_glm": lambda: Linear(poisson=True),
        "hgb": lambda: hgb(seed),
        "hgb_brief": lambda: hgb(seed, BRIEF),
        "hgb_default": lambda: Tree(HistGradientBoostingClassifier(random_state=seed), BRIEF),
        "hgb_poisson": lambda: PoissonTree(HistGradientBoostingRegressor(
            loss="poisson", max_iter=100, learning_rate=0.08, max_leaf_nodes=8, min_samples_leaf=300,
            l2_regularization=20.0, max_features=0.5, early_stopping=False, random_state=seed)),
        "random_forest": lambda: Tree(RandomForestClassifier(**forest)),
        "extra_trees": lambda: Tree(ExtraTreesClassifier(**forest)),
        "residual": lambda: Residual(seed=seed),
        "blend": lambda: Blend([LogRate("_ka_55"), Linear(), Residual(seed=seed)]),
    }
