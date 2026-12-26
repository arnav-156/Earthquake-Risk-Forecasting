"""Paths, configuration and logging shared by all stages."""
from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

import joblib
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "usgs"
EXTERNAL = ROOT / "data" / "external"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "reports" / "results"
FIGURES = ROOT / "reports" / "figures"
MODELS = ROOT / "models"

memory = joblib.Memory(ROOT / "data" / "cache", verbose=0)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def load_config(path: Path | str | None = None, **overrides: Any) -> dict[str, Any]:
    """Load YAML config; overrides use double underscores, e.g. grid__deg=1.0."""
    with open(path or ROOT / "configs" / "default.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg = copy.deepcopy(cfg)
    for key, value in overrides.items():
        node = cfg
        *parents, leaf = key.split("__")
        for p in parents:
            node = node[p]
        if leaf not in node:
            raise KeyError(f"unknown config key {key}")
        node[leaf] = value
    return cfg
