"""Prospective forecasts: issue once, never change, score only after the window has closed.

    python -m src.phase2.prospective issue 2027 p1 hist_freq smooth smooth_strain_linear p1_strain   # forecasts/2027/
    python -m src.phase2.prospective verify                    # recompute every checksum
    python -m src.phase2.prospective score 2027                # refuses before the window has closed and settled

Rules enforced by the code:
- the window must not have started, and the folder must not exist;
- code, configuration and catalog must be committed, so that the commit named in the record identifies all of them;
- the record holds the issue time, data cutoff, commit and the SHA-256 of catalog, strain data, features, model and forecast;
- the first model named is the reference and the last is the challenger; scoring compares those two;
- scoring writes to a separate file and leaves the forecast folder alone.

Checksums prove that files match their record. They do not prove when the record was made; for that, the commit has to be
published before the window starts, e.g. by pushing it to a public host.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import stat
import subprocess
import sys
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn

from src.common import PROCESSED, ROOT, get_logger
from src.evaluation.metrics import compare, score_table
from src.features.build import get_cube
from src.models.zoo import thin
from src.preprocessing.clean import load_catalog

log = get_logger("prospective")
FORECASTS = ROOT / "forecasts"
FILES = ("forecast.csv", "models.joblib", "map.png")
SETTLE_DAYS = 30  # wait for reviewed magnitudes of late December


def sha(data: bytes | Path) -> str:
    return hashlib.sha256(data.read_bytes() if isinstance(data, Path) else data).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def check_can_issue(year: int, folder: Path, now: dt.datetime) -> None:
    if now >= dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc):
        raise SystemExit(f"the {year} window has started; a forecast made now would not be prospective")
    if folder.exists():
        raise SystemExit(f"{folder} exists; an issued forecast is never replaced")


def draw(out: pd.DataFrame, name: str, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from src.phase2.figures import basemap
    from src.visualization.figures import EDGES, RAMP
    fig, ax = plt.subplots(figsize=(10, 4.8))
    lon, lat = np.unique(out[["lon_min", "lon_max"]]), np.unique(out[["lat_min", "lat_max"]])
    grid = out.sort_values(["lat_min", "lon_min"])[name].to_numpy().reshape(len(lat) - 1, len(lon) - 1)
    m = ax.pcolormesh(lon, lat, grid, cmap=ListedColormap(RAMP), norm=BoundaryNorm(EDGES, len(RAMP)))
    basemap(ax); fig.colorbar(m, ax=ax, shrink=.8, ticks=EDGES, format="%g", label="probability of an M5.5+ earthquake")
    ax.set_title(f"Forecast for {out['year'].iloc[0]}, model {name}, white = under {EDGES[1]:.0%}")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def issue(year: int, names: list[str]) -> None:
    from src.phase2.experiments import CFG, FIRST, make_table, models
    from src.phase2.acquire import P2
    folder, now = FORECASTS / str(year), dt.datetime.now(dt.timezone.utc)
    check_can_issue(year, folder, now)
    if dirty := git("status", "--porcelain", "--", "src", "configs", "data"):
        raise SystemExit(f"commit these first, the record refers to a commit:\n{dirty}")
    cube = get_cube(CFG)
    if cube.last != year - 1:
        raise SystemExit(f"features end in {cube.last}, a {year} forecast needs {year - 1}")
    table = make_table(cube, year)  # labels are unknown (NaN) in the last year
    train, x = table[table["year"] < year], table[table["year"] == year].reset_index(drop=True)
    data, w = thin(train)
    fitted = {n: models()[n]().fit(data, w) for n in names}
    b = cube.grid.bounds
    out = x[["cell", "year"]].assign(lat_min=b[:, 0], lat_max=b[:, 1], lon_min=b[:, 2], lon_max=b[:, 3], **{n: m.predict(x) for n, m in fitted.items()})
    folder.mkdir(parents=True)
    out.round(8).to_csv(folder / "forecast.csv", index=False, lineterminator="\n")
    joblib.dump(fitted, folder / "models.joblib", compress=3)
    draw(out, names[0], folder / "map.png")
    cat = load_catalog()
    record = {
        "target": f"at least one M{CFG['target_magnitude']}+ earthquake in ComCat in a {CFG['grid']['deg']} degree cell, {year}-01-01 to {year}-12-31 UTC",
        "issued_utc": now.isoformat(timespec="seconds"), "data_cutoff_utc": str(cat["time"].max()), "commit": git("rev-parse", "HEAD"),
        "models": names, "train_years": [FIRST, year - 1], "expected_active_cells": {n: round(float(out[n].sum()), 2) for n in names},
        "sha256": {"catalog.parquet": sha(PROCESSED / "catalog.parquet"), "gsrm_v2.1.parquet": sha(P2 / "gsrm_v2.1.parquet"),
                   "features": sha(x.drop(columns=["y", "count"]).to_numpy(np.float64).tobytes()),
                   "forecast.csv": sha(folder / "forecast.csv"), "models.joblib": sha(folder / "models.joblib"), "map.png": sha(folder / "map.png")},
        "config": CFG, "versions": {"python": platform.python_version(), "lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__, "numpy": np.__version__}}
    (folder / "record.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    for f in folder.iterdir():
        f.chmod(stat.S_IREAD)
    log.info("issued %s: %s", folder, record["expected_active_cells"])


def verify(root: Path = FORECASTS) -> int:
    """Number of forecasts checked. Raises if a file no longer matches its record."""
    n = 0
    for rec in sorted(root.glob("*/record.json")):
        want = json.loads(rec.read_text(encoding="utf-8"))["sha256"]
        for name in [n for n in want if n in FILES]:
            if sha(rec.parent / name) != want[name]:
                raise RuntimeError(f"{rec.parent / name} differs from its record")
        n += 1
    return n


def score(year: int, now: dt.datetime | None = None) -> None:
    now = now or dt.datetime.now(dt.timezone.utc)
    ready = dt.datetime(year + 1, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(days=SETTLE_DAYS)
    if now < ready:
        raise SystemExit(f"the {year} forecast can be scored from {ready:%Y-%m-%d}")
    verify()
    cube = get_cube(last=year)
    names = json.loads((FORECASTS / str(year) / "record.json").read_text())["models"]
    p = pd.read_csv(FORECASTS / str(year) / "forecast.csv")
    c = cube.layers["n55"][:, year - cube.start]
    p = p.assign(count=c, y=(c > 0).astype(float), area=cube.static["area"], lat=cube.grid.lat, lon=cube.grid.lon)
    s = score_table(p, names)
    s.to_csv(ROOT / "reports" / "phase2" / f"prospective_{year}.csv", index=False)
    log.info("\n%s\n%s", s.round(4).T.to_string(), compare(p, names[-1], names[0]))


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    if cmd == "issue":
        issue(int(rest[0]), rest[1:])
    elif cmd == "score":
        score(int(rest[0]))
    else:
        log.info("%d issued forecast(s) match their records", verify())
