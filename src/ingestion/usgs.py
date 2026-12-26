"""Resumable download of the USGS ComCat catalog, one cached gzip CSV per calendar year.

The FDSN service caps a query at 20,000 events. No year of M4.5+ comes close, and the
/count endpoint is checked against the rows received, so truncation cannot pass silently.
Nothing is filtered here: explosions and other event types are kept for the audit.

    python -m src.ingestion.usgs            # fetch what is missing
    python -m src.ingestion.usgs --refresh  # also re-fetch the most recent year
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

from src.common import RAW, get_logger, load_config

log = get_logger("ingestion")
API = "https://earthquake.usgs.gov/fdsnws/event/1"
API_LIMIT = 20_000
REQUIRED = {"time", "latitude", "longitude", "depth", "mag", "magType", "id", "updated", "type"}


def http_get(endpoint: str, params: dict[str, object], retries: int = 5) -> str:
    for attempt in range(retries):
        try:
            r = requests.get(f"{API}/{endpoint}", params=params, timeout=90)
            r.raise_for_status()
            return r.text
        except requests.RequestException as exc:
            # A 4xx other than 429 is our mistake; retrying cannot fix it.
            status = getattr(exc.response, "status_code", None)
            if attempt == retries - 1 or (status and 400 <= status < 500 and status != 429):
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def fetch_year(year: int, min_mag: float, out: Path, get: Callable[..., str] = http_get) -> dict:
    params = {
        "starttime": f"{year}-01-01T00:00:00",
        "endtime": f"{year}-12-31T23:59:59.999",
        "minmagnitude": min_mag,
        "orderby": "time-asc",
    }
    expected = int(get("count", {**params, "format": "text"}))
    if expected > API_LIMIT:
        raise RuntimeError(f"{year}: {expected} events exceed the API limit; use shorter windows")
    text = get("query", {**params, "format": "csv"})
    df = pd.read_csv(io.StringIO(text))
    if missing := REQUIRED - set(df.columns):
        raise RuntimeError(f"{year}: response lacks columns {missing}")
    # The live year can gain an event between the two calls.
    if abs(len(df) - expected) > (2 if year >= dt.date.today().year else 0):
        raise RuntimeError(f"{year}: count said {expected}, received {len(df)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
    tmp.replace(out)  # atomic: an interrupted run never leaves a half file
    return {
        "file": out.name, "endpoint": f"{API}/query", "params": params, "rows": len(df),
        "extracted_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }


def is_valid(entry: dict | None, path: Path) -> bool:
    return bool(entry) and path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]


def download(start: int, end: int, min_mag: float, raw: Path = RAW, refresh: bool = False,
             get: Callable[..., str] = http_get, workers: int = 4) -> dict[str, dict]:
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = raw / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    todo = []
    for y in range(start, end + 1):
        entry = manifest.get(str(y))
        same = entry is not None and entry["params"]["minmagnitude"] == min_mag
        if not (same and is_valid(entry, raw / f"{y}.csv.gz")) or (refresh and y == end):
            todo.append(y)
    log.info("%d years cached, %d to download", end - start + 1 - len(todo), len(todo))
    with ThreadPoolExecutor(workers) as pool:
        for y, entry in zip(todo, pool.map(lambda y: fetch_year(y, min_mag, raw / f"{y}.csv.gz", get), todo)):
            manifest[str(y)] = entry
            manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
            log.info("%d: %d events", y, entry["rows"])
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    c = load_config()["catalog"]
    download(c["start_year"], dt.date.today().year, c["min_magnitude"], refresh=args.refresh)
