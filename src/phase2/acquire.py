"""Phase 2 data: geodetic strain rate, two moment-magnitude catalogs, and event version history.

    python -m src.phase2.acquire [gsrm gcmt iscgem vintage]

Raw downloads go to data/external/phase2/raw (not in git); parsed copies and a manifest with URLs and
SHA-256 sums are kept beside it. Existing files are never downloaded again.

GSRM   Kreemer et al. (2014), doi:10.1002/2014GC005407. CC BY-NC-SA 3.0, GEM Foundation.
GCMT   Dziewonski et al. (1981), Ekstrom et al. (2012), globalcmt.org.
ISC-GEM  International Seismological Centre, doi:10.31905/D808B825. CC BY-SA 3.0. The ISC download page
       needs a form and a CAPTCHA, so this takes the copy that ISC contributes to USGS ComCat (1904-2021).
"""
from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import io
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.common import EXTERNAL, get_logger
from src.ingestion.usgs import API, http_get
from src.preprocessing.clean import load_catalog

log = get_logger("phase2.acquire")
P2 = EXTERNAL / "phase2"
RAW2 = P2 / "raw"
UNR = "https://geodesy.unr.edu/GSRM/"
LDEO = "https://www.ldeo.columbia.edu/~gcmt/projects/CMT/catalog/"
URLS = {
    "GSRM_average_strain_v2.1.txt.Z": UNR + "GSRM_average_strain_v2.1.txt.Z",
    "GSRM_average_strain_v2.2.txt.Z": UNR + "v2.2/GSRM_average_strain.txt.Z",
    "jan76_dec25.ndk.gz": LDEO + "jan76_dec25.ndk.gz",
}
STRAIN_COLS = ["lat", "lon", "exx", "eyy", "exy", "sd_exx", "sd_eyy", "sd_exy", "cc_xxyy", "cc_xxxy", "cc_yyxy", "e1", "e2", "azi_e1"]


def note(path: Path, **info: object) -> None:
    """Record provenance. Paths are relative to data/external/phase2."""
    mf = P2 / "manifest.json"
    m = json.loads(mf.read_text()) if mf.exists() else {}
    m[path.relative_to(P2).as_posix()] = {**info, "bytes": path.stat().st_size,
                                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                         "recorded_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    mf.write_text(json.dumps(m, indent=1, sort_keys=True))


def raw(name: str) -> Path:
    out = RAW2 / name
    if not out.exists():
        r = requests.get(URLS[name], timeout=180)
        r.raise_for_status()
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(r.content)
        tmp.replace(out)
    note(out, url=URLS[name])
    return out


def gunzip(path: Path) -> bytes:
    """`.Z` is LZW, which Python cannot read; gzip can. Git for Windows ships one."""
    if path.suffix == ".gz":
        return gzip.decompress(path.read_bytes())
    exe = shutil.which("gzip") or r"C:\Program Files\Git\usr\bin\gzip.exe"
    return subprocess.run([exe, "-dc", str(path)], check=True, capture_output=True).stdout


def gsrm() -> None:
    """Strain rate tensor per deforming 0.25 x 0.2 degree cell, 1e-9 per year. Absent cells are rigid by assumption."""
    for v in ("2.1", "2.2"):
        src = raw(f"GSRM_average_strain_v{v}.txt.Z")
        df = pd.read_csv(io.BytesIO(gunzip(src)), sep=r"\s+", comment="#", names=STRAIN_COLS)
        if v == "2.1" and len(df) != 145_086:  # number stated in the paper
            raise RuntimeError(f"GSRM {v}: {len(df)} cells")
        out = P2 / f"gsrm_v{v}.parquet"
        df.astype(np.float32).to_parquet(out, index=False)
        note(out, source=src.name, rows=len(df), licence="CC BY-NC-SA 3.0")
        log.info("GSRM %s: %d cells", v, len(df))


def parse_ndk(text: str) -> pd.DataFrame:
    """Five fixed-width lines per event. Mw = 2/3 (log10 M0 - 16.1), M0 in dyne-cm."""
    lines = [x for x in text.splitlines() if x.strip()]
    if len(lines) % 5:
        raise ValueError(f"ndk: {len(lines)} lines is not a multiple of 5")
    rows = []
    for i in range(0, len(lines), 5):
        h, name, cen, exp, last = lines[i:i + 5]
        rows.append((name[:16].strip(), h[5:26], float(h[27:33]), float(h[34:41]), float(h[42:47]), float(h[48:51]), float(h[52:55]),
                     float(cen[9:18]), float(cen[22:29]), float(cen[34:42]), float(cen[47:53]), int(exp[:2]), float(last[49:56])))
    d = pd.DataFrame(rows, columns=["id", "t", "hypo_lat", "hypo_lon", "hypo_depth", "mb", "ms", "shift", "latitude", "longitude", "depth", "exp", "m0"])
    # Seconds can read 60.0, so build the time from parts.
    p = d["t"].str.extract(r"(\d{4}/\d\d/\d\d) +(\d+):(\d+):([\d. ]+)")
    sec = p[1].astype(int) * 3600 + p[2].astype(int) * 60 + p[3].astype(float) + d["shift"]
    d["time"] = pd.to_datetime(p[0], format="%Y/%m/%d", utc=True) + pd.to_timedelta(sec, unit="s")
    d["mag"] = (2 / 3 * (np.log10(d["m0"]) + d["exp"] - 16.1)).round(2)
    return d.drop(columns=["t", "exp", "m0", "shift"]).sort_values("time").reset_index(drop=True)


def gcmt() -> None:
    text = gunzip(raw("jan76_dec25.ndk.gz")).decode("latin1")
    month = RAW2 / "2026_monthly.ndk"
    if not month.exists():
        parts = [requests.get(f"{LDEO}NEW_MONTHLY/2026/{m}26.ndk", timeout=90) for m in "jan feb mar apr may jun jul aug".split()]
        for r in parts:
            r.raise_for_status()
        month.write_bytes(b"".join(r.content for r in parts))
    note(month, url=LDEO + "NEW_MONTHLY/2026/", months="jan-aug")
    df = pd.concat([parse_ndk(text), parse_ndk(month.read_text("latin1"))], ignore_index=True).drop_duplicates("id")
    out = P2 / "gcmt.parquet"
    df.to_parquet(out, index=False)
    note(out, source="jan76_dec25.ndk.gz + 2026 monthly files", rows=len(df), first=str(df["time"].min()), last=str(df["time"].max()))
    log.info("GCMT: %d events, %s to %s", len(df), df["time"].min(), df["time"].max())


def iscgem() -> None:
    out = P2 / "iscgem.parquet"
    if out.exists():
        return
    spans = [(1900, 1949), (1950, 1972), *((y, y + 6) for y in range(1973, 2022, 7))]
    frames = []
    for a, b in spans:  # one at a time, cached, because the service answers 503 under load
        f = RAW2 / f"iscgem_{a}_{b}.csv"
        if not f.exists():
            q = {"catalog": "iscgem", "starttime": f"{a}-01-01", "endtime": f"{b}-12-31T23:59:59", "orderby": "time-asc"}
            n = int(http_get("count", {**q, "format": "text"}, retries=8))
            text = http_get("query", {**q, "format": "csv"}, retries=8)
            if len(pd.read_csv(io.StringIO(text))) != n:
                raise RuntimeError(f"ISC-GEM {a}-{b}: expected {n} events")
            f.write_text(text, encoding="utf-8")
        frames.append(pd.read_csv(f))
        log.info("ISC-GEM %d-%d: %d", a, b, len(frames[-1]))
    df = pd.concat(frames, ignore_index=True).drop_duplicates("id")[["id", "time", "latitude", "longitude", "depth", "mag", "magType", "magError", "updated", "type"]]
    df["time"] = pd.to_datetime(df["time"], format="ISO8601", utc=True)
    df.to_parquet(out, index=False)
    note(out, url=f"{API}/query?catalog=iscgem", rows=len(df), licence="CC BY-SA 3.0", first=str(df["time"].min()), last=str(df["time"].max()))


def versions(event_id: str) -> list[dict]:
    """Every archived version of an event's origins, with the time each one was published."""
    d = json.loads(http_get("query", {"eventid": event_id, "format": "geojson", "includesuperseded": "true"}))
    rows = []
    for q in d["properties"]["products"].get("origin", []):
        r = q["properties"]
        rows.append({"event": event_id, "source": q["source"], "code": q["code"], "published": q["updateTime"], "status": q["status"],
                     "weight": q["preferredWeight"], "mag": r.get("magnitude"), "magType": r.get("magnitude-type"),
                     "latitude": r.get("latitude"), "longitude": r.get("longitude"), "depth": r.get("depth"), "origin_time": r.get("eventtime")})
    return rows


def vintage(first: int = 2017, last: int = 2024, min_mag: float = 5.2, sample: int = 300) -> None:
    """Versions of all M5.2+ events of November and December, plus a random sample of the other months.

    A forecast issued on 1 January is exposed to preliminary values mostly in the last weeks before it.
    """
    out = P2 / "vintage_versions.parquet"
    if out.exists():
        return
    c = load_catalog()
    c = c[c["time"].dt.year.between(first, last) & (c["mag"] >= min_mag)]
    late = c["time"].dt.month >= 11
    pick = pd.concat([c[late], c[~late].sample(sample, random_state=0)])
    cache = RAW2 / "versions"
    cache.mkdir(exist_ok=True)

    def one(i: str) -> str | None:
        f = cache / f"{i}.json"
        if not f.exists():
            try:
                f.write_text(json.dumps(versions(i)))
            except Exception as exc:  # keep going; the count of failures is reported and stored
                return f"{i}: {exc}"[:150]
        return None

    with ThreadPoolExecutor(6) as pool:
        bad = [x for x in pool.map(one, pick["id"]) if x]
    df = pd.DataFrame([r for i in pick["id"] if (f := cache / f"{i}.json").exists() for r in json.loads(f.read_text())])
    df = df.merge(pick[["id", "time"]].assign(late=late.reindex(pick.index)), left_on="event", right_on="id").drop(columns="id")
    for k in ("mag", "latitude", "longitude", "depth"):
        df[k] = pd.to_numeric(df[k])
    df["published"] = pd.to_datetime(df["published"], unit="ms", utc=True)
    if len(bad) > 0.02 * len(pick):
        raise RuntimeError(f"{len(bad)} of {len(pick)} events failed, e.g. {bad[:3]}; run again to resume")
    df.to_parquet(out, index=False)
    note(out, url=f"{API}/query?eventid=...&includesuperseded=true", events=int(df["event"].nunique()), requested=len(pick), failed=bad)
    log.info("vintage: %d versions of %d events, %d failed", len(df), df["event"].nunique(), len(bad))


if __name__ == "__main__":
    RAW2.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["gsrm", "gcmt", "iscgem", "vintage"]:
        {"gsrm": gsrm, "gcmt": gcmt, "iscgem": iscgem, "vintage": vintage}[name]()
