import json

import numpy as np
import pandas as pd
import pytest

from src.ingestion import usgs
from src.preprocessing.clean import clean, decluster, haversine_km

HEADER = "time,latitude,longitude,depth,mag,magType,net,id,updated,place,type,status\n"


def row(i, year, mag=5.6, kind="earthquake"):
    return f"{year}-05-01T00:00:{i:02d}.000Z,{i},10,10,{mag},mww,us,ev{year}{i},2024-01-01T00:00:00Z,x,{kind},reviewed\n"


class FakeApi:
    def __init__(self, lie=0):
        self.queries, self.lie = [], lie

    def __call__(self, endpoint, params):
        year = params["starttime"][:4]
        if endpoint == "count":
            return str(3 + self.lie)
        self.queries.append(year)
        return HEADER + "".join(row(i, year) for i in range(3))


def test_download_resumes_and_repairs(tmp_path):
    api = FakeApi()
    usgs.download(2000, 2002, 4.5, tmp_path, get=api)
    assert sorted(api.queries) == ["2000", "2001", "2002"]
    usgs.download(2000, 2002, 4.5, tmp_path, get=api)
    assert len(api.queries) == 3, "cached years must not be fetched again"
    (tmp_path / "2001.csv.gz").write_bytes(b"corrupt")
    usgs.download(2000, 2002, 4.5, tmp_path, get=api)
    assert api.queries[3:] == ["2001"], "only the damaged year is repaired"
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert m["2001"]["rows"] == 3 and "extracted_utc" in m["2001"]


def test_truncated_response_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="count said"):
        usgs.download(2000, 2000, 4.5, tmp_path, get=FakeApi(lie=1))
    assert not (tmp_path / "2000.csv.gz").exists()


def test_clean_accounts_for_every_row():
    raw = pd.concat([pd.read_csv(pd.io.common.StringIO(HEADER + row(i, 2000))) for i in range(6)], ignore_index=True)
    raw.loc[1, "latitude"] = 95.0
    raw.loc[2, "type"] = "nuclear explosion"
    raw.loc[3, "id"] = raw.loc[0, "id"]
    raw.loc[4, "time"] = "garbage"
    ok, bad = clean(raw, 4.5)
    assert len(ok) + len(bad) == len(raw) and len(ok) == 2
    assert (bad["reason"] != "").all() and bad["reason"].nunique() == 4


def test_haversine():
    assert haversine_km(0, 0, 0, 90) == pytest.approx(np.pi / 2 * 6371)
    assert haversine_km(0, 179.5, 0, -179.5) == pytest.approx(111.19, abs=0.1)


def test_decluster_keeps_mainshock_and_distant_events():
    t = pd.to_datetime(["2000-01-01", "2000-01-05", "2000-01-05", "2005-01-01"], utc=True)
    df = pd.DataFrame({"time": t, "latitude": [0, 0.1, 40, 0], "longitude": 0.0, "mag": [7.5, 5.6, 5.6, 5.6]})
    assert decluster(df).tolist() == [True, False, True, True]
