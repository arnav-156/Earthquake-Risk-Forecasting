import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def synthetic() -> pd.DataFrame:
    """Clustered synthetic catalog, 1990-2005, with a fixed seed."""
    rng = np.random.default_rng(0)
    n = 3000
    centre = rng.uniform([-60, -180], [60, 180], (25, 2))[rng.integers(0, 25, n)]
    ll = centre + rng.normal(0, 1.5, (n, 2))
    t = pd.Timestamp("1990-01-01", tz="UTC") + pd.to_timedelta(np.sort(rng.uniform(0, 16 * 365.25, n)), unit="D")
    return pd.DataFrame({
        "id": [f"e{i}" for i in range(n)], "time": t, "latitude": ll[:, 0],
        "longitude": (ll[:, 1] + 180) % 360 - 180, "depth": rng.uniform(0, 300, n),
        "mag": np.round(4.5 + rng.exponential(0.45, n), 1).clip(max=9.0),
    })
