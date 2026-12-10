import sqlite3

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def opsim_dir(tmp_path):
    """A small fake OpSim database written in the real OpSim schema."""
    rng = np.random.default_rng(0)
    n = 20_000
    df = pd.DataFrame(
        {
            "observationStartMJD": 60800.0 + np.sort(rng.uniform(0, 200, n)),
            # A small patch of sky, so every simulated object gets observations.
            "fieldRA": rng.uniform(0.0, 5.0, n),
            "fieldDec": rng.uniform(-32.0, -28.0, n),
            "band": rng.choice(list("ugrizy"), n),
            "airmass": rng.uniform(1.0, 1.5, n),
            "visitExposureTime": np.full(n, 30.0),
            "numExposures": np.ones(n, dtype=int),
            "seeingFwhmEff": rng.uniform(0.7, 1.2, n),
            "skyBrightness": rng.uniform(19.0, 21.0, n),
            "fiveSigmaDepth": rng.uniform(23.0, 24.5, n),
            "rotSkyPos": rng.uniform(0, 360, n),
        }
    )
    d = tmp_path / "opsim"
    d.mkdir()
    for name in ["fake_a", "fake_b"]:
        with sqlite3.connect(d / f"{name}.db") as con:
            df.to_sql("observations", con, index=False)
    return d
