from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from crazy_u.features import (
    BANDS,
    FeatureTask,
    extract_features,
    feature_names,
    make_feature_tasks,
)
from crazy_u.runner import run_tasks
from crazy_u.tasks import make_tasks, run_dir


def _lightcurve(rng, peak_flux, bands=BANDS, n_per_band=20, t_peak=30.0):
    """A Gaussian-in-time flare with per-band peak fluxes, observed in each band."""
    rows = []
    for band in bands:
        t = np.sort(rng.uniform(0.0, 100.0, n_per_band))
        flux = peak_flux[band] * np.exp(-0.5 * ((t - t_peak) / 8.0) ** 2) + rng.normal(0.0, 1.0, n_per_band)
        rows += [{"mjd": ti, "filter": band, "flux": fi, "fluxerr": 1.0} for ti, fi in zip(t, flux)]
    rows.sort(key=lambda row: row["mjd"])
    return rows


def _lc_type():
    return pa.large_list(
        pa.struct([("mjd", pa.float64()), ("filter", pa.large_string()), ("flux", pa.float64()), ("fluxerr", pa.float64())])
    )


def test_extract_features_shapes_colors_and_meta():
    rng = np.random.default_rng(1)
    blue = {"u": 400.0, "g": 200.0, "r": 100.0, "i": 80.0, "z": 60.0, "y": 50.0}
    red = {"u": 25.0, "g": 50.0, "r": 100.0, "i": 120.0, "z": 140.0, "y": 150.0}
    no_u = _lightcurve(rng, red, bands=("g", "r", "i"))
    lcs = pa.array([_lightcurve(rng, blue), _lightcurve(rng, red), no_u], type=_lc_type())

    features, meta = extract_features(lcs)
    names = feature_names()
    assert features.shape == (3, len(names)) and features.dtype == np.float32
    col = {name: features[:, i] for i, name in enumerate(names)}

    # A UV-bright object is bluer (smaller u - g) than a red one, and u features need u data.
    assert col["color_max_u_g"][0] < 0 < col["color_max_u_g"][1]
    assert np.isnan(col["color_max_u_g"][2]) and np.isnan(col["ln1p_chi2_u"][2])
    # Bazin fits the r band and recovers the peak time.
    assert abs(col["bazin_fit_reference_time_r"][0] - 30.0) < 5.0
    # Meta columns count observations and S/N > 5 detections per band.
    assert list(meta["meta_n_obs_u"]) == [20, 20, 0]
    assert 0 < meta["meta_n_det_r"][0] <= 20


def test_feature_task_skips_unobserved(opsim_dir, tmp_path):
    sim_dir, features_dir = tmp_path / "sim", tmp_path / "features"
    tasks = make_tasks({"constant": 20}, ["fake_a"], opsim_dir=opsim_dir, output_dir=sim_dir, chunk_size=10)
    run_tasks(tasks, backend="sequential")

    feature_tasks = make_feature_tasks(run_dir(sim_dir, "fake_a", 0), run_dir(features_dir, "fake_a", 0), seed=0)
    assert len(feature_tasks) == 2 and all(isinstance(task, FeatureTask) for task in feature_tasks)
    done, failed = run_tasks(feature_tasks, backend="sequential")
    assert not failed

    sim = pd.concat(pd.read_parquet(task.output_path) for task in tasks)
    features = pd.concat(pd.read_parquet(path) for _, path in done)
    assert list(features.columns[:5]) == ["seed", "object_id", "model", "opsim", "is_uv_anomaly"]
    assert all(Path(path).is_relative_to(features_dir / "fake_a" / "seed0") for _, path in done)
    assert set(feature_names()) <= set(features.columns)
    assert "__index_level_0__" not in features.columns
    # Exactly the observed objects are kept.
    assert sorted(features["object_id"]) == sorted(sim.loc[sim["nobs"] > 0, "object_id"])
    assert (features["model"] == "constant").all() and not features["is_uv_anomaly"].any()
