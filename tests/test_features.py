import nested_pandas as npd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from crazy_u.features import (
    BANDS,
    chunk_features,
    extract_features,
    feature_names,
    read_manifest,
    write_run_features,
)
from crazy_u.simulation.chunks import make_chunks, run_chunks, run_dir


def _lightcurve(rng, peak_flux, bands=BANDS, n_per_band=20, t_peak=30.0):
    """A Gaussian-in-time flare with per-band peak fluxes, observed in each band."""
    rows = []
    for band in bands:
        t = np.sort(rng.uniform(0.0, 100.0, n_per_band))
        flux = peak_flux[band] * np.exp(-0.5 * ((t - t_peak) / 8.0) ** 2) + rng.normal(0.0, 1.0, n_per_band)
        rows += [{"mjd": ti, "filter": band, "flux": fi, "fluxerr": 1.0} for ti, fi in zip(t, flux)]
    rows.sort(key=lambda row: row["mjd"])
    return rows


def _nested(lightcurves):
    """A NestedFrame with one "lightcurve" per row, from lists of observation dicts."""
    flat = pd.DataFrame([obs | {"row": i} for i, lc in enumerate(lightcurves) for obs in lc]).set_index("row")
    return npd.NestedFrame(index=range(len(lightcurves))).join_nested(flat, "lightcurve")


def test_extract_features_shapes_colors_and_meta():
    rng = np.random.default_rng(1)
    blue = {"u": 400.0, "g": 200.0, "r": 100.0, "i": 80.0, "z": 60.0, "y": 50.0}
    red = {"u": 25.0, "g": 50.0, "r": 100.0, "i": 120.0, "z": 140.0, "y": 150.0}
    no_u = _lightcurve(rng, red, bands=("g", "r", "i"))
    no_bazin_bands = _lightcurve(rng, red, bands=("g", "i"))
    nf = _nested([_lightcurve(rng, blue), _lightcurve(rng, red), no_u, no_bazin_bands])

    features, meta = extract_features(nf, n_jobs=1)
    names = feature_names()
    assert features.shape == (4, len(names)) and features.dtype == np.float32
    col = {name: features[:, i] for i, name in enumerate(names)}

    # A UV-bright object is bluer (smaller u - g) than a red one, and u features need u data.
    assert col["color_max_u_g"][0] < 0 < col["color_max_u_g"][1]
    assert np.isnan(col["color_max_u_g"][2]) and np.isnan(col["ln1p_chi2_u"][2])
    # Bazin fits the r band and recovers the peak time.
    assert abs(col["bazin_fit_reference_time_r"][0] - 30.0) < 5.0
    # Meta columns count observations and S/N > 5 detections per band.
    assert list(meta["meta_n_obs_u"]) == [20, 20, 0, 0]
    # Bazin features of bands without points are NaN, not an error.
    assert np.isnan(col["bazin_fit_amplitude_r"][3]) and np.isfinite(col["ln1p_chi2_g"][3])
    assert 0 < meta["meta_n_det_r"][0] <= 20


def test_run_features_one_file(opsim_dir, tmp_path):
    sim_dir, path = tmp_path / "sim", tmp_path / "features" / "fake_a" / "seed0.parquet"
    chunks = make_chunks(
        {"constant": 20, "lfbot": 3}, ["fake_a"], opsim_dir=opsim_dir, output_dir=sim_dir, chunk_size={"default": 10}
    )
    run_chunks(chunks)

    write_run_features(run_dir(sim_dir, "fake_a", 0), path, seed=0, manifest={"code_hash": "x"})
    assert read_manifest(path) == {"code_hash": "x"}
    assert pq.ParquetFile(path).metadata.num_row_groups == 2  # one per model
    features = pd.read_parquet(path)
    sim = pd.concat(pd.read_parquet(chunk.output_path) for chunk in chunks)
    assert list(features.columns[:5]) == ["seed", "object_id", "model", "opsim", "is_uv_anomaly"]
    assert set(feature_names()) <= set(features.columns)
    # Exactly the observed objects are kept.
    observed = sim.loc[sim["nobs"] > 0]
    assert sorted(zip(features["model"], features["object_id"])) == sorted(
        zip(observed["model"], observed["object_id"])
    )
    assert (features["seed"] == 0).all() and not features["is_uv_anomaly"].any()


def test_chunk_features_drops_invalid_observations(tmp_path):
    """NaN or null fluxes (some models are undefined at some times) are dropped, not passed on."""
    rng = np.random.default_rng(2)
    flat = {"u": 100.0, "g": 100.0, "r": 100.0, "i": 100.0, "z": 100.0, "y": 100.0}
    good = _lightcurve(rng, flat)
    partly_bad = [obs | {"flux": np.nan, "fluxerr": np.nan} if i % 2 else obs for i, obs in enumerate(good)]
    all_bad = [obs | {"flux": np.nan} for obs in good[:5]]
    sim = _nested([good, partly_bad, all_bad])
    sim = sim.assign(object_id=[0, 1, 2], model="m", opsim="o", is_uv_anomaly=False)
    sim_path = tmp_path / "chunk-00000.parquet"
    sim.to_parquet(sim_path)

    features = chunk_features(sim_path, seed=0).to_pandas()
    assert list(features["object_id"]) == [0, 1]  # the object with only NaN fluxes is skipped
    n_obs = features[[f"meta_n_obs_{band}" for band in BANDS]].sum(axis=1)
    assert list(n_obs) == [len(good), len(good) // 2]
    assert np.isfinite(features["ln1p_chi2_r"]).all()
