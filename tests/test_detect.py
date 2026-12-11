import pickle

import numpy as np
import pandas as pd

from crazy_u.detect import (
    anomaly_ranks,
    detection_features,
    rank_metrics,
    read_results,
    read_settings,
    run_isolation_forest,
)
from crazy_u.features import feature_names
from crazy_u.plots import best_ranks, opsim_differences, plot_opsim_heatmap


def _features(rng, model, n, shift, is_uv_anomaly, seed):
    x = rng.normal(size=(n, len(feature_names()))).astype(np.float32) + shift
    x[rng.random(x.shape) < 0.3] = np.nan  # missing features must not make objects anomalous
    frame = pd.DataFrame(x, columns=feature_names())
    ids = pd.DataFrame({"seed": seed, "object_id": np.arange(n), "model": model, "is_uv_anomaly": is_uv_anomaly})
    return pd.concat([ids, frame], axis=1)


def test_anomaly_ranks_and_metrics():
    normal = np.sort(np.array([0.0, 1.0, 2.0, 3.0]))  # lower score = more anomalous
    ranks = anomaly_ranks(normal, np.array([2.5, -1.0, 0.5]))
    assert list(ranks) == [1, 3, 6]  # -1 first; 0.5 after normal 0.0; 2.5 after 0, 1, 2
    metrics = rank_metrics(ranks)
    assert metrics["log10_rank_top1"] == 0.0 and np.isnan(metrics["log10_rank_top5"])
    assert metrics["log10_rank_top5pct"] == 0.0  # ceil(5% of 3) = the 1st


def test_isolation_forest_trained_on_normals(tmp_path):
    rng = np.random.default_rng(0)
    for seed in (1, 2):  # seeds of one OpSim are pooled
        frame = pd.concat([
            _features(rng, "normal_a", 1000, 0.0, False, seed),
            _features(rng, "normal_b", 1000, 0.5, False, seed),
            _features(rng, "weird", 10, 6.0, True, seed),
            _features(rng, "subtle", 10, 0.0, True, seed),
        ], ignore_index=True)
        path = tmp_path / "features" / "fake_opsim" / f"seed{seed}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)

    out = tmp_path / "out"
    (path,) = run_isolation_forest(tmp_path / "features", out, n_subsamples=(64, 256, 1024), n_trees=64)
    assert plot_opsim_heatmap(out, tmp_path / "heatmap.png", baseline="fake_opsim").exists()
    results = read_results(out)
    assert read_settings(path)["seeds"] == [1, 2]
    assert "bazin_fit_reference_time_r" not in detection_features()
    assert len(results) == 3 * 2 and sorted(results["n_subsamples"].unique()) == [64, 256, 1024]
    assert (results["n_normal"] == 4000).all() and (results["n_anomalies"] == 20).all()
    weird = results[results["anomaly_class"] == "weird"]
    assert (weird["log10_rank_top5"] == np.log10(5)).all()  # found first by every forest
    subtle = results[results["anomaly_class"] == "subtle"]
    assert (subtle["log10_rank_top5"] > 2).all()  # buried among the normals
    assert path == out / "fake_opsim" / "ranks.parquet"
    with open(out / "fake_opsim" / "forests" / "nsub256.pkl", "rb") as f:
        assert pickle.load(f)["n_subsamples"] == 256

    other = results.assign(opsim="other", log10_rank_top1=results["log10_rank_top1"] + 1.0)
    diff = opsim_differences(pd.concat([results.assign(opsim="baseline"), other]), "baseline")
    np.testing.assert_allclose(diff["other"].xs("log10_rank_top1", level=1), -1.0)  # worse: negative
    assert (diff["baseline"].dropna() == 0).all()
    best = best_ranks(results.assign(opsim="baseline"))
    weird_top1 = results.loc[results["anomaly_class"] == "weird", "log10_rank_top1"].min()
    assert best.loc[("weird", "log10_rank_top1"), ("baseline", "value")] == weird_top1  # min over forests


def test_classifiers_and_ties(tmp_path):
    from crazy_u.detect import run_classifier, tied_anomaly_ranks

    # Ties with normals count half: an anomaly tied with two normals is ranked 2 (1 + 2/2).
    assert list(tied_anomaly_ranks(np.array([0.0, 0.0, 1.0]), np.array([0.0]))) == [2.0]

    rng = np.random.default_rng(1)
    frame = pd.concat([
        _features(rng, "normal_a", 600, 0.0, False, 1),
        _features(rng, "weird", 30, 3.0, True, 1),
    ], ignore_index=True)
    path = tmp_path / "features" / "fake_opsim" / "seed1.parquet"
    path.parent.mkdir(parents=True)
    frame.to_parquet(path)
    for name, params in (("random_forest", {"n_estimators": 20, "max_samples": None}),
                         ("lightgbm", {"n_estimators": 30, "min_child_samples": 5})):
        run_classifier(tmp_path / "features", tmp_path / name, classifier=name, params=params)
        results = read_results(tmp_path / name)
        assert (results["n_subsamples"] == 0).all() and len(results) == 1
        assert results["log10_rank_top5"].iloc[0] < np.log10(10), name  # supervised: found first
