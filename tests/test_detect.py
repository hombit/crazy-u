import pickle

import numpy as np
import pytest
import pandas as pd

from crazy_u.detect import (
    anomaly_ranks,
    detection_features,
    rank_metrics,
    tied_anomaly_ranks,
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
    metrics = rank_metrics(ranks, 100)
    assert metrics["log10_rank_top1"] == 0.0 and np.isnan(metrics["log10_rank_top5"])
    assert np.isnan(metrics["log10_rank_top10"]) and "log10_rank_top5pct" not in metrics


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

    # Repeated cross-validation: one row per repeat, read back as the median; band controls.
    from crazy_u.detect import bootstrap_metrics, read_settings
    out = tmp_path / "repeats"
    run_classifier(tmp_path / "features", out, params={"n_estimators": 20, "min_child_samples": 5},
                   n_repeats=2, exclude_bands=["u", "g"])
    raw = pd.read_parquet(out / "fake_opsim" / "ranks.parquet")
    assert sorted(raw["repeat"]) == [0, 1] and len(read_results(out)) == 1
    assert np.isclose(read_results(out)["log10_rank_top10"].iloc[0], raw["log10_rank_top10"].median())
    settings = read_settings(out / "fake_opsim" / "ranks.parquet")
    assert not {"ln1p_chi2_u", "color_max_u_g", "color_max_g_r", "bazin_dt0_u_r"} & set(settings["features"])
    assert {"ln1p_chi2_r", "color_max_r_i"} <= set(settings["features"])
    scores = pd.read_parquet(out / "fake_opsim" / "scores.parquet")
    assert {"score_r0_weird", "score_r1_weird"} <= set(scores.columns)
    boot = bootstrap_metrics(scores, n_boot=10, ties="half")
    assert sorted(boot["repeat"].unique()) == [0, 1] and len(boot) == 20


def test_bootstrap_spreads_around_the_point_estimates(tmp_path):
    from crazy_u.detect import bootstrap_metrics, read_bootstrap, run_bootstrap
    from crazy_u.plots import bootstrap_spread

    rng = np.random.default_rng(3)
    for opsim in ("baseline_fake", "other_fake"):
        frame = pd.concat([
            _features(rng, "normal_a", 1500, 0.0, False, 1),
            _features(rng, "odd", 60, 0.3, True, 1),
        ], ignore_index=True)
        path = tmp_path / "features" / opsim / "seed1.parquet"
        path.parent.mkdir(parents=True)
        frame.to_parquet(path)
    out = tmp_path / "out"
    run_isolation_forest(tmp_path / "features", out, n_subsamples=(64, 256), n_trees=32)
    scores = pd.read_parquet(out / "baseline_fake" / "scores.parquet")
    assert {"score_nsub64", "score_nsub256"} <= set(scores.columns) and len(scores) == 1560

    boot = bootstrap_metrics(scores, n_boot=200)
    assert len(boot) == 200 * 2 and set(boot["n_subsamples"]) == {64, 256}
    point = read_results(out).query("opsim == 'baseline_fake'").set_index("n_subsamples")
    for n_sub, group in boot.groupby("n_subsamples"):
        estimate, spread = point.loc[n_sub, "log10_rank_top10"], group["log10_rank_top10"]
        assert spread.std() > 0 and abs(spread.median() - estimate) < 3 * spread.std()

    run_bootstrap(out, n_boot=50)
    sigma = bootstrap_spread(read_bootstrap(out), "baseline_fake")
    assert (sigma.xs("log10_rank_top10", level=1) > 0).all().all()
    assert plot_opsim_heatmap(out, tmp_path / "heatmap.png").exists()


def test_bootstrap_without_resampling_is_the_point_estimate():
    """With every object drawn once, the bootstrap ranks are the plain ranks."""
    from crazy_u.detect import bootstrap_metrics

    class Identity:  # an rng that resamples nothing: integers(n, size=n) = arange(n)
        def integers(self, n, size):
            return np.arange(size)

    rng = np.random.default_rng(4)
    normal, odd = rng.normal(size=500), rng.normal(-1.0, 1.0, size=40)
    scores = pd.DataFrame({"model": ["n"] * 500 + ["odd"] * 40, "is_uv_anomaly": [False] * 500 + [True] * 40,
                           "score_nsub64": np.concatenate([normal, odd])})
    boot = bootstrap_metrics(scores, n_boot=1, random_seed=Identity())
    expected = rank_metrics(anomaly_ranks(np.sort(normal), odd), len(normal))
    for metric, value in expected.items():
        assert boot[metric].iloc[0] == value


def test_slsn_is_ordinary_and_registry_decides(tmp_path):
    """Stored is_uv_anomaly flags are overridden by the model registry (SLSNe became ordinary)."""
    import pandas as pd

    from crazy_u.detect import load_opsim_features
    from crazy_u.models import get_model

    assert not get_model("slsn").is_uv_anomaly
    assert get_model("slsn_uv").is_uv_anomaly and get_model("slsn_uv").twin_of == "slsn"
    (tmp_path / "op").mkdir()
    pd.DataFrame({"seed": [1, 1], "object_id": [0, 1], "model": ["slsn", "tde_uv"], "is_uv_anomaly": [True, True],
                  "x": [0.0, 1.0]}).to_parquet(tmp_path / "op" / "seed1.parquet")
    frame = load_opsim_features(tmp_path, "op", columns=["seed", "object_id", "model", "is_uv_anomaly", "x"])
    assert frame["is_uv_anomaly"].tolist() == [False, True]


def test_recall_at_normal_budgets():
    from crazy_u.detect import NORMAL_FRACTIONS, _bootstrap_recalls, normal_budget, recall_metric

    rng = np.random.default_rng(1)
    normals = np.sort(rng.normal(size=20_000))
    anomalies = rng.normal(-2.5, 1.0, size=3_000)  # lower score = more anomalous
    ranks = tied_anomaly_ranks(normals, anomalies)
    metrics = rank_metrics(ranks, len(normals))
    a = np.sort(anomalies)
    for f in NORMAL_FRACTIONS:
        k = normal_budget(f, len(normals))
        expected = np.mean(a < normals[k - 1])  # continuous scores: no ties
        assert metrics[recall_metric(f)] == pytest.approx(expected, abs=1 / len(a))
    assert np.isfinite(metrics["log10_rank_top10"])
    # The bootstrap's counting, with every normal counted once, gives the same recalls.
    cumulative = np.arange(len(normals) + 1)
    boot = _bootstrap_recalls(a, normals, cumulative, len(normals), "half")
    for f in NORMAL_FRACTIONS:
        assert boot[recall_metric(f)] == pytest.approx(metrics[recall_metric(f)], abs=1e-12)


def test_anomaly_share_at_top_k():
    from crazy_u.detect import TOP_K, _bootstrap_recalls, top_metric

    rng = np.random.default_rng(2)
    normals = np.sort(rng.normal(size=20_000))
    anomalies = rng.normal(-2.0, 1.0, size=3_000)  # lower score = more anomalous
    metrics = rank_metrics(tied_anomaly_ranks(normals, anomalies), len(normals))
    everything = np.sort(np.concatenate([normals, anomalies]))
    for k in TOP_K:
        expected = np.mean(np.isin(everything[:k], anomalies))
        assert metrics[top_metric(k)] == pytest.approx(expected, abs=1e-12)
    boot = _bootstrap_recalls(np.sort(anomalies), normals, np.arange(len(normals) + 1), len(normals), "half")
    for k in TOP_K:
        assert boot[top_metric(k)] == pytest.approx(metrics[top_metric(k)], abs=1e-12)
