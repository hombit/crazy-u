import numpy as np
import pytest


def test_feedback_finds_more_of_a_cluster():
    """A tight cluster at the edge of the normals: the forest alone puts some of it on top, and
    the expert's labels steer it to the rest."""
    from coniferest.aadforest import AADForest

    from crazy_u.aad import active_loop, leaf_indices

    rng = np.random.default_rng(0)
    x_normal = rng.normal(size=(5000, 2)).astype(np.float32)
    x_anomaly = (rng.normal(size=(50, 2)) * 0.2 + [2.5, 0.0]).astype(np.float32)
    forest = AADForest(n_trees=100, n_subsamples=256, random_seed=0, n_jobs=1, prior_influence=1.0).fit(x_normal)
    is_anomaly = np.r_[np.zeros(len(x_normal), bool), np.ones(len(x_anomaly), bool)]
    blocks = [(leaf_indices(forest, x_normal), x_normal), (leaf_indices(forest, x_anomaly), x_anomaly)]
    expected_initial = forest.score_samples(np.concatenate([x_normal, x_anomaly]))
    queried, initial, _ = active_loop(forest, blocks, is_anomaly, 100)
    np.testing.assert_allclose(initial, expected_initial, rtol=1e-5)  # the leaf sums are the forest's scores
    assert len(set(queried.tolist())) == 100
    without = is_anomaly[np.argsort(initial)[:100]].sum()
    assert 0 < without < 30
    assert is_anomaly[queried].sum() > without + 15


def test_forest_file_round_trip(tmp_path):
    from crazy_u.aad import _load_or_train_aad

    rng = np.random.default_rng(1)
    x = rng.normal(size=(1000, 3)).astype(np.float32)
    kwargs = dict(n_trees=10, n_subsamples=64, prior_influence=1.0, random_seed=0)
    model = _load_or_train_aad(tmp_path / "forest.pkl", x, np.zeros(3), **kwargs)
    loaded = _load_or_train_aad(tmp_path / "forest.pkl", x, np.zeros(3), **kwargs)  # from the file
    np.testing.assert_array_equal(loaded["forest"].score_samples(x), model["forest"].score_samples(x))
    with pytest.raises(SystemExit, match="n_trees"):  # a stored forest with other settings
        _load_or_train_aad(tmp_path / "forest.pkl", x, np.zeros(3), **(kwargs | {"n_trees": 11}))
    # Retraining (overwrite) with the same settings gives the same forest.
    retrained = _load_or_train_aad(tmp_path / "forest.pkl", x, np.zeros(3), overwrite=True, **kwargs)
    np.testing.assert_array_equal(retrained["forest"].score_samples(x), model["forest"].score_samples(x))


def test_run_aad_writes_each_experiment_and_resumes(tmp_path):
    import pandas as pd

    from crazy_u.aad import run_aad
    from crazy_u.detect import detection_features

    rng = np.random.default_rng(3)
    n_normal, n_odd = 2000, 200
    frame = pd.DataFrame(rng.normal(size=(n_normal + n_odd, len(detection_features()))), columns=detection_features())
    frame[detection_features()[0]] += np.r_[np.zeros(n_normal), np.full(n_odd, 3.0)]
    frame.insert(0, "seed", 1)
    frame.insert(1, "object_id", np.arange(len(frame)))
    frame.insert(2, "model", ["sn_ia_salt3"] * n_normal + ["tde_uv"] * n_odd)
    frame.insert(3, "is_uv_anomaly", [False] * n_normal + [True] * n_odd)
    (tmp_path / "features" / "op").mkdir(parents=True)
    frame.to_parquet(tmp_path / "features" / "op" / "seed1.parquet")
    kwargs = dict(contamination=0.02, n_queries=30, n_repeats=2, n_known=3, n_trees=20, n_subsamples=64, n_jobs=2)
    run_aad(tmp_path / "features", tmp_path / "out", **kwargs)
    experiments = sorted((tmp_path / "out" / "op" / "experiments").glob("*.npz"))
    assert [p.name for p in experiments] == ["tde_uv_repeat0.npz", "tde_uv_repeat1.npz"]
    results = pd.read_parquet(tmp_path / "out" / "op" / "results.parquet")
    assert len(results) == 2 * 3 and set(results["ranking"]) == {"forest", "examples", "active"}
    assert set(results["n_known"]) == {3}
    forests = sorted(p.name for p in (tmp_path / "out" / "op" / "forests").glob("*.pkl"))
    assert forests == ["repeat0.pkl", "repeat1.pkl"]
    queries = pd.read_parquet(tmp_path / "out" / "op" / "queries.parquet")
    assert len(queries) == 2 * 30

    # A stopped run: results gone, one experiment gone. Only that one is recomputed.
    (tmp_path / "out" / "op" / "results.parquet").unlink()
    kept = experiments[0].stat().st_mtime_ns
    experiments[1].unlink()
    run_aad(tmp_path / "features", tmp_path / "out", **kwargs)
    assert experiments[0].stat().st_mtime_ns == kept and experiments[1].exists()
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "out" / "op" / "results.parquet"), results)


def test_known_examples_steer_the_forest_to_a_hidden_cluster():
    """A cluster inside the normals is invisible to the forest and to the expert alone; a few
    known members plus the expert's normal labels lead the forest to it. (The known anomalies
    alone do not change the ranking: with only anomaly labels AAD's threshold absorbs them.)"""
    from coniferest.aadforest import AADForest

    from crazy_u.aad import active_loop, leaf_indices

    rng = np.random.default_rng(5)
    x_normal = rng.normal(size=(5000, 2)).astype(np.float32)
    cluster = (rng.normal(size=(60, 2)) * 0.05 + [1.0, 0.0]).astype(np.float32)
    x_anomaly, known_x = cluster[:50], cluster[50:]
    is_anomaly = np.r_[np.zeros(len(x_normal), bool), np.ones(len(x_anomaly), bool)]
    found = {}
    for known in (None, known_x):
        forest = AADForest(n_trees=100, n_subsamples=256, random_seed=0, n_jobs=1, prior_influence=1.0).fit(x_normal)
        blocks = [(leaf_indices(forest, x_normal), x_normal), (leaf_indices(forest, x_anomaly), x_anomaly)]
        queried, initial, _ = active_loop(forest, blocks, is_anomaly, 50, known_x=known)
        found[known is None] = is_anomaly[queried].sum()
    assert is_anomaly[np.argsort(initial)[:50]].sum() <= 2
    assert found[True] <= 2  # no examples: the expert never meets the cluster
    assert found[False] >= 15
