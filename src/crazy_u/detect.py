"""Anomaly-detection experiments on the light-curve features, per OpSim.

IsolationForest: for each OpSim independently (features of all seeds pooled: seeds are
complementary samples of the same populations), forests are trained on the "normal" classes
only (``is_uv_anomaly`` False), one per n_subsamples value on a log2 grid (N_SUBSAMPLES),
with a fixed random seed, and pickled. Each forest then ranks
all normal objects plus one anomaly class from most to least anomalous, for each anomaly
class. The metrics are the 1-based ranks of the top-1 anomaly, of the 5th, and of the
anomaly at 5% of the class (ceil(0.05 n), at least the 1st), reported as log10(rank).

Results, one directory per OpSim: <output_dir>/<opsim>/ranks.parquet, one row per (forest
n_subsamples, anomaly class), with the settings in the file metadata, and the forests
<output_dir>/<opsim>/forests/nsub<N>.pkl (a dict
with the forest, the features and the NaN fill values).

Features: crazy_u.features.feature_names() without absolute-time features (Bazin reference
times, which only say when the object happened). No transformations; NaN (features that
cannot be computed, e.g. u-band fits of objects without u detections) are filled with the
feature's median over the normal objects, so that missing values never make an object
anomalous (coniferest accepts NaN, but NaN rows then score as more anomalous).
"""

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from crazy_u.features import feature_names

logger = logging.getLogger(__name__)

# Modules whose code determines the detection outputs: their hash goes into the metadata.
DETECT_MODULES = ("detect", "features")
SETTINGS_KEY = b"crazy_u_detect"


def detection_features():
    """Feature columns used for detection: all but absolute times."""
    return [name for name in feature_names() if not name.startswith("bazin_fit_reference_time_")]


def load_opsim_features(features_dir, opsim, columns=None):
    """Features of all seeds of one OpSim: <features_dir>/<opsim>/seed*.parquet."""
    paths = sorted((Path(features_dir) / opsim).glob("seed*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no feature files in {Path(features_dir) / opsim}")
    columns = columns or ["seed", "object_id", "model", "is_uv_anomaly", *detection_features()]
    return pd.concat((pd.read_parquet(path, columns=columns) for path in paths), ignore_index=True)


def anomaly_classes(frame):
    """Anomaly classes present in a feature frame, sorted."""
    return sorted(frame.loc[frame["is_uv_anomaly"], "model"].unique())


def _fill_nan(x, fill):
    """x (float32, n_objects x n_features) with NaN replaced by the per-feature fill values."""
    return np.where(np.isnan(x), fill.astype(x.dtype), x)


def nan_fill_values(x):
    """Per-feature medians of x ignoring NaN (0 for a feature NaN for all objects)."""
    medians = np.nanmedian(x, axis=0)
    return np.where(np.isnan(medians), 0.0, medians)


def train_forest(x_normal, fill, *, n_trees, n_subsamples, random_seed, n_jobs=-1):
    """An IsolationForest trained on (NaN-filled) normal objects, as a picklable dict."""
    from coniferest.isoforest import IsolationForest

    forest = IsolationForest(n_trees=n_trees, n_subsamples=n_subsamples, random_seed=random_seed, n_jobs=n_jobs)
    forest.fit(_fill_nan(x_normal, fill))
    return {"forest": forest, "features": detection_features(), "fill": fill, "random_seed": random_seed,
            "n_subsamples": n_subsamples, "n_trees": n_trees}


def score(model, x):
    """IsolationForest scores of raw feature rows: lower is more anomalous."""
    return model["forest"].score_samples(_fill_nan(x, model["fill"]))


def anomaly_ranks(normal_scores_sorted, anomaly_scores):
    """1-based ranks of the anomalies, best first, among the normals plus these anomalies.

    The k-th best anomaly (k = 1, 2, ...) is preceded by the normals scoring lower than it
    and by k - 1 anomalies.
    """
    a = np.sort(anomaly_scores)
    return np.searchsorted(normal_scores_sorted, a, side="left") + np.arange(1, len(a) + 1)


def rank_metrics(ranks):
    """log10 of the ranks of the top-1 anomaly, the 5th, and the one at 5% of the class."""
    n = len(ranks)
    top5pct = max(1, int(np.ceil(0.05 * n)))
    return {
        "log10_rank_top1": np.log10(ranks[0]),
        "log10_rank_top5": np.log10(ranks[4]) if n >= 5 else np.nan,
        "log10_rank_top5pct": np.log10(ranks[top5pct - 1]),
    }


def _load_or_train(path, x_normal, fill, **kwargs):
    import pickle

    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    model = train_forest(x_normal, fill, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(path)
    return model


N_SUBSAMPLES = (64, 256, 1024, 4096, 1 << 14, 1 << 16)


def run_isolation_forest(features_dir, output_dir, opsims=None, *, n_subsamples=N_SUBSAMPLES, n_trees=5000,
                         random_seed=0, n_jobs=-1, overwrite=False):
    """IsolationForest experiments: one forest per n_subsamples value, trained on normal
    objects, evaluated on each anomaly class; one result file per OpSim."""
    from crazy_u.manifest import code_hash, environment

    features_dir, output_dir = Path(features_dir), Path(output_dir)
    opsims = opsims or sorted(p.name for p in features_dir.iterdir() if p.is_dir())
    settings = {
        "method": "IsolationForest trained on normal classes",
        "n_subsamples": list(n_subsamples),
        "n_trees": n_trees,
        "random_seed": random_seed,
        "features": detection_features(),
        "nan": "median of the normal objects",
        "code_hash": code_hash(DETECT_MODULES),
        **environment(("coniferest", "numpy")),
    }
    paths = []
    for opsim in opsims:
        path = output_dir / opsim / "ranks.parquet"
        paths.append(path)
        if path.exists() and not overwrite:
            logger.info(f"{path} exists, skipping")
            continue
        frame = load_opsim_features(features_dir, opsim)
        features = detection_features()
        normal = frame["is_uv_anomaly"].to_numpy() == False
        x_normal = frame.loc[normal, features].to_numpy(dtype=np.float32)
        fill = nan_fill_values(x_normal)
        classes = anomaly_classes(frame)
        x_anomalies = {c: frame.loc[frame["model"] == c, features].to_numpy(dtype=np.float32) for c in classes}
        rows = []
        for n_sub in n_subsamples:
            model = _load_or_train(
                output_dir / opsim / "forests" / f"nsub{n_sub}.pkl", x_normal, fill,
                n_trees=n_trees, n_subsamples=n_sub, random_seed=random_seed, n_jobs=n_jobs,
            )
            normal_scores = np.sort(score(model, x_normal))
            for anomaly_class in classes:
                ranks = anomaly_ranks(normal_scores, score(model, x_anomalies[anomaly_class]))
                rows.append({
                    "n_subsamples": n_sub,
                    "anomaly_class": anomaly_class,
                    "n_normal": len(normal_scores),
                    "n_anomalies": len(ranks),
                    **rank_metrics(ranks),
                })
            logger.info(f"{opsim}: n_subsamples={n_sub} done")
        table = pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False)
        seeds = sorted(frame["seed"].unique().tolist())
        metadata = {SETTINGS_KEY: json.dumps({**settings, "opsim": opsim, "seeds": seeds}, sort_keys=True)}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        pq.write_table(table.replace_schema_metadata(metadata), tmp)
        tmp.rename(path)
        logger.info(f"Wrote {path}")
    return paths


def tied_anomaly_ranks(normal_scores_sorted, anomaly_scores):
    """anomaly_ranks with ties to normal scores counted half (classifier probabilities tie a lot)."""
    a = np.sort(anomaly_scores)
    below = np.searchsorted(normal_scores_sorted, a, side="left")
    equal = np.searchsorted(normal_scores_sorted, a, side="right") - below
    return below + 0.5 * equal + np.arange(1, len(a) + 1)


CLASSIFIERS = {
    # name: (description, default parameters, package for the manifest)
    "lightgbm": ("LightGBM classifier, normal vs one anomaly class",
                 {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 63}, "lightgbm"),
    "random_forest": ("RandomForest classifier, normal vs one anomaly class",
                      {"n_estimators": 200, "min_samples_leaf": 5, "max_features": "sqrt", "max_samples": 0.2},
                      "scikit-learn"),
}


def _make_classifier(name, params, random_state, n_jobs):
    if name == "lightgbm":
        import lightgbm

        return lightgbm.LGBMClassifier(random_state=random_state, n_jobs=n_jobs, verbose=-1, **params)
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(random_state=random_state, n_jobs=n_jobs, **params)
    raise ValueError(f"unknown classifier {name!r}; known: {', '.join(CLASSIFIERS)}")


def run_classifier(features_dir, output_dir, opsims=None, *, classifier="lightgbm", n_folds=5, params=None,
                   random_state=0, n_jobs=-1, overwrite=False):
    """Supervised baseline: for each OpSim and anomaly class, a classifier (CLASSIFIERS) separates
    normal (0) from that class (1), unbalanced (no class weights; NaN handled by the trees).
    Every object is scored out of fold (stratified K-fold), and the anomalies are ranked among
    the normals by the predicted probability, with the same metrics as the IsolationForest
    experiments. Results: <output_dir>/<opsim>/ranks.parquet (models are not kept).
    """
    from sklearn.model_selection import StratifiedKFold

    from crazy_u.manifest import code_hash, environment

    description, defaults, package = CLASSIFIERS[classifier]
    params = {**defaults, **(params or {})}
    features_dir, output_dir = Path(features_dir), Path(output_dir)
    opsims = opsims or sorted(p.name for p in features_dir.iterdir() if p.is_dir())
    settings = {
        "method": description,
        "params": params,
        "n_folds": n_folds,
        "random_state": random_state,
        "features": detection_features(),
        "nan": "native (sklearn trees)",
        "code_hash": code_hash(DETECT_MODULES),
        **environment((package, "scikit-learn", "numpy")),
    }
    paths = []
    for opsim in opsims:
        path = output_dir / opsim / "ranks.parquet"
        paths.append(path)
        if path.exists() and not overwrite:
            logger.info(f"{path} exists, skipping")
            continue
        frame = load_opsim_features(features_dir, opsim)
        rows = []
        for anomaly_class in anomaly_classes(frame):
            data = frame[~frame["is_uv_anomaly"] | (frame["model"] == anomaly_class)]
            x = data[detection_features()].to_numpy(dtype=np.float32)
            y = (data["model"] == anomaly_class).to_numpy()
            probability = np.empty(len(y))
            folds = list(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state).split(x, y))

            def fit_fold(x, y, train, test, threads):
                model = _make_classifier(classifier, params, random_state, threads)
                return test, model.fit(x[train], y[train]).predict_proba(x[test])[:, 1]

            # One model does not keep all cores busy: fit the folds concurrently in threads (the
            # tree libraries release the GIL), sharing the cores between them.
            cores = os.cpu_count() if n_jobs == -1 else n_jobs
            with ThreadPoolExecutor(max_workers=len(folds)) as pool:
                threads = max(1, cores // len(folds))
                jobs = [pool.submit(fit_fold, x, y, train, test, threads) for train, test in folds]
                for job in jobs:
                    test, fold_probability = job.result()
                    probability[test] = fold_probability
            # Most anomalous first: score = -probability, as for the IsolationForest.
            ranks = tied_anomaly_ranks(np.sort(-probability[~y]), -probability[y])
            rows.append({
                "anomaly_class": anomaly_class,
                "n_normal": int((~y).sum()),
                "n_anomalies": len(ranks),
                **rank_metrics(ranks),
            })
            logger.info(f"{opsim} / {anomaly_class}: rank of the 5th anomaly {ranks[4]:.1f} of {len(y)}")
        table = pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False)
        seeds = sorted(frame["seed"].unique().tolist())
        metadata = {SETTINGS_KEY: json.dumps({**settings, "opsim": opsim, "seeds": seeds}, sort_keys=True)}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        pq.write_table(table.replace_schema_metadata(metadata), tmp)
        tmp.rename(path)
        logger.info(f"Wrote {path}")
    return paths


def read_results(output_dir):
    """All result files of a method's output directory as one frame with an ``opsim`` column."""
    frames = []
    for path in sorted(Path(output_dir).glob("*/ranks.parquet")):
        frame = pd.read_parquet(path).assign(opsim=path.parent.name)
        if "n_subsamples" not in frame:  # methods without a hyperparameter grid: one configuration
            frame["n_subsamples"] = 0
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def read_settings(path):
    """The settings stored in a result file's metadata."""
    return json.loads(pq.read_schema(path).metadata[SETTINGS_KEY])
