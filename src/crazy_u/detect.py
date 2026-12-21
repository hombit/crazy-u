"""Detection experiments on the light-curve features, one OpSim at a time.

Each OpSim is analysed separately, with the features of all its seeds pooled (seeds are
complementary samples of the same populations). An object is "normal" (an ordinary population,
``is_uv_anomaly`` False) or belongs to an anomaly class (a rare population, ``model``).

Methods. Each writes <output_dir>/<opsim>/ranks.parquet, one row of metrics per anomaly class
and method setting, and scores.parquet, the score of every object (ID columns and one column
per score; lower is more anomalous), both with the settings in the file metadata:

- ``run_classifier`` (the paper's): for each anomaly class a LightGBM classifier, normal vs
  that class, scores every object out of fold (stratified K-fold), repeated n_repeats times
  with other folds and random states. ranks has a ``repeat`` column, scores a
  ``score_r<repeat>_<class>`` column per repeat and class. LightGBM handles NaN itself.
- ``run_isolation_forest``: IsolationForests trained on the normal objects only, one per
  n_subsamples value (N_SUBSAMPLES), pickled to <output_dir>/<opsim>/forests/nsub<N>.pkl.
  ranks has an ``n_subsamples`` column, scores a ``score_nsub<N>`` column per forest. NaN are
  filled with the feature's median over the normals, so that a missing value never makes an
  object anomalous (coniferest would score NaN rows as more anomalous).
- active anomaly detection (AADForest) is in crazy_u.aad.

Metrics (rank_metrics), from the ranks of a class's objects among all normals plus that class:
the recall at normal budgets, the share of the class scoring above the ceil(f * n_normal) most
anomalous-looking normals, for f in NORMAL_FRACTIONS (the paper's is f = 0.1%); the share of
the class among the k top-ranked objects (TOP_K); and log10 of the 1-based ranks of the class's
1st, 5th and 10th object. Classifier probabilities tie a lot: there, normals tied with an
anomaly count half (tied_anomaly_ranks).

Uncertainties: ``run_bootstrap`` resamples the scored objects (the normals and each class
separately, with replacement), recomputes the metrics of every score column, and writes
<output_dir>/<opsim>/bootstrap.parquet.

Features: detection_features(), all of crazy_u.features.feature_names() but the Bazin
reference times, which only say when an object happened.
"""

import json
import logging
import os
import zlib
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
# Columns identifying an object in the scores files.
SCORE_ID_COLUMNS = ("seed", "object_id", "model", "is_uv_anomaly")


def detection_features():
    """Feature columns used for detection: all but absolute times (Bazin reference times)."""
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


# Follow-up budgets: fractions of the normal objects flagged (the most anomalous-looking).
NORMAL_FRACTIONS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)


def recall_metric(fraction):
    """Column name of the recall at a normal budget, e.g. recall_at_0.001_normals."""
    return f"recall_at_{fraction:g}_normals"


RECALL_METRICS = tuple(recall_metric(f) for f in NORMAL_FRACTIONS)

# Top of the ranked list (normals and anomalies together) an expert would look at.
TOP_K = (100, 1000)


def top_metric(k):
    """Column name of the share of anomalies among the k top-ranked objects, e.g. frac_anomalies_top100."""
    return f"frac_anomalies_top{k}"


TOP_METRICS = tuple(top_metric(k) for k in TOP_K)


def normal_budget(fraction, n_normal):
    """Number of normals flagged at a budget: ceil(fraction * n_normal), at least 1."""
    return max(1, int(np.ceil(fraction * n_normal)))


def rank_metrics(ranks, n_normal):
    """log10 of the ranks of the top-1 anomaly, the 5th and the 10th; the recall at each
    normal budget (NORMAL_FRACTIONS); and the share of anomalies among the k top-ranked
    objects (TOP_K), which, unlike the recall, grows with the size of the anomaly class.

    Recall at a budget: flag the k = ceil(fraction * n_normal) most anomalous-looking normals and
    everything scoring above the k-th of them; the recall is the share of the anomaly class
    flagged with them, i.e. the anomalies with fewer than k normals ranked above them (ranks
    minus the anomaly's place among the anomalies; normals tied with it count half). Unlike
    the ranks, it does not depend on the size of the anomaly class.
    """
    ranks = np.asarray(ranks, dtype=float)
    n = len(ranks)
    normals_above = ranks - np.arange(1, n + 1)
    return {
        "log10_rank_top1": np.log10(ranks[0]),
        "log10_rank_top5": np.log10(ranks[4]) if n >= 5 else np.nan,
        "log10_rank_top10": np.log10(ranks[9]) if n >= 10 else np.nan,
        **{recall_metric(f): float(np.mean(normals_above < normal_budget(f, n_normal))) for f in NORMAL_FRACTIONS},
        **{top_metric(k): float(np.sum(ranks <= k)) / k for k in TOP_K},
    }


def list_opsims(features_dir, opsims=None):
    """opsims if given, else every OpSim directory in features_dir."""
    return opsims or sorted(p.name for p in Path(features_dir).iterdir() if p.is_dir())


def _metric_row(setting, anomaly_class, ranks, n_normal):
    """One row of ranks.parquet: the method setting (a dict), the class, the sizes, rank_metrics."""
    return {**setting, "anomaly_class": anomaly_class, "n_normal": n_normal, "n_anomalies": len(ranks),
            **rank_metrics(ranks, n_normal)}


def _run_per_opsim(features_dir, output_dir, opsims, settings, *, ties, overwrite, evaluate):
    """The loop the detection methods share.

    For each OpSim, unless both result files exist (or overwrite): load the features of all its
    seeds, call evaluate(frame, opsim_output_dir), which returns (score columns, a dict of
    arrays aligned with frame; metric rows), and write scores.parquet and ranks.parquet with
    settings, the OpSim and its seeds in the metadata. ties ("none" or "half") goes into the
    scores' metadata, for the bootstrap. Returns the ranks paths.
    """
    features_dir, output_dir = Path(features_dir), Path(output_dir)
    paths = []
    for opsim in list_opsims(features_dir, opsims):
        path = output_dir / opsim / "ranks.parquet"
        paths.append(path)
        if path.exists() and path.with_name("scores.parquet").exists() and not overwrite:
            logger.info(f"{path} exists, skipping")
            continue
        frame = load_opsim_features(features_dir, opsim)
        columns, rows = evaluate(frame, path.parent)
        scores = pd.concat([frame[list(SCORE_ID_COLUMNS)], pd.DataFrame(columns, index=frame.index)], axis=1)
        metadata = {**settings, "opsim": opsim, "seeds": sorted(frame["seed"].unique().tolist())}
        _write_parquet(path.with_name("scores.parquet"), scores, {**metadata, "ties": ties})
        _write_parquet(path, pd.DataFrame(rows), metadata)
    return paths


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

    def evaluate(frame, opsim_dir):
        normal = ~frame["is_uv_anomaly"].to_numpy()
        x = frame[settings["features"]].to_numpy(dtype=np.float32)
        fill = nan_fill_values(x[normal])
        model_column = frame["model"].to_numpy()
        columns, rows = {}, []
        for n_sub in n_subsamples:
            model = _load_or_train(opsim_dir / "forests" / f"nsub{n_sub}.pkl", x[normal], fill,
                                   n_trees=n_trees, n_subsamples=n_sub, random_seed=random_seed, n_jobs=n_jobs)
            object_scores = columns[f"score_nsub{n_sub}"] = score(model, x)
            normal_scores = np.sort(object_scores[normal])
            for anomaly_class in anomaly_classes(frame):
                ranks = anomaly_ranks(normal_scores, object_scores[model_column == anomaly_class])
                rows.append(_metric_row({"n_subsamples": n_sub}, anomaly_class, ranks, len(normal_scores)))
            logger.info(f"{opsim_dir.name}: n_subsamples={n_sub} done")
        return columns, rows

    return _run_per_opsim(features_dir, output_dir, opsims, settings, ties="none", overwrite=overwrite,
                          evaluate=evaluate)


def _write_parquet(path, frame, settings):
    """frame to path (through a temporary file), with settings in the metadata."""
    table = pa.Table.from_pandas(frame, preserve_index=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    pq.write_table(table.replace_schema_metadata({SETTINGS_KEY: json.dumps(settings, sort_keys=True)}), tmp)
    tmp.rename(path)
    logger.info(f"Wrote {path}")


def tied_anomaly_ranks(normal_scores_sorted, anomaly_scores):
    """anomaly_ranks with ties to normal scores counted half (classifier probabilities tie a lot)."""
    a = np.sort(anomaly_scores)
    below = np.searchsorted(normal_scores_sorted, a, side="left")
    equal = np.searchsorted(normal_scores_sorted, a, side="right") - below
    return below + 0.5 * equal + np.arange(1, len(a) + 1)


LIGHTGBM_PARAMS = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 63}


def run_classifier(features_dir, output_dir, opsims=None, *, n_folds=5, params=None, random_state=0, n_repeats=1,
                   n_jobs=-1, overwrite=False):
    """Supervised: for each OpSim and anomaly class, a LightGBM classifier separates normal (0)
    from that class (1), unbalanced (no class weights; NaN handled by the trees).
    Every object is scored out of fold (stratified K-fold), and the anomalies are ranked among
    the normals by the predicted probability, with the same metrics as the IsolationForest
    experiments. Results: <output_dir>/<opsim>/ranks.parquet (models are not kept).

    The cross-validation is repeated n_repeats times with different fold splits and classifier
    random states (random_state + repeat), so that the spread over repeats measures the training
    noise: ranks.parquet has a ``repeat`` column, and scores.parquet a ``score_r<repeat>_<class>``
    column per repeat and class.
    """
    from crazy_u.manifest import code_hash, environment

    params = {**LIGHTGBM_PARAMS, **(params or {})}
    settings = {
        "method": "LightGBM classifier, normal vs one anomaly class",
        "params": params,
        "n_folds": n_folds,
        "random_state": random_state,
        "n_repeats": n_repeats,
        "features": detection_features(),
        "nan": "native (LightGBM)",
        "code_hash": code_hash(DETECT_MODULES),
        **environment(("lightgbm", "scikit-learn", "numpy")),
    }

    def evaluate(frame, opsim_dir):
        columns, rows = {}, []
        for anomaly_class in anomaly_classes(frame):
            # The normals and this class only; the other classes' objects get NaN scores.
            selected = (~frame["is_uv_anomaly"] | (frame["model"] == anomaly_class)).to_numpy()
            data = frame[selected]
            x = data[settings["features"]].to_numpy(dtype=np.float32)
            y = (data["model"] == anomaly_class).to_numpy()
            for repeat in range(n_repeats):
                probability = _out_of_fold_probability(x, y, params, n_folds, random_state + repeat, n_jobs)
                # Most anomalous first: score = -probability, as for the IsolationForest.
                ranks = tied_anomaly_ranks(np.sort(-probability[~y]), -probability[y])
                column = columns[f"score_r{repeat}_{anomaly_class}"] = np.full(len(frame), np.nan)
                column[selected] = -probability
                rows.append(_metric_row({"repeat": repeat}, anomaly_class, ranks, int((~y).sum())))
                logger.info(f"{opsim_dir.name} / {anomaly_class} / repeat {repeat}: recall at 0.1% of normals "
                            f"{rows[-1][recall_metric(1e-3)]:.3f}, rank of the 10th anomaly "
                            f"{rows[-1]['log10_rank_top10']:.2f} (log10) of {len(y)}")
        return columns, rows

    return _run_per_opsim(features_dir, output_dir, opsims, settings, ties="half", overwrite=overwrite,
                          evaluate=evaluate)


def _out_of_fold_probability(x, y, params, n_folds, random_state, n_jobs):
    """Out-of-fold LightGBM probabilities of class 1 from stratified K-fold cross-validation."""
    import lightgbm
    from sklearn.model_selection import StratifiedKFold

    probability = np.empty(len(y))
    folds = list(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state).split(x, y))

    def fit_fold(train, test, threads):
        model = lightgbm.LGBMClassifier(random_state=random_state, n_jobs=threads, verbose=-1, **params)
        return test, model.fit(x[train], y[train]).predict_proba(x[test])[:, 1]

    # One model does not keep all cores busy: fit the folds concurrently in threads (LightGBM
    # releases the GIL), sharing the cores between them.
    cores = os.cpu_count() if n_jobs == -1 else n_jobs
    with ThreadPoolExecutor(max_workers=len(folds)) as pool:
        threads = max(1, cores // len(folds))
        for test, fold_probability in pool.map(lambda fold: fit_fold(*fold, threads), folds):
            probability[test] = fold_probability
    return probability


def _score_columns(scores, classes):
    """(repeat, n_subsamples, anomaly class, score column) of a scores frame. IsolationForest
    columns score_nsub<N> score every class (repeat 0); classifier columns score_r<repeat>_<class>
    their own class only (n_subsamples 0)."""
    forests = sorted(int(c.removeprefix("score_nsub")) for c in scores if c.startswith("score_nsub"))
    if forests:
        return [(0, n_sub, c, f"score_nsub{n_sub}") for n_sub in forests for c in classes]
    out = []
    for c in classes:
        for column in scores:
            prefix, _, name = column.partition("_r")[2].partition("_")
            if column.startswith("score_r") and prefix.isdigit() and name == c:
                out.append((int(prefix), 0, c, column))
    return out


BOOTSTRAP_BLOCK = 10  # replicates per parallel task; fixed, so results do not depend on n_jobs


def bootstrap_metrics(scores, n_boot=1000, random_seed=0, ties="none", n_jobs=-1):
    """Bootstrap replicates of the rank metrics from per-object scores.

    Each replicate resamples, with replacement, the normal objects and each anomaly class
    separately (keeping their numbers), shared by all score columns, so that the best forest
    of a replicate is chosen on the same sample. Normals enter through their resampling
    counts: the rank of an anomaly is the number of resampled normals scoring lower (ties
    count half if ties == "half"), plus its place among the resampled anomalies.
    Classifier repeats (cross-validation with other folds and random states) are evaluated on
    the same resamplings, so the spread over replicates and repeats together includes the
    training noise. Returns a frame: replicate, repeat, n_subsamples, anomaly_class, n_normal,
    n_anomalies, metrics.

    Replicates run in blocks of BOOTSTRAP_BLOCK on n_jobs processes, each block with its own
    generator spawned from random_seed, so the result depends on the seed but not on n_jobs.
    random_seed may also be an object with an integers method: then all replicates use it,
    in order, in this process.
    """
    normal = ~scores["is_uv_anomaly"].to_numpy()
    model = scores["model"].to_numpy()
    classes = sorted(set(model[~normal]))
    columns = _score_columns(scores, classes)
    # Normal scores of each column, sorted, with the sorting order to apply the counts to.
    sorted_normals = {}
    for column in {column for *_, column in columns}:
        values = scores[column].to_numpy()[normal]
        valid = ~np.isnan(values)  # classifier columns: every normal is scored, kept for safety
        order = np.flatnonzero(valid)[np.argsort(values[valid], kind="stable")]
        sorted_normals[column] = (values[order], order)
    anomalies = {c: {column: scores[column].to_numpy()[model == c] for *_, cc, column in columns if cc == c}
                 for c in classes}
    n_normal = int(normal.sum())
    args = (sorted_normals, anomalies, columns, classes, n_normal, ties)
    if hasattr(random_seed, "integers"):
        return pd.DataFrame(_bootstrap_block(random_seed, range(n_boot), *args))

    from joblib import Parallel, delayed

    starts = range(0, n_boot, BOOTSTRAP_BLOCK)
    seeds = np.random.SeedSequence(random_seed).spawn(len(starts))
    blocks = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_bootstrap_block)(np.random.default_rng(seed), range(start, min(start + BOOTSTRAP_BLOCK, n_boot)),
                                  *args)
        for seed, start in zip(seeds, starts))
    return pd.DataFrame([row for block in blocks for row in block])


def _bootstrap_block(rng, replicates, sorted_normals, anomalies, columns, classes, n_normal, ties):
    """Rows of bootstrap_metrics for the given replicate numbers, drawn from rng."""
    rows = []
    ks = {"log10_rank_top1": 1, "log10_rank_top5": 5, "log10_rank_top10": 10}
    for replicate in replicates:
        counts = np.bincount(rng.integers(n_normal, size=n_normal), minlength=n_normal)
        cumulative = {column: np.concatenate([[0], np.cumsum(counts[order])])
                      for column, (_, order) in sorted_normals.items()}
        for anomaly_class in classes:
            n = len(next(iter(anomalies[anomaly_class].values())))
            sample = rng.integers(n, size=n)
            for repeat, n_sub, cc, column in columns:
                if cc != anomaly_class:
                    continue
                a = np.sort(anomalies[anomaly_class][column][sample])
                normal_sorted = sorted_normals[column][0]
                row = {"replicate": replicate, "repeat": repeat, "n_subsamples": n_sub, "anomaly_class": anomaly_class,
                       "n_normal": n_normal, "n_anomalies": n}
                for metric, k in ks.items():
                    if k > n:
                        row[metric] = np.nan
                        continue
                    value = a[k - 1]
                    left = np.searchsorted(normal_sorted, value, side="left")
                    below = cumulative[column][left]
                    if ties == "half":
                        right = np.searchsorted(normal_sorted, value, side="right")
                        below = below + 0.5 * (cumulative[column][right] - below)
                    row[metric] = np.log10(below + k)
                row.update(_bootstrap_recalls(a, normal_sorted, cumulative[column], n_normal, ties))
                rows.append(row)
    return rows


def _bootstrap_recalls(anomalies_sorted, normal_sorted, cumulative, n_normal, ties):
    """Recalls at each normal budget and top-k shares of one bootstrap replicate (see rank_metrics).

    cumulative[i] is the number of resampled normals among the i lowest-scoring ones. The
    number of resampled normals ranked above an anomaly grows with its score, so only the
    anomalies up to the largest budget's (or k's) normal need to be counted.
    """
    ks = np.array([normal_budget(f, n_normal) for f in NORMAL_FRACTIONS])
    j = np.searchsorted(cumulative, max(ks.max(), max(TOP_K)), side="left")  # cumulative[j] >= that
    a = anomalies_sorted
    if 1 <= j <= len(normal_sorted):
        a = a[: np.searchsorted(a, normal_sorted[j - 1], side="right")]
    left = np.searchsorted(normal_sorted, a, side="left")
    above = cumulative[left].astype(float)
    if ties == "half":
        above += 0.5 * (cumulative[np.searchsorted(normal_sorted, a, side="right")] - cumulative[left])
    n_caught = np.searchsorted(above, ks, side="left")  # above is sorted: those with above < k
    n = len(anomalies_sorted)
    ranks = above + np.arange(1, len(a) + 1)
    return {**{recall_metric(f): float(c) / n for f, c in zip(NORMAL_FRACTIONS, n_caught)},
            **{top_metric(k): float(np.sum(ranks <= k)) / k for k in TOP_K}}


def run_bootstrap(output_dir, n_boot=1000, random_seed=0, overwrite=False, n_jobs=-1):
    """Bootstrap replicates for every OpSim of a results directory, from its scores files:
    <output_dir>/<opsim>/bootstrap.parquet."""
    paths = []
    for scores_path in sorted(Path(output_dir).glob("*/scores.parquet")):
        path = scores_path.with_name("bootstrap.parquet")
        paths.append(path)
        if path.exists() and not overwrite:
            logger.info(f"{path} exists, skipping")
            continue
        settings = read_settings(scores_path)
        scores = pd.read_parquet(scores_path)
        # Independent resamplings per OpSim: the seed is combined with the OpSim name.
        seed = [random_seed, zlib.crc32(scores_path.parent.name.encode())]
        logger.info(f"{scores_path.parent.name}: {n_boot} bootstrap replicates")
        frame = bootstrap_metrics(scores, n_boot=n_boot, random_seed=seed, ties=settings.get("ties", "none"),
                                  n_jobs=n_jobs)
        _write_parquet(path, frame, {**settings, "n_boot": n_boot, "bootstrap_random_seed": random_seed})
    return paths


def read_bootstrap(output_dir):
    """All bootstrap files of a results directory as one frame with an ``opsim`` column, or None."""
    paths = sorted(Path(output_dir).glob("*/bootstrap.parquet"))
    if not paths:
        return None
    return pd.concat((pd.read_parquet(path).assign(opsim=path.parent.name) for path in paths), ignore_index=True)


def read_settings(path):
    """The settings stored in a result file's metadata."""
    return json.loads(pq.read_schema(path).metadata[SETTINGS_KEY])
