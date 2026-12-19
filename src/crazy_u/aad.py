"""Active anomaly detection (AADForest, Das et al. 2017, as implemented in coniferest), per OpSim.

For each OpSim and repeat one AADForest is trained on the normal objects only (``is_uv_anomaly``
False), seeded with (random_seed, repeat), and pickled; every experiment of that repeat starts
from a copy of it. An experiment is one anomaly class and one repeat: the pool is all normal
objects plus a random subsample of the class, of ceil(contamination * n_normal) objects.
Optionally, n_known other objects of the class, outside the pool, are labelled anomalies in
advance (an astronomer's known examples). A simulated expert is then shown the most anomalous
unlabelled object of the pool n_queries times, labels it (anomaly if it belongs to the class,
normal otherwise) and the forest reweights its leaves with all labels so far (fit_known).
Repeats differ in the forest, the anomaly subsample and the known examples.

Metrics: the share of anomalies among the first k objects (k in detect.TOP_K) of three
rankings: "forest", the forest before any label (a plain isolation forest on the same pool);
"examples", after the known anomalies only; "active", the expert's queries.

prior_influence (default 1) ties the new leaf weights to the previous ones: with coniferest's
default of 0 and only normal labels the weight problem is unconstrained, and the weights, and
with them the ranking, can collapse.

Rescoring the pool after every label: each object's leaf in every tree is computed once
(``apply``), so a score is a sum of leaf values times weights over the trees. Only
``budget="auto"`` is supported: fit_known then does not need the scores of the pool.

Results, per OpSim: <output_dir>/<opsim>/results.parquet, one row per (anomaly class, repeat,
ranking); queries.parquet, every query of every experiment (step, object IDs, is_anomaly);
forests/repeat<N>.pkl, the trained forests with the features and NaN fill values;
experiments/*.npz, each experiment as soon as it finishes, so that a stopped run resumes
(--overwrite clears them).
"""

import copy
import logging
import pickle
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from crazy_u.detect import (
    SCORE_ID_COLUMNS, TOP_K, _fill_nan, _write_parquet, anomaly_classes, detection_features, load_opsim_features,
    nan_fill_values, top_metric,
)

logger = logging.getLogger(__name__)

CONTAMINATION = 1e-3
N_QUERIES = 1000
N_REPEATS = 5


class ConstantPrior:
    """prior_influence as a picklable callable: coniferest wraps a number in a lambda."""

    def __init__(self, value):
        self.value = value

    def __call__(self, anomaly_count, nominal_count):
        return self.value


def reciprocal_map(depth):
    """coniferest's "reciprocal" leaf-value map, -1/depth, as a picklable function."""
    return -np.reciprocal(depth)


def train_aad_forest(x_normal, fill, *, n_trees, n_subsamples, prior_influence, random_seed):
    """An AADForest built on the (NaN-filled) normal objects, as a picklable dict."""
    from coniferest.aadforest import AADForest

    forest = AADForest(n_trees=n_trees, n_subsamples=n_subsamples, prior_influence=ConstantPrior(prior_influence),
                       map_value=reciprocal_map, random_seed=random_seed, n_jobs=1)
    forest.fit(_fill_nan(x_normal, fill))
    return {"forest": forest, "features": detection_features(), "fill": fill, "n_trees": n_trees,
            "n_subsamples": n_subsamples, "prior_influence": prior_influence, "random_seed": random_seed}


def leaf_indices(forest, x):
    """Global leaf index of every object (rows of x, NaN-filled) in every tree, as small integers."""
    leaves = forest.apply(np.ascontiguousarray(x))
    return leaves.astype(np.uint16 if leaves.max() < 2**16 else np.uint32)


def active_loop(forest, blocks, is_anomaly, n_queries, label=None, log_every=100, known_x=None):
    """Simulated expert session on a pool made of blocks: (leaves, x) pairs, concatenated in
    order, x NaN-filled; kept apart so that the large normal block is shared, not copied.

    known_x: rows (NaN-filled) of anomalies known in advance, outside the pool: the forest is
    fitted to them before the first query, and they stay among the labels.

    forest is modified (copy it first). Returns (queried pool indices, initial scores, scores
    after the known anomalies alone): the scores of the forest before any label, and after the
    known anomalies but before any query; lower is more anomalous.
    """
    from coniferest.label import Label

    evaluator = forest.evaluator
    starts = np.cumsum([0] + [len(x) for _, x in blocks])

    def pool_scores():
        leaf_scores = (evaluator.leaf_values * evaluator.weights).astype(np.float32)
        return np.concatenate([leaf_scores[leaves].sum(axis=1) for leaves, _ in blocks])

    def rows(indices):
        block = np.searchsorted(starts, indices, side="right") - 1
        return np.stack([blocks[b][1][i - starts[b]] for b, i in zip(block, indices)])

    initial = pool_scores()
    if known_x is None or len(known_x) == 0:
        known_x = np.empty((0, blocks[0][1].shape[1]), dtype=blocks[0][1].dtype)
    else:
        forest.fit_known(known_x, known_x, np.full(len(known_x), Label.ANOMALY))
    with_examples = pool_scores()
    scores = with_examples.copy()
    queried = []
    start = time.perf_counter()
    for step in range(1, min(n_queries, starts[-1]) + 1):
        scores[queried] = np.inf
        queried.append(int(np.argmin(scores)))
        labels = np.r_[np.full(len(known_x), Label.ANOMALY),
                       np.where(is_anomaly[queried], Label.ANOMALY, Label.REGULAR)]
        known = np.concatenate([known_x, rows(queried)])
        # budget="auto": the first argument is only scored for a quantile budget, so the known
        # objects stand in for the pool.
        forest.fit_known(known, known, labels)
        scores = pool_scores()
        if label is not None and step % log_every == 0:
            logger.info(f"{label}: {step} queries, {is_anomaly[queried].sum()} anomalies found, "
                        f"{time.perf_counter() - start:.0f} s")
    return np.array(queried), initial, with_examples


def _experiment(model, normal_leaves, x_normal, anomaly_leaves, x_anomaly, known_x, n_queries, label, path):
    """One experiment, saved to path (.npz: queried pool indices, and is_anomaly of the queries,
    of the first objects of the initial ranking and of the ranking after the known anomalies)
    as soon as it finishes."""
    # loky workers do not inherit the logging setup: progress lines go to their stderr.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    forest = copy.deepcopy(model["forest"])
    is_anomaly = np.r_[np.zeros(len(x_normal), bool), np.ones(len(x_anomaly), bool)]
    queried, initial, with_examples = active_loop(
        forest, [(normal_leaves, x_normal), (anomaly_leaves, x_anomaly)], is_anomaly, n_queries, label=label,
        known_x=known_x)
    found = is_anomaly[queried]
    found_no_feedback = is_anomaly[np.argsort(initial, kind="stable")[: max(TOP_K)]]
    found_examples = is_anomaly[np.argsort(with_examples, kind="stable")[: max(TOP_K)]]
    tmp = path.with_name(f".{path.stem}.tmp.npz")
    np.savez(tmp, queried=queried, found=found, found_no_feedback=found_no_feedback, found_examples=found_examples)
    tmp.rename(path)
    logger.info(f"{label}: done, anomalies in the first 100 / 1000: active {found[:100].sum()} / "
                f"{found[:1000].sum()}, examples only {found_examples[:100].sum()} / {found_examples[:1000].sum()}, "
                f"forest only {found_no_feedback[:100].sum()} / {found_no_feedback[:1000].sum()}")


def run_aad(features_dir, output_dir, opsims=None, *, contamination=CONTAMINATION, n_queries=N_QUERIES,
            n_repeats=N_REPEATS, n_known=0, classes=None, n_trees=100, n_subsamples=256, prior_influence=1.0, random_seed=0,
            n_jobs=-1, overwrite=False):
    """AADForest experiments for every OpSim, anomaly class and repeat; one result directory per OpSim.

    Each repeat has its own forest (seeded with random_seed and the repeat), shared by all
    classes, its own anomaly subsample and its own n_known anomalies known in advance. classes
    restricts the anomaly classes (default: all)."""
    from joblib import Parallel, delayed

    from crazy_u.detect import DETECT_MODULES
    from crazy_u.manifest import code_hash, environment

    features_dir, output_dir = Path(features_dir), Path(output_dir)
    opsims = opsims or sorted(p.name for p in features_dir.iterdir() if p.is_dir())
    settings = {
        "method": "AADForest trained on normal classes, simulated expert on normals + one anomaly class",
        "contamination": contamination, "n_queries": n_queries, "n_repeats": n_repeats, "n_trees": n_trees,
        "n_subsamples": n_subsamples, "prior_influence": prior_influence, "budget": "auto", "n_known": n_known,
        "forests": "one per repeat, seeded with (random_seed, repeat)",
        "random_seed": random_seed, "features": detection_features(), "nan": "median of the normal objects",
        "code_hash": code_hash((*DETECT_MODULES, "aad")), **environment(("coniferest", "numpy")),
    }
    paths = []
    for opsim in opsims:
        path = output_dir / opsim / "results.parquet"
        paths.append(path)
        if path.exists() and not overwrite:
            logger.info(f"{path} exists, skipping")
            continue
        frame = load_opsim_features(features_dir, opsim)
        normal = ~frame["is_uv_anomaly"].to_numpy()
        x = frame[detection_features()].to_numpy(dtype=np.float32)
        fill = nan_fill_values(x[normal])
        x = _fill_nan(x, fill)
        normal_index = np.flatnonzero(normal)
        x_normal = x[normal_index]
        models, normal_leaves = [], []
        for repeat in range(n_repeats):
            seed = int(np.random.SeedSequence([random_seed, repeat]).generate_state(1)[0])
            models.append(_load_or_train_aad(output_dir / opsim / "forests" / f"repeat{repeat}.pkl", x_normal, fill,
                                             n_trees=n_trees, n_subsamples=n_subsamples,
                                             prior_influence=prior_influence, random_seed=seed))
            normal_leaves.append(leaf_indices(models[-1]["forest"], x_normal))
        n_anomalies = int(np.ceil(contamination * len(normal_index)))
        model_column = frame["model"].to_numpy()
        tasks = []
        for anomaly_class in anomaly_classes(frame):
            if classes is not None and anomaly_class not in classes:
                continue
            members = np.flatnonzero(model_column == anomaly_class)
            for repeat in range(n_repeats):
                rng = np.random.default_rng([random_seed, zlib.crc32(opsim.encode()),
                                             zlib.crc32(anomaly_class.encode()), repeat])
                chosen = np.sort(rng.choice(members, size=min(n_anomalies, len(members)), replace=False))
                outside = np.setdiff1d(members, chosen)
                known = np.sort(rng.choice(outside, size=min(n_known, len(outside)), replace=False))
                tasks.append((anomaly_class, repeat, chosen, known))
        # One file per experiment, written when it finishes: a stopped run resumes where it was.
        experiments_dir = output_dir / opsim / "experiments"
        if overwrite and experiments_dir.exists():
            for old in experiments_dir.glob("*.npz"):
                old.unlink()
        experiments_dir.mkdir(parents=True, exist_ok=True)
        files = [experiments_dir / f"{anomaly_class}_repeat{repeat}.npz" for anomaly_class, repeat, *_ in tasks]
        todo = [(task, file) for task, file in zip(tasks, files) if not file.exists()]
        logger.info(f"{opsim}: {len(tasks)} experiments ({len(tasks) - len(todo)} already done), "
                    f"{len(normal_index)} normals + {n_anomalies} anomalies, {n_known} known anomalies, "
                    f"{n_queries} queries each")
        Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
            delayed(_experiment)(models[repeat], normal_leaves[repeat], x_normal,
                                 leaf_indices(models[repeat]["forest"], x[chosen]), x[chosen], x[known], n_queries,
                                 f"{opsim} / {anomaly_class} / repeat {repeat}", file)
            for (anomaly_class, repeat, chosen, known), file in todo)
        rows, queries = [], []
        ids = frame[list(SCORE_ID_COLUMNS)]
        for (anomaly_class, repeat, chosen, known), file in zip(tasks, files):
            saved = np.load(file)
            queried, found = saved["queried"], saved["found"]
            pool_index = np.concatenate([normal_index, chosen])
            base = {"anomaly_class": anomaly_class, "repeat": repeat, "n_normal": len(normal_index),
                    "n_anomalies": len(chosen)}
            base["n_known"] = len(known)
            # ranking: "forest" (no labels), "examples" (known anomalies only), "active" (the queries)
            for ranking, hits in (("forest", saved["found_no_feedback"]), ("examples", saved["found_examples"]),
                                  ("active", found)):
                rows.append({**base, "ranking": ranking, **{top_metric(k): hits[:k].sum() / k for k in TOP_K}})
            q = ids.iloc[pool_index[queried]].reset_index(drop=True)
            queries.append(q.assign(anomaly_class=anomaly_class, repeat=repeat, step=np.arange(1, len(q) + 1),
                                    is_anomaly=found))
        metadata = {**settings, "opsim": opsim, "seeds": sorted(frame["seed"].unique().tolist())}
        _write_parquet(path.with_name("queries.parquet"), pd.concat(queries, ignore_index=True), metadata)
        _write_parquet(path, pd.DataFrame(rows), metadata)
    return paths


def _load_or_train_aad(path, x_normal, fill, **kwargs):
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    model = train_aad_forest(x_normal, fill, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(path)
    return model
