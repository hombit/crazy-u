"""Command line entry point.

    crazy-u-sim prefetch configs/local.toml   # download the OpSims (once, on a node with network)
    crazy-u-sim run configs/local.toml        # simulate; re-running skips finished chunks
    crazy-u-sim status configs/local.toml --watch 10   # progress of a run, from any terminal
    crazy-u-sim features configs/local.toml   # light-curve features of the finished chunks
    crazy-u-sim isoforest                     # IsolationForest anomaly ranks per OpSim and class
    crazy-u-sim classifier                    # supervised baseline (LightGBM), same rank metrics
    crazy-u-sim plot-detection output/detection/isoforest   # heatmap vs baseline, <dir>.png
    crazy-u-sim list-models
"""

import argparse
import json
import logging
import sys
import tomllib

from crazy_u.manifest import check_manifest, code_hash, environment
from crazy_u.models import MODELS, get_model
from crazy_u.opsims import DEFAULT_OPSIMS, prefetch
from crazy_u.rates import TWIN_FRACTION
from crazy_u.runner import run_tasks
from crazy_u.tasks import SIM_MODULES, make_tasks, run_dir

logger = logging.getLogger(__name__)

# Simulation packages whose versions must match to resume a simulation output directory.
SIM_PACKAGES = ("lightcurvelynx", "redback", "sncosmo")


def load_config(path):
    """Read a TOML run config (see configs/); opsims defaults to all four v5.3.7 runs."""
    with open(path, "rb") as f:
        config = tomllib.load(f)
    config.setdefault("opsims", list(DEFAULT_OPSIMS))
    return config


def cmd_prefetch(config, args):
    from crazy_u.models import prefetch_model_data

    prefetch(config["opsims"], config["opsim_dir"], force=args.force)
    prefetch_model_data()


def resolve_counts(models_config, twin_fraction=TWIN_FRACTION):
    """Number of objects per model and OpSim.

    Rates are not modelled: ordinary models take num_samples from the config, chosen to give
    enough data. A "*" twin without its own num_samples gets twin_fraction of its parent's.
    """
    counts = {}
    for name, spec in models_config.items():
        if "num_samples" in spec:
            counts[name] = int(spec["num_samples"])
            continue
        parent = get_model(name).twin_of
        if parent is None or parent not in models_config or "num_samples" not in models_config[parent]:
            raise ValueError(f"{name}: set num_samples, or configure its parent model with num_samples")
        counts[name] = max(1, round(twin_fraction * models_config[parent]["num_samples"]))
    return counts


def chunk_sizes(config):
    """Objects per task: run.chunk_size as the default, overridden by models.<name>.chunk_size."""
    default = config.get("run", {}).get("chunk_size", 10_000)
    sizes = {name: int(spec["chunk_size"]) for name, spec in config["models"].items() if "chunk_size" in spec}
    return {"default": default, **sizes}


def _tasks(config):
    run = config.get("run", {})
    counts = resolve_counts(config["models"], run.get("twin_fraction", TWIN_FRACTION))
    tasks = make_tasks(
        counts,
        config["opsims"],
        opsim_dir=config["opsim_dir"],
        output_dir=config["output_dir"],
        chunk_size=chunk_sizes(config),
        base_seed=run.get("seed", 0),
    )
    return counts, tasks


def _bar(done, total, width=30):
    filled = round(width * done / total) if total else width
    return f"[{'#' * filled}{'.' * (width - filled)}] {done:>5}/{total:<5} {100 * done / max(total, 1):5.1f}%"


def status_report(config):
    """Text report of finished chunks (parquet files on disk) per OpSim and per model."""
    _, tasks = _tasks(config)
    done = {task: task.output_path.exists() for task in tasks}
    seed = config.get("run", {}).get("seed", 0)
    lines = [f"{config['output_dir']} (seed {seed}): {_bar(sum(done.values()), len(tasks))}", "", "by OpSim:"]
    width = max(len(name) for name in config["opsims"] + list(config["models"]))
    for opsim in config["opsims"]:
        sub = [ok for task, ok in done.items() if task.opsim == opsim]
        lines.append(f"  {opsim:<{width}} {_bar(sum(sub), len(sub))}")
    lines += ["", "by model:"]
    for model in config["models"]:
        sub = [ok for task, ok in done.items() if task.model == model]
        lines.append(f"  {model:<{width}} {_bar(sum(sub), len(sub))}")
    return "\n".join(lines)


def cmd_status(config, args):
    import time

    while True:
        report = status_report(config)
        if args.watch:
            print("\033[2J\033[H" + time.strftime("%H:%M:%S") + f"  (every {args.watch:g} s, Ctrl-C to stop)\n")
        print(report, flush=True)
        if not args.watch:
            return 0
        time.sleep(args.watch)


def cmd_run(config, args):
    run = config.get("run", {})
    counts = resolve_counts(config["models"], run.get("twin_fraction", TWIN_FRACTION))
    manifest = {
        "code_hash": code_hash(SIM_MODULES),
        "seed": run.get("seed", 0),
        "chunk_size": chunk_sizes(config),
        "counts": counts,
        **environment((*SIM_PACKAGES, "numpy", "scipy", "astropy")),
    }
    for opsim in config["opsims"]:
        check_manifest(
            run_dir(config["output_dir"], opsim, manifest["seed"]),
            manifest,
            keys=("code_hash", "seed", "chunk_size", *SIM_PACKAGES),
            force=args.overwrite or args.force_resume,
        )
    for name, n in counts.items():
        logger.info(f"{name}: {n} objects per OpSim")
    tasks = make_tasks(
        counts,
        config["opsims"],
        opsim_dir=config["opsim_dir"],
        output_dir=config["output_dir"],
        chunk_size=manifest["chunk_size"],
        base_seed=manifest["seed"],
        simulate_kwargs={
            name: spec.get("simulate_kwargs", {}) for name, spec in config["models"].items()
        },
    )
    logger.info(f"{len(tasks)} tasks")
    done, failed = run_tasks(
        tasks,
        backend=run.get("backend", "loky"),
        n_jobs=run.get("n_jobs", 1),
        overwrite=args.overwrite,
        dask=config.get("dask"),
    )
    print(f"{len(done)} tasks done, {len(failed)} failed")
    return 1 if failed else 0


def features_dir(config):
    """Feature output directory: features.output_dir, or "features" next to the light curves'.

    Light curves live in <output>/lightcurves, so features go to <output>/features, one file
    per run: <opsim>/seed<N>.parquet.
    """
    from pathlib import Path

    default = Path(config["output_dir"]).parent / "features"
    return Path(config.get("features", {}).get("output_dir", default))


def cmd_features(config, args):
    from crazy_u.features import (
        FEATURE_MODULES,
        feature_names,
        read_manifest,
        write_run_features,
    )

    seed = config.get("run", {}).get("seed", 0)
    n_jobs = config.get("features", {}).get("n_jobs", -1)
    base = {
        "code_hash": code_hash(FEATURE_MODULES),
        "features": feature_names(),
        **environment(("light-curve", "nested-pandas", "pyarrow", "numpy")),
    }
    for opsim in config["opsims"]:
        sim_dir = run_dir(config["output_dir"], opsim, seed)
        path = features_dir(config) / opsim / f"seed{seed}.parquet"
        if path.exists() and not args.overwrite:
            old = read_manifest(path) or {}
            stale = [key for key in ("code_hash", "features", "light-curve") if old.get(key) != base[key]]
            if stale:
                raise SystemExit(f"{path} was made with other {', '.join(stale)}: use --overwrite")
            logger.info(f"{path} exists, skipping")
            continue
        sim_manifest = sim_dir / "manifest.json"
        manifest = {
            **base,
            "simulation_dir": str(sim_dir),
            "simulation_manifest": json.loads(sim_manifest.read_text()) if sim_manifest.exists() else None,
        }
        write_run_features(sim_dir, path, seed, manifest, n_jobs=n_jobs)
    return 0


def cmd_isoforest(args):
    from crazy_u.detect import run_isolation_forest

    run_isolation_forest(
        args.features_dir, args.output_dir, args.opsims,
        n_subsamples=args.n_subsamples, n_trees=args.n_trees, random_seed=args.seed,
        n_jobs=args.n_jobs, overwrite=args.overwrite,
    )
    return 0


def cmd_plot_detection(args):
    from pathlib import Path

    from crazy_u.plots import plot_opsim_heatmap

    results = Path(args.results_dir)
    print(plot_opsim_heatmap(results, results.with_suffix(".png"), baseline=args.baseline))
    return 0


def cmd_classifier(args):
    from crazy_u.detect import run_classifier

    run_classifier(args.features_dir, args.output_dir or f"output/detection/{args.model}", args.opsims,
                   classifier=args.model, n_folds=args.n_folds, n_jobs=args.n_jobs, overwrite=args.overwrite)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="crazy-u-sim")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prefetch", help="download the OpSims into the config's opsim_dir, and model data")
    p.add_argument("config", nargs="?", help="config file (default: all OpSims into data/opsim)")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("run", help="run the simulations")
    p.add_argument("config")
    p.add_argument("--overwrite", action="store_true", help="re-simulate finished chunks")
    p.add_argument("--force-resume", action="store_true",
                   help="keep finished chunks even if the code or settings changed since they were made")
    p = sub.add_parser("features", help="extract light-curve features: one file per OpSim and seed")
    p.add_argument("config")
    p.add_argument("--overwrite", action="store_true", help="recompute existing feature files")
    p = sub.add_parser("isoforest", help="IsolationForests trained on normal classes, ranks of each anomaly class")
    p.add_argument("--features-dir", default="output/features")
    p.add_argument("--output-dir", default="output/detection/isoforest")
    p.add_argument("--opsims", nargs="+", help="default: all OpSims in features-dir")
    p.add_argument("--n-trees", type=int, default=5000)
    p.add_argument("--n-subsamples", type=int, nargs="+", default=[64, 256, 1024, 4096, 1 << 14, 1 << 16],
                   help="one forest per value")
    p.add_argument("--seed", type=int, default=0, help="random seed of the forests")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("classifier", help="supervised baseline: a classifier, normal vs each anomaly class")
    p.add_argument("--model", default="lightgbm", choices=["lightgbm", "random_forest"])
    p.add_argument("--features-dir", default="output/features")
    p.add_argument("--output-dir", help="default: output/detection/<model>")
    p.add_argument("--opsims", nargs="+", help="default: all OpSims in features-dir")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("plot-detection", help="heatmap of a detection results directory vs baseline: <dir>.png")
    p.add_argument("results_dir")
    p.add_argument("--baseline", help="OpSim to compare with (default: the one named baseline*)")
    p = sub.add_parser("status", help="show how many chunks of a run are finished")
    p.add_argument("config")
    p.add_argument("--watch", type=float, default=0, metavar="SECONDS", help="refresh every SECONDS")
    sub.add_parser("list-models")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.command == "list-models":
        for name, spec in MODELS.items():
            twin = f" [twin of {spec.twin_of}]" if spec.twin_of else ""
            print(f"{name}{twin}: {(spec.factory.__doc__ or '').strip().splitlines()[0]}")
        return 0
    if args.command == "isoforest":
        return cmd_isoforest(args)
    if args.command == "classifier":
        return cmd_classifier(args)
    if args.command == "plot-detection":
        return cmd_plot_detection(args)
    if args.command == "prefetch" and args.config is None:
        config = {"opsims": list(DEFAULT_OPSIMS), "opsim_dir": "data/opsim"}
    else:
        config = load_config(args.config)
    if args.command == "prefetch":
        return cmd_prefetch(config, args)
    if args.command == "status":
        try:
            return cmd_status(config, args)
        except KeyboardInterrupt:
            return 0
    if args.command == "features":
        return cmd_features(config, args)
    return cmd_run(config, args)


if __name__ == "__main__":
    sys.exit(main())
