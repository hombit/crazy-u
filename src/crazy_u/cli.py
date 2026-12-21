"""Command line entry point. To reproduce the paper, run these in order:

    crazy-u-sim prefetch configs/uonly.toml   # download the OpSims (once, on a node with network)
    crazy-u-sim run configs/uonly.toml        # simulate; re-running skips finished chunks
    crazy-u-sim status configs/uonly.toml --watch 10   # progress of a run, from any terminal
    crazy-u-sim features configs/uonly.toml   # light-curve features of the finished chunks
    crazy-u-sim classifier      # LightGBM, rare vs ordinary: output/uonly/detection/lightgbm
    crazy-u-sim bootstrap output/uonly/detection/lightgbm      # bootstrap replicates of the metrics
    crazy-u-sim plot-recall output/uonly/detection/lightgbm paper/figures/recall.pdf   # the paper figure

Side experiments, not in the figure: ``isoforest`` (IsolationForests trained on the ordinary
objects) and ``aadforest`` (active anomaly detection). The detection commands read
output/uonly/features and write output/uonly/detection/<method> unless --features-dir and
--output-dir say otherwise. ``list-models`` lists the models and their twins.
"""

import argparse
import json
import logging
import os
import sys
import time
import tomllib
from pathlib import Path

from crazy_u.aad import run_aad
from crazy_u.detect import N_SUBSAMPLES, run_bootstrap, run_classifier, run_isolation_forest
from crazy_u.features import FEATURE_MODULES, feature_names, read_manifest, write_run_features
from crazy_u.manifest import check_manifest, code_hash, environment
from crazy_u.models import MODELS, get_model, prefetch_model_data
from crazy_u.opsims import DEFAULT_OPSIMS, prefetch
from crazy_u.plots import plot_recall
from crazy_u.rates import TWIN_FRACTION
from crazy_u.runner import run_tasks
from crazy_u.tasks import SIM_MODULES, make_tasks, run_dir

logger = logging.getLogger(__name__)

# Defaults of the analysis commands: the paper run's directories (configs/uonly.toml).
FEATURES_DIR = "output/uonly/features"
DETECTION_DIR = "output/uonly/detection"

# Simulation packages whose versions must match to resume a simulation output directory.
SIM_PACKAGES = ("lightcurvelynx", "redback", "sncosmo")


def load_config(path):
    """Read a TOML run config (see configs/); opsims defaults to all four v5.3.7 runs."""
    with open(path, "rb") as f:
        config = tomllib.load(f)
    config.setdefault("opsims", list(DEFAULT_OPSIMS))
    return config


def resolve_counts(models_config, twin_fraction=TWIN_FRACTION):
    """Number of objects per model and OpSim.

    Rates are not modelled: ordinary models take num_samples from the config, chosen to give
    enough data. A twin without its own num_samples gets twin_fraction of its parent's.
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


def run_settings(config):
    """The settings of a simulation run, defaults filled in: the tasks are built from them, and
    the run manifest records them."""
    run = config.get("run", {})
    return {
        "seed": run.get("seed", 0),
        "chunk_size": chunk_sizes(config),
        "counts": resolve_counts(config["models"], run.get("twin_fraction", TWIN_FRACTION)),
        "noise": run.get("noise", "poisson"),
        "pair_twins": run.get("pair_twins", False),
    }


def simulation_tasks(config, settings):
    """Every chunk of the run, as tasks (run and status use the same list)."""
    return make_tasks(
        settings["counts"],
        config["opsims"],
        opsim_dir=config["opsim_dir"],
        output_dir=config["output_dir"],
        chunk_size=settings["chunk_size"],
        base_seed=settings["seed"],
        noise=settings["noise"],
        pair_twins=settings["pair_twins"],
        simulate_kwargs={name: spec.get("simulate_kwargs", {}) for name, spec in config["models"].items()},
    )


# ---------------------------------------------------------------------------------------------
# Commands: each with the function that adds its parser just above it


def _prefetch_parser(commands):
    parser = commands.add_parser("prefetch", help="download the OpSims into the config's opsim_dir, and model data")
    parser.set_defaults(func=cmd_prefetch)
    parser.add_argument("config", nargs="?", help="config file (default: all OpSims into data/opsim)")
    parser.add_argument("--force", action="store_true")


def cmd_prefetch(args):
    config = load_config(args.config) if args.config else {"opsims": list(DEFAULT_OPSIMS), "opsim_dir": "data/opsim"}
    prefetch(config["opsims"], config["opsim_dir"], force=args.force)
    prefetch_model_data()
    return 0


# One thread per process for JAX (EzTaoX): set before the workers start, which inherit it.
SINGLE_THREAD_XLA_FLAGS = ("--xla_cpu_multi_thread_eigen=false", "intra_op_parallelism_threads=1")


def _single_thread_jax():
    flags = os.environ.get("XLA_FLAGS", "").split()
    os.environ["XLA_FLAGS"] = " ".join(flags + [f for f in SINGLE_THREAD_XLA_FLAGS if f not in flags])


def _run_parser(commands):
    parser = commands.add_parser("run", help="run the simulations")
    parser.set_defaults(func=cmd_run)
    parser.add_argument("config")
    parser.add_argument("--overwrite", action="store_true", help="re-simulate finished chunks")
    parser.add_argument(
        "--force-resume",
        action="store_true",
        help="keep finished chunks even if the code or settings changed since they were made",
    )


def cmd_run(args):
    config = load_config(args.config)
    _single_thread_jax()
    run = config.get("run", {})
    settings = run_settings(config)
    manifest = (
        {
            "code_hash": code_hash(SIM_MODULES),
        }
        | settings
        | environment((*SIM_PACKAGES, "numpy", "scipy", "astropy"))
    )
    for opsim in config["opsims"]:
        check_manifest(
            run_dir(config["output_dir"], opsim, manifest["seed"]),
            manifest,
            keys=("code_hash", "seed", "chunk_size", "noise", "pair_twins", *SIM_PACKAGES),
            force=args.overwrite or args.force_resume,
        )
    for name, n in settings["counts"].items():
        logger.info(f"{name}: {n} objects per OpSim")
    tasks = simulation_tasks(config, settings)
    logger.info(f"{len(tasks)} tasks")
    done, failed = run_tasks(
        tasks, backend=run.get("backend", "loky"), n_jobs=run.get("n_jobs", 1), overwrite=args.overwrite
    )
    print(f"{len(done)} tasks done, {len(failed)} failed")
    return 1 if failed else 0


def _bar(done, total, width=30):
    filled = round(width * done / total) if total else width
    return f"[{'#' * filled}{'.' * (width - filled)}] {done:>5}/{total:<5} {100 * done / max(total, 1):5.1f}%"


def status_report(config):
    """Text report of finished chunks (parquet files on disk) per OpSim and per model."""
    settings = run_settings(config)
    done = {task: task.output_path.exists() for task in simulation_tasks(config, settings)}
    seed = settings["seed"]
    lines = [f"{config['output_dir']} (seed {seed}): {_bar(sum(done.values()), len(done))}", "", "by OpSim:"]
    width = max(len(name) for name in config["opsims"] + list(config["models"]))
    for opsim in config["opsims"]:
        sub = [ok for task, ok in done.items() if task.opsim == opsim]
        lines.append(f"  {opsim:<{width}} {_bar(sum(sub), len(sub))}")
    lines += ["", "by model:"]
    for model in config["models"]:
        sub = [ok for task, ok in done.items() if task.model == model]
        lines.append(f"  {model:<{width}} {_bar(sum(sub), len(sub))}")
    return "\n".join(lines)


def _status_parser(commands):
    parser = commands.add_parser("status", help="show how many chunks of a run are finished")
    parser.set_defaults(func=cmd_status)
    parser.add_argument("config")
    parser.add_argument("--watch", type=float, default=0, metavar="SECONDS", help="refresh every SECONDS")


def cmd_status(args):
    config = load_config(args.config)
    try:
        while True:
            report = status_report(config)
            if args.watch:
                print("\033[2J\033[H" + time.strftime("%H:%M:%S") + f"  (every {args.watch:g} s, Ctrl-C to stop)\n")
            print(report, flush=True)
            if not args.watch:
                return 0
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return 0


def features_dir(config):
    """Feature output directory: features.output_dir, by default "features" next to output_dir
    (output/uonly/lightcurves -> output/uonly/features). One file per run: <opsim>/seed<N>.parquet.
    """
    default = Path(config["output_dir"]).parent / "features"
    return Path(config.get("features", {}).get("output_dir", default))


def _features_parser(commands):
    parser = commands.add_parser("features", help="extract light-curve features: one file per OpSim and seed")
    parser.set_defaults(func=cmd_features)
    parser.add_argument("config")
    parser.add_argument("--overwrite", action="store_true", help="recompute existing feature files")


def cmd_features(args):
    config = load_config(args.config)

    seed = config.get("run", {}).get("seed", 0)
    n_jobs = config.get("features", {}).get("n_jobs", -1)
    base = {
        "code_hash": code_hash(FEATURE_MODULES),
        "features": feature_names(),
    } | environment(("light-curve", "nested-pandas", "pyarrow", "numpy"))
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
        manifest = base | {
            "simulation_dir": str(sim_dir),
            "simulation_manifest": json.loads(sim_manifest.read_text()) if sim_manifest.exists() else None,
        }
        write_run_features(sim_dir, path, seed, manifest, n_jobs=n_jobs)
    return 0


def _detection_args(parser, method, n_jobs_help=None):
    """Options the detection commands share: where to read and write, which OpSims, n_jobs, overwrite."""
    parser.add_argument("--features-dir", default=FEATURES_DIR)
    parser.add_argument("--output-dir", default=f"{DETECTION_DIR}/{method}")
    parser.add_argument("--opsims", nargs="+", help="default: all OpSims in features-dir")
    parser.add_argument("--n-jobs", type=int, default=-1, help=n_jobs_help)
    parser.add_argument("--overwrite", action="store_true")


def _classifier_parser(commands):
    parser = commands.add_parser("classifier", help="supervised: a LightGBM classifier, normal vs each anomaly class")
    parser.set_defaults(func=cmd_classifier)
    _detection_args(parser, "lightgbm")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument(
        "--n-repeats",
        type=int,
        default=5,
        help="cross-validation repeats with other folds and random states (training noise)",
    )


def cmd_classifier(args):
    run_classifier(
        args.features_dir,
        args.output_dir,
        args.opsims,
        n_folds=args.n_folds,
        n_repeats=args.n_repeats,
        n_jobs=args.n_jobs,
        overwrite=args.overwrite,
    )
    return 0


def _bootstrap_parser(commands):
    parser = commands.add_parser("bootstrap", help="bootstrap replicates of a detection results directory's metrics")
    parser.set_defaults(func=cmd_bootstrap)
    parser.add_argument("results_dir")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--overwrite", action="store_true")


def cmd_bootstrap(args):
    run_bootstrap(
        args.results_dir, n_boot=args.n_boot, random_seed=args.seed, overwrite=args.overwrite, n_jobs=args.n_jobs
    )
    return 0


def _plot_recall_parser(commands):
    parser = commands.add_parser(
        "plot-recall", help="recall per rare population and OpSim vs baseline (the paper figure)"
    )
    parser.set_defaults(func=cmd_plot_recall)
    parser.add_argument("results_dir")
    parser.add_argument("output", help="figure path; the suffix sets the format")
    parser.add_argument("--baseline", help="OpSim to compare with (default: the one named baseline*)")


def cmd_plot_recall(args):
    print(plot_recall(args.results_dir, args.output, baseline=args.baseline))
    return 0


def _isoforest_parser(commands):
    parser = commands.add_parser("isoforest", help="IsolationForests trained on the ordinary objects (side experiment)")
    parser.set_defaults(func=cmd_isoforest)
    _detection_args(parser, "isoforest")
    parser.add_argument("--n-trees", type=int, default=5000)
    parser.add_argument(
        "--n-subsamples", type=int, nargs="+", help="one forest per value (default: detect.N_SUBSAMPLES, 64 to 65536)"
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed of the forests")


def cmd_isoforest(args):
    run_isolation_forest(
        args.features_dir,
        args.output_dir,
        args.opsims,
        n_subsamples=args.n_subsamples or N_SUBSAMPLES,
        n_trees=args.n_trees,
        random_seed=args.seed,
        n_jobs=args.n_jobs,
        overwrite=args.overwrite,
    )
    return 0


def _aadforest_parser(commands):
    parser = commands.add_parser("aadforest", help="active anomaly detection with a simulated expert (side experiment)")
    parser.set_defaults(func=cmd_aadforest)
    _detection_args(parser, "aadforest", n_jobs_help="parallel experiments")
    parser.add_argument("--contamination", type=float, default=1e-3, help="anomalies in the pool per normal object")
    parser.add_argument("--n-queries", type=int, default=1000)
    parser.add_argument("--n-repeats", type=int, default=5, help="repeats: forest, anomaly subsample, known examples")
    parser.add_argument("--n-known", type=int, default=0, help="anomalies of the class labelled before the first query")
    parser.add_argument("--classes", nargs="+", help="anomaly classes to run (default: all)")
    parser.add_argument("--n-trees", type=int, default=100)
    parser.add_argument("--n-subsamples", type=int, default=256)
    parser.add_argument("--prior-influence", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0, help="random seed of the forest and the subsamples")


def cmd_aadforest(args):
    run_aad(
        args.features_dir,
        args.output_dir,
        args.opsims,
        contamination=args.contamination,
        n_queries=args.n_queries,
        n_repeats=args.n_repeats,
        n_known=args.n_known,
        classes=args.classes,
        n_trees=args.n_trees,
        n_subsamples=args.n_subsamples,
        prior_influence=args.prior_influence,
        random_seed=args.seed,
        n_jobs=args.n_jobs,
        overwrite=args.overwrite,
    )
    return 0


def _list_models_parser(commands):
    commands.add_parser("list-models", help="the registered models, with their twins").set_defaults(
        func=cmd_list_models
    )


def cmd_list_models(args):
    for name, spec in MODELS.items():
        twin = f" [twin of {spec.twin_of}]" if spec.twin_of else ""
        print(f"{name}{twin}: {(spec.factory.__doc__ or '').strip().splitlines()[0]}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="crazy-u-sim")
    commands = parser.add_subparsers(dest="command", required=True)
    _prefetch_parser(commands)
    _run_parser(commands)
    _status_parser(commands)
    _features_parser(commands)
    _classifier_parser(commands)
    _bootstrap_parser(commands)
    _plot_recall_parser(commands)
    _isoforest_parser(commands)
    _aadforest_parser(commands)
    _list_models_parser(commands)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
