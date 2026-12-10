"""Command line entry point.

    crazy-u-sim prefetch configs/local.toml   # download the OpSims (once, on a node with network)
    crazy-u-sim run configs/local.toml        # simulate; re-running skips finished chunks
    crazy-u-sim status configs/local.toml --watch 10   # progress of a run, from any terminal
    crazy-u-sim list-models
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys
import tomllib

from crazy_u.models import MODELS, get_model
from crazy_u.opsims import DEFAULT_OPSIMS, prefetch
from crazy_u.rates import TWIN_FRACTION
from crazy_u.runner import run_tasks
from crazy_u.tasks import make_tasks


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


def code_hash():
    """A hash of the crazy_u sources: changes whenever any module of the package changes."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def environment():
    """Versions needed to reproduce a run: key packages and, if available, the git commit."""
    import platform
    import subprocess
    from importlib.metadata import PackageNotFoundError, version

    env = {"python": platform.python_version()}
    for package in ("crazy-u", "lightcurvelynx", "redback", "sncosmo", "numpy", "scipy", "astropy"):
        try:
            env[package] = version(package)
        except PackageNotFoundError:
            env[package] = None
    try:
        root = Path(__file__).parent
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=root, capture_output=True, text=True)
        env["git_commit"] = commit.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        env["git_commit"] = None
    return env


def check_manifest(output_dir, manifest, force=False):
    """Refuse to resume into output_dir if its finished chunks came from other code or settings.

    Resuming skips existing chunks, so without this check a run after a model fix would
    silently mix old and new outputs. New models may be added to an existing output_dir;
    the code, seed, chunk size, simulation package versions and the counts of models already
    there must match. The manifest also records the git commit and other versions, so the
    run can be reproduced: same code, versions and config give identical outputs.
    The manifest is (re)written with the union of the counts.
    """
    path = Path(output_dir) / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        keys = ("code_hash", "seed", "chunk_size", "lightcurvelynx", "redback", "sncosmo")
        problems = [
            f"{key}: {old.get(key)!r} in {path}, now {manifest.get(key)!r}"
            for key in keys
            if key in manifest and old.get(key) != manifest[key]
        ]
        problems += [
            f"{name}: {old['counts'][name]} objects in {path}, now {n}"
            for name, n in manifest["counts"].items()
            if name in old.get("counts", {}) and old["counts"][name] != n
        ]
        if problems and not force:
            raise SystemExit(
                "Existing outputs do not match this run:\n  " + "\n  ".join(problems)
                + "\nUse a new output_dir, --overwrite to re-simulate everything, or --force-resume "
                "to keep the finished chunks anyway."
            )
        manifest = {**manifest, "counts": {**old.get("counts", {}), **manifest["counts"]}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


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
    lines = [f"{config['output_dir']}: {_bar(sum(done.values()), len(tasks))}", "", "by OpSim:"]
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
        "code_hash": code_hash(),
        "seed": run.get("seed", 0),
        "chunk_size": chunk_sizes(config),
        "counts": counts,
        **environment(),
    }
    check_manifest(config["output_dir"], manifest, force=args.overwrite or args.force_resume)
    for name, n in counts.items():
        logging.info(f"{name}: {n} objects per OpSim")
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
    logging.info(f"{len(tasks)} tasks")
    done, failed = run_tasks(
        tasks,
        backend=run.get("backend", "loky"),
        n_jobs=run.get("n_jobs", 1),
        overwrite=args.overwrite,
        dask=config.get("dask"),
    )
    print(f"{len(done)} tasks done, {len(failed)} failed")
    return 1 if failed else 0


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
    return cmd_run(config, args)


if __name__ == "__main__":
    sys.exit(main())
