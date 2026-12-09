"""Command line entry point.

    crazy-u-sim prefetch configs/local.toml   # download the OpSims (once, on a node with network)
    crazy-u-sim run configs/local.toml        # simulate; re-running skips finished chunks
    crazy-u-sim list-models
"""

import argparse
import logging
import sys
import tomllib

from crazy_u.models import MODELS
from crazy_u.opsims import DEFAULT_OPSIMS, prefetch
from crazy_u.runner import run_tasks
from crazy_u.tasks import make_tasks


def load_config(path):
    with open(path, "rb") as f:
        config = tomllib.load(f)
    config.setdefault("opsims", list(DEFAULT_OPSIMS))
    return config


def cmd_prefetch(config, args):
    prefetch(config["opsims"], config["opsim_dir"], force=args.force)


def cmd_run(config, args):
    run = config.get("run", {})
    tasks = make_tasks(
        {name: spec["num_samples"] for name, spec in config["models"].items()},
        config["opsims"],
        opsim_dir=config["opsim_dir"],
        output_dir=config["output_dir"],
        chunk_size=run.get("chunk_size", 10_000),
        base_seed=run.get("seed", 0),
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
    p = sub.add_parser("prefetch", help="download the OpSim databases into the config's opsim_dir")
    p.add_argument("config", nargs="?", help="config file (default: all OpSims into data/opsim)")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("run", help="run the simulations")
    p.add_argument("config")
    p.add_argument("--overwrite", action="store_true", help="re-simulate finished chunks")
    sub.add_parser("list-models")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.command == "list-models":
        for name, spec in MODELS.items():
            print(f"{name}: {(spec.factory.__doc__ or '').strip().splitlines()[0]}")
        return 0
    if args.command == "prefetch" and args.config is None:
        config = {"opsims": list(DEFAULT_OPSIMS), "opsim_dir": "data/opsim"}
    else:
        config = load_config(args.config)
    if args.command == "prefetch":
        return cmd_prefetch(config, args)
    return cmd_run(config, args)


if __name__ == "__main__":
    sys.exit(main())
