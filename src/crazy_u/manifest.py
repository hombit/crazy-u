"""Run manifests: the code hash, settings and package versions behind an output, so that a
resumed run never mixes outputs made by different code or settings; and atomic file writes.

The simulation writes ``manifest.json`` into each run directory (check_manifest). Features and
detection results store theirs in the parquet metadata instead.
"""

import hashlib
import json
import os
import platform
import subprocess
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

_PACKAGE_DIR = Path(__file__).parent


def code_hash(modules):
    """A hash of the given crazy_u modules or subpackages (names without .py): changes whenever
    one of their files changes.

    Hash only the code a stage depends on, so that adding or editing another stage's code does
    not invalidate its outputs.
    """
    digest = hashlib.sha256()
    for name in sorted(modules):
        path = _PACKAGE_DIR / name
        for file in sorted(path.rglob("*.py")) if path.is_dir() else [path.with_suffix(".py")]:
            digest.update(str(file.relative_to(_PACKAGE_DIR)).encode())
            digest.update(file.read_bytes())
    return digest.hexdigest()[:16]


def environment(packages):
    """Versions needed to reproduce a run: Python, the given packages and the git commit."""
    env = {"python": platform.python_version()}
    for package in ("crazy-u",) + tuple(packages):
        try:
            env[package] = version(package)
        except PackageNotFoundError:
            env[package] = None
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_PACKAGE_DIR, capture_output=True, text=True, check=True
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "."],
            cwd=_PACKAGE_DIR,
            capture_output=True,
            text=True,
            check=False,
        )
        env["git_commit"] = commit.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        env["git_commit"] = None
    return env


def check_manifest(output_dir, manifest, keys, force=False):
    """Refuse to resume into output_dir if its finished chunks came from other code or settings.

    Parameters
    ----------
    output_dir : str or Path
        The stage's output directory; its manifest.json is checked and (re)written.
    manifest : dict
        The current run's manifest, with every key and "counts" (model -> objects per OpSim):
        the run may add models, but the counts of models already there must match.
    keys : iterable of str
        Manifest keys that must match the existing manifest (code hash, seed, versions, ...).
    force : bool
        Write the new manifest even if it does not match (--force-resume, --overwrite).
    """
    path = Path(output_dir) / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        problems = [
            f"{key}: {old.get(key)!r} in {path}, now {manifest.get(key)!r}"
            for key in keys
            if old.get(key) != manifest[key]
        ]
        problems += [
            f"{name}: {old['counts'][name]} objects in {path}, now {n}"
            for name, n in manifest["counts"].items()
            if name in old.get("counts", {}) and old["counts"][name] != n
        ]
        if problems and not force:
            raise SystemExit(
                "Existing outputs do not match this run:\n  "
                + "\n  ".join(problems)
                + "\nUse a new output directory, --overwrite to redo everything, or --force-resume "
                "to keep the finished chunks anyway."
            )
        manifest = manifest | {"counts": old.get("counts", {}) | manifest["counts"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


@contextmanager
def atomic_path(path):
    """A temporary path next to path, renamed to path when the block succeeds: a stopped run
    never leaves a partial file that a resumed run would take for a finished one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    yield tmp
    tmp.rename(path)
