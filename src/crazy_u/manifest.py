"""Run manifests: what made the files in an output directory, so that resuming never mixes outputs.

Each stage (simulation, feature extraction, ...) writes ``manifest.json`` into its output
directory with a hash of the modules the stage depends on, its settings and package versions.
A resumed run must match it: otherwise finished chunks would silently mix with new ones.
"""

import hashlib
import json
from pathlib import Path

_PACKAGE_DIR = Path(__file__).parent


def code_hash(modules):
    """A hash of the given crazy_u modules (file names without .py): changes whenever one changes.

    Hash only the modules a stage depends on, so that adding or editing another stage's code
    does not invalidate its outputs.
    """
    digest = hashlib.sha256()
    for name in sorted(modules):
        path = _PACKAGE_DIR / f"{name}.py"
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def environment(packages):
    """Versions needed to reproduce a run: Python, the given packages and the git commit."""
    import platform
    import subprocess
    from importlib.metadata import PackageNotFoundError, version

    env = {"python": platform.python_version()}
    for package in ("crazy-u", *packages):
        try:
            env[package] = version(package)
        except PackageNotFoundError:
            env[package] = None
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_PACKAGE_DIR, capture_output=True, text=True, check=True
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "."], cwd=_PACKAGE_DIR, capture_output=True, text=True,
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
        The current run's manifest. An optional "counts" dict (model -> objects per OpSim)
        may gain new models, but the counts of models already there must match.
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
            if key in manifest and old.get(key) != manifest[key]
        ]
        problems += [
            f"{name}: {old['counts'][name]} objects in {path}, now {n}"
            for name, n in manifest.get("counts", {}).items()
            if name in old.get("counts", {}) and old["counts"][name] != n
        ]
        if problems and not force:
            raise SystemExit(
                "Existing outputs do not match this run:\n  " + "\n  ".join(problems)
                + "\nUse a new output directory, --overwrite to redo everything, or --force-resume "
                "to keep the finished chunks anyway."
            )
        if "counts" in manifest:
            manifest = {**manifest, "counts": {**old.get("counts", {}), **manifest["counts"]}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
