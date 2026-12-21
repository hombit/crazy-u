import numpy as np
import pandas as pd
import pytest

from crazy_u.runner import run_tasks
from crazy_u.tasks import make_tasks


def _read_all(done):
    return pd.concat([pd.read_parquet(path) for _, path in done], ignore_index=True)


@pytest.mark.parametrize("backend,n_jobs", [("sequential", 1), ("loky", 2)])
def test_run(opsim_dir, tmp_path, backend, n_jobs):
    tasks = make_tasks(
        {"constant": 25},
        ["fake_a", "fake_b"],
        opsim_dir=opsim_dir,
        output_dir=tmp_path / "out",
        chunk_size=10,
        base_seed=1,
    )
    assert len(tasks) == 6  # 3 chunks (10 + 10 + 5) x 2 OpSims
    # OpSim above seed above model: all runs of one OpSim live in one directory.
    assert tasks[0].output_path == tmp_path / "out" / "fake_a" / "seed1" / "constant" / "chunk-00000.parquet"

    done, failed = run_tasks(tasks, backend=backend, n_jobs=n_jobs)
    assert not failed, failed[0][1]
    df = _read_all(done)

    assert len(df) == 50
    assert set(df["model"]) == {"constant"}
    assert set(df["opsim"]) == {"fake_a", "fake_b"}
    for _, group in df.groupby("opsim"):
        assert sorted(group["object_id"]) == list(range(25))


def test_resume_and_reproducible(opsim_dir, tmp_path):
    kwargs = {"opsim_dir": opsim_dir, "chunk_size": 10, "base_seed": 7}
    tasks = make_tasks({"constant": 20}, ["fake_a"], output_dir=tmp_path / "a", **kwargs)
    done, _ = run_tasks(tasks, backend="sequential")
    mtimes = [path.stat().st_mtime_ns for _, path in done]

    # Resuming skips finished chunks.
    done_again, _ = run_tasks(tasks, backend="sequential")
    assert [path.stat().st_mtime_ns for _, path in done_again] == mtimes

    # Same seed and task in another directory gives identical parameters.
    tasks_b = make_tasks({"constant": 20}, ["fake_a"], output_dir=tmp_path / "b", **kwargs)
    done_b, _ = run_tasks(tasks_b, backend="sequential")
    a, b = _read_all(done), _read_all(done_b)
    np.testing.assert_array_equal(a["ra"], b["ra"])
    np.testing.assert_array_equal(a["t0"], b["t0"])


def test_resolve_counts():
    from crazy_u.cli import resolve_counts

    counts = resolve_counts({"tde": {"num_samples": 1000}, "tde_uv": {}, "slsn": {"num_samples": 50}, "slsn_uv": {}})
    assert counts == {"tde": 1000, "tde_uv": 10, "slsn": 50, "slsn_uv": 1}
    assert resolve_counts({"tde": {"num_samples": 1000}, "tde_uv": {"num_samples": 300}})["tde_uv"] == 300
    with pytest.raises(ValueError):
        resolve_counts({"tde_uv": {}})


def test_manifest_blocks_stale_resume(tmp_path):
    from crazy_u.manifest import check_manifest

    keys = ("code_hash", "seed", "chunk_size")
    base = {"code_hash": "a", "seed": 1, "chunk_size": 10, "counts": {"constant": 20}}
    check_manifest(tmp_path, base, keys)
    # Same settings, plus a new model: allowed, and the manifest keeps both models.
    check_manifest(tmp_path, {**base, "counts": {"constant": 20, "lfbot": 5}}, keys)
    # Changed code or a changed count for an existing model: refused unless forced.
    with pytest.raises(SystemExit, match="code_hash"):
        check_manifest(tmp_path, {**base, "code_hash": "b"}, keys)
    with pytest.raises(SystemExit, match="constant"):
        check_manifest(tmp_path, {**base, "counts": {"constant": 30}}, keys)
    check_manifest(tmp_path, {**base, "code_hash": "b"}, keys, force=True)


def test_sim_code_hash_ignores_other_stages():
    """Adding or editing feature or detection code must not invalidate simulation outputs."""
    from crazy_u.manifest import code_hash
    from crazy_u.tasks import SIM_MODULES

    assert not {"cli", "runner", "manifest", "features", "detect"} & set(SIM_MODULES)
    assert code_hash(SIM_MODULES) == code_hash(reversed(SIM_MODULES))


def test_per_model_chunk_size(tmp_path):
    from crazy_u.cli import chunk_sizes

    config = {"run": {"chunk_size": 10}, "models": {"constant": {"num_samples": 25, "chunk_size": 4}, "lfbot": {}}}
    sizes = chunk_sizes(config)
    assert sizes == {"default": 10, "constant": 4}
    tasks = make_tasks({"constant": 25, "lfbot": 25}, ["x"], opsim_dir=tmp_path, output_dir=tmp_path, chunk_size=sizes)
    by_model = {m: [t.num_samples for t in tasks if t.model == m] for m in ("constant", "lfbot")}
    assert by_model == {"constant": [4, 4, 4, 4, 4, 4, 1], "lfbot": [10, 10, 5]}


def test_paired_twins(opsim_dir, tmp_path):
    """With pair_twins, a twin built on its parent's model (tde_uv) has object i of chunk k equal
    to parent object i of chunk k (same redshift, t0, position), with independent noise; the
    twin takes the parent's chunk size."""
    tasks = make_tasks(
        {"tde": 6, "tde_uv": 6},
        ["fake_a"],
        opsim_dir=opsim_dir,
        output_dir=tmp_path,
        chunk_size={"default": 2, "tde": 3},
        base_seed=5,
        pair_twins=True,
    )
    twin_tasks = [t for t in tasks if t.model == "tde_uv"]
    assert [t.num_samples for t in twin_tasks] == [3, 3] and all(t.pair_with == "tde" for t in twin_tasks)
    done, failed = run_tasks(tasks, backend="sequential")
    assert not failed, failed[0][1]
    df = _read_all(done).sort_values(["model", "object_id"])
    parent, twin = df[df.model == "tde"], df[df.model == "tde_uv"]
    for column in ("z", "t0", "ra", "dec"):
        np.testing.assert_allclose(parent[column].to_numpy(), twin[column].to_numpy())
    with pytest.raises(ValueError, match="pair_twins"):
        make_tasks(
            {"tde": 6, "tde_uv": 5}, ["fake_a"], opsim_dir=opsim_dir, output_dir=tmp_path, chunk_size=3, pair_twins=True
        )


@pytest.mark.parametrize(
    "parent,twin,expected",
    [
        (
            "sn_ia_salt3",
            "sn_ia_salt3_early_uv",
            {  # sncosmo
                "sn_ia_salt3": (0.16547378088973874, 89.84291189879367, 32325.107914307624),
                "sn_ia_salt3_early_uv": (0.16547378088973874, 225.2323982087882, 32325.107914307624),
            },
        ),
        (
            "tde",
            "tde_uv",
            {  # redback
                "tde": (0.3731163306699581, -277.46959911281493, 1451.4121273199985),
                "tde_uv": (0.3731163306699581, -40.420543293439785, 3354.5415415919915),
            },
        ),
    ],
)
def test_simulation_regression(opsim_dir, tmp_path, parent, twin, expected):
    """Pinned values of a small run and its paired twin: any change to what the simulation
    produces for a given seed fails here. Change the numbers only for an intended model change.
    expected: model -> (redshift, first noisy flux, peak noiseless flux) of the first object."""
    tasks = make_tasks(
        {parent: 5, twin: 5},
        ["fake_a"],
        opsim_dir=opsim_dir,
        output_dir=tmp_path,
        chunk_size=5,
        base_seed=20261217,
        pair_twins=True,
    )
    done, failed = run_tasks(tasks, backend="sequential")
    assert not failed, failed[0][1]
    first = {path.parent.name: pd.read_parquet(path).iloc[0] for _, path in done}
    for model, (z, flux, peak) in expected.items():
        row = first[model]
        lc = row["lightcurve"]
        np.testing.assert_allclose(
            [row["z"], lc["flux"][0], np.max(lc["flux_perfect"])], [z, flux, peak], rtol=1e-6, err_msg=model
        )
