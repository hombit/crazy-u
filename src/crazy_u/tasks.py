"""Splitting a (models x OpSims) simulation into independent, resumable tasks.

One task = one chunk of one model on one OpSim, written to its own parquet file:

    <output_dir>/<opsim>/seed<N>/<model>/chunk-<NNNNN>.parquet

OpSim is the top level because every analysis compares OpSims; runs with different seeds
are complementary samples of the same populations, and each <opsim>/seed<N> directory
(``run_dir``) is one run with its own manifest.

Every file carries explicit ``model``, ``is_uv_anomaly`` (True for the rare populations),
``opsim``, ``chunk`` and ``object_id`` (unique within model and OpSim) columns, so all outputs
can be concatenated or read as one dataset.
Seeds come from a SeedSequence keyed by (base_seed, model, opsim, chunk): results do not
depend on how tasks are scheduled, and re-running a single task reproduces it exactly.

Paired twins (``pair_twins``): a twin with as many objects as its parent uses the parent's
chunk size and samples its parameters with the parent chunk's seed. Its noise comes from its
own seed. For twins built on the parent's model (sn_ia_salt3_early_uv, tde_uv, slsn_uv, clagn),
object i of twin chunk k is then object i of parent chunk k with the UV change: same redshift,
t0, position and physics. The other twins (sn_ii_shock_cooling, unnova, ldwarf_flare) are
other models and only share the seed.

crazy_u.runner needs a task to be picklable, with ``label`` (for logs), ``output_path`` and
``run(overwrite=False) -> output_path``, which skips finished outputs.
"""

import hashlib
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from lightcurvelynx.simulate import simulate_lightcurves

from crazy_u.models import get_model
from crazy_u.opsims import load_survey

# Modules whose code determines the simulation outputs: their hash goes into the manifest.
SIM_MODULES = ("agn", "effects", "lfbot", "models", "opsims", "rates", "tasks")

logger = logging.getLogger(__name__)


def _name_key(name):
    """A stable 32-bit integer key for a string (Python's hash() is salted per process)."""
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")


def run_dir(output_dir, opsim, seed):
    """Directory of one run (one OpSim, one seed): <output_dir>/<opsim>/seed<N>."""
    return Path(output_dir) / opsim / f"seed{seed}"


@dataclass(frozen=True)
class Task:
    """One chunk of one model on one OpSim: everything a worker needs, and nothing it must share.

    ``object_id = chunk * chunk_size + id`` is unique within (model, opsim) as long as
    chunk_size is not changed between runs into the same output directory (the run manifest
    enforces this). With ``drop_empty_rows`` some ids are missing, which is fine.
    """

    model: str
    opsim: str
    chunk: int
    num_samples: int
    chunk_size: int
    base_seed: int
    opsim_dir: str
    output_dir: str
    simulate_kwargs: dict = field(default_factory=dict, hash=False)
    noise: str = "poisson"
    pair_with: str | None = None  # parent model whose parameters this twin chunk reuses

    @property
    def label(self):
        return f"{self.model} / {self.opsim} / chunk {self.chunk}"

    @property
    def output_path(self):
        return run_dir(self.output_dir, self.opsim, self.base_seed) / self.model / f"chunk-{self.chunk:05d}.parquet"

    def run(self, overwrite=False):
        return run_task(self, overwrite=overwrite)

    @property
    def seed(self):
        """Seed of the noise, and of the parameters unless the task is a paired twin."""
        return self._seed(self.model)

    @property
    def parameter_seed(self):
        """Seed of the parameter draws: the parent chunk's for a paired twin, else self.seed."""
        return self._seed(self.pair_with or self.model)

    def _seed(self, model):
        return np.random.SeedSequence([self.base_seed, _name_key(model), _name_key(self.opsim), self.chunk])


def make_tasks(
    models,
    opsims,
    *,
    opsim_dir,
    output_dir,
    chunk_size,
    base_seed=0,
    simulate_kwargs=None,
    noise="poisson",
    pair_twins=False,
):
    """Build the task list.

    Parameters
    ----------
    models : dict[str, int]
        Model name -> total number of objects to simulate per OpSim.
    chunk_size : int or dict[str, int]
        Objects per task, for all models or per model (models missing from the dict use
        its "default" entry). Cheap models want larger chunks, so that the fixed cost of a
        task (imports, loading the OpSim) stays small.
    opsims : list of str
        OpSim names, see crazy_u.opsims.OPSIM_URLS.
    simulate_kwargs : dict[str, dict], optional
        Per-model overrides of simulate_lightcurves keyword arguments.
    noise : str
        The noise model, see crazy_u.opsims.noise_model.
    pair_twins : bool
        Make every twin whose parent is in ``models`` the object-by-object counterpart of its
        parent (see the module docstring). Requires equal counts.
    """
    simulate_kwargs = simulate_kwargs or {}
    tasks = []
    # OpSim-major order, so that consecutive tasks reuse the OpSim cached in the worker.
    for opsim in opsims:
        for model, total in models.items():
            kwargs = {**get_model(model).simulate_kwargs, **simulate_kwargs.get(model, {})}
            parent = get_model(model).twin_of if pair_twins else None
            if parent is not None and parent not in models:
                parent = None
            if parent is not None and models[parent] != total:
                raise ValueError(f"pair_twins: {model} has {total} objects, its parent {parent} {models[parent]}")
            size_of = parent or model
            size = chunk_size.get(size_of, chunk_size["default"]) if isinstance(chunk_size, dict) else chunk_size
            for chunk in range(math.ceil(total / size)):
                tasks.append(
                    Task(
                        model=model,
                        opsim=opsim,
                        chunk=chunk,
                        num_samples=min(size, total - chunk * size),
                        chunk_size=size,
                        base_seed=base_seed,
                        opsim_dir=str(opsim_dir),
                        output_dir=str(output_dir),
                        simulate_kwargs=kwargs,
                        noise=noise,
                        pair_with=parent,
                    )
                )
    return tasks


def run_task(task, overwrite=False):
    """Simulate one task and write its parquet file; return the output path.

    Skips (and returns the path of) tasks whose output already exists, unless overwrite.
    """
    path = task.output_path
    if path.exists() and not overwrite:
        return path

    survey = load_survey(task.opsim, task.opsim_dir, task.noise)
    model = get_model(task.model).factory(survey)
    graph_state = None
    if task.pair_with is not None:
        # The parent chunk's parameters: its simulation draws them first from the same seed.
        graph_state = model.sample_parameters(
            num_samples=task.num_samples, rng_info=np.random.default_rng(task.parameter_seed)
        )
    rng = np.random.default_rng(task.seed)
    results = simulate_lightcurves(
        model,
        task.num_samples,
        survey,
        rng=rng,
        progress_bar=False,
        graph_state=graph_state,
        **task.simulate_kwargs,
    )

    results["object_id"] = np.int64(task.chunk) * task.chunk_size + np.asarray(results["id"], dtype=np.int64)
    results["model"] = task.model
    results["is_uv_anomaly"] = get_model(task.model).is_uv_anomaly
    results["opsim"] = task.opsim
    results["chunk"] = np.int32(task.chunk)

    write_parquet_atomic(results.reset_index(drop=True), path)  # no __index_level_0__ column
    logger.info(f"Wrote {len(results)} objects to {path}")
    return path


def write_parquet_atomic(frame, path):
    """Write a (nested) data frame to parquet via a temporary file and a rename.

    A killed worker then never leaves a truncated file that a resumed run would mistake for
    a finished one.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(tmp)
    tmp.rename(path)
