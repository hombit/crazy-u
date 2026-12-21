"""Running a (models x OpSims) simulation as independent, resumable chunks.

One chunk = up to chunk_size objects of one model on one OpSim, written to its own parquet file:

    <output_dir>/<opsim>/seed<N>/<model>/chunk-<NNNNN>.parquet

OpSim is the top level because every analysis compares OpSims; runs with different seeds
are complementary samples of the same populations, and each <opsim>/seed<N> directory
(``run_dir``) is one run with its own manifest.

Every file carries explicit ``model``, ``is_uv_anomaly`` (True for the rare populations),
``opsim``, ``chunk`` and ``object_id`` (unique within model and OpSim) columns, so all outputs
can be concatenated or read as one dataset.
Seeds come from a SeedSequence keyed by (base_seed, model, opsim, chunk): results do not
depend on how chunks are scheduled, and re-running a single chunk reproduces it exactly.

Paired twins (``pair_twins``): a twin with as many objects as its parent uses the parent's
chunk size and samples its parameters with the parent chunk's seed. Its noise comes from its
own seed. For twins built on the parent's model (sn_ia_salt3_early_uv, tde_uv, slsn_uv, clagn),
object i of twin chunk k is then object i of parent chunk k with the UV change: same redshift,
t0, position and physics. The other twins (sn_ii_shock_cooling, unnova, ldwarf_flare) are
other models and only share the seed.

run_chunks runs the chunks on local processes (joblib/loky). Each chunk runs serially
(LightCurveLynx models are not thread-safe); on a cluster, run one job per node, each with its
own OpSims.
"""

import hashlib
import logging
import math
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, parallel_config
from lightcurvelynx.simulate import simulate_lightcurves
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from crazy_u.manifest import atomic_path
from crazy_u.models import get_model
from crazy_u.opsims import load_survey

# Modules whose code determines the simulation outputs: their hash goes into the manifest.
SIM_MODULES = ("agn", "effects", "lfbot", "models", "opsims", "rates", "simulation")

logger = logging.getLogger(__name__)


def _name_key(name):
    """A stable 32-bit integer key for a string (Python's hash() is salted per process)."""
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")


def run_dir(output_dir, opsim, seed):
    """Directory of one run (one OpSim, one seed): <output_dir>/<opsim>/seed<N>."""
    return Path(output_dir) / opsim / f"seed{seed}"


@dataclass(frozen=True)
class Chunk:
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
    noise: str
    pair_with: str | None  # parent model whose parameters this twin chunk reuses
    simulate_kwargs: dict = field(hash=False)

    @property
    def label(self):
        return f"{self.model} / {self.opsim} / chunk {self.chunk}"

    @property
    def output_path(self):
        return run_dir(self.output_dir, self.opsim, self.base_seed) / self.model / f"chunk-{self.chunk:05d}.parquet"

    def run(self, overwrite=False):
        """Simulate the chunk and write its parquet file; return the output path.

        Skips (and returns the path of) a chunk whose output already exists, unless overwrite.
        """
        path = self.output_path
        if path.exists() and not overwrite:
            return path

        survey = load_survey(self.opsim, self.opsim_dir, self.noise)
        model = get_model(self.model).factory(survey)
        graph_state = None
        if self.pair_with is not None:
            # The parent chunk's parameters: its simulation draws them first from the same seed.
            graph_state = model.sample_parameters(
                num_samples=self.num_samples, rng_info=np.random.default_rng(self.parameter_seed)
            )
        results = simulate_lightcurves(
            model,
            self.num_samples,
            survey,
            rng=np.random.default_rng(self.seed),
            progress_bar=False,
            graph_state=graph_state,
            **self.simulate_kwargs,
        )

        results["object_id"] = np.int64(self.chunk) * self.chunk_size + np.asarray(results["id"], dtype=np.int64)
        results["model"] = self.model
        results["is_uv_anomaly"] = get_model(self.model).is_uv_anomaly
        results["opsim"] = self.opsim
        results["chunk"] = np.int32(self.chunk)

        with atomic_path(path) as tmp:
            results.reset_index(drop=True).to_parquet(tmp)  # no __index_level_0__ column
        logger.info(f"Wrote {len(results)} objects to {path}")
        return path

    @property
    def seed(self):
        """Seed of the noise, and of the parameters unless the chunk is a paired twin."""
        return self._seed(self.model)

    @property
    def parameter_seed(self):
        """Seed of the parameter draws: the parent chunk's for a paired twin, else self.seed."""
        return self._seed(self.pair_with or self.model)

    def _seed(self, model):
        return np.random.SeedSequence([self.base_seed, _name_key(model), _name_key(self.opsim), self.chunk])


def make_chunks(
    models,
    opsims,
    *,
    opsim_dir,
    output_dir,
    chunk_size,
    base_seed=0,
    noise="poisson",
    pair_twins=False,
):
    """Every chunk of the simulation.

    Parameters
    ----------
    models : dict[str, int]
        Model name -> total number of objects to simulate per OpSim.
    chunk_size : dict[str, int]
        Objects per chunk per model; models missing from the dict use its "default" entry.
        Cheap models want larger chunks, so that the fixed cost of a chunk (imports, loading
        the OpSim) stays small.
    opsims : list of str
        OpSim names, see crazy_u.opsims.OPSIM_URLS.
    noise : str
        The noise model, see crazy_u.opsims.noise_model.
    pair_twins : bool
        Make every twin whose parent is in ``models`` the object-by-object counterpart of its
        parent (see the module docstring). Requires equal counts.
    """
    chunks = []
    # OpSim-major order, so that consecutive chunks reuse the OpSim cached in the worker.
    for opsim in opsims:
        for model, total in models.items():
            parent = get_model(model).twin_of if pair_twins else None
            if parent is not None and parent not in models:
                parent = None
            if parent is not None and models[parent] != total:
                raise ValueError(f"pair_twins: {model} has {total} objects, its parent {parent} {models[parent]}")
            size_of = parent or model
            size = chunk_size.get(size_of, chunk_size["default"])
            for chunk in range(math.ceil(total / size)):
                chunks.append(
                    Chunk(
                        model=model,
                        opsim=opsim,
                        chunk=chunk,
                        num_samples=min(size, total - chunk * size),
                        chunk_size=size,
                        base_seed=base_seed,
                        opsim_dir=str(opsim_dir),
                        output_dir=str(output_dir),
                        simulate_kwargs=get_model(model).simulate_kwargs,
                        noise=noise,
                        pair_with=parent,
                    )
                )
    return chunks


def _safe_run(chunk, overwrite):
    """Run one chunk, returning (chunk, path, None) or (chunk, None, traceback) instead of raising."""
    try:
        return chunk, chunk.run(overwrite=overwrite), None
    except Exception:  # noqa: BLE001 - a failed chunk is reported, not fatal
        return chunk, None, traceback.format_exc()


def run_chunks(chunks, *, n_jobs=1, overwrite=False):
    """Run all chunks on n_jobs processes (in this process if n_jobs is 1); return (done, failed),
    lists of (chunk, path) and (chunk, traceback)."""
    calls = (delayed(_safe_run)(chunk, overwrite) for chunk in chunks)
    with parallel_config(backend="loky", n_jobs=n_jobs):
        results = _collect(Parallel(return_as="generator_unordered")(calls), len(chunks))
    done = [(chunk, path) for chunk, path, error in results if error is None]
    failed = [(chunk, error) for chunk, _, error in results if error is not None]
    return done, failed


def _collect(results_iter, total):
    """Gather results as they finish, with a progress bar (ETA, failures) on stderr.

    Each finished chunk is also logged, so a log file shows progress without the bar.
    """
    results = []
    failed = 0
    with logging_redirect_tqdm(), tqdm(total=total, unit="chunk", dynamic_ncols=True, disable=None) as bar:
        for i, result in enumerate(results_iter, 1):
            chunk, _, error = result
            failed += error is not None
            status = "FAILED" if error else "ok"
            logger.info(f"[{i}/{total}] {chunk.label}: {status}")
            if error:
                logger.error(f"{chunk.label}:\n{error}")
            bar.set_postfix_str(chunk.label + (f", {failed} failed" if failed else ""))
            bar.update()
            results.append(result)
    return results
