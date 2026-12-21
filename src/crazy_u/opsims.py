"""Registry of the Rubin OpSim runs we simulate on, with download and per-process caching.

Downloading is a separate, explicit step (`prefetch`): on a cluster, run it once on a node
with network access, writing into a directory shared by all workers, so that workers never
race to download the same ~0.7 GB file.
"""

from functools import lru_cache
from pathlib import Path

import onnxruntime as ort
import pooch
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel
from lightcurvelynx.noise_models.uncle_val_noise_model import UncleValCorrectedNoiseModel
from lightcurvelynx.obstable.opsim import OpSim
from lightcurvelynx.survey_info import SurveyInfo

_S3DF = "https://s3df.slac.stanford.edu/data/rubin/sim-data/sims_featureScheduler_runs5.3"

OPSIM_URLS = {
    "baseline_v5.3.7_10yrs": f"{_S3DF}/baseline/baseline_v5.3.7_10yrs.db",
    "delay_roll_v5.3.7_10yrs": f"{_S3DF}/delay_roll/delay_roll_v5.3.7_10yrs.db",
    "three_stripes_kr_v5.3.7_10yrs": f"{_S3DF}/three_stripes_kr/three_stripes_kr_v5.3.7_10yrs.db",
    # The only copy on S3DF lives in the maf_2y directory.
    "double_stripes_timing_bands_v5.3.7_10yrs": f"{_S3DF}/maf_2y/double_stripes_timing_bands_v5.3.7_10yrs.db",
}

# SHA-256 of the files the paper's run used.
OPSIM_SHA256 = {
    "baseline_v5.3.7_10yrs": "eab6b75dc1744f5788e67c279d434662d8fa77cdc0a2f183ce179e7bd9f5b3f8",
    "delay_roll_v5.3.7_10yrs": "7c555ec0aa36ae46c386131bff9fda41aaeb36a17fe39992a5331b183bce0f2b",
    "three_stripes_kr_v5.3.7_10yrs": "081f63d514584034e21e43d0e72ca7ae32676c6ecc2b35ef6e05df813a3e3c97",
    "double_stripes_timing_bands_v5.3.7_10yrs": "76131acd29f56b735ae8f1a03550702730dd334ff40fa6671678a73b90345bb9",
}

DEFAULT_OPSIMS = tuple(OPSIM_URLS)

# Only the OpSim columns LightCurveLynx needs (pointing, time, band and noise inputs): the full
# table has ~50 columns, including strings, and is several times larger in memory.
OPSIM_COLUMNS = (
    "observationStartMJD",
    "fieldRA",
    "fieldDec",
    "band",
    "rotSkyPos",
    "visitExposureTime",
    "numExposures",
    "airmass",
    "seeingFwhmEff",
    "skyBrightness",
    "fiveSigmaDepth",
)


def opsim_path(name, opsim_dir):
    """Local path of the OpSim database with the given name.

    Any <name>.db already present in opsim_dir is accepted, so custom OpSims can be used
    by dropping them there.
    """
    path = Path(opsim_dir) / f"{name}.db"
    if name not in OPSIM_URLS and not path.exists():
        raise KeyError(f"Unknown OpSim {name!r}, known: {list(OPSIM_URLS)}")
    return path


def prefetch(names, opsim_dir, force=False):
    """Download the OpSim databases missing from opsim_dir, checked against OPSIM_SHA256; return
    their paths. A file already there is checked too, and downloaded again if it does not match."""
    paths = []
    for name in names:
        path = opsim_path(name, opsim_dir)
        if name in OPSIM_URLS:
            if force:
                path.unlink(missing_ok=True)
            pooch.retrieve(
                OPSIM_URLS[name],
                known_hash=f"sha256:{OPSIM_SHA256[name]}",
                fname=path.name,
                path=path.parent,
                progressbar=True,
            )
        paths.append(path)
    return paths


NOISE_MODELS = ("poisson", "uncleval")


def noise_model(name):
    """A LightCurveLynx flux noise model: "poisson" (from the OpSim sky, seeing and exposure) or
    "uncleval" (the Poisson errors corrected with the uncle-val model trained on Rubin DP2 forced
    photometry; LightCurveLynx downloads it once)."""
    if name == "poisson":
        return PoissonFluxNoiseModel()
    if name == "uncleval":
        return _single_thread_uncleval()(PoissonFluxNoiseModel())
    raise ValueError(f"unknown noise model {name!r}, known: {NOISE_MODELS}")


@lru_cache(maxsize=1)
def _single_thread_uncleval():
    """UncleValCorrectedNoiseModel whose onnxruntime session runs on one thread.

    By default onnxruntime starts a thread per core of the machine in every process: with
    one process per core (loky, Slurm nodes) that oversubscribes the node many times over.
    """

    class SingleThreadUncleVal(UncleValCorrectedNoiseModel):
        @property
        def session(self):
            if self._session is None:
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                options.inter_op_num_threads = 1
                self._session = ort.InferenceSession(
                    str(self.model_path), sess_options=options, providers=self.providers
                )
            return self._session

    return SingleThreadUncleVal


@lru_cache(maxsize=1)
def load_survey(name, opsim_dir, noise="poisson"):
    """Load an OpSim as a LightCurveLynx SurveyInfo with the given noise model, caching the
    last one per worker process.

    Only one is kept to bound worker memory; tasks are ordered OpSim-major so consecutive
    tasks on a worker mostly reuse it.
    """
    path = opsim_path(name, opsim_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, run `crazy-u-sim prefetch` first")
    query = f"SELECT {', '.join(OPSIM_COLUMNS)} FROM observations"
    return SurveyInfo(OpSim.from_db(path, sql_query=query), survey_name="LSST", noise_model=noise_model(noise))
