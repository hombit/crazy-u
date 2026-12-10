"""Light-curve features of the simulated chunks, with the light-curve package.

One feature task per simulation chunk, written to the same layout as the light curves:

    <features_dir>/<opsim>/seed<N>/<model>/chunk-<NNNNN>.parquet

so that one OpSim's features of all seeds are read from <features_dir>/<opsim>.
Each row is one simulated object with at least one observation (never observed objects
are skipped): ``seed``, ``object_id``, ``model``, ``opsim``, ``is_uv_anomaly`` (``seed`` and
``object_id`` together identify an object within a model and OpSim), ``meta_*`` columns for
selection cuts (observation and S/N > 5 detection counts per band: they describe the cadence,
so they are not meant as anomaly-detection features), and float32 feature columns, listed by
``feature_names()``, NaN where a feature cannot be computed (e.g. too few points in a band).

All features use fluxes (nJy) of all observations, detections or not: u-band fluxes of
faint transients are often negative, where magnitudes do not exist, and a missing UV signal
is information too. Features that only measure the cadence (number of observations,
duration, time intervals) are deliberately left out, so that the detection compares
physics seen through different cadences rather than the cadences themselves.
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from crazy_u.tasks import write_parquet_atomic

logger = logging.getLogger(__name__)

# Ceres (light-curve's Bazin fits) logs every failed fit to stderr through glog; failed fits
# are expected (NaN features), so silence it. Must be set before light_curve is imported.
os.environ.setdefault("GLOG_minloglevel", "3")

# Modules whose code determines the feature outputs: their hash goes into the manifest.
FEATURE_MODULES = ("features",)

BANDS = ("u", "g", "r", "i", "z", "y")
COLOR_PAIRS = (("u", "g"), ("g", "r"), ("r", "i"), ("i", "z"), ("z", "y"))
BAZIN_BANDS = ("r", "u")
DETECTION_SNR = 5.0
ARROW_FIELDS = {"t": "mjd", "m": "flux", "sigma": "fluxerr", "band": "filter"}
ID_COLUMNS = ("object_id", "model", "opsim", "is_uv_anomaly")
_MAG_PER_LN = 2.5 / np.log(10.0)


def _band_extractor():
    """Per-band variability and shape features: evaluated in each of BANDS separately."""
    import light_curve as licu

    bands = list(BANDS)
    return licu.Extractor(
        licu.ReducedChi2(transform=True, bands=bands),
        licu.ExcessVariance(bands=bands),
        licu.StetsonK(bands=bands),
        licu.Skew(bands=bands),
        licu.Kurtosis(bands=bands),
        licu.BeyondNStd(1.0, bands=bands),
        licu.EtaE(bands=bands),
    )


def _bazin_extractor():
    """Bazin fits in BAZIN_BANDS with the Ceres solver."""
    import light_curve as licu

    return licu.BazinFit("ceres", bands=list(BAZIN_BANDS))


def _color_names():
    return [f"color_{stat}_{a}_{b}" for stat in ("max", "median") for a, b in COLOR_PAIRS]


def _bazin_derived_names():
    u, r = "u", "r"
    return [f"bazin_dt0_{u}_{r}", f"bazin_color_{u}_{r}"]


def feature_names():
    """Names of the feature columns, in output order."""
    return [
        *_band_extractor().names,
        *_color_names(),
        *_bazin_extractor().names,
        *_bazin_derived_names(),
    ]


def _select_bands(lcs, bands):
    """The same light curves (a non-null list<struct> array) with only observations in bands."""
    values = lcs.flatten()
    keep = pc.is_in(values.field("filter"), value_set=pa.array(bands, values.field("filter").type))
    parents = pc.list_parent_indices(lcs).filter(keep)
    counts = np.bincount(parents.to_numpy(zero_copy_only=False), minlength=len(lcs))
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return pa.LargeListArray.from_arrays(pa.array(offsets), values.filter(keep))


def _per_band_stats(lcs):
    """Per-object, per-band statistics as (n_objects, n_bands) arrays, NaN where a band is empty.

    Returns peak and median flux, median flux error, and the numbers of observations and of
    S/N > DETECTION_SNR detections.
    """
    values = lcs.flatten()
    flux = values.field("flux")
    fluxerr = values.field("fluxerr")
    table = pa.table(
        {
            "row": pc.list_parent_indices(lcs),
            "band": values.field("filter"),
            "flux": flux,
            "fluxerr": fluxerr,
            "det": pc.cast(pc.greater(pc.divide(flux, fluxerr), DETECTION_SNR), pa.int64()),
        }
    )
    grouped = table.group_by(["row", "band"]).aggregate(
        [
            ("flux", "max"),
            ("flux", "approximate_median"),
            ("fluxerr", "approximate_median"),
            ("flux", "count"),
            ("det", "sum"),
        ]
    )
    rows = grouped["row"].to_numpy()
    band_index = {band: i for i, band in enumerate(BANDS)}
    cols = np.array([band_index.get(b, -1) for b in grouped["band"].to_pylist()])
    known = cols >= 0
    rows, cols = rows[known], cols[known]
    stats = {}
    for name, column in (
        ("max", "flux_max"),
        ("median", "flux_approximate_median"),
        ("err", "fluxerr_approximate_median"),
        ("n_obs", "flux_count"),
        ("n_det", "det_sum"),
    ):
        fill = 0.0 if name.startswith("n_") else np.nan
        out = np.full((len(lcs), len(BANDS)), fill)
        out[rows, cols] = grouped[column].to_numpy()[known]
        stats[name] = out
    return stats


def _asinh_mag(flux, softening):
    """Asinh magnitude (Lupton et al. 1999) up to a constant: finite for zero and negative flux."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return -_MAG_PER_LN * (np.arcsinh(flux / (2.0 * softening)) + np.log(softening))


def _colors(stats):
    """Asinh-magnitude differences of per-band peak and median fluxes, softened by the flux error."""
    index = {band: i for i, band in enumerate(BANDS)}
    out = []
    for stat in ("max", "median"):
        mag = _asinh_mag(stats[stat], stats["err"])
        out += [mag[:, index[a]] - mag[:, index[b]] for a, b in COLOR_PAIRS]
    return np.stack(out, axis=1)


def _bazin_derived(bazin, names):
    """t0(u) - t0(r) and the u - r colour of the fitted amplitudes (asinh mag, unit softening)."""
    col = {name: bazin[:, i] for i, name in enumerate(names)}
    dt0 = col["bazin_fit_reference_time_u"] - col["bazin_fit_reference_time_r"]
    color = _asinh_mag(col["bazin_fit_amplitude_u"], 1.0) - _asinh_mag(col["bazin_fit_amplitude_r"], 1.0)
    return np.stack([dt0, color], axis=1)


def extract_features(lcs, n_jobs=1):
    """Features of a light-curve array: (n_objects, n_features) float32 and a dict of meta columns.

    Parameters
    ----------
    lcs : pyarrow.Array
        list<struct<mjd, filter, flux, fluxerr, ...>> without nulls, one non-empty, time-sorted
        light curve per object. Features that cannot be computed are NaN.
    n_jobs : int
        Threads for light-curve's ``many``; keep 1 when tasks already run in parallel.
    """
    if lcs.null_count:
        raise ValueError("extract_features needs light curves without nulls")
    band_features = _band_extractor().many(lcs, arrow_fields=ARROW_FIELDS, fill_value=np.nan, n_jobs=n_jobs)
    stats = _per_band_stats(lcs)
    bazin_extractor = _bazin_extractor()
    bazin = bazin_extractor.many(
        _select_bands(lcs, list(BAZIN_BANDS)), arrow_fields=ARROW_FIELDS, fill_value=np.nan, n_jobs=n_jobs
    )
    with np.errstate(invalid="ignore"):
        features = np.concatenate(
            [band_features, _colors(stats), bazin, _bazin_derived(bazin, bazin_extractor.names)], axis=1
        ).astype(np.float32)
    meta = {f"meta_n_obs_{band}": stats["n_obs"][:, i].astype(np.int32) for i, band in enumerate(BANDS)}
    meta |= {f"meta_n_det_{band}": stats["n_det"][:, i].astype(np.int32) for i, band in enumerate(BANDS)}
    return features, meta


@dataclass(frozen=True)
class FeatureTask:
    """Features of one simulation chunk (see crazy_u.tasks for the task interface)."""

    sim_path: str
    output_path: Path
    seed: int

    @property
    def label(self):
        opsim, seed, model, chunk = Path(self.sim_path).parts[-4:]
        return f"features {opsim} / {seed} / {model} / {chunk.removesuffix('.parquet')}"

    def run(self, overwrite=False):
        import nested_pandas as npd
        import pandas as pd

        path = Path(self.output_path)
        if path.exists() and not overwrite:
            return path
        sim = npd.read_parquet(self.sim_path, columns=[*ID_COLUMNS, "lightcurve"])
        lcs = sim["lightcurve"].array.list_array
        lcs = lcs.combine_chunks() if isinstance(lcs, pa.ChunkedArray) else lcs
        # Skip objects without light curves (never observed): null, or empty, lists.
        observed = pc.and_(lcs.is_valid(), pc.greater(pc.list_value_length(lcs), 0))
        observed = observed.fill_null(False)
        keep = observed.to_numpy(zero_copy_only=False)
        lcs = lcs.filter(observed)
        frame = pd.DataFrame({"seed": np.full(int(keep.sum()), self.seed, np.int64)})
        frame = frame.assign(**{name: np.asarray(sim[name])[keep] for name in ID_COLUMNS})
        if len(lcs):
            features, meta = extract_features(lcs)
        else:
            features = np.empty((0, len(feature_names())), np.float32)
            meta = {f"meta_n_{kind}_{band}": np.empty(0, np.int32) for kind in ("obs", "det") for band in BANDS}
        frame = pd.concat([frame, pd.DataFrame(meta), pd.DataFrame(features, columns=feature_names())], axis=1)
        write_parquet_atomic(frame, path)
        logger.info(f"Wrote features of {len(frame)} of {len(sim)} objects (the observed ones) to {path}")
        return path


def make_feature_tasks(sim_dir, features_dir, seed, models=None):
    """One FeatureTask per simulation chunk of one run, optionally only for some models.

    sim_dir and features_dir are the run directories <root>/<opsim>/seed<N> of the light
    curves and the features (see crazy_u.tasks.run_dir); seed goes into the seed column.
    """
    sim_dir, features_dir = Path(sim_dir), Path(features_dir)
    tasks = []
    for sim_path in sorted(sim_dir.glob("*/chunk-*.parquet")):
        relative = sim_path.relative_to(sim_dir)
        if models is not None and relative.parts[0] not in models:
            continue
        tasks.append(FeatureTask(sim_path=str(sim_path), output_path=features_dir / relative, seed=seed))
    return tasks
