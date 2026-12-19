"""Light-curve features of the simulated chunks, with the light-curve package.

One parquet file per run (one OpSim, one seed), with one row group per model:

    <features_dir>/<opsim>/seed<N>.parquet

so that one OpSim's features of all seeds are read from <features_dir>/<opsim>. The run's
manifest (code hash, feature names, versions, the simulation manifest) is stored in the
file's key-value metadata under MANIFEST_KEY. Simulation chunks are read one at a time and
light-curve's ``many`` parallelizes over objects with threads.

Observations with null or NaN time, flux or error are dropped (some models give NaN fluxes
where they are undefined, e.g. the LFBOT engine model long after the burst). Each row is one
simulated object with at least one remaining observation (never observed objects are skipped): ``seed``, ``object_id``, ``model``, ``opsim``, ``is_uv_anomaly`` (``seed`` and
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

import json
import logging
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

# Ceres (light-curve's Bazin fits) logs every failed fit to stderr through glog; failed fits
# are expected (NaN features), so silence it. Must be set before light_curve is imported.
os.environ.setdefault("GLOG_minloglevel", "3")

# Modules whose code determines the feature outputs: their hash goes into the manifest.
FEATURE_MODULES = ("features",)

BANDS = ("u", "g", "r", "i", "z", "y")
COLOR_PAIRS = (("u", "g"), ("g", "r"), ("r", "i"), ("i", "z"), ("z", "y"))
DETECTION_SNR = 5.0
ARROW_FIELDS = {"t": "mjd", "m": "flux", "sigma": "fluxerr", "band": "filter"}
ID_COLUMNS = ("object_id", "model", "opsim", "is_uv_anomaly")
MANIFEST_KEY = b"crazy_u_manifest"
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
    """Bazin fits in each of BANDS with the Ceres solver."""
    import light_curve as licu

    return licu.BazinFit("ceres", bands=list(BANDS))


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


def _per_band_stats(nf):
    """Per-object, per-band statistics as (n_objects, n_bands) arrays, NaN where a band is empty.

    Returns peak and median flux, median flux error, and the numbers of observations and of
    S/N > DETECTION_SNR detections. nf must have a unique index.
    """
    flat = nf["lightcurve"].nest.to_flat(columns=["filter", "flux", "fluxerr"])
    flat = flat.assign(det=flat["flux"] / flat["fluxerr"] > DETECTION_SNR)
    grouped = flat.groupby([flat.index, "filter"]).agg(
        max=("flux", "max"),
        median=("flux", "median"),
        err=("fluxerr", "median"),
        n_obs=("flux", "size"),
        n_det=("det", "sum"),
    )
    stats = {}
    for name in grouped.columns:
        fill = 0 if name.startswith("n_") else np.nan
        table = grouped[name].unstack("filter").reindex(index=nf.index, columns=list(BANDS))
        stats[name] = table.fillna(fill).to_numpy(dtype=float)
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


def extract_features(nf, n_jobs=1):
    """Features of light curves: (n_objects, n_features) float32 and a dict of meta columns.

    Parameters
    ----------
    nf : nested_pandas.NestedFrame
        With a "lightcurve" nested column (mjd, filter, flux, fluxerr, ...): one non-empty,
        time-sorted light curve per row, without null or NaN values, and a unique index.
        Features that cannot be computed are NaN.
    n_jobs : int
        Threads for light-curve's ``many``; -1 for all cores.
    """
    many = {"arrow_fields": ARROW_FIELDS, "fill_value": np.nan, "n_jobs": n_jobs}
    band_features = _band_extractor().many(nf["lightcurve"], **many)  # an arrow column: no copy
    stats = _per_band_stats(nf)
    bazin_extractor = _bazin_extractor()
    bazin = bazin_extractor.many(nf["lightcurve"], **many)
    with np.errstate(invalid="ignore"):
        features = np.concatenate(
            [band_features, _colors(stats), bazin, _bazin_derived(bazin, bazin_extractor.names)], axis=1
        ).astype(np.float32)
    meta = {f"meta_n_obs_{band}": stats["n_obs"][:, i].astype(np.int32) for i, band in enumerate(BANDS)}
    meta |= {f"meta_n_det_{band}": stats["n_det"][:, i].astype(np.int32) for i, band in enumerate(BANDS)}
    return features, meta


def output_schema():
    """Arrow schema of the feature files (with no metadata)."""
    fields = [
        ("seed", pa.int64()),
        ("object_id", pa.int64()),
        ("model", pa.string()),
        ("opsim", pa.string()),
        ("is_uv_anomaly", pa.bool_()),
        *((f"meta_n_{kind}_{band}", pa.int32()) for kind in ("obs", "det") for band in BANDS),
        *((name, pa.float32()) for name in feature_names()),
    ]
    return pa.schema(fields)


def chunk_features(sim_path, seed, n_jobs=-1):
    """Features of one simulation chunk as an arrow table with output_schema().

    Observations with null or NaN values are dropped, and objects without any left (never
    observed, or only invalid points) are skipped.
    """
    import nested_pandas as npd
    import pandas as pd

    sim = npd.read_parquet(sim_path, columns=[*ID_COLUMNS, "lightcurve"])
    # nested-pandas makes light curves emptied by dropna null, so the second dropna skips them.
    sim = sim.dropna(subset=[f"lightcurve.{name}" for name in ("mjd", "filter", "flux", "fluxerr")])
    sim = sim.dropna(subset="lightcurve")
    frame = pd.DataFrame({"seed": np.full(len(sim), seed, np.int64)})
    frame = frame.assign(**{name: sim[name].to_numpy() for name in ID_COLUMNS})
    if len(sim):
        features, meta = extract_features(sim, n_jobs=n_jobs)
        frame = pd.concat([frame, pd.DataFrame(meta), pd.DataFrame(features, columns=feature_names())], axis=1)
        return pa.Table.from_pandas(frame, schema=output_schema(), preserve_index=False)
    return output_schema().empty_table()


def write_run_features(sim_dir, path, seed, manifest, n_jobs=-1):
    """Features of all simulation chunks of one run into one parquet file, a row group per model.

    sim_dir is the run's light-curve directory <root>/<opsim>/seed<N> (crazy_u.tasks.run_dir).
    The file is written to a temporary name and renamed when complete.
    """
    sim_dir, path = Path(sim_dir), Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    schema = output_schema().with_metadata({MANIFEST_KEY: json.dumps(manifest, sort_keys=True)})
    n_objects = n_rows = 0
    with pq.ParquetWriter(tmp, schema) as writer:
        for model_dir in sorted(p for p in sim_dir.iterdir() if p.is_dir()):
            tables = []
            for sim_path in sorted(model_dir.glob("chunk-*.parquet")):
                n_objects += pq.ParquetFile(sim_path).metadata.num_rows
                tables.append(chunk_features(sim_path, seed, n_jobs=n_jobs))
            table = pa.concat_tables(tables) if tables else schema.empty_table()
            writer.write_table(table.replace_schema_metadata(schema.metadata), row_group_size=max(len(table), 1))
            n_rows += len(table)
            logger.info(f"{path}: {model_dir.name}, {len(table)} objects")
    tmp.rename(path)
    logger.info(f"Wrote features of {n_rows} of {n_objects} simulated objects (the observed ones) to {path}")
    return path


def read_manifest(path):
    """The manifest stored in a feature file's metadata, or None."""
    metadata = pq.read_schema(path).metadata or {}
    return json.loads(metadata[MANIFEST_KEY]) if MANIFEST_KEY in metadata else None
