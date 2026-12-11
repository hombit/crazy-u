# crazy-u

Simulations of transients and variables that look anomalous in the Rubin u band, run with
LightCurveLynx on four v5.3.7 OpSims: `baseline`, `delay_roll`, `three_stripes_kr` and
`double_stripes_timing_bands`.

- `literature_review_uv_u_band.md`: literature review, with Δu and u-change timescales.
- `model_reuse.md`: which redback / MOSFiT / LightCurveLynx models cover which phenomenon.
- `report/index.html`: the two combined as an HTML report.

## Running

```sh
uv sync --extra dask --extra dev
uv run crazy-u-sim list-models
uv run crazy-u-sim prefetch configs/local.toml   # download the OpSims into opsim_dir
uv run crazy-u-sim run configs/local.toml        # loky, local processes
uv run crazy-u-sim run configs/slurm.toml        # joblib -> dask -> dask-jobqueue
uv run pytest
```

Work is split into tasks of one (model, OpSim, chunk) each. Each task writes its own
`<output_dir>/<opsim>/seed<N>/<model>/chunk-NNNNN.parquet` with `model`, `opsim`, `chunk` and
unique `object_id` columns. Seeds depend only on (seed, model, OpSim, chunk), so results
do not depend on scheduling. Re-running skips finished chunks, so a killed job is resumed
by running the same command again. Failed tasks are logged, and the command exits non-zero.

Outputs of different stages never share a directory: light curves go to
`output/lightcurves/`, features to `output/features/`, detection results to
`output/detection/`, logs to `output/logs/`. OpSim is the top level because all analysis
compares OpSims; runs with different seeds are complementary samples of the same
populations, so `output/features/<opsim>/` holds everything one OpSim's experiments need.

```
uv run crazy-u-sim features configs/local_6h.toml   # output/features/<opsim>/seed<N>.parquet
uv run crazy-u-sim isoforest                        # output/detection/isoforest/<opsim>/ranks.parquet
uv run crazy-u-sim classifier                       # output/detection/lightgbm/<opsim>/ranks.parquet
uv run crazy-u-sim plot-detection output/detection/isoforest   # also output/detection/lightgbm
```

Features (`src/crazy_u/features.py`): light-curve's per-band variability features, asinh
colours and Bazin fits in all bands, computed with `many` on the nested Arrow column, one
file per OpSim and seed with a row group per model; null/NaN observations are dropped and
never-observed objects skipped. Detection (`src/crazy_u/detect.py`): IsolationForests
trained on the normal classes only, separately for each OpSim, one per `n_subsamples` on a
log2 grid (64 ... 65536; 5000 trees, seed 0, pickled), scored on the normals plus each
anomaly class; the metrics are log10 ranks of the top-1, 5th and 5%-of-class anomaly. The
figure compares the best rank over the forests of each OpSim with baseline's for the
anomaly at 5% of the class (`baseline - OpSim`, positive: found earlier; baseline column:
log10(rank / k), 0 = perfect) and frames the best OpSim when it beats a random ordering
(hypergeometric p, Bonferroni-corrected). `classifier` is the supervised counterpart:
LightGBM (or `--model random_forest`), normal vs one anomaly class, unbalanced, scored out of
fold (5-fold), with the same metrics and figure.

Each `<opsim>/seed<N>` run directory has a `manifest.json` with a hash of the `crazy_u` sources, the seed,
the chunk size and the per-model counts. A run refuses to resume into a directory made by
other code or settings, so outputs of old and new models never mix silently: use a new
`output_dir`, `--overwrite`, or `--force-resume`. Adding models to a config is allowed.

Counts are set per model in the config (`num_samples` per OpSim); rates only shape the
redshift distributions, which stop at a per-class `zmax` where u is still detectable. UV
twins without their own `num_samples` get `run.twin_fraction` (default 1%) of their
parent's. For stellar flares `num_samples` counts drawn flares: only those with a visit
within ±1 d of the peak are kept.

Distributed runs need `opsim_dir` and `output_dir` on a shared filesystem. Run `prefetch`
once beforehand. Workers must be single-threaded (`cores == processes` in dask-jobqueue),
because LightCurveLynx models are not thread-safe.

UV/IGM SED effects live in `src/crazy_u/effects.py`:
- `add_rest_uv_mag_effect(model, delta_mag, uv_phase_start=..., uv_phase_end=...)`: multiplies the SED by 10^(−0.4 Δm) blueward of a rest-frame cutoff (Balmer limit 3646 Å by default, or Lyα), optionally only within a rest-frame phase window. It handles redback models, which redshift internally, by converting observed λ and t with z and t0.
- `MadauIGMEffect()`: Madau (1995) mean Lyman-series forest absorption, with zero transmission below the Lyman limit, applied in the observer frame.

Add models in `src/crazy_u/models.py` with `@register_model(name, rate_class=..., twin_of=..., **simulate_kwargs)`. The
current priors are placeholders.
