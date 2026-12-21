# crazy-u

Simulations of rare transients and variables with distinctive u-band light curves, run with
LightCurveLynx on four v5.3.7 OpSims: `baseline`, `delay_roll`, `three_stripes_kr` and
`double_stripes_timing_bands`. The RNAAS note is in `paper/`.

- `literature_review_uv_u_band.md`: literature review, with Δu and u-change timescales.
- `model_reuse.md`: which redback / MOSFiT / LightCurveLynx models cover which phenomenon.
- `report/index.html`: the two combined as an HTML report.
- `report_plan/index.html`: the simulation plan written before the runs.

Terms: ordinary populations have `is_uv_anomaly = False` and are called "normal" in column
names. Rare populations are twins of an ordinary model (`twin_of`), called "anomaly classes"
in column names.

## Running

```sh
uv sync --extra dev
uv run crazy-u-sim list-models
uv run crazy-u-sim prefetch configs/uonly.toml   # download the OpSims into opsim_dir
uv run crazy-u-sim run configs/uonly.toml        # simulate (loky, local processes)
uv run crazy-u-sim status configs/uonly.toml --watch 10   # progress, from another terminal
uv run crazy-u-sim features configs/uonly.toml   # output/uonly/features/<opsim>/seed<N>.parquet
uv run crazy-u-sim classifier                   # output/uonly/detection/lightgbm/<opsim>/
uv run crazy-u-sim bootstrap output/uonly/detection/lightgbm
uv run crazy-u-sim plot-recall output/uonly/detection/lightgbm paper/figures/recall.pdf
uv run pytest
```

`configs/uonly.toml` is the paper's run. On Delta it ran as two single-node Slurm jobs of two
OpSims each, with `opsims = [...]` in the config. The detection commands, `classifier` and
the side experiments `isoforest` (IsolationForests trained on the ordinary objects) and
`aadforest` (active anomaly detection with a simulated expert), read `output/uonly/features`
and write `output/uonly/detection/<method>` unless `--features-dir` and `--output-dir` say
otherwise.

Work is split into tasks of one (model, OpSim, chunk) each. Each task writes its own
`<output_dir>/<opsim>/seed<N>/<model>/chunk-NNNNN.parquet` with `model`, `opsim`, `chunk` and
unique `object_id` columns. Seeds depend only on (seed, model, OpSim, chunk), so results
do not depend on scheduling. Re-running skips finished chunks, so a killed job is resumed
by running the same command again. Failed tasks are logged, and the command exits non-zero.
With `pair_twins`, a twin chunk draws its parameters with its parent chunk's seed and its noise
with its own. For the twins built on the parent's model (`sn_ia_salt3_early_uv`, `tde_uv`,
`slsn_uv`, `clagn`), object i is then the parent's object i with the UV change. The other
twins (`sn_ii_shock_cooling`, `unnova`, `ldwarf_flare`) are other models and only share the
seed.

Seeds: simulation chunks from (`run.seed`, model, OpSim, chunk); classifier repeat r uses
random state r; bootstrap replicates from `--seed` and the OpSim name. The tests pin a few
simulated values (`tests/test_pipeline.py::test_simulation_regression`), so a change in what
the simulation produces fails them.

Each `<opsim>/seed<N>` run directory has a `manifest.json` with a hash of the simulation
sources, the seed, the chunk sizes and the per-model counts. A run refuses to resume into a
directory made by other code or settings: use a new `output_dir`, `--overwrite`, or
`--force-resume`.

Counts are set per model in the config (`num_samples` per OpSim). Rates only shape the
redshift distributions, which stop at a per-class `zmax` where u is still detectable. UV
twins without their own `num_samples` get `run.twin_fraction` of their parent's count. For
stellar flares, `num_samples` counts drawn flares: only those with a visit within ±1 d of
the peak are kept.

Features (`src/crazy_u/features.py`): light-curve's per-band variability statistics, colours
and Bazin fits, from the fluxes of all observations. Detection (`src/crazy_u/detect.py`):
for each OpSim and rare population, a LightGBM classifier scores every object out of fold
(5-fold, repeated); the figure of merit is the recall at a budget of ordinary objects, with
bootstrap uncertainties (`bootstrap`). Every detection method writes the same
`<opsim>/ranks.parquet` and `<opsim>/scores.parquet` files.

UV/IGM effects live in `src/crazy_u/effects.py`: `add_rest_uv_mag_effect` (a magnitude change
at rest-frame wavelengths observed only in u, or blueward of a rest-frame cutoff, within a
phase window), `ObsBandStepEffect` (a temporary step in one observer-frame band, for the
changing-look AGN) and `MadauIGMEffect` (Madau 1995 mean IGM absorption). Add models in
`src/crazy_u/models.py` with `@register_model(name, rate_class=..., twin_of=..., **simulate_kwargs)`.
