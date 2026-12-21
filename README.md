# crazy-u

How the Rubin LSST u-band cadence affects the discovery of rare transients and variables that
differ from ordinary ones mainly in the u band. We simulate light curves with LightCurveLynx on
four v5.3.7 OpSims and measure how well a LightGBM classifier recovers each rare population.

The pipeline is in `src/crazy_u`, the config of the simulations used in the draft note is
`configs/uonly.toml`, and the draft is in `paper/`.

```sh
uv sync --extra dev
uv run pre-commit install                        # ruff check and format on commit
uv run crazy-u-sim prefetch configs/uonly.toml   # download the OpSims
uv run crazy-u-sim run configs/uonly.toml        # simulate; rerun to resume
uv run crazy-u-sim status configs/uonly.toml     # progress
uv run crazy-u-sim features configs/uonly.toml   # light-curve features
uv run crazy-u-sim classifier                    # LightGBM, rare vs ordinary
uv run crazy-u-sim bootstrap output/uonly/detection/lightgbm
uv run crazy-u-sim plot-recall output/uonly/detection/lightgbm paper/figures/recall.pdf
uv run pytest
```
