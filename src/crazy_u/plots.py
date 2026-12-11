"""Figures of the anomaly-detection results."""

from pathlib import Path

import numpy as np
import pandas as pd

from crazy_u.detect import read_results

# Categorical slots 1-4 (blue, orange, aqua, yellow), validated for colour-vision deficiency;
# three are below 3:1 contrast on white, so boxes also carry an edge in the text colour and
# the legend names every OpSim.
OPSIM_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
TEXT = "#1a1a1a"
TEXT_SECONDARY = "#6b6b6b"
GRID = "#e7e7e7"
# Diverging blue <-> red with a neutral grey midpoint: blue = better than baseline.
DIVERGING = ("#a12a2b", "#ec4647", "#efefef", "#257de0", "#0f4a96")
METRIC_SHORT = {"log10_rank_top1": "top-1", "log10_rank_top5": "top-5", "log10_rank_top5pct": "top-5%"}
METRICS = (
    ("log10_rank_top1", "top-1 anomaly"),
    ("log10_rank_top5", "5th anomaly"),
    ("log10_rank_top5pct", "anomaly at 5% of the class"),
)


def _short_opsim(name):
    return name.removesuffix("_10yrs").removesuffix("_v5.3.7")


def best_ranks(results):
    """The best (smallest) log10 rank over forests (n_subsamples values), per OpSim, anomaly
    class and metric, and the n_subsamples giving it: a frame indexed by (anomaly_class,
    metric) with columns (opsim, "value"/"n_subsamples")."""
    metrics = [metric for metric, _ in METRICS]
    long = results.melt(id_vars=["opsim", "anomaly_class", "n_subsamples"], value_vars=metrics, var_name="metric")
    long = long.dropna(subset=["value"])
    best = long.loc[long.groupby(["anomaly_class", "metric", "opsim"])["value"].idxmin()]
    wide = best.pivot(index=["anomaly_class", "metric"], columns="opsim", values=["value", "n_subsamples"])
    order = pd.MultiIndex.from_product([sorted(results["anomaly_class"].unique()), metrics])
    return wide.swaplevel(axis=1).reindex(order)


def opsim_differences(results, baseline):
    """baseline - OpSim of the best log10 ranks (positive: found earlier than on baseline);
    a frame indexed by (anomaly_class, metric) with one column per OpSim."""
    best = best_ranks(results).xs("value", axis=1, level=1)
    return best.rsub(best[baseline], axis=0)


def plot_opsim_heatmap(results_dir, path, baseline=None, metric="log10_rank_top5", title=None):
    """Heatmap of baseline - OpSim best log10 rank of one metric (best over the forests of each
    OpSim): rows anomaly classes, columns OpSims. Positive (blue): found earlier than on
    baseline."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    results = read_results(results_dir)
    opsims = sorted(results["opsim"].unique())
    baseline = baseline or next(o for o in opsims if o.startswith("baseline"))
    opsims = [baseline] + [o for o in opsims if o != baseline]
    diff = opsim_differences(results, baseline)[opsims].xs(metric, level=1)
    delta = diff.to_numpy(dtype=float)
    vmax = max(float(np.nanmax(np.abs(delta))), 0.1)
    cmap = LinearSegmentedColormap.from_list("red_blue", DIVERGING)
    labels = list(diff.index)

    fig, ax = plt.subplots(figsize=(1.9 * len(opsims) + 3.0, 0.45 * len(diff) + 1.8))
    image = ax.imshow(delta, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    for (r, c), value in np.ndenumerate(delta):
        if c == 0 or np.isnan(value):
            continue
        ink = "#ffffff" if abs(value) > 0.6 * vmax else TEXT
        ax.text(c, r, f"{value:+.2f}", ha="center", va="center", fontsize=7, color=ink)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8, color=TEXT)
    ax.set_xticks(range(len(opsims)))
    ax.set_xticklabels(opsims, rotation=90, fontsize=8, color=TEXT)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.03)
    bar.set_label("log10 rank: baseline - OpSim  (positive: found earlier)", fontsize=8, color=TEXT)
    bar.ax.tick_params(labelsize=8, colors=TEXT_SECONDARY)
    bar.outline.set_visible(False)
    what = {"log10_rank_top1": "the top anomaly", "log10_rank_top5": "the 5th anomaly",
            "log10_rank_top5pct": "the anomaly at 5% of the class"}[metric]
    ax.set_title(title or f"Rank of {what} among normal objects, IsolationForest:\n"
                 f"log10 rank on baseline - on each OpSim (positive: found earlier)", fontsize=9, color=TEXT)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def read_settings_any(results_dir):
    """Settings of one result file of the directory (all OpSims share them)."""
    from crazy_u.detect import read_settings

    return read_settings(next(Path(results_dir).glob("*/ranks.parquet")))
