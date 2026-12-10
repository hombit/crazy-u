"""Figures of the anomaly-detection results."""

from pathlib import Path

import numpy as np

from crazy_u.detect import read_results

# Categorical slots 1-4 (blue, orange, aqua, yellow), validated for colour-vision deficiency;
# three are below 3:1 contrast on white, so boxes also carry an edge in the text colour and
# the legend names every OpSim.
OPSIM_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
TEXT = "#1a1a1a"
TEXT_SECONDARY = "#6b6b6b"
GRID = "#e7e7e7"
METRICS = (
    ("log10_rank_top1", "top-1 anomaly"),
    ("log10_rank_top5", "5th anomaly"),
    ("log10_rank_top5pct", "anomaly at 5% of the class"),
)


def _short_opsim(name):
    return name.removesuffix("_10yrs").removesuffix("_v5.3.7")


def plot_rank_metrics(results_dir, path, title=None):
    """One panel per metric: log10(rank) per anomaly class, per OpSim (a box over forest seeds,
    or a marker for a single forest).

    Lower is better (the anomaly is found earlier); the dotted line per class marks the
    expected rank of the same anomaly in a random ranking.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    results = read_results(results_dir)
    classes = sorted(results["anomaly_class"].unique())
    opsims = sorted(results["opsim"].unique())
    width = 0.8 / len(opsims)
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(1.25 * len(classes) + 1.5, 3.0 * len(METRICS)), sharex=True)
    for ax, (metric, label) in zip(axes, METRICS):
        for j, anomaly_class in enumerate(classes):
            sub = results[results["anomaly_class"] == anomaly_class]
            for i, opsim in enumerate(opsims):
                values = sub.loc[sub["opsim"] == opsim, metric].dropna().to_numpy()
                if not len(values):
                    continue
                x = j - 0.4 + width * (i + 0.5)
                if len(values) == 1:  # a single forest: a marker, not a degenerate box
                    ax.plot([x], values, marker="o", markersize=8, color=OPSIM_COLORS[i % 4],
                            markeredgecolor=TEXT, markeredgewidth=0.6, linestyle="none")
                    continue
                box = ax.boxplot(values, positions=[x], widths=width * 0.8,
                                 patch_artist=True, showfliers=False, whis=(5, 95))
                for patch in box["boxes"]:
                    patch.set(facecolor=OPSIM_COLORS[i % 4], edgecolor=TEXT, linewidth=0.6)
                for part in ("whiskers", "caps", "medians"):
                    for line in box[part]:
                        line.set(color=TEXT, linewidth=0.8)
            # Random ranking: the k-th of n anomalies among n_normal + n objects.
            n, n_normal = sub["n_anomalies"].median(), sub["n_normal"].median()
            k = {"log10_rank_top1": 1, "log10_rank_top5": 5, "log10_rank_top5pct": max(1, np.ceil(0.05 * n))}[metric]
            ax.hlines(np.log10(k * (n_normal + n) / (n + 1)), j - 0.45, j + 0.45, color=TEXT_SECONDARY,
                      linestyle=(0, (1, 2)), linewidth=1.2)
        ax.set_ylabel(f"log10 rank of\n{label}", color=TEXT, fontsize=9)
        ax.grid(True, axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(GRID)
    axes[-1].set_xticks(range(len(classes)))
    axes[-1].set_xticklabels(classes, rotation=30, ha="right", color=TEXT, fontsize=8)
    handles = [Patch(facecolor=OPSIM_COLORS[i % 4], edgecolor=TEXT, linewidth=0.6, label=_short_opsim(o))
               for i, o in enumerate(opsims)]
    handles.append(plt.Line2D([], [], color=TEXT_SECONDARY, linestyle=(0, (1, 2)), label="random ranking"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    if title:
        fig.suptitle(title, y=1.03, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
