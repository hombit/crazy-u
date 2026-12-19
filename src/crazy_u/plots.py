"""Figures of the anomaly-detection results."""

from pathlib import Path

import numpy as np
import pandas as pd

from crazy_u.detect import read_bootstrap, read_results

# Categorical slots 1-4 (blue, orange, aqua, yellow), validated for colour-vision deficiency;
# three are below 3:1 contrast on white, so boxes also carry an edge in the text colour and
# the legend names every OpSim.
OPSIM_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
TEXT = "#1a1a1a"
TEXT_SECONDARY = "#6b6b6b"
GRID = "#e7e7e7"
# Diverging blue <-> red with a neutral grey midpoint: blue = better than baseline.
DIVERGING = ("#a12a2b", "#ec4647", "#efefef", "#257de0", "#0f4a96")
METRIC_SHORT = {"log10_rank_top1": "top-1", "log10_rank_top5": "top-5", "log10_rank_top10": "top-10"}
METRICS = (
    ("log10_rank_top1", "top-1 anomaly"),
    ("log10_rank_top5", "5th anomaly"),
    ("log10_rank_top10", "10th anomaly"),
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


def bootstrap_spread(bootstrap, baseline):
    """Bootstrap standard deviations, indexed by (anomaly_class, metric) with one column per
    OpSim: of baseline - OpSim of the best log10 ranks for the OpSims, and of the best log10
    rank itself for the baseline. The best forest is taken within each replicate (and classifier
    repeat, which adds the training noise to the spread); replicates of
    different OpSims are independent samples, so pairing them by number is arbitrary."""
    metrics = [metric for metric, _ in METRICS]
    if "repeat" not in bootstrap:
        bootstrap = bootstrap.assign(repeat=0)
    long = bootstrap.melt(id_vars=["replicate", "repeat", "opsim", "anomaly_class", "n_subsamples"],
                          value_vars=metrics, var_name="metric")
    # Best forest per replicate and repeat; replicates and repeats together give the spread.
    best = long.groupby(["anomaly_class", "metric", "opsim", "replicate", "repeat"])["value"].min()
    best = best.unstack("opsim")
    diff = best.rsub(best[baseline], axis=0)
    diff[baseline] = best[baseline]
    return diff.groupby(level=["anomaly_class", "metric"]).std()


METRIC_K = {"log10_rank_top1": lambda n: 1, "log10_rank_top5": lambda n: 5, "log10_rank_top10": lambda n: 10}


def random_p_value(rank, k, n_anomalies, n_normal):
    """P(the k-th anomaly is at rank <= rank) in a random ordering of the normals and anomalies:
    the hypergeometric probability of at least k anomalies among the first rank objects."""
    from scipy.stats import hypergeom

    return hypergeom.sf(k - 1, n_normal + n_anomalies, n_anomalies, rank)


def plot_opsim_heatmap(results_dir, path, baseline=None, metric="log10_rank_top10", title=None, alpha=0.01):
    """Heatmap of baseline - OpSim best log10 rank of one metric (best over the forests of each
    OpSim): rows anomaly classes, columns OpSims. Positive (blue): found earlier than on
    baseline.

    In each row the best OpSim (all of them, if tied) is framed when its rank is significantly
    better than a random ordering: p < alpha / (forests per OpSim x OpSims), a Bonferroni
    correction for taking the best forest and the best OpSim.
    """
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

    fig, ax = plt.subplots(figsize=(1.9 * len(opsims) + 3.0, 0.4 * len(diff) + (1.8 if title is None else 0.8)))
    image = ax.imshow(delta, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    bootstrap = read_bootstrap(results_dir)
    sigma = None if bootstrap is None else bootstrap_spread(bootstrap, baseline)[opsims].xs(metric, level=1)

    def pm(r, c):
        return "" if sigma is None else f"\u00b1{sigma.iloc[r, c]:.2f}"

    # Baseline column: its own log10 rank, the rank, and the expected rank of a random ranking.
    best = best_ranks(results).xs("value", axis=1, level=1)[baseline].xs(metric, level=1)
    sizes = results[results["opsim"] == baseline].groupby("anomaly_class")[["n_anomalies", "n_normal"]].first()
    for r, anomaly_class in enumerate(diff.index):
        value = best[anomaly_class]
        if np.isnan(value):
            continue
        n, n_normal = sizes.loc[anomaly_class]
        k = METRIC_K[metric](n)
        random_rank = k * (n_normal + n) / (n + 1)
        # log10(rank / k): 0 for a perfect ranking (the k anomalies before every normal object).
        ax.text(0, r, f"{value - np.log10(k):.2f}{pm(r, 0)}  ({10 ** value:.0f}; random {random_rank:.0f})",
                ha="center", va="center",
                fontsize=7, color=TEXT)
    for (r, c), value in np.ndenumerate(delta):
        if c == 0 or np.isnan(value):
            continue
        ink = "#ffffff" if abs(value) > 0.6 * vmax else TEXT
        # Bold: the difference is more than twice its bootstrap standard deviation.
        bold = sigma is not None and round(abs(value), 2) > 0 and abs(value) > 2 * sigma.iloc[r, c]
        ax.text(c, r, f"{value:+.2f}{pm(r, c)}", ha="center", va="center", fontsize=7, color=ink,
                fontweight="bold" if bold else "normal")
    # Frame the best OpSim of each row when it beats a random ordering significantly.
    all_best = best_ranks(results).xs("value", axis=1, level=1)[opsims].xs(metric, level=1)
    n_trials = results.groupby("opsim")["n_subsamples"].nunique().max() * len(opsims)
    for r, anomaly_class in enumerate(diff.index):
        row = all_best.loc[anomaly_class].to_numpy(dtype=float)
        if np.all(np.isnan(row)):
            continue
        for c in np.flatnonzero(np.isclose(row, np.nanmin(row))):
            sub = results[(results["opsim"] == opsims[c]) & (results["anomaly_class"] == anomaly_class)].iloc[0]
            n, n_normal = int(sub["n_anomalies"]), int(sub["n_normal"])
            rank = int(np.ceil(10 ** row[c]))  # tied ranks can be fractional
            if random_p_value(rank, METRIC_K[metric](n), n, n_normal) < alpha / n_trials:
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor=TEXT, linewidth=2.5))
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8, color=TEXT)
    ax.set_xticks(range(len(opsims)))
    ax.set_xticklabels([_short_opsim(o) for o in opsims], fontsize=8, color=TEXT)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.03)
    bar.set_label("log10 rank: baseline - OpSim  (positive: found earlier)", fontsize=8, color=TEXT)
    bar.ax.tick_params(labelsize=8, colors=TEXT_SECONDARY)
    bar.outline.set_visible(False)
    what = {"log10_rank_top1": "the top anomaly", "log10_rank_top5": "the 5th anomaly",
            "log10_rank_top10": "the 10th anomaly"}[metric]
    method = read_settings_any(results_dir).get("method", "").split()[0] or "detection"
    ax.set_title(title if title is not None else f"Rank of {what} among normal objects, {method}:\n"
                 f"baseline: log10(rank / k), 0 = perfect; other OpSims: log10 rank on baseline - on the OpSim "
                 f"(positive: found earlier)\nframed: best OpSim, "
                 f"better than random at p < {alpha:g}/{n_trials}"
                 + ("" if sigma is None else f"; \u00b1 bootstrap SD ({bootstrap['replicate'].nunique()} "
                    f"replicates{_repeats(bootstrap)}), bold: |difference| > 2 SD"), fontsize=9, color=TEXT)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _repeats(bootstrap):
    n = bootstrap["repeat"].nunique() if "repeat" in bootstrap else 1
    return f" x {n} cross-validation repeats" if n > 1 else ""


def read_settings_any(results_dir):
    """Settings of one result file of the directory (all OpSims share them)."""
    from crazy_u.detect import read_settings

    return read_settings(next(Path(results_dir).glob("*/ranks.parquet")))


CLASS_LABELS = {
    "clagn": "changing-look AGN",
    "ldwarf_flare": "L-dwarf flare",
    "slsn_uv": "SLSN, UV-bright",
    "sn_ia_salt3_early_uv": "SN Ia, early UV",
    "sn_ii_shock_cooling": "SN II, shock cooling",
    "tde_uv": "TDE, UV-bright",
    "unnova": "failed SN",
}
FEATURE_SET_MARKERS = ("o", "s", "^", "D")


def plot_feature_sets(results_dirs, labels, path, baseline=None, metric="log10_rank_top10", title=None):
    """Dot plot comparing feature sets (e.g. all bands, no u, no u and g): one row per anomaly
    class; the first panel is log10(rank / k) on baseline, each further panel baseline - OpSim
    log10 rank for one OpSim (positive: found earlier). Bars are +-1 bootstrap SD; markers are
    filled where a difference exceeds 2 SD."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    sets = []
    for results_dir in results_dirs:
        results = read_results(results_dir)
        opsims = sorted(results["opsim"].unique())
        base = baseline or next(o for o in opsims if o.startswith("baseline"))
        opsims = [base] + [o for o in opsims if o != base]
        best = best_ranks(results).xs("value", axis=1, level=1)[opsims].xs(metric, level=1)
        sizes = results[results["opsim"] == base].groupby("anomaly_class")["n_anomalies"].first()
        k = np.log10([METRIC_K[metric](n) for n in sizes.reindex(best.index)])
        value = best.rsub(best[base], axis=0)
        value[base] = best[base] - k
        bootstrap = read_bootstrap(results_dir)
        sigma = (bootstrap_spread(bootstrap, base)[opsims].xs(metric, level=1).reindex(best.index)
                 if bootstrap is not None else value * np.nan)
        sets.append((value, sigma))
    opsims = list(sets[0][0].columns)
    classes = sorted(sets[0][0].index, key=lambda c: CLASS_LABELS.get(c, c).lower(), reverse=True)

    fig, axes = plt.subplots(1, len(opsims), figsize=(1.75 * len(opsims) + 1.4, 0.36 * len(classes) + 1.1),
                             sharey=True, gridspec_kw={"wspace": 0.08})
    offsets = (np.arange(len(sets)) - (len(sets) - 1) / 2) * 0.24
    for c, (ax, opsim) in enumerate(zip(axes, opsims)):
        for s, (value, sigma) in enumerate(sets):
            v = value.loc[classes, opsim].to_numpy(float)
            e = sigma.loc[classes, opsim].to_numpy(float)
            y = np.arange(len(classes)) + offsets[s]
            color = OPSIM_COLORS[s]
            ax.errorbar(v, y, xerr=e, fmt="none", ecolor=color, elinewidth=1.2, capsize=0)
            significant = (np.abs(v) > 2 * e) & (np.round(np.abs(v), 2) > 0) if c else np.zeros(len(v), bool)
            for filled in (False, True):
                m = significant == filled
                ax.scatter(v[m], y[m], marker=FEATURE_SET_MARKERS[s], s=22, zorder=3, linewidths=1.0,
                           edgecolors=color, facecolors=color if filled else "white")
        ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.8, zorder=0)
        for r in range(len(classes)):
            if r % 2 == 0:
                ax.axhspan(r - 0.5, r + 0.5, color="#f6f6f6", zorder=-1, linewidth=0)
        ax.set_title(("baseline:\nlog10(rank / k)" if c == 0 else
                      f"{_short_opsim(opsim)}:\nbaseline − OpSim"), fontsize=8, color=TEXT)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7, colors=TEXT_SECONDARY, length=2)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_ylim(-0.6, len(classes) - 0.4)
    lim = max(0.25, max(float(np.nanmax(np.abs(v.iloc[:, 1:].to_numpy(float)) + s.iloc[:, 1:].to_numpy(float)))
                        for v, s in sets)) * 1.08
    for ax in axes[1:]:
        ax.set_xlim(-lim, lim)
    axes[0].set_xlim(-0.15, max(float(np.nanmax(v.iloc[:, 0] + s.iloc[:, 0])) for v, s in sets) * 1.08)
    axes[0].set_yticks(range(len(classes)))
    axes[0].set_yticklabels([CLASS_LABELS.get(c, c) for c in classes], fontsize=8, color=TEXT)
    handles = [Line2D([], [], marker=FEATURE_SET_MARKERS[s], color=OPSIM_COLORS[s], markerfacecolor=OPSIM_COLORS[s],
                      linestyle="-", linewidth=1.2, markersize=5, label=label) for s, label in enumerate(labels)]
    fig.legend(handles=handles, loc="upper center", ncol=len(labels), frameon=False, fontsize=8,
               bbox_to_anchor=(0.55, 0.02))
    if title:
        fig.suptitle(title, fontsize=9, color=TEXT)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def recall_with_spread(results_dir, metric, baseline=None):
    """Recall-type metric (higher is better) per anomaly class: (value, sigma) frames with one
    column per OpSim, baseline first. value: the baseline's mean over classifier repeats, and
    OpSim - baseline for the others. sigma: of the repeat mean, from the bootstrap (replicates
    of the repeat-averaged metric) and the scatter between repeats added in quadrature,
    sigma^2 = sd_boot^2 + sd_repeats^2 / n_repeats; OpSims are independent samples."""
    ranks = pd.concat(pd.read_parquet(path).assign(opsim=path.parent.name)
                      for path in sorted(Path(results_dir).glob("*/ranks.parquet")))
    opsims = sorted(ranks["opsim"].unique())
    base = baseline or next(o for o in opsims if o.startswith("baseline"))
    opsims = [base] + [o for o in opsims if o != base]
    per_repeat = ranks.groupby(["anomaly_class", "opsim"])[metric]
    mean = per_repeat.mean().unstack("opsim")[opsims]
    repeat_var = (per_repeat.var(ddof=1) / per_repeat.count()).fillna(0.0).unstack("opsim")[opsims]
    boot = read_bootstrap(results_dir).groupby(["anomaly_class", "opsim", "replicate"])[metric].mean()
    boot_var = boot.groupby(level=["anomaly_class", "opsim"]).var().unstack("opsim")[opsims]
    var = boot_var + repeat_var
    value = mean.sub(mean[base], axis=0)
    value[base] = mean[base]
    sigma = np.sqrt(var.add(var[base], axis=0))
    sigma[base] = np.sqrt(var[base])
    return value, sigma


PAPER_WIDTH_IN = 7.1  # AASTeX 7 text width (513 pt): figures are drawn at their printed size


def plot_recall(results_dir, path, metric="recall_at_0.001_normals", baseline=None, xlabel="recall",
                width=PAPER_WIDTH_IN, fontsize=10):
    """Dot plot of a recall-type metric, drawn at its printed width: one row per anomaly class;
    the first panel is the baseline value, each further panel OpSim - baseline (positive: more
    of the class found). Bars are +-1 sigma; markers are filled where a difference exceeds 2 sigma."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    value, sigma = recall_with_spread(results_dir, metric, baseline)
    opsims = list(value.columns)
    classes = sorted(value.index, key=lambda c: value.loc[c, opsims[0]])
    style = {"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
             "mathtext.fontset": "stix", "font.size": fontsize, "axes.labelsize": fontsize,
             "axes.titlesize": fontsize, "xtick.labelsize": fontsize, "ytick.labelsize": fontsize,
             "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
             "xtick.top": True, "ytick.right": True, "text.color": "black", "axes.labelcolor": "black",
             "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black"}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, len(opsims), figsize=(width, 0.3 * len(classes) + 1.0), sharey=True,
                                 gridspec_kw={"wspace": 0.06, "width_ratios": [1.15] + [1] * (len(opsims) - 1)})
        y = np.arange(len(classes))
        for c, (ax, opsim) in enumerate(zip(axes, opsims)):
            v = value.loc[classes, opsim].to_numpy(float)
            e = sigma.loc[classes, opsim].to_numpy(float)
            ax.errorbar(v, y, xerr=e, fmt="none", ecolor="black", elinewidth=0.9, capsize=2, capthick=0.9)
            significant = np.abs(v) > 2 * e if c else np.ones(len(v), bool)
            for filled in (False, True):
                m = significant == filled
                ax.plot(v[m], y[m], "o", markersize=4.5, markeredgewidth=0.9, markeredgecolor="black",
                        markerfacecolor="black" if filled else "white", zorder=3)
            ax.axvline(0, color="black", linewidth=0.6, linestyle="--", zorder=0)
            ax.set_title("baseline" if c == 0 else _short_opsim(opsim).replace("_timing_bands", ""), pad=4)
            ax.set_ylim(-0.6, len(classes) - 0.4)
            ax.tick_params(axis="y", length=0)
        lim = float(np.nanmax(np.abs(value.iloc[:, 1:].to_numpy(float)) + sigma.iloc[:, 1:].to_numpy(float))) * 1.15
        step = 0.02 if lim > 0.025 else 0.01
        for ax in axes[1:]:
            ax.set_xlim(-lim, lim)
            ax.set_xticks(np.arange(-np.floor(lim / step), np.floor(lim / step) + 1) * step)
            ax.set_xlabel(r"$\Delta$ recall")
        axes[0].set_xlim(-0.04, 0.8)
        axes[0].set_xticks([0.0, 0.2, 0.4, 0.6])
        axes[0].set_xlabel(xlabel)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels([CLASS_LABELS.get(c, c) for c in classes])
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return path
