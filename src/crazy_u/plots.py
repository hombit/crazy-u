"""The paper figure: recall of each rare population per OpSim, against the baseline."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from crazy_u.detect import read_bootstrap

CLASS_LABELS = {
    "clagn": "changing-look AGN",
    "ldwarf_flare": "L-dwarf flare",
    "slsn_uv": "SLSN, UV-bright",
    "sn_ia_salt3_early_uv": "SN Ia, early UV",
    "sn_ii_shock_cooling": "SN II, shock cooling",
    "tde_uv": "TDE, UV-bright",
    "unnova": "failed SN",
}


def _short_opsim(name):
    return name.removesuffix("_10yrs").removesuffix("_v5.3.7")


def recall_with_spread(results_dir, metric, baseline=None):
    """(value, sigma) frames of a recall-type metric (higher is better) of classifier results:
    one row per anomaly class, one column per OpSim, baseline first.

    value: for the baseline, the mean over classifier repeats; for the others, OpSim - baseline.
    sigma of a repeat mean: sigma^2 = bootstrap variance of the repeat-averaged metric + variance
    between repeats / n_repeats. The OpSims are independent samples, so for a difference the two
    OpSims' variances add."""
    ranks = pd.concat(
        pd.read_parquet(path).assign(opsim=path.parent.name)
        for path in sorted(Path(results_dir).glob("*/ranks.parquet"))
    )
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


def plot_recall(
    results_dir,
    path,
    metric="recall_at_0.001_normals",
    baseline=None,
    xlabel="recall at 0.1%",
    width=PAPER_WIDTH_IN,
    fontsize=10,
):
    """Dot plot of a recall-type metric, drawn at its printed width: one row per anomaly class;
    the first panel is the baseline value, each further panel OpSim - baseline (positive: more
    of the class found). Bars are +-1 sigma; markers are filled where a difference exceeds 2 sigma."""
    value, sigma = recall_with_spread(results_dir, metric, baseline)
    opsims = list(value.columns)
    classes = sorted(value.index, key=lambda c: value.loc[c, opsims[0]])
    style = {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": fontsize,
        "axes.labelsize": fontsize,
        "axes.titlesize": fontsize,
        "xtick.labelsize": fontsize,
        "ytick.labelsize": fontsize,
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "text.color": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.edgecolor": "black",
    }
    with mpl.rc_context(style):
        fig = Figure(figsize=(width, 0.3 * len(classes) + 1.0))
        axes = fig.subplots(
            1, len(opsims), sharey=True, gridspec_kw={"wspace": 0.06, "width_ratios": [1.15] + [1] * (len(opsims) - 1)}
        )
        y = np.arange(len(classes))
        for c, (ax, opsim) in enumerate(zip(axes, opsims)):
            v = value.loc[classes, opsim].to_numpy(float)
            e = sigma.loc[classes, opsim].to_numpy(float)
            ax.errorbar(v, y, xerr=e, fmt="none", ecolor="black", elinewidth=0.9, capsize=2, capthick=0.9)
            significant = np.abs(v) > 2 * e if c else np.ones(len(v), bool)
            for filled in (False, True):
                m = significant == filled
                ax.plot(
                    v[m],
                    y[m],
                    "o",
                    markersize=4.5,
                    markeredgewidth=0.9,
                    markeredgecolor="black",
                    markerfacecolor="black" if filled else "white",
                    zorder=3,
                )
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
    return path
