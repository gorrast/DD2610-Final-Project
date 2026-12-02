"""Figures comparable with the paper's, drawn from the committed result tables.

Colours and mark specs follow the default palette of the `dataviz` skill (light mode; static PNG for
the report, so there is no hover layer; the CSV tables next to each figure are the table view).
Scatter forms use at most three categorical slots, and every series also has its own marker shape.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import models as M
from .env import results_dir
from .paper_reference import DISPLAY_SCALE

# dataviz default palette, light mode
SERIES = {"duo": "#257de0", "duo_unweighted": "#f47230", "duo_uq": "#00b894"}  # slots 1-3
BASE_COLORS = {"convnext_base": "#257de0", M.VIT_KEY: "#f47230"}  # slots 1-2
MARKERS = {"duo": "o", "duo_unweighted": "s", "duo_uq": "^"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
METHOD_NAMES = {"duo": "Asymmetric Duo (learned weights)", "duo_unweighted": "Unweighted Duo",
                "duo_uq": "UQ-only Duo", "ts": "Base model + temperature scaling"}
METRIC_LABELS = {
    "acc": "Accuracy (%)", "auroc": "AUROC (%)", "aurc": "AURC (x100, lower is better)", "sac98": "SAC@98 (%)",
    "nll": "NLL (x10, lower is better)", "brier": "Brier (x1e5, lower is better)", "ece": "ECE (%, lower is better)",
}
DATASET_NAMES = {"imagenet": "ImageNet", "imagenetv2": "ImageNet V2", "caltech256": "Caltech 256"}
SHORT = {"resnet10t": "R10T", "resnet18": "R18", "resnet50": "R50", "resnet101": "R101", "resnet152": "R152",
         "resnet200d": "R200D", "convnext_base": "ConvNeXt-B", M.VIT_KEY: "ViT-B/16", M.VIT_RUNNER_UP_KEY: "ViT-B/16 (2nd)"}
DPI = 150


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 9,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "figure.dpi": DPI,
        "savefig.dpi": DPI, "savefig.bbox": "tight",
    })
    return plt


def _read(dataset: str):
    import pandas as pd

    return pd.read_csv(results_dir() / dataset / "metrics.csv")


def _style_balance_axis(ax, sub):
    ax.set_xscale("log")
    ticks = sorted(sub["balance"].unique())
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.2f}" for t in ticks], rotation=0, fontsize=7)
    ax.minorticks_off()
    from matplotlib.ticker import NullFormatter, NullLocator

    top = ax.secondary_xaxis("top")
    top.xaxis.set_minor_locator(NullLocator())
    top.xaxis.set_minor_formatter(NullFormatter())
    names = sub.drop_duplicates("sidekick").sort_values("balance")
    top.set_xticks(list(names["balance"]))
    top.set_xticklabels([SHORT.get(s, s) for s in names["sidekick"]], fontsize=7, color=INK2)
    top.tick_params(length=0)
    top.spines["top"].set_visible(False)
    ax.set_xlabel("FLOPs balance (sidekick / base)")


def _base_line(ax, value, label=True):
    ax.axhline(value, color=INK, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    if label:
        ax.annotate("base", xy=(1.0, value), xycoords=("axes fraction", "data"), xytext=(2, 0),
                    textcoords="offset points", color=INK, fontsize=7, va="center", annotation_clip=False)


def metric_vs_balance(metric: str, datasets=("imagenet", "imagenetv2", "caltech256"), methods=None,
                      out: Path | None = None) -> Path:
    """Analogue of Figs 3-6: one metric against FLOPs balance, rows = datasets, columns = bases."""
    plt = _plt()
    scale = DISPLAY_SCALE[metric]
    methods = methods or (("duo", "duo_unweighted") if metric == "acc" else ("duo", "duo_unweighted", "duo_uq"))
    data = {d: _read(d) for d in datasets if (results_dir() / d / "metrics.csv").exists()}
    fig, axes = plt.subplots(len(data), len(M.BASES), figsize=(7.2, 2.5 * len(data)), squeeze=False)
    for i, (dataset, df) in enumerate(data.items()):
        for j, base in enumerate(M.BASES):
            ax = axes[i][j]
            sub = df[(df["kind"] == "pair") & (df["base"] == base)]
            base_val = df[(df["kind"] == "single") & (df["base"] == base) & (df["method"] == "ts")][metric].iloc[0]
            _base_line(ax, base_val * scale)
            for method in methods:
                s = sub[sub["method"] == method].sort_values("balance")
                ax.plot(s["balance"], s[metric] * scale, color=SERIES[method], linewidth=1.0, alpha=0.6, zorder=2)
                ax.scatter(s["balance"], s[metric] * scale, color=SERIES[method], marker=MARKERS[method], s=36,
                           edgecolors="white", linewidths=1.0, zorder=3, label=METHOD_NAMES[method])
            _style_balance_axis(ax, sub[sub["method"] == methods[0]])
            ax.set_title(f"{DATASET_NAMES[dataset]} - base {SHORT[base]}", loc="left")
            if j == 0:
                ax.set_ylabel(METRIC_LABELS[metric])
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(methods), bbox_to_anchor=(0.5, 1.02), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = out or results_dir() / "figures" / f"fig_{metric}_vs_balance.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def differences(dataset: str, metrics=("acc", "auroc", "aurc", "sac98"), out: Path | None = None) -> Path:
    """Method minus temperature-scaled base, with paired-bootstrap 95% intervals."""
    import pandas as pd

    plt = _plt()
    boot = pd.read_csv(results_dir() / dataset / "bootstrap.csv")
    df = _read(dataset)
    fig, axes = plt.subplots(len(metrics), len(M.BASES), figsize=(7.2, 2.2 * len(metrics)), squeeze=False)
    for i, metric in enumerate(metrics):
        for j, base in enumerate(M.BASES):
            ax = axes[i][j]
            ax.axhline(0, color=INK, linewidth=1.0, zorder=1)
            sub = boot[(boot["base"] == base) & (boot["metric"] == metric)]
            bal = df[(df["kind"] == "pair") & (df["base"] == base)][["sidekick", "balance"]].drop_duplicates()
            sub = sub.merge(bal, on="sidekick")
            methods = [m for m in ("duo", "duo_unweighted", "duo_uq") if m in set(sub["method"])]
            offsets = {m: f for m, f in zip(methods, (0.96, 1.0, 1.04))}
            for method in methods:
                s = sub[sub["method"] == method].sort_values("balance")
                x = s["balance"] * offsets[method]
                y = s["diff"] * DISPLAY_SCALE[metric]
                err = np.vstack([y - s["ci_low"] * DISPLAY_SCALE[metric], s["ci_high"] * DISPLAY_SCALE[metric] - y])
                ax.errorbar(x, y, yerr=err, fmt=MARKERS[method], color=SERIES[method], markersize=5,
                            markeredgecolor="white", markeredgewidth=0.8, elinewidth=1.0, capsize=0,
                            label=METHOD_NAMES[method], zorder=3)
            _style_balance_axis(ax, bal)
            if i == 0:
                ax.set_title(f"{DATASET_NAMES[dataset]} - base {SHORT[base]}", loc="left")
            if j == 0:
                ax.set_ylabel("delta " + METRIC_LABELS[metric].split(" (")[0])
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = out or results_dir() / dataset / "figures" / "differences_vs_base.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def appendix_grid(dataset: str, base: str, out: Path | None = None) -> Path:
    """Analogue of the App. G grids: every metric against FLOPs balance for one base model."""
    plt = _plt()
    df = _read(dataset)
    metrics = ("acc", "nll", "ece", "brier", "auroc", "aurc", "sac98")
    fig, axes = plt.subplots(2, 4, figsize=(10, 4.8))
    sub = df[(df["kind"] == "pair") & (df["base"] == base)]
    for ax, metric in zip(axes.flat, metrics):
        scale = DISPLAY_SCALE[metric]
        base_val = df[(df["kind"] == "single") & (df["base"] == base) & (df["method"] == "ts")][metric].iloc[0]
        _base_line(ax, base_val * scale, label=False)
        for method in ("duo", "duo_unweighted", "duo_uq"):
            s = sub[sub["method"] == method].sort_values("balance")
            if s[metric].isna().all() or (metric == "acc" and method == "duo_uq"):
                continue
            ax.plot(s["balance"], s[metric] * scale, color=SERIES[method], linewidth=1.0, alpha=0.6)
            ax.scatter(s["balance"], s[metric] * scale, color=SERIES[method], marker=MARKERS[method], s=28,
                       edgecolors="white", linewidths=0.8, zorder=3, label=METHOD_NAMES[method])
        ax.set_xscale("log")
        ax.minorticks_off()
        ticks = sorted(sub["balance"].unique())
        ax.set_xticks(ticks)
        ax.set_xticklabels([SHORT[s] for s in sub.drop_duplicates("sidekick").sort_values("balance")["sidekick"]],
                           rotation=45, fontsize=6)
        ax.set_title(METRIC_LABELS[metric], loc="left", fontsize=8)
    from matplotlib.lines import Line2D

    axes.flat[-1].axis("off")
    handles = [Line2D([], [], color=SERIES[m], marker=MARKERS[m], linestyle="-", linewidth=1.0, markersize=6,
                      markeredgecolor="white") for m in ("duo", "duo_unweighted", "duo_uq")]
    handles.append(Line2D([], [], color=INK, linewidth=1.0, linestyle=(0, (4, 3))))
    labels = [METHOD_NAMES[m] for m in ("duo", "duo_unweighted", "duo_uq")] + [METHOD_NAMES["ts"]]
    axes.flat[-1].legend(handles, labels, loc="center", fontsize=7)
    fig.suptitle(f"{DATASET_NAMES[dataset]} - base {SHORT[base]} (x axis: sidekick, ordered by FLOPs balance)",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout()
    out = out or results_dir() / dataset / "figures" / f"grid_{base}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def weight_ratio(datasets=("imagenet", "caltech256"), out: Path | None = None) -> Path:
    """Analogue of Fig. 10: learned T_large / T_small against FLOPs balance."""
    plt = _plt()
    data = {d: _read(d) for d in datasets if (results_dir() / d / "metrics.csv").exists()}
    fig, axes = plt.subplots(1, len(data), figsize=(3.6 * len(data), 2.8), squeeze=False)
    for ax, (dataset, df) in zip(axes[0], data.items()):
        ax.axhline(1.0, color=INK, linewidth=1.0, linestyle=(0, (4, 3)))
        for base, marker in zip(M.BASES, ("o", "s")):
            s = df[(df["kind"] == "pair") & (df["base"] == base) & (df["method"] == "duo")].sort_values("balance")
            ax.plot(s["balance"], s["T_ratio"], color=BASE_COLORS[base], linewidth=1.0, alpha=0.6)
            ax.scatter(s["balance"], s["T_ratio"], color=BASE_COLORS[base], marker=marker, s=36,
                       edgecolors="white", linewidths=1.0, zorder=3, label=f"base {SHORT[base]}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_xlabel("FLOPs balance (sidekick / base)")
        ax.set_title(DATASET_NAMES[dataset], loc="left")
    axes[0][0].set_ylabel("T_large / T_small")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = out or results_dir() / "figures" / "fig10_weight_ratio.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def size_vs_accuracy(datasets=("imagenet", "imagenetv2", "caltech256"), out: Path | None = None) -> Path:
    """Analogue of Fig. 2: accuracy of the eight models against their FLOPs (one series per panel)."""
    plt = _plt()
    data = {d: _read(d) for d in datasets if (results_dir() / d / "metrics.csv").exists()}
    fig, axes = plt.subplots(1, len(data), figsize=(3.4 * len(data), 3.0), squeeze=False)
    for ax, (dataset, df) in zip(axes[0], data.items()):
        s = df[(df["kind"] == "single") & (df["method"] == "raw")].sort_values("gflops")
        x, y = s["gflops"].to_numpy(), s["acc"].to_numpy() * 100
        ax.scatter(x, y, color=SERIES["duo"], s=36, edgecolors="white", linewidths=1.0, zorder=3)
        for xi, yi, key in zip(x, y, s["base"]):
            ax.annotate(SHORT.get(key, key), (xi, yi), xytext=(4, -3), textcoords="offset points", fontsize=7,
                        color=INK2)
        r = np.corrcoef(np.log(x), y)[0, 1]
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_title(f"{DATASET_NAMES[dataset]} (r = {r:.2f} vs log FLOPs)", loc="left")
        ax.set_xlabel("GFLOPs (fvcore, 224 x 224)")
    axes[0][0].set_ylabel("Accuracy (%)")
    fig.tight_layout()
    out = out or results_dir() / "figures" / "fig2_size_vs_accuracy.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def make_figures(dataset: str) -> list[Path]:
    """Per-dataset figures, then the cross-dataset ones from whatever datasets are evaluated."""
    outs = [differences(dataset)]
    outs += [appendix_grid(dataset, base) for base in M.BASES]
    outs += [metric_vs_balance(m) for m in ("acc", "auroc", "aurc", "sac98")]
    outs += [weight_ratio(), size_vs_accuracy()]
    return outs
