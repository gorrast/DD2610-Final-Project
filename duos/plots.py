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


def _bases(*frames) -> list[str]:
    """The base models that have pairs in any of the frames (metrics or bootstrap tables), in registry order;
    an analysis may cover a subset of the models."""
    present = set()
    for df in frames:
        rows = df[df["kind"] == "pair"] if "kind" in df else df
        present |= set(rows["base"])
    return [b for b in M.BASES if b in present]


def _figure_legend(fig, axes, ncol, y):
    """One legend for the figure, from every panel (a panel may lack a series)."""
    handles = {}
    for ax in axes:
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    fig.legend(list(handles.values()), list(handles), loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, y),
               fontsize=8)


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


def _scatter(ax, x, y, method, size, label=None):
    """Filled markers with a white ring; the UQ-only Duo is a larger hollow triangle drawn underneath,
    so that it stays visible where it coincides with the Duo (as it often does on AURC and SAC@98)."""
    if method == "duo_uq":
        ax.scatter(x, y, marker=MARKERS[method], s=size * 2.0, facecolors="none", edgecolors=SERIES[method],
                   linewidths=1.3, zorder=2.5, label=label)
    else:
        ax.scatter(x, y, color=SERIES[method], marker=MARKERS[method], s=size, edgecolors="white", linewidths=1.0,
                   zorder=4 if method == "duo" else 3, label=label)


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
    bases = _bases(*data.values())
    fig, axes = plt.subplots(len(data), len(bases), figsize=(3.6 * len(bases), 2.5 * len(data)), squeeze=False)
    for i, (dataset, df) in enumerate(data.items()):
        for j, base in enumerate(bases):
            ax = axes[i][j]
            sub = df[(df["kind"] == "pair") & (df["base"] == base)]
            if sub.empty:  # this base was not analysed on this dataset
                ax.axis("off")
                ax.set_title(f"{DATASET_NAMES[dataset]} - base {SHORT[base]}: not evaluated", loc="left")
                continue
            base_val = df[(df["kind"] == "single") & (df["base"] == base) & (df["method"] == "ts")][metric].iloc[0]
            _base_line(ax, base_val * scale)
            for method in methods:
                s = sub[sub["method"] == method].sort_values("balance")
                ax.plot(s["balance"], s[metric] * scale, color=SERIES[method], linewidth=1.0, alpha=0.6, zorder=2)
                _scatter(ax, s["balance"], s[metric] * scale, method, 36, label=METHOD_NAMES[method])
            _style_balance_axis(ax, sub[sub["method"] == methods[0]])
            ax.set_title(f"{DATASET_NAMES[dataset]} - base {SHORT[base]}", loc="left")
            if j == 0:
                ax.set_ylabel(METRIC_LABELS[metric])
    _figure_legend(fig, axes.flat, len(methods), 1.02)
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
    bases = _bases(boot)
    fig, axes = plt.subplots(len(metrics), len(bases), figsize=(3.6 * len(bases), 2.2 * len(metrics)), squeeze=False)
    for i, metric in enumerate(metrics):
        for j, base in enumerate(bases):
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
    _figure_legend(fig, axes.flat, 3, 1.02)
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
            _scatter(ax, s["balance"], s[metric] * scale, method, 28, label=METHOD_NAMES[method])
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
                      markeredgecolor="white") for m in ("duo", "duo_unweighted")]
    handles.append(Line2D([], [], color=SERIES["duo_uq"], marker=MARKERS["duo_uq"], linestyle="-", linewidth=1.0,
                          markersize=8, markerfacecolor="none", markeredgecolor=SERIES["duo_uq"]))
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
            if s.empty:
                continue
            ax.plot(s["balance"], s["T_ratio"], color=BASE_COLORS[base], linewidth=1.0, alpha=0.6)
            ax.scatter(s["balance"], s["T_ratio"], color=BASE_COLORS[base], marker=marker, s=36,
                       edgecolors="white", linewidths=1.0, zorder=3, label=f"base {SHORT[base]}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.minorticks_off()
        pair_rows = df[(df["kind"] == "pair") & (df["method"] == "duo")]
        lo, hi = min(1.0, pair_rows["T_ratio"].min()), pair_rows["T_ratio"].max()
        yt = [t for t in (0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30) if lo / 1.2 <= t <= hi * 1.2]
        ax.set_yticks(yt)
        ax.set_yticklabels([f"{t:g}" for t in yt])
        xt = [t for t in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0) if pair_rows["balance"].min() / 1.3 <= t <= pair_rows["balance"].max() * 1.3]
        ax.set_xticks(xt)
        ax.set_xticklabels([f"{t:g}" for t in xt])
        ax.set_xlabel("FLOPs balance (sidekick / base)")
        ax.set_title(DATASET_NAMES[dataset], loc="left")
    axes[0][0].set_ylabel("T_large / T_small")
    _figure_legend(fig, axes.flat, 2, 1.04)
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
        xt = [t for t in (0.5, 1, 2, 5, 10, 20, 50) if x.min() / 1.5 <= t <= x.max() * 1.5]
        ax.set_xticks(xt)
        ax.set_xticklabels([f"{t:g}" for t in xt])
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
    outs += [appendix_grid(dataset, base) for base in _bases(_read(dataset))]
    outs += [metric_vs_balance(m) for m in ("acc", "auroc", "aurc", "sac98")]
    outs += [weight_ratio(), size_vs_accuracy()]
    if dataset == "caltech256":
        outs += [p for p in [lpft_curves()] if p is not None]
    return outs


def lpft_curves(keys=None, out: Path | None = None, trial_tables: dict | None = None) -> Path | None:
    """Validation accuracy per FT epoch of every trial (grey), the selected trial highlighted (blue), and
    the best LP accuracy (dashed), one panel per model. Reads results/caltech256/lpft/<model>/trials.csv,
    or the paths in `trial_tables` ({model: path}, e.g. smoke runs); models without a table are left out."""
    import pandas as pd
    from matplotlib.ticker import MaxNLocator

    if trial_tables is None:
        trial_tables = {k: results_dir() / "caltech256" / "lpft" / k / "trials.csv"
                        for k in (keys or list(M.BASES) + list(M.SIDEKICKS))}
    tables = {k: Path(v) for k, v in trial_tables.items() if Path(v).exists() and (keys is None or k in keys)}
    keys = list(tables)
    if not keys:
        return None
    plt = _plt()
    cols = min(4, len(keys))
    rows = (len(keys) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.3 * rows), squeeze=False)
    for ax, key in zip(axes.flat, keys):
        t = pd.read_csv(tables[key])
        ft, lp = t[t["phase"] == "ft"].dropna(subset=["epoch"]), t[t["phase"] == "lp"].dropna(subset=["epoch"])
        sel = ft[ft["selected"].astype(str) == "True"]
        sel_lr = float(sel["lr"].iloc[0]) if len(sel) else None
        for lr, g in ft.groupby("lr"):
            if sel_lr is not None and float(lr) == sel_lr:
                continue
            ax.plot(g["epoch"], g["val_acc"] * 100, color=AXIS, linewidth=1.0, zorder=2)
        if sel_lr is not None:
            g = ft[ft["lr"] == sel_lr]
            ax.plot(g["epoch"], g["val_acc"] * 100, color=SERIES["duo"], linewidth=2.0, zorder=3)
            ax.scatter(sel["epoch"], sel["val_acc"] * 100, color=SERIES["duo"], s=36, edgecolors="white",
                       linewidths=1.0, zorder=4)
            ax.annotate(f"lr {sel_lr:.3g}", (sel["epoch"].iloc[0], sel["val_acc"].iloc[0] * 100), xytext=(0, -12),
                        textcoords="offset points", fontsize=7, color=INK2, ha="center")
        if len(lp):
            _base_line(ax, lp["val_acc"].max() * 100, label=False)
            ax.annotate("LP", xy=(1.0, lp["val_acc"].max() * 100), xycoords=("axes fraction", "data"),
                        xytext=(2, 0), textcoords="offset points", fontsize=7, color=INK, va="center",
                        annotation_clip=False)
        ax.set_title(SHORT.get(key, key), loc="left")
        ax.set_xlabel("FT epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    for r in range(rows):
        axes[r][0].set_ylabel("Val. accuracy (%)")
    fig.suptitle("Caltech 256 fine-tuning: every FT trial (grey), the selected one (blue), best LP (dashed)",
                 x=0.01, ha="left", color=INK, fontsize=9)
    fig.tight_layout()
    out = out or results_dir() / "caltech256" / "figures" / "lpft_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
