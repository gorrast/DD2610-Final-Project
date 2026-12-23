"""Figures comparable with the paper's, drawn from the committed result tables.

The look copies the paper's own figures `[P Fig. 2-6, 10, 11-14]`, read from the rendered pages (S17):
serif type, boxed square-ish panels, a linear FLOPs-balance axis from 0 to 1 with dotted guides every
0.25, unconnected round markers with a thin white edge ("Duo: Ours" salmon, "Duo: Unweighted"
lavender, "Duo: UQ Only" mint, the last two lighter), the base model as a red dashed line, its name in
a corner of the panel, "<Dataset> <Metric> <arrow>" titles and a framed legend under each row. The
paper does not say how its figures were drawn; the colours are matched by eye to the rendered pages
[GAP G29]. Figures with no paper analogue (bootstrap differences, LP-FT curves) use the same style.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import models as M
from .env import results_dir
from .paper_reference import DISPLAY_SCALE

# Colours matched by eye to the rendered pages of the paper [P Fig. 3-6, 11-14] [GAP G29]
SERIES = {"duo": "#fc8d62", "duo_unweighted": "#8da0cb", "duo_uq": "#66c2a5"}
ALPHA = {"duo": 0.85, "duo_unweighted": 0.45, "duo_uq": 0.5}
BASE_RED = "#d62728"
# [P Fig. 10 (left)]: one light colour per base model
BASE_COLORS = {"convnext_base": "#a1c9f4", M.VIT_KEY: "#ff9f9b"}
# [P Fig. 2]: one light colour per model family
FAMILY_COLORS = {"ResNet": "#d0bbff", "ConvNeXt": "#fab0e4", "ViT": "#e8e36a"}
INK, INK2, GRID, AXIS = "#000000", "#666666", "#b0b0b0", "#c2c2c2"
METHOD_NAMES = {"duo": "Duo: Ours", "duo_unweighted": "Duo: Unweighted", "duo_uq": "Duo: UQ Only",
                "ts": "Base Model"}
METRIC_TITLES = {"acc": "Acc ↑", "auroc": "AUROC ↑", "aurc": "AURC ↓", "sac98": "SAC@98 ↑",
                 "nll": "NLL ↓", "brier": "Brier ↓", "ece": "ECE ↓"}
METRIC_NAMES = {"acc": "Acc", "auroc": "AUROC", "aurc": "AURC", "sac98": "SAC@98", "nll": "NLL", "brier": "Brier",
                "ece": "ECE"}
HIGHER_IS_BETTER = {"acc", "auroc", "sac98"}
# the paper's Figs 3-6 and 11-14: Acc/NLL/ECE/Brier against the Unweighted Duo, AUROC/AURC/SAC against UQ-only
METHODS_FOR = {"acc": ("duo_unweighted", "duo"), "nll": ("duo_unweighted", "duo"), "ece": ("duo_unweighted", "duo"),
               "brier": ("duo_unweighted", "duo"), "auroc": ("duo_uq", "duo"), "aurc": ("duo_uq", "duo"),
               "sac98": ("duo_uq", "duo")}
DATASET_NAMES = {"imagenet": "ImageNet", "imagenetv2": "ImageNet V2", "caltech256": "Caltech 256"}
SHORT = {"resnet10t": "R10T", "resnet18": "R18", "resnet50": "R50", "resnet101": "R101", "resnet152": "R152",
         "resnet200d": "R200D", "convnext_base": "ConvNext-B", M.VIT_KEY: "ViT-B Clip",
         M.VIT_RUNNER_UP_KEY: "ViT-B Clip (2nd)"}
PANEL = (2.05, 1.75)  # inches per panel
DPI = 200


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.edgecolor": INK, "axes.linewidth": 0.8, "axes.labelcolor": INK,
        "axes.titlecolor": INK, "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "axes.grid": False, "legend.frameon": True,
        "legend.edgecolor": "#cccccc", "legend.fancybox": True, "figure.dpi": DPI, "savefig.dpi": DPI,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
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


def _evaluated(datasets) -> dict:
    return {d: _read(d) for d in datasets if (results_dir() / d / "metrics.csv").exists()}


def _legend_handles(methods, base_line=True):
    from matplotlib.lines import Line2D

    methods = sorted(methods, key=lambda m: m != "duo")  # the paper lists "Duo: Ours" first
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=4.5, markerfacecolor=SERIES[m],
                      markeredgecolor="white", markeredgewidth=0.5, alpha=max(ALPHA[m], 0.6)) for m in methods]
    labels = [METHOD_NAMES[m] for m in methods]
    if base_line:
        handles.append(Line2D([], [], color=BASE_RED, linestyle="--", linewidth=1.2))
        labels.append(METHOD_NAMES["ts"])
    return handles, labels


def _balance_axis(ax):
    """[P Fig. 3-6]: linear balance axis 0..1, dotted guides at the tick marks, no horizontal grid."""
    ax.set_xlim(-0.07, 1.04)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1"])
    for x in (0, 0.25, 0.5, 0.75):
        ax.axvline(x, color=GRID, linestyle=":", linewidth=0.7, zorder=0)
    ax.set_xlabel("FLOPs Balance", labelpad=1.5)
    from matplotlib.ticker import MaxNLocator

    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=3))
    ax.tick_params(pad=1.5)


def _base_name(ax, base, metric):
    """The base model's name in the corner away from the base line, as in the paper's panels."""
    top = metric not in HIGHER_IS_BETTER
    ax.text(0.98, 0.97 if top else 0.03, SHORT[base], transform=ax.transAxes, ha="right",
            va="top" if top else "bottom", fontsize=6.3, zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.8))


def _dots(ax, x, y, method, size=22):
    ax.scatter(x, y, s=size, color=SERIES[method], alpha=ALPHA[method], edgecolors="white", linewidths=0.5,
               zorder=4 if method == "duo" else 3)


def _panel(ax, df, dataset, base, metric, methods=None):
    """One panel of Figs 3-6 / 11-14: the Duos of one base model on one dataset, against FLOPs balance."""
    scale = DISPLAY_SCALE[metric]
    sub = df[(df["kind"] == "pair") & (df["base"] == base)]
    ax.set_title(f"{DATASET_NAMES[dataset]} {METRIC_TITLES[metric]}", pad=3)
    if sub.empty:  # this base was not analysed on this dataset
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.5, 0.5, f"{SHORT[base]}:\nnot evaluated", transform=ax.transAxes, ha="center", va="center",
                color=INK2, fontsize=6.5)
        return
    base_val = df[(df["kind"] == "single") & (df["base"] == base) & (df["method"] == "ts")][metric].iloc[0]
    ax.axhline(base_val * scale, color=BASE_RED, linestyle="--", linewidth=1.2, zorder=2)
    for method in methods or METHODS_FOR[metric]:
        s = sub[sub["method"] == method]
        if s[metric].notna().any():
            _dots(ax, s["balance"], s[metric] * scale, method)
    _balance_axis(ax)
    _base_name(ax, base, metric)


def _scale_note(metric):
    scale = DISPLAY_SCALE[metric]
    return None if scale == 1 else f"{METRIC_NAMES[metric]} scaled by {scale:g} for legibility."


def metric_vs_balance(metric: str, datasets=("imagenet", "imagenetv2", "caltech256"), methods=None,
                      out: Path | None = None) -> Path:
    """Analogue of Figs 3-6 [P Fig. 3-6]: one metric against FLOPs balance, one panel per dataset (columns)
    and base model (rows), one legend underneath."""
    plt = _plt()
    methods = methods or METHODS_FOR[metric]
    data = _evaluated(datasets)
    bases = _bases(*data.values())
    fig, axes = plt.subplots(len(bases), len(data), figsize=(PANEL[0] * len(data), PANEL[1] * len(bases) + 0.35),
                             squeeze=False)
    for i, base in enumerate(bases):
        for j, (dataset, df) in enumerate(data.items()):
            _panel(axes[i][j], df, dataset, base, metric, methods)
    fig.subplots_adjust(wspace=0.32, hspace=0.62, bottom=0.30 / (PANEL[1] * len(bases) + 0.35) + 0.12)
    fig.legend(*_legend_handles(methods), loc="lower center", ncol=len(methods) + 1, bbox_to_anchor=(0.5, -0.01),
               handletextpad=0.4, columnspacing=1.6)
    out = out or results_dir() / "figures" / f"fig_{metric}_vs_balance.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def appendix_grid(base: str, datasets=("imagenet", "imagenetv2", "caltech256"), out: Path | None = None) -> Path:
    """Analogue of the App. G figures [P Fig. 11-14]: every metric (rows) on every dataset (columns) for one
    base model, a legend and a scale note under each row."""
    plt = _plt()
    data = _evaluated(datasets)
    metrics = ("acc", "nll", "ece", "brier", "auroc", "aurc", "sac98")
    row_h = PANEL[1] + 0.3
    fig = plt.figure(figsize=(PANEL[0] * len(data) + 0.3, row_h * len(metrics)))
    for sf, metric in zip(fig.subfigures(len(metrics), 1), metrics):
        axes = sf.subplots(1, len(data), squeeze=False)[0]
        for ax, (dataset, df) in zip(axes, data.items()):
            _panel(ax, df, dataset, base, metric)
        sf.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.27, wspace=0.34)
        sf.legend(*_legend_handles(METHODS_FOR[metric]), loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0),
                  handletextpad=0.4, columnspacing=1.6)
        note = _scale_note(metric)
        if note:
            sf.text(0.985, 0.035, note, ha="right", va="bottom", fontsize=5, color="#888888")
    out = out or results_dir() / "figures" / f"appendix_{base}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def differences(dataset: str, metrics=("acc", "auroc", "aurc", "sac98"), out: Path | None = None) -> Path:
    """No paper analogue: each Duo minus the temperature-scaled base, with paired-bootstrap 95% intervals,
    in the style of the paper's figures."""
    import pandas as pd

    plt = _plt()
    boot = pd.read_csv(results_dir() / dataset / "bootstrap.csv")
    df = _read(dataset)
    bases = _bases(boot)
    fig, axes = plt.subplots(len(bases), len(metrics), figsize=(PANEL[0] * len(metrics), PANEL[1] * len(bases) + 0.35),
                             squeeze=False)
    for i, base in enumerate(bases):
        bal = df[(df["kind"] == "pair") & (df["base"] == base)][["sidekick", "balance"]].drop_duplicates()
        for j, metric in enumerate(metrics):
            ax = axes[i][j]
            ax.axhline(0, color=BASE_RED, linestyle="--", linewidth=1.2, zorder=2)
            sub = boot[(boot["base"] == base) & (boot["metric"] == metric)].merge(bal, on="sidekick")
            methods = [m for m in ("duo_unweighted", "duo_uq", "duo") if m in set(sub["method"])]
            offsets = {"duo_unweighted": -0.018, "duo_uq": 0.018, "duo": 0.0}
            for method in methods:
                s = sub[sub["method"] == method]
                y = s["diff"] * DISPLAY_SCALE[metric]
                err = np.vstack([y - s["ci_low"] * DISPLAY_SCALE[metric], s["ci_high"] * DISPLAY_SCALE[metric] - y])
                ax.errorbar(s["balance"] + offsets[method], y, yerr=err, fmt="none", ecolor=SERIES[method],
                            elinewidth=0.9, alpha=min(1.0, ALPHA[method] + 0.2), zorder=3)
                _dots(ax, s["balance"] + offsets[method], y, method, size=18)
            _balance_axis(ax)
            ax.set_title(f"{DATASET_NAMES[dataset]} Δ{METRIC_TITLES[metric]}", pad=3)
            _base_name(ax, base, metric)
    fig.subplots_adjust(wspace=0.34, hspace=0.62, bottom=0.30 / (PANEL[1] * len(bases) + 0.35) + 0.12)
    handles, labels = _legend_handles(("duo_unweighted", "duo_uq", "duo"), base_line=False)
    from matplotlib.lines import Line2D

    handles.append(Line2D([], [], color=BASE_RED, linestyle="--", linewidth=1.2))
    labels.append("Base Model (difference 0); bars: 95% bootstrap CI")
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01), handletextpad=0.4,
               columnspacing=1.6)
    out = out or results_dir() / dataset / "figures" / "differences_vs_base.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def relative_improvement(df, base: str, metric: str = "acc"):
    """% of the base model's remaining error removed by the Duo: (err_base - err_duo) / err_base * 100.
    The paper's Fig. 10 colour scale is "Relative Improvement on Accuracy" without a definition; Fig. 1
    plots "relative improvements toward perfect scores", which this follows [P Fig. 1, 10] [GAP G30]."""
    base_val = df[(df["kind"] == "single") & (df["base"] == base) & (df["method"] == "ts")][metric].iloc[0]
    s = df[(df["kind"] == "pair") & (df["base"] == base) & (df["method"] == "duo")]
    return s, (s[metric] - base_val) / (1.0 - base_val) * 100


def weight_ratio(dataset: str = "caltech256", out: Path | None = None) -> Path | None:
    """Analogue of Fig. 10 [P Fig. 10]: (left) the learned T_large / T_small against FLOPs balance, one colour
    per base model; (right) the same points coloured by the relative improvement on accuracy."""
    if not (results_dir() / dataset / "metrics.csv").exists():
        return None
    plt = _plt()
    df = _read(dataset)
    bases = _bases(df)
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [1.45, 1]})
    for base in bases:
        s = df[(df["kind"] == "pair") & (df["base"] == base) & (df["method"] == "duo")]
        left.scatter(s["balance"], s["T_ratio"], s=24, color=BASE_COLORS[base], edgecolors="white", linewidths=0.5,
                     label=SHORT[base], zorder=3)
    left.axhline(1.0, color="#777777", linestyle="--", linewidth=1.0, label="Equal weighting", zorder=2)
    ymax = max(df.loc[(df["kind"] == "pair") & (df["method"] == "duo"), "T_ratio"].max() * 1.15, 3.0)
    left.set_ylim(0, ymax)
    left.set_xlim(-0.05, 1.02)
    left.text(0.5, 1.0 + 0.09 * ymax, r"Higher $T_{\rm large}$ (more weight to $f_{\rm large}$)", ha="center",
              color="#888888", fontsize=6.5, zorder=1)
    left.text(0.5, 1.0 - 0.09 * ymax, r"Higher $T_{\rm small}$ (more weight to $f_{\rm small}$)", ha="center",
              va="top", color="#888888", fontsize=6.5, zorder=1)
    left.set_title(f"Asymmetric Duos' Learned Weighting on {dataset}", pad=4)
    left.set_xlabel("FLOPs Balance")
    left.set_ylabel(r"Temperature Ratio $T_{\rm large}/T_{\rm small}$")
    left.legend(loc="upper right")

    xs, ys, cs = [], [], []
    for base in bases:
        s, rel = relative_improvement(df, base)
        xs += list(s["balance"])
        ys += list(s["T_ratio"])
        cs += list(rel)
    vmax = max(5.0, float(np.ceil(max(cs) / 5) * 5))
    sc = right.scatter(xs, ys, c=np.clip(cs, 0, None), cmap="GnBu_r", vmin=0, vmax=vmax, s=24, edgecolors="white",
                       linewidths=0.4, zorder=3)
    cb = fig.colorbar(sc, ax=right, extend="min" if min(cs) < 0 else "neither")
    cb.set_label("Relative Improvement on Accuracy", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    right.set_ylim(0, ymax)
    right.set_xlim(-0.05, 1.02)
    right.set_xticks([0, 0.25, 0.5, 0.75])
    right.set_xticklabels(["0.00", "0.25", "0.50", "0.75"])
    right.set_xlabel("FLOPs Balance")
    right.set_ylabel(r"Temperature Ratio $T_{\rm large}/T_{\rm small}$")
    fig.tight_layout(w_pad=1.5)
    name = "fig10_weight_ratio.png" if dataset == "caltech256" else f"fig10_weight_ratio_{dataset}.png"
    out = out or results_dir() / "figures" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def _family(key: str) -> str:
    return "ConvNeXt" if key.startswith("convnext") else "ViT" if key.startswith("vit") else "ResNet"


def _params(dataset: str) -> dict:
    """Parameter counts with this dataset's head, from the committed fvcore table (results/setup/flops.csv)."""
    import pandas as pd

    path = results_dir() / "setup" / "flops.csv"
    if not path.exists():
        return {}
    f = pd.read_csv(path)
    classes = 257 if dataset == "caltech256" else 1000
    f = f[f["num_classes"] == classes]
    return dict(zip(f["model"], f["params"]))


def size_vs_accuracy(datasets=("imagenet", "imagenetv2", "caltech256"), out: Path | None = None) -> Path:
    """Analogue of Fig. 2 [P Fig. 2]: accuracy of the eight models against FLOPs (log scale), coloured by
    model family and sized by parameter count."""
    plt = _plt()
    from matplotlib.lines import Line2D

    data = _evaluated(datasets)
    fig, axes = plt.subplots(1, len(data), figsize=(PANEL[0] * len(data), PANEL[1] + 0.55), squeeze=False)
    size = lambda p: 6 + 0.9 * p / 1e6  # noqa: E731  marker area from parameter count
    for ax, (dataset, df) in zip(axes[0], data.items()):
        s = df[(df["kind"] == "single") & (df["method"] == "raw")].sort_values("gflops")
        params = _params(dataset)
        for key, g, acc in zip(s["base"], s["gflops"], s["acc"]):
            ax.scatter(g, acc * 100, s=size(params.get(key, 25e6)), color=FAMILY_COLORS[_family(key)],
                       edgecolors="white", linewidths=0.5, zorder=3)
        ax.set_xscale("log")
        ax.margins(x=0.12, y=0.12)
        ax.grid(True, which="major", color="#dddddd", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        xt = [t for t in (0.1, 1, 10, 100) if s["gflops"].min() / 3 <= t <= s["gflops"].max() * 3]
        ax.set_xticks(xt)
        ax.set_xticklabels([f"{t:g}" for t in xt])
        ax.set_xlabel(r"FLOPs ($10^9$)")
        ax.set_title(f"{DATASET_NAMES[dataset]} Acc ↑", pad=3)
        from matplotlib.ticker import MaxNLocator

        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    fig.subplots_adjust(wspace=0.3, bottom=0.33)
    fams = [f for f in FAMILY_COLORS if any(_family(k) == f for d in data.values() for k in d["base"])]
    fh = [Line2D([], [], linestyle="none", marker="o", markersize=4, markerfacecolor=FAMILY_COLORS[f],
                 markeredgecolor="white") for f in fams]
    sizes = (20, 50, 90)
    sh = [Line2D([], [], linestyle="none", marker="o", markersize=np.sqrt(size(p * 1e6)), markerfacecolor="#444444",
                 markeredgecolor="white") for p in sizes]
    fig.legend(fh, fams, loc="lower left", ncol=len(fams), bbox_to_anchor=(0.08, 0.0), handletextpad=0.3)
    fig.legend(sh, [str(p) for p in sizes], loc="lower right", ncol=len(sizes), bbox_to_anchor=(0.97, 0.0),
               title=r"Parameter Count ($10^6$)", title_fontsize=6, handletextpad=0.3)
    out = out or results_dir() / "figures" / "fig2_size_vs_accuracy.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def make_figures(dataset: str) -> list[Path]:
    """Per-dataset figures, then the cross-dataset ones from whatever datasets are evaluated."""
    outs = [differences(dataset)]
    bases = _bases(*_evaluated(("imagenet", "imagenetv2", "caltech256")).values())
    outs += [appendix_grid(base) for base in bases]
    outs += [metric_vs_balance(m) for m in ("acc", "auroc", "aurc", "sac98")]
    outs += [p for p in (weight_ratio("caltech256"), weight_ratio("imagenet")) if p is not None]
    outs += [size_vs_accuracy()]
    if dataset == "caltech256":
        outs += [p for p in [lpft_curves()] if p is not None]
    return outs


def lpft_curves(keys=None, out: Path | None = None, trial_tables: dict | None = None) -> Path | None:
    """Validation accuracy per FT epoch of every trial (grey), the selected trial highlighted, and the best
    LP accuracy (red dashed), one panel per model. Reads results/caltech256/lpft/<model>/trials.csv, or the
    paths in `trial_tables` ({model: path}, e.g. smoke runs); models without a table are left out."""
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
    fig, axes = plt.subplots(rows, cols, figsize=(PANEL[0] * cols, (PANEL[1] + 0.2) * rows + 0.3), squeeze=False)
    sel_color = SERIES["duo"]
    for ax, key in zip(axes.flat, keys):
        t = pd.read_csv(tables[key])
        ft, lp = t[t["phase"] == "ft"].dropna(subset=["epoch"]), t[t["phase"] == "lp"].dropna(subset=["epoch"])
        sel = ft[ft["selected"].astype(str) == "True"]
        sel_lr = float(sel["lr"].iloc[0]) if len(sel) else None
        for lr, g in ft.groupby("lr"):
            if sel_lr is not None and float(lr) == sel_lr:
                continue
            ax.plot(g["epoch"], g["val_acc"] * 100, color=AXIS, linewidth=0.9, zorder=2)
        if sel_lr is not None:
            g = ft[ft["lr"] == sel_lr]
            ax.plot(g["epoch"], g["val_acc"] * 100, color=sel_color, linewidth=1.6, zorder=3)
            ax.scatter(sel["epoch"], sel["val_acc"] * 100, color=sel_color, s=22, edgecolors="white",
                       linewidths=0.5, zorder=4)
            ax.annotate(f"lr {sel_lr:.3g}", (sel["epoch"].iloc[0], sel["val_acc"].iloc[0] * 100), xytext=(-3, -11),
                        textcoords="offset points", fontsize=6, color=INK2, ha="right")
        if len(lp):
            ax.axhline(lp["val_acc"].max() * 100, color=BASE_RED, linestyle="--", linewidth=1.1, zorder=1)
        ax.set_title(f"{SHORT.get(key, key)} Val. Acc ↑", pad=3)
        ax.set_xlabel("FT Epoch", labelpad=1.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=AXIS, linewidth=0.9), Line2D([], [], color=sel_color, linewidth=1.6),
               Line2D([], [], color=BASE_RED, linestyle="--", linewidth=1.1)]
    fig.subplots_adjust(wspace=0.32, hspace=0.6, bottom=0.3 / ((PANEL[1] + 0.2) * rows + 0.3) + 0.1)
    fig.legend(handles, ["FT trial", "Selected FT trial", "Best LP"], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.01))
    out = out or results_dir() / "caltech256" / "figures" / "lpft_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
