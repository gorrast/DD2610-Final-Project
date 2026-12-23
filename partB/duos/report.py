"""Tables of `docs/reproduction-report.md`, generated from the committed result files.

The report holds blocks delimited by `<!-- BEGIN name -->` and `<!-- END name -->`; `refresh()`
replaces the text between them with the table of that name, so every number in the report comes
from `results/` and can be regenerated with `python -m duos report`.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np

from . import models as M
from .env import REPO_ROOT, read_json, results_dir

DATASET_NAMES = {"imagenet": "ImageNet", "imagenetv2": "ImageNet V2", "caltech256": "Caltech 256"}
SHORT = {"resnet10t": "ResNet-10T", "resnet18": "ResNet-18", "resnet50": "ResNet-50", "resnet101": "ResNet-101",
         "resnet152": "ResNet-152", "resnet200d": "ResNet-200D", "convnext_base": "ConvNeXt-B",
         M.VIT_KEY: "ViT-B/16 CLIP", M.VIT_RUNNER_UP_KEY: "ViT-B/16 CLIP (G9 runner-up)"}
# Report units: percent for accuracy, AUROC, SAC@98, ECE; AURC x 100; NLL as is; Brier x 1e5 (mean over classes)
UNIT = {"acc": 100.0, "auroc": 100.0, "sac98": 100.0, "ece": 100.0, "aurc": 100.0, "nll": 1.0, "brier": 1e5}
FMT = {"acc": "{:.2f}", "auroc": "{:.2f}", "sac98": "{:.1f}", "ece": "{:.2f}", "aurc": "{:.2f}", "nll": "{:.3f}",
       "brier": "{:.1f}"}
HEAD = {"acc": "Acc %", "auroc": "AUROC %", "aurc": "AURC x100", "sac98": "SAC@98 %", "nll": "NLL",
        "brier": "Brier x1e5", "ece": "ECE %"}


def _csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _fmt(metric: str, x: float, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    v = x * UNIT[metric]
    s = FMT[metric].format(v)
    return ("+" + s if signed and v >= 0 else s).replace("+-", "-")


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


# ----------------------------------------------------------------------------------------------
# Setup tables


def models_table() -> str:
    from .pipeline import flops_table

    flops = flops_table()
    check = read_json(results_dir() / "setup" / "check.json") if (results_dir() / "setup" / "check.json").exists() else {}
    acc = {r["model"]: r for r in check.get("accuracy", [])}
    g9 = read_json(M.g9_choice_path())
    rows = []
    for key in list(M.BASES) + list(M.SIDEKICKS):
        spec = M.get_spec(key)
        g = flops[(key, 1000)]
        a = acc.get(key, {})
        meta = f"{a['meta_acc']:.2f}" if "meta_acc" in a else "-"
        bal = [f"{g / flops[(b, 1000)]:.3f}" if key not in M.BASES else "-" for b in M.BASES]
        rows.append([SHORT[key], f"`{spec.weights}`", f"{g:.2f}", f"{a.get('calib_acc', float('nan')):.2f}", meta,
                     *bal])
    rows.append([SHORT[M.VIT_RUNNER_UP_KEY], f"`{g9['runner_up']}`", f"{flops[(M.VIT_RUNNER_UP_KEY, 1000)]:.2f}",
                 f"{next(c['acc_224'] for c in g9['candidates'] if c['tag'] == g9['runner_up']):.2f}", "-", "-", "-"])
    return _table(["Model", "Checkpoint", "GFLOPs (224, 1000 classes)", "ImageNet calib. acc %",
                   "weights.meta acc %", f"Balance vs {SHORT[M.BASES[0]]}", f"Balance vs {SHORT[M.BASES[1]]}"], rows)


def lpft_table() -> str:
    rows = []
    for key in list(M.BASES) + list(M.SIDEKICKS):
        path = results_dir() / "caltech256" / "lpft" / key / "summary.json"
        if not path.exists():
            rows.append([SHORT[key]] + ["not run"] + [""] * 7)
            continue
        s = read_json(path)
        status = s.get("trial_status", {})
        failed = [k for k, v in status.items() if v != "finished"]
        prec = s["precision"] + (" (checkpointing)" if s.get("grad_checkpointing") else "")
        rows.append([SHORT[key], f"{s['batch']} / {s['micro_batch']}", prec,
                     f"{s['lp']['lr']:.3g} (ep. {s['lp']['epoch']})", f"{s['lp']['val_acc'] * 100:.2f}",
                     f"{s['ft']['lr']:.3g} (ep. {s['ft']['epoch']})", f"{s['ft']['val_acc'] * 100:.2f}",
                     f"{s['ft']['val_nll']:.3f}", ", ".join(failed) if failed else "none"])
    return _table(["Model", "Batch / micro-batch", "Precision", "LP lr (epoch)", "LP val acc %", "FT lr (epoch)",
                   "FT val acc %", "FT val NLL", "Unfinished trials"], rows)


def lpft_grid_table() -> str:
    """Best validation accuracy of every LP and FT trial (all epochs considered)."""
    rows = []
    for key in list(M.BASES) + list(M.SIDEKICKS):
        path = results_dir() / "caltech256" / "lpft" / key / "trials.csv"
        if not path.exists():
            continue
        trials = _csv(path)
        for phase in ("lp", "ft"):
            by_lr = {}
            for t in trials:
                if t["phase"] == phase:
                    by_lr.setdefault(float(t["lr"]), []).append(t)
            cells = []
            for lr, ts in sorted(by_lr.items()):
                best = max(ts, key=lambda t: (_f(t["val_acc"]), -_f(t["val_nll"])))
                mark = "**" if any(t.get("selected") == "True" for t in ts) else ""
                status = ts[-1].get("trial_status", "")
                cells.append(f"{mark}{lr:.3g}: {_f(best['val_acc']) * 100:.2f}{mark}"
                             + ("" if status in ("finished", "") else f" ({status})"))
            rows.append([SHORT[key], phase.upper(), "; ".join(cells)])
    return _table(["Model", "Phase", "lr: best val acc % (selected in bold)"], rows)


# ----------------------------------------------------------------------------------------------
# Result tables


def _metrics(dataset: str):
    import pandas as pd

    return pd.read_csv(results_dir() / dataset / "metrics.csv")


def _boot(dataset: str) -> dict:
    return {(r["base"], r["sidekick"], r["method"], r["metric"]): r for r in _csv(results_dir() / dataset / "bootstrap.csv")}


def singles_table(dataset: str) -> str:
    df = _metrics(dataset)
    s = df[df["kind"] == "single"]
    rows = []
    for key in [k for k in list(M.BASES) + list(M.SIDEKICKS) if k in set(s["base"])]:  # the analysed models
        raw = s[(s["base"] == key) & (s["method"] == "raw")].iloc[0]
        ts = s[(s["base"] == key) & (s["method"] == "ts")].iloc[0]
        rows.append([SHORT[key], f"{raw['gflops']:.2f}", f"{ts['temperature']:.3f}"]
                    + [_fmt(m, ts[m]) for m in ("acc", "auroc", "aurc", "sac98", "nll", "brier", "ece")]
                    + [_fmt("ece", raw["ece"]), _fmt("nll", raw["nll"])])
    return _table(["Model", "GFLOPs", "T"] + [HEAD[m] for m in ("acc", "auroc", "aurc", "sac98", "nll", "brier", "ece")]
                  + ["ECE % (raw)", "NLL (raw)"], rows)


def _delta(boot, base, side, method, metric) -> str:
    r = boot.get((base, side, method, metric))
    if r is None:
        return "n/a"
    d, lo, hi = _f(r["diff"]), _f(r["ci_low"]), _f(r["ci_high"])
    star = "*" if (lo > 0 or hi < 0) else ""
    return f"{_fmt(metric, d, True)}{star}"


NOT_ANALYSED = "_This base model was not part of the analysis of this dataset._"


def pairs_table(dataset: str, base: str) -> str:
    """Differences to the temperature-scaled base; * marks a 95% interval that excludes 0."""
    df = _metrics(dataset)
    if base not in set(df[df["kind"] == "pair"]["base"]):
        return NOT_ANALYSED
    boot = _boot(dataset)
    p = df[(df["kind"] == "pair") & (df["base"] == base) & (df["method"] == "duo")].sort_values("balance")
    rows = []
    for r in p.itertuples():
        rows.append([SHORT[r.sidekick], f"{r.balance:.3f}", f"{r.T_large:.3f} / {r.T_small:.3f}"]
                    + [_delta(boot, base, r.sidekick, "duo", m) for m in ("acc", "auroc", "aurc", "sac98", "nll", "ece")]
                    + [_delta(boot, base, r.sidekick, "duo_unweighted", "acc")]
                    + [_delta(boot, base, r.sidekick, "duo_uq", m) for m in ("auroc", "aurc", "sac98")])
    return _table(["Sidekick", "Balance", "T_large / T_small", "Duo dAcc", "Duo dAUROC", "Duo dAURC", "Duo dSAC",
                   "Duo dNLL", "Duo dECE", "Unweighted dAcc", "UQ-only dAUROC", "UQ-only dAURC", "UQ-only dSAC"], rows)


def pairs_values_table(dataset: str, base: str) -> str:
    """Absolute values of the four methods, for comparison with the paper's figures."""
    df = _metrics(dataset)
    if base not in set(df[df["kind"] == "pair"]["base"]):
        return NOT_ANALYSED
    single = df[(df["kind"] == "single") & (df["base"] == base) & (df["method"] == "ts")].iloc[0]
    rows = [["(base, temperature-scaled)", "0"] + [_fmt(m, single[m]) for m in ("acc", "auroc", "aurc", "sac98")]
            + ["", "", ""]]
    p = df[(df["kind"] == "pair") & (df["base"] == base)]
    for side in p.sort_values("balance")["sidekick"].unique():
        g = p[p["sidekick"] == side].set_index("method")
        rows.append([SHORT[side], f"{g.loc['duo', 'balance']:.3f}"]
                    + [_fmt(m, g.loc["duo", m]) for m in ("acc", "auroc", "aurc", "sac98")]
                    + [_fmt("acc", g.loc["duo_unweighted", "acc"])]
                    + [_fmt("auroc", g.loc["duo_uq", "auroc"]) + " / " + _fmt("aurc", g.loc["duo_uq", "aurc"]),
                       _fmt("sac98", g.loc["duo_uq", "sac98"])])
    return _table(["Sidekick", "Balance", "Duo Acc %", "Duo AUROC %", "Duo AURC x100", "Duo SAC@98 %",
                   "Unweighted Acc %", "UQ-only AUROC / AURC", "UQ-only SAC@98 %"], rows)


def base_reference_table() -> str:
    path = results_dir() / "base_reference.csv"
    rows = []
    for r in _csv(path):
        scale = {1e5: "x1e5"}.get(_f(r["display_scale"]), f"x{_f(r['display_scale']):g}")
        rows.append([DATASET_NAMES[r["dataset"]], SHORT[r["base"]], r["metric"], scale,
                     f"{_f(r['ours']):.2f}", f"{_f(r['paper_approx']):g}", f"{_f(r['diff']):+.2f}"])
    return _table(["Dataset", "Base", "Metric", "Paper's scale", "Ours", "Paper (read off the figure)", "Ours - paper"],
                  rows)


def claims_table() -> str:
    text = (results_dir() / "claims.md").read_text(encoding="utf-8")
    return text.split("\n\nDetails:")[0].strip()


def claims_details() -> str:
    text = (results_dir() / "claims.md").read_text(encoding="utf-8")
    return text.split("Details:\n\n", 1)[1].strip() if "Details:" in text else ""


def sensitivity_table(dataset: str) -> str:
    """Per gap and variant: the largest absolute change of each metric over pairs and methods. G4 (Brier
    summed over classes) only rescales the Brier score by the number of classes and is not listed."""
    path = results_dir() / dataset / "sensitivity.csv"
    groups = {}
    for r in _csv(path):
        if r["gap"] in ("G13", "G9", "G4"):
            continue
        groups.setdefault((r["gap"], r["variant"], r["metric"]), []).append(_f(r["diff"]))
    out = []
    for (gap, variant, metric), diffs in sorted(groups.items()):
        d = np.array([x for x in diffs if not math.isnan(x)])
        if not len(d):
            continue
        scale = UNIT.get(metric, 1.0)
        out.append([gap, variant, HEAD.get(metric, metric), f"{np.max(np.abs(d)) * scale:.3f}",
                    f"{np.mean(d) * scale:+.3f}", str(len(d))])
    return _table(["Gap", "Variant", "Metric", "Largest abs. change", "Mean change", "Cases"], out)


def g13_table() -> str:
    """Spread of the ImageNet test metrics over other calibration splits (each evaluated on its complement)."""
    path = results_dir() / "imagenet" / "sensitivity.csv"
    rows = [r for r in _csv(path) if r["gap"] == "G13"]
    out = []
    for method in ("duo", "duo_uq", "duo_unweighted", "base_ts"):
        for metric in ("acc", "auroc", "aurc", "sac98"):
            per_variant = {}
            for r in rows:
                if r["method"] == method and r["metric"] == metric and r["variant"].startswith("uniform seed"):
                    per_variant.setdefault((r["base"], r["sidekick"]), []).append(_f(r["value"]))
            if not per_variant:
                continue
            sds = [np.std(v, ddof=1) * UNIT[metric] for v in per_variant.values() if len(v) > 1]
            out.append([method, HEAD[metric], f"{np.median(sds):.3f}", f"{np.max(sds):.3f}", str(len(sds))])
    return _table(["Method", "Metric", "Median SD over 10 splits", "Largest SD", "Pairs"], out)


def g9_table(dataset: str) -> str:
    """Runner-up ViT checkpoint (G9) against the chosen one: base and Duo values."""
    path = results_dir() / dataset / "sensitivity.csv"
    rows = [r for r in _csv(path) if r["gap"] == "G9"]
    df = _metrics(dataset)
    out = []
    for metric in ("acc", "auroc", "aurc", "sac98"):
        chosen_base = df[(df["kind"] == "single") & (df["base"] == M.VIT_KEY) & (df["method"] == "ts")][metric].iloc[0]
        ru_base = next(_f(r["value"]) for r in rows if r["method"] == "base_ts" and r["metric"] == metric)
        chosen_duo = df[(df["kind"] == "pair") & (df["base"] == M.VIT_KEY) & (df["method"] == "duo")]
        ru_duo = {r["sidekick"]: _f(r["value"]) for r in rows if r["method"] == "duo" and r["metric"] == metric}
        gains_c = [float(v) - chosen_base for v in chosen_duo[metric]]
        gains_r = [ru_duo[s] - ru_base for s in chosen_duo["sidekick"]]
        out.append([HEAD[metric], _fmt(metric, chosen_base), _fmt(metric, ru_base),
                    f"{np.mean(gains_c) * UNIT[metric]:+.3f}", f"{np.mean(gains_r) * UNIT[metric]:+.3f}"])
    return _table(["Metric", "Chosen base", "Runner-up base", "Mean Duo gain (chosen)", "Mean Duo gain (runner-up)"],
                  out)


# ----------------------------------------------------------------------------------------------
# Refresh


def tables() -> dict:
    out = {}

    def add(name, fn, *args):
        try:
            out[name] = fn(*args)
        except (FileNotFoundError, KeyError, IndexError, StopIteration) as exc:
            out[name] = f"_Not available yet ({type(exc).__name__})._"  # no message: it may hold absolute paths

    add("models", models_table)
    add("lpft", lpft_table)
    add("lpft_grid", lpft_grid_table)
    for d in DATASET_NAMES:
        add(f"singles_{d}", singles_table, d)
        for b in M.BASES:
            add(f"pairs_{d}_{b}", pairs_table, d, b)
            add(f"values_{d}_{b}", pairs_values_table, d, b)
        add(f"sensitivity_{d}", sensitivity_table, d)
    add("g13", g13_table)
    add("g9_imagenet", g9_table, "imagenet")
    add("g9_imagenetv2", g9_table, "imagenetv2")
    add("base_reference", base_reference_table)
    add("claims", claims_table)
    add("claims_details", claims_details)
    return out


BLOCK = re.compile(r"<!-- BEGIN (?P<name>[\w.-]+) -->.*?<!-- END (?P=name) -->", re.S)


def refresh(path: Path | None = None) -> list[str]:
    path = path or REPO_ROOT / "docs" / "reproduction-report.md"
    text = path.read_text(encoding="utf-8")
    t = tables()
    used = []

    def sub(m):
        name = m.group("name")
        if name not in t:
            return m.group(0)
        used.append(name)
        return f"<!-- BEGIN {name} -->\n{t[name]}\n<!-- END {name} -->"

    path.write_text(BLOCK.sub(sub, text), encoding="utf-8")
    return used
