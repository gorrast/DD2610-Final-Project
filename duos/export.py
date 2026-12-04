"""Copy the pipeline's outputs into the group's deliverable layout [USER 2026-12-03].

The pipeline keeps its own working layout (resumable run folders under `artifacts/runs/`, `.npz` logits
under `artifacts/logits/`, the committed record under `results/`). This module writes the layout the
group asked for, under `DUOS_EXPORT` (default `<repo>/partB`, not committed: it holds checkpoints and
logits of several GB):

    models/<model>/{lp.pth, ff.pth, compute_time.txt}
    logits/<model>/{caltech256_val, caltech256_test, imagenet_val, imagenet_test, imagenet_ood_test}.csv
    evaluation/checkpoints/<caltech256|imagenet>/{temperature_single_model, temperature_duo}.csv
    evaluation/configs/{backbones, duos}.csv
    evaluation/evaluation/eval_res/evaluation_{single_model,duo}_<caltech256|imagenet|imagenet_ood>.csv
    evaluation/evaluation/figures/{Accuracy, AUROC, AURC, SAC@98}.{pdf,png}, duos_<dataset>.png
    evaluation/y-prediction/<caltech256|imagenet>/<split>/point_prediction.csv

The file names and folders are the group's; the columns inside the CSV files are not specified and
are chosen here [GAP G28]. Everything is derived from existing outputs; nothing is refitted.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import models as M
from .env import REPO_ROOT, artifacts_dir, get_logger, read_json, results_dir
from .inference import load_logits, logits_dir

EXPORT_MODELS = tuple(M.BASES) + tuple(M.SIDEKICKS)  # the 8 models; the G9 runner-up is not exported

# (pipeline dataset, pipeline split) -> names in the export [USER 2026-12-03]
LOGIT_FILES = {
    ("caltech256", "val"): "caltech256_val",
    ("caltech256", "test"): "caltech256_test",
    ("imagenet", "calib"): "imagenet_val",  # the 2,500-image calibration split
    ("imagenet", "test"): "imagenet_test",
    ("imagenetv2", "test"): "imagenet_ood_test",
}
PREDICTION_DIRS = {
    ("caltech256", "val"): "caltech256/val",
    ("caltech256", "test"): "caltech256/test",
    ("imagenet", "calib"): "imagenet/val",
    ("imagenet", "test"): "imagenet/test",
    ("imagenetv2", "test"): "imagenet/ood_test",
}
EVAL_NAMES = {"caltech256": "caltech256", "imagenet": "imagenet", "imagenetv2": "imagenet_ood"}
FIT_DATASET = {"caltech256": "caltech256", "imagenet": "imagenet", "imagenetv2": "imagenet"}  # V2 reuses ImageNet
FIGURE_NAMES = {"acc": "Accuracy", "auroc": "AUROC", "aurc": "AURC", "sac98": "SAC@98"}
DUO_METHODS = ("duo", "duo_unweighted", "duo_uq")


def export_root(smoke: bool = False) -> Path:
    if smoke:
        return artifacts_dir() / "smoke" / "partB"
    return Path(os.environ.get("DUOS_EXPORT", REPO_ROOT / "partB"))


# ----------------------------------------------------------------------------------------------
# models/<model>/


def _epoch_seconds(trial_dirs) -> float:
    total = 0.0
    for tdir in trial_dirs:
        if (tdir / "result.json").exists():
            total += sum(rec.get("seconds", 0.0) for rec in read_json(tdir / "result.json").get("history", []))
    return total


def compute_time(run_root: Path, summary: dict | None = None) -> str:
    """Device and hours of LP (feature extraction + every LP trial) and FT (every FT trial) [GAP G28]."""
    run_root = Path(run_root)
    feat_seconds, feat_missing = 0.0, []
    for path in sorted((run_root / "features").glob("*.pt")):
        blob = torch.load(path, map_location="cpu", weights_only=True)
        if "seconds" in blob:
            feat_seconds += float(blob["seconds"])
        else:
            feat_missing.append(path.stem)
    lp = feat_seconds + _epoch_seconds(sorted((run_root / "lp").glob("lr_*")))
    ff = _epoch_seconds(sorted((run_root / "ft").glob("lr_*")))
    gpus = ((summary or {}).get("metadata") or {}).get("gpu") or []
    device = ", ".join(gpus) if gpus else ("cpu" if summary else "unknown")
    lines = [f"model: {run_root.name}", f"device: {device}",
             f"lp_hours: {lp / 3600:.3f}", f"ff_hours: {ff / 3600:.3f}",
             "# lp_hours: feature extraction (train + val) and every LP trial; "
             "ff_hours: every FT trial (training and per-epoch validation)"]
    if feat_missing:
        lines.append(f"# feature extraction time not recorded for: {', '.join(feat_missing)}")
    return "\n".join(lines) + "\n"


def export_model(key: str, smoke: bool = False, out: Path | None = None, run_root: Path | None = None,
                 results_root: Path | None = None, pretrained: bool = True) -> Path:
    """lp.pth: full model (pretrained backbone + selected LP head); ff.pth: selected FT checkpoint.

    Both are state_dicts of `models.build_model(spec, num_classes=257)` [GAP G28].
    """
    from .pipeline import _lr_dir, runs_root

    spec = M.get_spec(key)
    run_root = Path(run_root) if run_root is not None else (
        artifacts_dir() / "smoke" / "runs" / key if smoke else runs_root() / key)
    results_root = Path(results_root) if results_root is not None else (
        run_root / "results" if smoke else results_dir() / "caltech256" / "lpft" / key)
    selected = read_json(run_root / "selected.json")
    dest = (Path(out) if out is not None else export_root(smoke)) / "models" / key
    dest.mkdir(parents=True, exist_ok=True)

    model = M.build_model(spec, num_classes=257, pretrained=pretrained)
    head = torch.load(run_root / "lp" / _lr_dir(selected["lp"]["lr"]) / "head.pt", map_location="cpu",
                      weights_only=True)
    M.get_head(model, spec).load_state_dict(head)
    torch.save(model.state_dict(), dest / "lp.pth")
    shutil.copyfile(run_root / selected["ft"]["checkpoint"], dest / "ff.pth")
    summary = read_json(results_root / "summary.json") if (results_root / "summary.json").exists() else None
    (dest / "compute_time.txt").write_text(compute_time(run_root, summary), encoding="utf-8")
    get_logger().info("exported %s to %s", key, dest)
    return dest


# ----------------------------------------------------------------------------------------------
# logits/<model>/


def write_logits_csv(path: Path, logit_set, chunk: int = 5000) -> None:
    """Columns: image (relative path), label, logit_0 ... logit_{C-1} (float32, 9 significant digits)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    c = logit_set.logits.shape[1]
    cols = ["image", "label"] + [f"logit_{i}" for i in range(c)]
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        for start in range(0, len(logit_set), chunk):
            sl = slice(start, start + chunk)
            df = pd.DataFrame(logit_set.logits[sl], columns=cols[2:])
            df.insert(0, "label", logit_set.labels[sl])
            df.insert(0, "image", logit_set.relpaths[sl])
            df.to_csv(f, header=start == 0, index=False, float_format="%.9g")
    os.replace(tmp, path)


def export_logits(dataset: str, keys=None, smoke: bool = False, out: Path | None = None,
                  logits_root: Path | None = None, overwrite: bool = False) -> list[Path]:
    logits_root = Path(logits_root) if logits_root is not None else (
        artifacts_dir() / "smoke" / "logits" if smoke else logits_dir())
    out = Path(out) if out is not None else export_root(smoke)
    written = []
    for key in keys or EXPORT_MODELS:
        for (ds, split), name in LOGIT_FILES.items():
            src = logits_root / ds / key / f"{split}.npz"
            if ds != dataset or not src.exists():
                continue
            dest = out / "logits" / key / f"{name}.csv"
            if dest.exists() and not overwrite and dest.stat().st_mtime >= src.stat().st_mtime:
                continue
            write_logits_csv(dest, load_logits(src))
            written.append(dest)
            get_logger().info("logits %s -> %s", src.name, dest)
    return written


# ----------------------------------------------------------------------------------------------
# evaluation/


def _pred_conf(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predicted class, its softmax probability, and the log-sum-exp per row."""
    z = np.asarray(z, dtype=np.float64)
    m = z.max(axis=1)
    lse = m + np.log(np.exp(z - m[:, None]).sum(axis=1))
    return z.argmax(axis=1), np.exp(m - lse), lse


def point_predictions(dataset: str, split: str, fits: dict, logits_root: Path | None = None) -> pd.DataFrame | None:
    """One row per image: label, then predicted class and confidence (max softmax probability) of every
    temperature-scaled model and of every Duo method of the fitted pairs [GAP G28]. Covers the models in
    `fits` (all 8, or the subset an analysis was run on); None if any of their logits are missing."""
    from .duo import combine

    root = Path(logits_root) if logits_root is not None else logits_dir()
    keys = [k for k in EXPORT_MODELS if k in fits["temperatures"]]
    bases = [k for k in keys if k in M.BASES]
    paths = {k: root / dataset / k / f"{split}.npz" for k in keys}
    if not bases or not all(p.exists() for p in paths.values()):
        return None
    temps = {k: fits["temperatures"][k]["T"] for k in keys}
    cols, z = {}, {}
    for k in keys:
        ls = load_logits(paths[k])
        if not cols:
            cols["image"], cols["label"] = ls.relpaths, ls.labels
        elif not np.array_equal(ls.relpaths, cols["image"]):
            raise RuntimeError(f"{k} {dataset}/{split}: image order differs between models")
        if k in M.BASES:
            z[k] = ls.logits
        pred, conf, _ = _pred_conf(ls.logits / temps[k])  # [GAP G1] z / T
        cols[f"{k}:pred"], cols[f"{k}:confidence"] = pred, conf
        if k not in M.BASES:
            for base in bases:
                t_l, t_s = (fits["duo_weights"][f"{base}+{k}"][t] for t in ("T_large", "T_small"))
                zl = z[base]
                pd_, cd_, lse = _pred_conf(combine(zl, ls.logits, t_l, t_s))  # [P §3.1]
                pu, cu, _ = _pred_conf(combine(zl, ls.logits, 0.5, 0.5))  # [GAP G2]
                pair = f"{base}+{k}"
                cols[f"{pair}:duo:pred"], cols[f"{pair}:duo:confidence"] = pd_, cd_
                cols[f"{pair}:duo_unweighted:pred"], cols[f"{pair}:duo_unweighted:confidence"] = pu, cu
                pb = cols[f"{base}:pred"]  # [GAP G26] UQ-only: base prediction, Duo probability of it
                zd = combine(zl[np.arange(len(pb)), pb][:, None], ls.logits[np.arange(len(pb)), pb][:, None], t_l, t_s)[:, 0]
                cols[f"{pair}:duo_uq:pred"], cols[f"{pair}:duo_uq:confidence"] = pb, np.exp(zd - lse)
    return pd.DataFrame(cols)


def _pairs_frame() -> pd.DataFrame:
    flops = pd.read_csv(results_dir() / "setup" / "flops.csv")
    g = {(r.model, int(r.num_classes)): r.gflops for r in flops.itertuples()}
    rows = []
    for base in M.BASES:
        for sk in M.SIDEKICKS:
            row = {"pair": f"{base}+{sk}", "large": base, "small": sk}
            for heads, name in ((1000, "imagenet"), (257, "caltech256")):
                if (base, heads) in g and (sk, heads) in g:
                    row[f"balance_{name}"] = g[(sk, heads)] / g[(base, heads)]  # [P §3.1]
            rows.append(row)
    return pd.DataFrame(rows)


def _backbones_frame() -> pd.DataFrame:
    flops = pd.read_csv(results_dir() / "setup" / "flops.csv")
    rows = []
    for k in EXPORT_MODELS:
        s = M.get_spec(k)
        row = {"model": k, "label": s.label, "role": "large" if s.role == "base" else "small",
               "source": s.source, "arch": s.arch, "weights": s.weights}
        for heads in (1000, 257):
            f = flops[(flops["model"] == k) & (flops["num_classes"] == heads)]
            if len(f):
                row[f"gflops_{heads}_classes"] = float(f["gflops"].iloc[0])
                row[f"params_{heads}_classes"] = int(f["params"].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def _duo_eval_frame(dataset: str) -> pd.DataFrame:
    m = pd.read_csv(results_dir() / dataset / "metrics.csv")
    pairs = m[m["kind"] == "pair"].reset_index(drop=True)
    boot_path = results_dir() / dataset / "bootstrap.csv"
    if boot_path.exists():  # paired-bootstrap difference to the base, as extra columns
        b = pd.read_csv(boot_path)
        wide = b.pivot_table(index=["base", "sidekick", "method"], columns="metric",
                             values=["diff", "ci_low", "ci_high"])
        wide.columns = [f"{metric}_{stat}_vs_base" for stat, metric in wide.columns]
        pairs = pairs.merge(wide.reset_index(), on=["base", "sidekick", "method"], how="left")
    return pairs


def export_evaluation(out: Path | None = None, figures: bool = True, predictions: bool = True,
                      logits_root: Path | None = None) -> list[Path]:
    """Everything under evaluation/ that the existing results allow; datasets not evaluated are skipped."""
    from . import plots

    out = (Path(out) if out is not None else export_root()) / "evaluation"
    log, written = get_logger(), []

    def save(df: pd.DataFrame, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        written.append(path)

    for ds in ("caltech256", "imagenet"):
        fp = results_dir() / ds / "fits.json"
        if not fp.exists():
            continue
        fits = read_json(fp)
        save(pd.DataFrame([{"model": k, "temperature": v["T"], "nll_val": v["nll"], "nll_val_raw": v["nll_raw"],
                            "fit_split": fits["fit_split"], "n": fits["n"]}
                           for k, v in fits["temperatures"].items() if k in EXPORT_MODELS]),
             out / "checkpoints" / ds / "temperature_single_model.csv")
        save(pd.DataFrame([{"pair": p, "large": p.split("+")[0], "small": p.split("+")[1], "T_large": v["T_large"],
                            "T_small": v["T_small"], "nll_val": v["nll"], "nll_val_init": v["nll_init"],
                            "fit_split": fits["fit_split"], "n": fits["n"]}
                           for p, v in fits["duo_weights"].items()]),
             out / "checkpoints" / ds / "temperature_duo.csv")

    if (results_dir() / "setup" / "flops.csv").exists():
        save(_backbones_frame(), out / "configs" / "backbones.csv")
        save(_pairs_frame(), out / "configs" / "duos.csv")

    evaluated = [ds for ds in EVAL_NAMES if (results_dir() / ds / "metrics.csv").exists()]
    for ds in evaluated:
        m = pd.read_csv(results_dir() / ds / "metrics.csv")
        res = out / "evaluation" / "eval_res"
        save(m[m["kind"] == "single"], res / f"evaluation_single_model_{EVAL_NAMES[ds]}.csv")
        save(_duo_eval_frame(ds), res / f"evaluation_duo_{EVAL_NAMES[ds]}.csv")

    if figures and evaluated:
        fig_dir = out / "evaluation" / "figures"
        for metric, name in FIGURE_NAMES.items():
            for ext in ("png", "pdf"):
                written.append(plots.metric_vs_balance(metric, out=fig_dir / f"{name}.{ext}"))
        for ds in evaluated:
            if (results_dir() / ds / "bootstrap.csv").exists():
                written.append(plots.differences(ds, out=fig_dir / f"duos_{EVAL_NAMES[ds]}.png"))

    if predictions:
        for (ds, split), sub in PREDICTION_DIRS.items():
            fp = results_dir() / FIT_DATASET[ds] / "fits.json"
            if not fp.exists():
                continue
            df = point_predictions(ds, split, read_json(fp), logits_root=logits_root)
            if df is not None:
                save(df, out / "y-prediction" / sub / "point_prediction.csv")
                log.info("point predictions %s/%s: %d images", ds, split, len(df))
    return written
