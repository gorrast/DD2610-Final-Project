"""Analysis of one dataset: fit on held-out logits, freeze, evaluate on test logits.

Steps (`run(dataset, step)`):

- `fit`: temperatures of every model and Duo weights of the 12 (base, sidekick) pairs, from the
  ImageNet calibration split or the Caltech validation split only. ImageNet V2 has no fit of its own:
  it reuses the ImageNet fits [USER 2026-12-02]. Written to `results/<dataset>/fits.json`.
- `evaluate`: refuses to run unless the fits file is committed and unchanged (the freeze), then
  computes all metrics on the test split, plus paired-bootstrap intervals of method-minus-base
  differences [GAP G22].
- `sensitivity`: the alternatives listed for G1-G6, G13 and G9 in `docs/paper-gaps.md`.
- `figures`: see `duos/plots.py`.
- `claims`: the checks of `docs/claim-checks.md` (`duos/claims.py`), over every evaluated dataset.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np

from . import models as M
from .calibration import fit_duo_weights, fit_temperature
from .duo import METHODS, combine, pair_predictions, single_raw, single_ts
from .env import REPO_ROOT, get_logger, read_json, results_dir, run_metadata, write_json
from .inference import LogitSet, load_logits, logits_path
from .metrics import (ALL_METRICS, Ranking, aurc_tie_boundaries, ece, evaluate, float32_uncertainty,
                      random_tie_order, sac_first_crossing, sac_grid, stats_from_logits)

FIT_SOURCE = {"imagenet": ("imagenet", "calib"), "imagenetv2": ("imagenet", "calib"),
              "caltech256": ("caltech256", "val")}  # [USER 2026-12-02] V2 reuses the ImageNet fits
HEAD_CLASSES = {"imagenet": 1000, "imagenetv2": 1000, "caltech256": 257}
N_BOOTSTRAP = 1000  # [GAP G22]
BOOTSTRAP_SEED = 0
DUO_METHODS = ("duo_unweighted", "duo", "duo_uq")


def pairs(bases=M.BASES, sidekicks=M.SIDEKICKS) -> list[tuple[str, str]]:
    return [(b, s) for b in bases for s in sidekicks]  # [USER 2026-12-02] all 12 pairs [GAP G11]


def pair_name(base: str, sidekick: str) -> str:
    return f"{base}+{sidekick}"


def fits_path(dataset: str) -> Path:
    return results_dir() / FIT_SOURCE[dataset][0] / "fits.json"


def _load(dataset: str, key: str, part: str) -> LogitSet:
    path = logits_path(dataset, key, part)
    if not path.exists():
        raise FileNotFoundError(f"missing logits {dataset}/{key}/{part}: run the inference stage first")
    return load_logits(path)


def _load_all(dataset: str, keys, part: str) -> dict[str, LogitSet]:
    sets = {k: _load(dataset, k, part) for k in keys}
    first = next(iter(sets.values()))
    for k, s in sets.items():
        if not (np.array_equal(s.labels, first.labels) and np.array_equal(s.relpaths, first.relpaths)):
            raise RuntimeError(f"{dataset}/{part}: images or labels of {k} differ from the other models")
    return sets


def _digest(relpaths) -> str:
    h = hashlib.sha256()
    for r in relpaths:
        h.update(str(r).encode("utf-8") + b"\n")
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------
# Fit (held-out data only)


def fit(dataset: str, bases=M.BASES, sidekicks=M.SIDEKICKS, extra_models=()) -> dict:
    """Fit temperatures and Duo weights on the dataset's held-out split and write fits.json."""
    log = get_logger()
    if dataset == "imagenetv2":
        log.info("ImageNet V2 reuses the ImageNet fits (%s)", fits_path("imagenet"))
        return read_json(fits_path("imagenet"))
    source, part = FIT_SOURCE[dataset]
    keys = list(bases) + list(sidekicks) + [k for k in extra_models if k not in bases]
    sets = _load_all(source, keys, part)
    labels = next(iter(sets.values())).labels
    out = {"dataset": dataset, "fit_split": f"{source}/{part}", "n": int(len(labels)),
           "fit_relpaths_sha256": _digest(next(iter(sets.values())).relpaths),
           "logits_sha256": {k: s.meta.get("sha256") for k, s in sets.items()},
           "temperatures": {}, "duo_weights": {}}
    for key, s in sets.items():
        res = fit_temperature(s.logits, labels)  # [P §4] L-BFGS on held-out NLL [GAP G1]
        out["temperatures"][key] = {"T": res.params[0], "nll": res.nll, "nll_raw": res.nll_init,
                                    "iterations": res.iterations, "converged": res.converged}
    duo_bases = list(bases) + [k for k in extra_models if k not in bases]
    for base in duo_bases:
        for side in sidekicks:
            res = fit_duo_weights(sets[base].logits, sets[side].logits, labels)  # [P §3.1] [GAP G1]
            out["duo_weights"][pair_name(base, side)] = {
                "T_large": res.params[0], "T_small": res.params[1], "nll": res.nll, "nll_init": res.nll_init,
                "iterations": res.iterations, "converged": res.converged}
            log.info("fit %s: T_large %.4f, T_small %.4f, held-out NLL %.4f", pair_name(base, side),
                     res.params[0], res.params[1], res.nll)
    out["metadata"] = run_metadata()
    write_json(fits_path(dataset), out)
    return out


# ----------------------------------------------------------------------------------------------
# Freeze check


def committed_state(path: Path) -> dict:
    """Whether `path` is tracked by git and identical to the committed version."""
    path = Path(path).resolve()
    try:
        rel = path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return {"committed": False, "reason": "outside the repository"}

    def git(*args):
        return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True)

    tracked = git("ls-files", "--error-unmatch", rel).returncode == 0
    unchanged = git("diff", "--quiet", "HEAD", "--", rel).returncode == 0
    commit = git("log", "-n", "1", "--format=%H", "--", rel).stdout.strip() or None
    return {"committed": tracked and unchanged, "tracked": tracked, "unchanged": unchanged, "commit": commit,
            "path": rel}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frozen_fits(dataset: str, require_committed: bool = True) -> tuple[dict, dict]:
    path = fits_path(dataset)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run the fit step first")
    state = committed_state(path)
    if require_committed and not state["committed"]:
        raise RuntimeError(f"{state.get('path', path)} is not committed or has changed since: commit the fits "
                           "before evaluating on test data (pass require_committed=False only for smoke runs)")
    state["sha256"] = _sha256_file(path)
    return read_json(path), state


# ----------------------------------------------------------------------------------------------
# Evaluate (test data)


def _flops(dataset: str, keys, flops: dict | None):
    if flops is not None:
        return flops
    from .pipeline import flops_table

    table = flops_table()
    return {k: table[(k, HEAD_CLASSES[dataset])] for k in keys}


def _test_sets(dataset: str, keys, fits: dict) -> dict[str, LogitSet]:
    sets = _load_all(dataset, keys, "test")
    if dataset != "imagenetv2" and fits["fit_split"].split("/")[0] == dataset:
        source, part = FIT_SOURCE[dataset]
        held_out = set(_load(source, keys[0], part).relpaths.tolist())
        test = next(iter(sets.values())).relpaths
        if held_out.intersection(test.tolist()):
            raise RuntimeError(f"{dataset}: test images overlap the held-out split used for fitting")
    return sets


def predictions(dataset: str, fits: dict, bases=M.BASES, sidekicks=M.SIDEKICKS) -> tuple[dict, np.ndarray]:
    """SampleStats of every single model (raw, temperature-scaled) and of every pair and method."""
    keys = list(bases) + list(sidekicks)
    sets = _test_sets(dataset, keys, fits)
    labels = next(iter(sets.values())).labels
    preds = {}
    for key, s in sets.items():
        preds[("single", key, "", "raw")] = single_raw(s.logits, labels)
        preds[("single", key, "", "ts")] = single_ts(s.logits, labels, fits["temperatures"][key]["T"])
    for base, side in pairs(bases, sidekicks):
        w = fits["duo_weights"][pair_name(base, side)]
        stats = pair_predictions(sets[base].logits, sets[side].logits, labels, fits["temperatures"][base]["T"],
                                 (w["T_large"], w["T_small"]))
        for method, st in stats.items():
            preds[("pair", base, side, method)] = st
    return preds, labels


def evaluate_dataset(dataset: str, require_committed: bool = True, bases=M.BASES, sidekicks=M.SIDEKICKS,
                     flops: dict | None = None, n_bootstrap: int = N_BOOTSTRAP) -> dict:
    log = get_logger()
    fits, state = load_frozen_fits(dataset, require_committed)
    keys = list(bases) + list(sidekicks)
    gflops = _flops(dataset, keys, flops)
    preds, labels = predictions(dataset, fits, bases, sidekicks)
    rankings = {name: Ranking(st.uscore, st.correct) for name, st in preds.items()}
    rows = []
    for name, st in preds.items():
        kind, a, b, method = name
        m = evaluate(st, ranking=rankings[name])
        row = {"dataset": dataset, "kind": kind, "base": a, "sidekick": b, "method": method, "n": len(st)}
        if kind == "single":
            row.update(gflops=gflops[a], temperature=fits["temperatures"][a]["T"] if method == "ts" else 1.0)
        else:
            w = fits["duo_weights"][pair_name(a, b)]
            row.update(gflops_large=gflops[a], gflops_small=gflops[b], balance=gflops[b] / gflops[a],  # [P §3.2]
                       T_large=w["T_large"], T_small=w["T_small"], T_ratio=w["T_large"] / w["T_small"])
        row.update(m)
        rows.append(row)
    out_dir = results_dir() / dataset
    from .pipeline import _write_csv

    _write_csv(out_dir / "metrics.csv", rows)
    boot = bootstrap(preds, rankings, bases, sidekicks, n_bootstrap) if n_bootstrap else []
    if boot:
        _write_csv(out_dir / "bootstrap.csv", boot)
    info = {"dataset": dataset, "fits": state, "n_test": int(len(labels)),
            "test_relpaths_sha256": _digest(next(iter(_load_all(dataset, [keys[0]], "test").values())).relpaths),
            "n_bootstrap": n_bootstrap, "bootstrap_seed": BOOTSTRAP_SEED, "metadata": run_metadata()}
    write_json(out_dir / "evaluation.json", info)
    log.info("%s: wrote metrics for %d predictors on %d test images", dataset, len(rows), len(labels))
    return {"rows": rows, "bootstrap": boot, "info": info}


def bootstrap(preds: dict, rankings: dict, bases, sidekicks, n_bootstrap: int = N_BOOTSTRAP,
              seed: int = BOOTSTRAP_SEED) -> list[dict]:
    """Paired bootstrap over test images: every method of a pair minus the temperature-scaled base
    model, on the same resamples [GAP G22]. Percentile 95% intervals."""
    names = [("pair", b, s, m) for b, s in pairs(bases, sidekicks) for m in DUO_METHODS]
    names += [("single", b, "", "ts") for b in bases]
    n = len(next(iter(preds.values())))
    rng = np.random.default_rng(seed)
    values = {name: np.empty((n_bootstrap, len(ALL_METRICS))) for name in names}
    probs = np.full(n, 1.0 / n)
    for i in range(n_bootstrap):
        w = rng.multinomial(n, probs)
        for name in names:
            m = evaluate(preds[name], w=w, ranking=rankings[name])
            values[name][i] = [m[k] for k in ALL_METRICS]
    rows = []
    for b, s in pairs(bases, sidekicks):
        ref_name = ("single", b, "", "ts")
        ref_point = evaluate(preds[ref_name], ranking=rankings[ref_name])
        for method in DUO_METHODS:
            name = ("pair", b, s, method)
            point = evaluate(preds[name], ranking=rankings[name])
            diff = values[name] - values[ref_name]
            for j, metric in enumerate(ALL_METRICS):
                d = diff[:, j]
                if np.all(np.isnan(d)):
                    continue
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                rows.append({"base": b, "sidekick": s, "method": method, "metric": metric,
                             "diff": point[metric] - ref_point[metric], "ci_low": lo, "ci_high": hi,
                             "boot_mean": float(np.nanmean(d)), "p_le_0": float(np.mean(d <= 0)),
                             "n_bootstrap": n_bootstrap})
    return rows


# ----------------------------------------------------------------------------------------------
# Sensitivity analyses


def sensitivity(dataset: str, require_committed: bool = True, bases=M.BASES, sidekicks=M.SIDEKICKS) -> list[dict]:
    """Effect of each documented alternative (G1-G6, G13, G9) on the test metrics."""
    log = get_logger()
    fits, _ = load_frozen_fits(dataset, require_committed)
    keys = list(bases) + list(sidekicks)
    sets = _test_sets(dataset, keys, fits)
    labels = next(iter(sets.values())).labels
    source, part = FIT_SOURCE[dataset]
    held = _load_all(source, keys, part)
    held_labels = next(iter(held.values())).labels
    rows = []

    def add(gap, variant, base, side, method, metric, value, default):
        rows.append({"gap": gap, "variant": variant, "base": base, "sidekick": side, "method": method,
                     "metric": metric, "value": value, "default": default, "diff": value - default})

    for base, side in pairs(bases, sidekicks):
        w = fits["duo_weights"][pair_name(base, side)]
        zl, zs = sets[base].logits, sets[side].logits
        default = {m: evaluate(st) for m, st in pair_predictions(
            zl, zs, labels, fits["temperatures"][base]["T"], (w["T_large"], w["T_small"])).items()}
        # G1: other initialisations and Adam for the Duo weights (fitted on held-out data again)
        for variant, kwargs in (("init (0.5, 0.5)", {"init": (0.5, 0.5)}), ("init (2, 0)", {"init": (2.0, 0.0)}),
                                ("Adam", {"method": "adam"})):
            res = fit_duo_weights(held[base].logits, held[side].logits, held_labels, **kwargs)
            st = stats_from_logits(combine(zl, zs, *res.params), labels)
            add("G1", variant, base, side, "duo", "T_large", res.params[0], w["T_large"])
            add("G1", variant, base, side, "duo", "T_small", res.params[1], w["T_small"])
            for metric, value in evaluate(st).items():
                add("G1", variant, base, side, "duo", metric, value, default["duo"][metric])
        # G2: Unweighted Duo on individually temperature-scaled logits
        t_l, t_s = fits["temperatures"][base]["T"], fits["temperatures"][side]["T"]
        st = stats_from_logits(0.5 * np.asarray(zl, np.float64) / t_l + 0.5 * np.asarray(zs, np.float64) / t_s, labels)
        for metric, value in evaluate(st).items():
            add("G2", "calibrated inputs", base, side, "duo_unweighted", metric, value, default["duo_unweighted"][metric])
        stats = pair_predictions(zl, zs, labels, t_l, (w["T_large"], w["T_small"]))
        for method, st in stats.items():
            # G3: ECE bins
            for bins in (10, 20):
                add("G3", f"{bins} bins", base, side, method, "ece", ece(st.conf, st.correct, bins), default[method]["ece"])
            # G4: Brier summed over classes
            if st.brier is not None:
                add("G4", "sum over classes", base, side, method, "brier", default[method]["brier"] * zl.shape[1],
                    default[method]["brier"])
            # G5: float32 1 - p ranking, tie variants; G6: SAC variants
            z = {"base_ts": np.asarray(zl, np.float64) / t_l, "duo_unweighted": combine(zl, zs, 0.5, 0.5)}.get(
                method, combine(zl, zs, w["T_large"], w["T_small"]))
            u32 = float32_uncertainty(z, st.pred).astype(np.float64)
            r32 = Ranking(u32, st.correct)
            add("G5", "float32 1-p, ties in sample order", base, side, method, "aurc", r32.aurc(), default[method]["aurc"])
            add("G5", "float32 1-p, ties in sample order", base, side, method, "auroc", r32.auroc(), default[method]["auroc"])
            add("G5", "float32 1-p, ties in sample order", base, side, method, "sac98", r32.sac(), default[method]["sac98"])
            add("G5", "float32 1-p, tie groups at boundaries", base, side, method, "aurc",
                aurc_tie_boundaries(u32, st.correct), default[method]["aurc"])
            rand = [Ranking(random_tie_order(u32, seed), st.correct) for seed in range(5)]
            add("G5", "float32 1-p, random tie-breaking (5 seeds)", base, side, method, "aurc",
                float(np.mean([r.aurc() for r in rand])), default[method]["aurc"])
            add("G5", "float32 1-p, random tie-breaking (5 seeds)", base, side, method, "sac98",
                float(np.mean([r.sac() for r in rand])), default[method]["sac98"])
            add("G6", "accuracy required at every lower coverage", base, side, method, "sac98",
                sac_first_crossing(st.uscore, st.correct), default[method]["sac98"])
            add("G6", "1% coverage grid", base, side, method, "sac98", sac_grid(st.uscore, st.correct),
                default[method]["sac98"])
    if dataset == "imagenet":
        rows += _calibration_split_sensitivity(keys, bases, sidekicks)
    if dataset in ("imagenet", "imagenetv2"):
        rows += _g9_runner_up(dataset, sidekicks)
    from .pipeline import _write_csv

    _write_csv(results_dir() / dataset / "sensitivity.csv", rows)
    log.info("%s: %d sensitivity rows", dataset, len(rows))
    return rows


def _calibration_split_sensitivity(keys, bases, sidekicks, seeds=range(1, 11)) -> list[dict]:
    """G13: other ImageNet calibration splits (10 uniform seeds, stratified, 1% and 10%). Each split is
    fitted on its own calibration images and evaluated on its own complement."""
    calib, test = _load_all("imagenet", keys, "calib"), _load_all("imagenet", keys, "test")
    full = {k: (np.concatenate([calib[k].logits, test[k].logits])) for k in keys}
    labels = np.concatenate([next(iter(calib.values())).labels, next(iter(test.values())).labels])
    n = len(labels)
    variants = []
    for seed in seeds:
        variants.append((f"uniform seed {seed}", np.random.default_rng(seed).permutation(n)[:2500]))
    rng = np.random.default_rng(100)
    strat = []
    by_class = [np.flatnonzero(labels == c) for c in range(1000)]
    extra = set(rng.permutation(1000)[:500].tolist())
    for c, idx in enumerate(by_class):
        strat.extend(rng.choice(idx, 3 if c in extra else 2, replace=False).tolist())
    variants.append(("stratified 2-3 per class", np.array(strat)))
    variants.append(("uniform 1% (500)", np.random.default_rng(0).permutation(n)[:500]))
    variants.append(("uniform 10% (5000)", np.random.default_rng(0).permutation(n)[:5000]))
    rows = []
    for name, cal_idx in variants:
        mask = np.zeros(n, dtype=bool)
        mask[cal_idx] = True
        temps = {k: fit_temperature(full[k][mask], labels[mask]).params[0] for k in bases}
        for base, side in pairs(bases, sidekicks):
            w = fit_duo_weights(full[base][mask], full[side][mask], labels[mask]).params
            stats = pair_predictions(full[base][~mask], full[side][~mask], labels[~mask], temps[base], w)
            for method, st in stats.items():
                for metric, value in evaluate(st).items():
                    rows.append({"gap": "G13", "variant": name, "base": base, "sidekick": side, "method": method,
                                 "metric": metric, "value": value, "default": np.nan, "diff": np.nan})
    return rows


def _g9_runner_up(dataset: str, sidekicks) -> list[dict]:
    """G9: pairs built on the runner-up ViT checkpoint (fitted on the ImageNet calibration split)."""
    key = M.VIT_RUNNER_UP_KEY
    try:
        cal = _load_all("imagenet", [key] + list(sidekicks), "calib")
        test = _load_all(dataset, [key] + list(sidekicks), "test")
    except FileNotFoundError:
        get_logger().warning("G9 runner-up logits missing; skipped")
        return []
    y_cal, y = next(iter(cal.values())).labels, next(iter(test.values())).labels
    t = fit_temperature(cal[key].logits, y_cal).params[0]
    rows = []
    single = evaluate(single_ts(test[key].logits, y, t))
    for metric, value in single.items():
        rows.append({"gap": "G9", "variant": "runner-up checkpoint", "base": key, "sidekick": "", "method": "base_ts",
                     "metric": metric, "value": value, "default": np.nan, "diff": np.nan})
    for side in sidekicks:
        w = fit_duo_weights(cal[key].logits, cal[side].logits, y_cal).params
        for method, st in pair_predictions(test[key].logits, test[side].logits, y, t, w).items():
            for metric, value in evaluate(st).items():
                rows.append({"gap": "G9", "variant": "runner-up checkpoint", "base": key, "sidekick": side,
                             "method": method, "metric": metric, "value": value, "default": np.nan, "diff": np.nan})
    return rows


# ----------------------------------------------------------------------------------------------
# Entry points and tables


def roles(models="all") -> tuple[list[str], list[str]]:
    """The bases and sidekicks among `models` ("all" = the 8 models), in registry order. Every pair of a
    chosen base and a chosen sidekick is analysed, so a subset needs at least one of each."""
    if models is None or models == "all":
        return list(M.BASES), list(M.SIDEKICKS)
    models = [models] if isinstance(models, str) else list(models)
    unknown = [k for k in models if k not in M.BASES and k not in M.SIDEKICKS]
    if unknown:
        raise ValueError(f"unknown model keys {unknown}; choose from {list(M.BASES) + list(M.SIDEKICKS)}")
    bases, sidekicks = [k for k in M.BASES if k in models], [k for k in M.SIDEKICKS if k in models]
    if not bases or not sidekicks:
        raise ValueError(f"MODELS needs at least one base {list(M.BASES)} and one sidekick {list(M.SIDEKICKS)}")
    return bases, sidekicks


def fitted_roles(dataset: str, models="all") -> tuple[list[str], list[str]]:
    """Bases and sidekicks for the test-data steps: "all" means every model in the frozen fits; a list
    must be covered by them (temperatures and the Duo weights of all its pairs)."""
    path = fits_path(dataset)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run the fit step first")
    fits = read_json(path)
    fitted = [k for k in fits["temperatures"] if k in M.BASES or k in M.SIDEKICKS]
    bases, sidekicks = roles(fitted if models is None or models == "all" else models)
    missing = [k for k in bases + sidekicks if k not in fits["temperatures"]]
    missing += [pair_name(b, s) for b, s in pairs(bases, sidekicks) if pair_name(b, s) not in fits["duo_weights"]]
    if missing:
        raise ValueError(f"{path.name} has no fit for {missing}: run the fit step with these models first")
    return bases, sidekicks


def run(dataset: str, step: str, require_committed: bool = True, models="all"):
    """One analysis step on `models` ("all" or a list of keys). The fit step fits exactly these models;
    the test-data steps use them, or with "all" every model in the frozen fits."""
    if step == "fit":
        bases, sidekicks = roles(models)
        return fit(dataset, bases, sidekicks, extra_models=())
    if step == "evaluate":
        bases, sidekicks = fitted_roles(dataset, models)
        return evaluate_dataset(dataset, require_committed=require_committed, bases=bases, sidekicks=sidekicks)
    if step == "sensitivity":
        bases, sidekicks = fitted_roles(dataset, models)
        return sensitivity(dataset, require_committed=require_committed, bases=bases, sidekicks=sidekicks)
    if step == "figures":
        from . import plots

        return plots.make_figures(dataset)
    if step == "claims":
        from . import claims

        return claims.run()  # every evaluated dataset [GAP G27]
    raise ValueError(f"unknown analysis step {step!r}")


def fits_table(dataset: str):
    import pandas as pd

    fits = read_json(fits_path(dataset))
    rows = [{"pair": k, **v} for k, v in fits["duo_weights"].items()]
    return pd.DataFrame(rows)


def metrics_table(dataset: str):
    import pandas as pd

    return pd.read_csv(results_dir() / dataset / "metrics.csv")
