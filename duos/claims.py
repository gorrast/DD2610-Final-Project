"""Claim checks fixed before any test metric existed (`docs/claim-checks.md`, gap G27).

Reads `results/<dataset>/metrics.csv` and `bootstrap.csv` (the `evaluate` step) and writes
`results/claims.csv`, `results/claims.md` and `results/base_reference.csv`. All thresholds below
are G27 defaults; the claims themselves are quoted from the paper in `docs/claim-checks.md`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .env import results_dir
from .paper_reference import BASE_REFERENCE, DISPLAY_SCALE

DATASETS = ("imagenet", "imagenetv2", "caltech256")
FIT_DATASETS = ("imagenet", "caltech256")  # V2 reuses the ImageNet fits [USER 2026-12-02]
HIGHER_IS_BETTER = {"acc": True, "auroc": True, "sac98": True, "aurc": False, "nll": False, "brier": False,
                    "ece": False}
PP = {"acc": 100.0, "auroc": 100.0, "sac98": 100.0, "ece": 100.0, "aurc": 100.0, "nll": 1.0, "brier": 1.0}
MIN_BALANCE = 0.10  # [P §5.1] "after the FLOPs balance reaches 10%"
EFFICIENT = (0.10, 0.30)  # [P Abstract] "~10-20% more computation"; [P App. F.2] "0.1 < FB < 0.3"
MOSTLY = 0.8  # [GAP G27]
NEAR_ALL = 11 / 12  # [GAP G27] "almost all": 11 of 12 pairs
SMALL_DROP_PP = 1.0  # [GAP G27] C2: a "minor" accuracy drop
LITTLE_ECE_PP = 1.0  # [GAP G27] C7: "little improvement" in ECE
SAC_MATCH_PP = 1.0  # [GAP G27] C11: UQ-only "matches" the Duo
HARM_HOLDS, HARM_MOSTLY = 0.05, 0.10  # [GAP G27] C14: "almost never harms"
EFFICIENT_METRICS = ("acc", "auroc", "aurc", "sac98")
HARM_METRICS = ("acc", "auroc", "aurc", "sac98", "nll", "brier")


@dataclass
class Cmp:
    """One method of one pair against the temperature-scaled base, on one metric."""

    base: str
    sidekick: str
    balance: float
    method: str
    metric: str
    value: float
    base_value: float
    diff: float
    ci_low: float
    ci_high: float

    @property
    def better(self) -> bool:
        return self.diff > 0 if HIGHER_IS_BETTER[self.metric] else self.diff < 0

    @property
    def sig_better(self) -> bool:
        return self.ci_low > 0 if HIGHER_IS_BETTER[self.metric] else self.ci_high < 0

    @property
    def sig_worse(self) -> bool:
        return self.ci_high < 0 if HIGHER_IS_BETTER[self.metric] else self.ci_low > 0

    @property
    def no_information(self) -> bool:
        # SAC@98 of 0 for both: no coverage reaches 98% accuracy, nothing to compare
        return self.metric == "sac98" and self.value == 0 and self.base_value == 0


def load_comparisons(dataset: str) -> tuple[list[Cmp], "object"]:
    import pandas as pd

    d = results_dir() / dataset
    metrics = pd.read_csv(d / "metrics.csv")
    boot = pd.read_csv(d / "bootstrap.csv")
    base = metrics[(metrics["kind"] == "single") & (metrics["method"] == "ts")].set_index("base")
    ci = {(r.base, r.sidekick, r.method, r.metric): (r.diff, r.ci_low, r.ci_high) for r in boot.itertuples()}
    out = []
    for r in metrics[(metrics["kind"] == "pair") & (metrics["method"] != "base_ts")].itertuples():
        for metric in HIGHER_IS_BETTER:
            value = getattr(r, metric)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                continue  # NLL and Brier of the UQ-only Duo are undefined [GAP G26]
            b = float(base.loc[r.base, metric])
            diff, lo, hi = ci.get((r.base, r.sidekick, r.method, metric), (value - b, np.nan, np.nan))
            if not math.isclose(diff, value - b, rel_tol=1e-9, abs_tol=1e-12):
                raise RuntimeError(f"{dataset} {r.base}+{r.sidekick} {r.method} {metric}: bootstrap.csv and "
                                   "metrics.csv disagree")
            out.append(Cmp(r.base, r.sidekick, float(r.balance), r.method, metric, float(value), b, float(diff),
                           float(lo), float(hi)))
    return out, metrics


def _select(cmps, method=None, metric=None, where=None):
    return [c for c in cmps if (method is None or c.method == method) and (metric is None or c.metric == metric)
            and (where is None or where(c))]


def _verdict(n: int, n_holds: int, n_mostly: int, need_holds: int) -> str:
    if n == 0:
        return "n/a"
    if n_holds >= need_holds:
        return "holds"
    if n_mostly >= MOSTLY * n - 1e-9:
        return "mostly"
    return "fails"


def overall(verdicts) -> str:
    v = [x for x in verdicts if x != "n/a"]
    if not v:
        return "n/a"
    if all(x == "holds" for x in v):
        return "holds"
    if all(x in ("holds", "mostly") for x in v):
        return "mostly"
    if any(x in ("holds", "mostly") for x in v):
        return "partly"
    return "differs" if all(x.startswith("differs") for x in v) else "fails"


def _row(claim, dataset, verdict, n, n_holds=None, n_mostly=None, detail=""):
    return {"claim": claim, "dataset": dataset, "verdict": verdict, "n": n, "n_holds_condition": n_holds,
            "n_mostly_condition": n_mostly, "detail": detail}


def _smallest_pairs(cmps):
    by_base = {}
    for c in cmps:
        if c.base not in by_base or c.balance < by_base[c.base]:
            by_base[c.base] = c.balance
    return {(b, bal) for b, bal in by_base.items()}


def _pp(c: Cmp, x: float) -> str:
    return f"{x * PP[c.metric]:+.2f}"


def check_dataset(dataset: str, cmps: list[Cmp]) -> list[dict]:
    rows = []
    above = lambda c: c.balance >= MIN_BALANCE - 1e-12  # noqa: E731
    below = lambda c: c.balance < MIN_BALANCE - 1e-12  # noqa: E731
    efficient = lambda c: EFFICIENT[0] - 1e-12 <= c.balance <= EFFICIENT[1] + 1e-12  # noqa: E731

    # C1 accuracy at balance >= 0.10
    s = _select(cmps, "duo", "acc", above)
    n_sig = sum(c.sig_better for c in s)
    rows.append(_row("C1", dataset, _verdict(len(s), sum(c.better for c in s), sum(c.better for c in s), len(s)),
                     len(s), sum(c.better for c in s), sum(c.better for c in s),
                     f"{sum(c.better for c in s)}/{len(s)} better, {n_sig} significantly; median diff "
                     f"{np.median([c.diff * 100 for c in s]) if s else float('nan'):+.2f} pp"))

    # C2 smallest Duos: no significant gain and at most a minor drop
    s = _select(cmps, "duo", "acc", below)
    ok = [not c.sig_better and c.diff * 100 >= -SMALL_DROP_PP for c in s]
    if not s:
        v = "n/a"
    elif all(ok):
        v = "holds"
    elif any(c.sig_better for c in s):
        v = "differs (significant gain)"
    else:
        v = "differs (drop > 1 pp)"
    rows.append(_row("C2", dataset, v, len(s), sum(ok), None,
                     "; ".join(f"{c.base}+{c.sidekick} {c.diff * 100:+.2f} pp [{c.ci_low * 100:+.2f}, "
                               f"{c.ci_high * 100:+.2f}]" for c in s)))

    # C3 Unweighted Duo below the base at the smallest balance
    smallest = _smallest_pairs(_select(cmps, "duo_unweighted", "acc"))
    s = _select(cmps, "duo_unweighted", "acc", lambda c: (c.base, c.balance) in smallest)
    sig_neg = sum(c.ci_high < 0 for c in s)
    neg = sum(c.diff < 0 for c in s)
    v = "n/a" if not s else ("holds" if sig_neg == len(s) else ("mostly" if neg == len(s) else "fails"))
    rows.append(_row("C3", dataset, v, len(s), sig_neg, neg,
                     "; ".join(f"{c.base}+{c.sidekick} {c.diff * 100:+.2f} pp [{c.ci_low * 100:+.2f}, "
                               f"{c.ci_high * 100:+.2f}]" for c in s)))

    # C5 AUROC of the Duo, almost all pairs
    s = _select(cmps, "duo", "auroc")
    k = sum(c.better for c in s)
    rows.append(_row("C5", dataset, _verdict(len(s), k, k, math.ceil(NEAR_ALL * len(s) - 1e-9)), len(s), k, k,
                     f"{k}/{len(s)} better, {sum(c.sig_better for c in s)} significantly"))

    # C6 AUROC of the UQ-only Duo
    s = _select(cmps, "duo_uq", "auroc")
    duo = {(c.base, c.sidekick): c for c in _select(cmps, "duo", "auroc")}
    ratios = [c.diff / duo[(c.base, c.sidekick)].diff for c in s if duo[(c.base, c.sidekick)].diff > 0]
    k_sig, k = sum(c.sig_better for c in s), sum(c.better for c in s)
    rows.append(_row("C6", dataset, _verdict(len(s), k_sig, k, math.ceil(NEAR_ALL * len(s) - 1e-9)), len(s), k_sig, k,
                     f"{k_sig}/{len(s)} significantly better, {k} better; median UQ-only/Duo AUROC gain "
                     f"{np.median(ratios) if ratios else float('nan'):.2f}"))

    # C7 ECE changes little
    s = _select(cmps, "duo", "ece")
    med = float(np.median([abs(c.diff) * 100 for c in s])) if s else float("nan")
    base_ece = sorted({(c.base, round(c.base_value * 100, 2)) for c in s})
    rows.append(_row("C7", dataset, "n/a" if not s else ("holds" if med <= LITTLE_ECE_PP else "fails"), len(s),
                     None, None, f"median abs diff {med:.2f} pp; base ECE " +
                     ", ".join(f"{b} {e:.2f}%" for b, e in base_ece)))

    # C8 AURC of the Duo at balance >= 0.10, significant
    s = _select(cmps, "duo", "aurc", above)
    k_sig, k = sum(c.sig_better for c in s), sum(c.better for c in s)
    rows.append(_row("C8", dataset, _verdict(len(s), k_sig, k, len(s)), len(s), k_sig, k,
                     f"{k_sig}/{len(s)} significantly better, {k} better"))

    # C9 AURC of the UQ-only Duo at balance >= 0.10
    s = _select(cmps, "duo_uq", "aurc", above)
    k_sig, k = sum(c.sig_better for c in s), sum(c.better for c in s)
    rows.append(_row("C9", dataset, _verdict(len(s), k_sig, k, math.ceil(MOSTLY * len(s) - 1e-9)), len(s), k_sig, k,
                     f"{k_sig}/{len(s)} significantly better, {k} better"))

    # C10 SAC@98 of the Duo, all pairs, minus no-information comparisons
    s_all = _select(cmps, "duo", "sac98")
    s = [c for c in s_all if not c.no_information]
    k_sig, k = sum(c.sig_better for c in s), sum(c.better for c in s)
    rows.append(_row("C10", dataset, _verdict(len(s), k_sig, k, len(s)), len(s), k_sig, k,
                     f"{k_sig}/{len(s)} significantly better, {k} better; {len(s_all) - len(s)} n/a (both 0)"))

    # C11 UQ-only SAC@98 matches the Duo
    uq = {(c.base, c.sidekick): c for c in _select(cmps, "duo_uq", "sac98")}
    pairs_ = [(c, uq[(c.base, c.sidekick)]) for c in s_all if (c.base, c.sidekick) in uq]
    pairs_ = [(d, u) for d, u in pairs_ if not (d.value == 0 and u.value == 0)]
    gaps = [(u.value - d.value) * 100 for d, u in pairs_]
    k = sum(abs(g) <= SAC_MATCH_PP for g in gaps)
    rows.append(_row("C11", dataset, _verdict(len(gaps), k, k, math.ceil(NEAR_ALL * len(gaps) - 1e-9)), len(gaps),
                     k, k, f"{k}/{len(gaps)} within 1 pp; UQ-only minus Duo from "
                     f"{min(gaps) if gaps else float('nan'):+.2f} to {max(gaps) if gaps else float('nan'):+.2f} pp"))

    # C12 NLL and Brier at balance >= 0.10
    nll = {(c.base, c.sidekick): c for c in _select(cmps, "duo", "nll", above)}
    brier = {(c.base, c.sidekick): c for c in _select(cmps, "duo", "brier", above)}
    both = [nll[p].better and brier[p].better for p in nll if p in brier]
    k = sum(both)
    rows.append(_row("C12", dataset, _verdict(len(both), k, k, len(both)), len(both), k, k,
                     f"{k}/{len(both)} better on both; NLL better {sum(c.better for c in nll.values())}, Brier better "
                     f"{sum(c.better for c in brier.values())}"))

    # C13 efficient window: all four headline metrics significantly better
    s = [c for c in _select(cmps, "duo", where=efficient) if c.metric in EFFICIENT_METRICS and not c.no_information]
    k_sig = sum(c.sig_better for c in s)
    rows.append(_row("C13", dataset, _verdict(len(s), k_sig, k_sig, len(s)), len(s), k_sig, k_sig,
                     f"{k_sig}/{len(s)} pair-metric cases significantly better "
                     f"({len({(c.base, c.sidekick) for c in s})} pairs in [0.10, 0.30])"))

    # C14 almost never harms
    s = [c for c in _select(cmps, "duo") if c.metric in HARM_METRICS and not c.no_information]
    worse = [c for c in s if c.sig_worse]
    frac = len(worse) / len(s) if s else float("nan")
    v = "n/a" if not s else ("holds" if frac <= HARM_HOLDS else ("mostly" if frac <= HARM_MOSTLY else "fails"))
    rows.append(_row("C14", dataset, v, len(s), len(worse), None,
                     f"{len(worse)}/{len(s)} significantly worse ({frac:.1%})" +
                     (": " + ", ".join(f"{c.base}+{c.sidekick} {c.metric}" for c in worse) if worse else "")))
    return rows


def _ranks(x) -> np.ndarray:
    x = np.asarray(x, float)
    ranks = np.empty(len(x))
    ranks[np.argsort(x, kind="mergesort")] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        tied = x == v
        ranks[tied] = ranks[tied].mean()  # average ranks for ties
    return ranks


def pearson(x, y) -> float:
    return float(np.corrcoef(np.asarray(x, float), np.asarray(y, float))[0, 1])


def spearman(x, y) -> float:
    return pearson(_ranks(x), _ranks(y))  # Pearson correlation of ranks [PRIOR][GAP G27]


def check_weights(dataset: str, metrics) -> list[dict]:
    """C4: learned weight ratio against balance, per base (fitted datasets only)."""
    duo = metrics[(metrics["kind"] == "pair") & (metrics["method"] == "duo")]
    met, details, ratios = 0, [], []
    for base, g in duo.groupby("base", sort=False):
        g = g.sort_values("balance")
        first = float(g["T_ratio"].iloc[0])
        rho = spearman(g["balance"], g["T_ratio"]) if len(g) > 1 else float("nan")
        ok = first > 1 and rho < 0
        met += ok
        ratios += list(g["T_ratio"])
        details.append(f"{base}: ratio at smallest balance {first:.2f}, Spearman rho {rho:+.2f}, ratios "
                       + ", ".join(f"{r:.2f}" for r in g["T_ratio"]))
    n = duo["base"].nunique()
    v = "n/a" if n == 0 else ("holds" if met == n else ("mostly" if met >= 1 else "fails"))
    detail = "; ".join(details) + (f"; largest ratio {max(ratios):.2f} (paper, Caltech: up to 7x)"
                                   if dataset == "caltech256" and ratios else "")
    return [_row("C4", dataset, v, n, met, None, detail)]


def check_size(dataset: str, metrics) -> list[dict]:
    """C15: accuracy against log FLOPs over the single models (raw logits)."""
    s = metrics[(metrics["kind"] == "single") & (metrics["method"] == "raw")]
    x, y = np.log(s["gflops"].to_numpy(float)), s["acc"].to_numpy(float)
    r, rho = pearson(x, y), spearman(x, y)
    return [_row("C15", dataset, "holds" if r > 0 else "fails", len(s), None, None,
                 f"Pearson r {r:+.2f}, Spearman rho {rho:+.2f} over {len(s)} models")]


def base_reference(dataset: str, metrics) -> list[dict]:
    rows = []
    ts = metrics[(metrics["kind"] == "single") & (metrics["method"] == "ts")].set_index("base")
    for (key, ds), ref in BASE_REFERENCE.items():
        if ds != dataset or key not in ts.index:
            continue
        for metric, paper in ref.items():
            ours = float(ts.loc[key, metric]) * DISPLAY_SCALE[metric]
            rows.append({"dataset": dataset, "base": key, "metric": metric, "display_scale": DISPLAY_SCALE[metric],
                         "ours": round(ours, 3), "paper_approx": paper, "diff": round(ours - paper, 3)})
    return rows


ORDER = [f"C{i}" for i in range(1, 16)]
DATASET_NAMES = {"imagenet": "ImageNet", "imagenetv2": "ImageNet V2", "caltech256": "Caltech 256"}


def run(datasets=DATASETS) -> list[dict]:
    from .pipeline import _write_csv

    rows, ref = [], []
    present = [d for d in datasets if (results_dir() / d / "bootstrap.csv").exists()]
    for dataset in present:
        cmps, metrics = load_comparisons(dataset)
        rows += check_dataset(dataset, cmps)
        if dataset in FIT_DATASETS:
            rows += check_weights(dataset, metrics)
        rows += check_size(dataset, metrics)
        ref += base_reference(dataset, metrics)
    rows.sort(key=lambda r: (ORDER.index(r["claim"]), DATASETS.index(r["dataset"])))
    _write_csv(results_dir() / "claims.csv", rows)
    _write_csv(results_dir() / "base_reference.csv", ref)
    (results_dir() / "claims.md").write_text(markdown(rows, present), encoding="utf-8")
    return rows


def markdown(rows, datasets) -> str:
    lines = ["| Claim | " + " | ".join(DATASET_NAMES[d] for d in datasets) + " | Overall |",
             "|---|" + "---|" * (len(datasets) + 1)]
    for claim in ORDER:
        cells = {r["dataset"]: r for r in rows if r["claim"] == claim}
        if not cells:
            continue
        verdicts = [cells[d]["verdict"] for d in datasets if d in cells]
        line = [claim] + [(cells[d]["verdict"] if d in cells else "(same fits as ImageNet)" if claim == "C4" else "")
                          for d in datasets] + [overall(verdicts)]
        lines.append("| " + " | ".join(line) + " |")
    lines += ["", "Details:", ""]
    for r in rows:
        lines.append(f"- {r['claim']} {DATASET_NAMES[r['dataset']]}: {r['verdict']}. {r['detail']}")
    return "\n".join(lines) + "\n"
