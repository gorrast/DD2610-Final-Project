"""Evaluation metrics: accuracy, NLL, Brier, ECE, AUROC, AURC and SAC@98 [P §5, App. G].

All metrics are computed in float64 from per-sample statistics, so a whole test set never has to be
held as a probability matrix. Ranking metrics order samples by the uncertainty score
`u = log(1 - p_hat)`, where `p_hat` is the probability of the predicted class [GAP G5].

Every ranking metric also accepts integer resampling counts `w` (one per sample), which is how the
paired bootstrap evaluates a resample without copying the data [GAP G22]. With `w = None` (all ones)
they reduce to the usual definitions; the tests check both against direct computations.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

CHUNK_ROWS = 8192
ECE_BINS = 15  # [GAP G3]
SAC_THRESHOLD = 0.98  # [P §5.4] SAC@98


# ----------------------------------------------------------------------------------------------
# Per-sample statistics


@dataclass
class SampleStats:
    """Per-sample quantities of one predictor on one dataset split."""

    pred: np.ndarray  # predicted class (n,)
    correct: np.ndarray  # bool (n,)
    conf: np.ndarray  # probability assigned to the predicted class (n,)
    uscore: np.ndarray  # log(1 - conf), computed without cancellation (n,) [GAP G5]
    nll: np.ndarray | None  # -log p(y) (n,); None without a full distribution [GAP G26]
    brier: np.ndarray | None  # mean over classes of (p - onehot)^2 (n,) [GAP G4]; None as above

    def __len__(self) -> int:
        return len(self.correct)

    def subset(self, index: np.ndarray) -> "SampleStats":
        def pick(a):
            return None if a is None else a[index]

        return SampleStats(self.pred[index], self.correct[index], self.conf[index], self.uscore[index],
                           pick(self.nll), pick(self.brier))


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    m = z.max(axis=1, keepdims=True)
    out = z - m
    out -= np.log(np.exp(out).sum(axis=1, keepdims=True))
    return out


def softmax(z: np.ndarray) -> np.ndarray:
    return np.exp(log_softmax(z))


def _logsumexp_rows(z: np.ndarray) -> np.ndarray:
    m = z.max(axis=1)
    finite = np.isfinite(m)
    m_safe = np.where(finite, m, 0.0)
    return np.where(finite, m_safe + np.log(np.exp(z - m_safe[:, None]).sum(axis=1)), m)


def stats_from_logits(z: np.ndarray, labels: np.ndarray, pred: np.ndarray | None = None,
                      full_distribution: bool = True) -> SampleStats:
    """Per-sample statistics of the predictive distribution softmax(z).

    `pred` defaults to argmax z. The UQ-only Duo passes the base model's prediction and
    `full_distribution=False` [P §3.1][GAP G26]. The uncertainty score is
    log(1 - p_pred) = LSE(z without pred) - LSE(z) [GAP G5]: it orders samples exactly like
    1 - p_pred but keeps its resolution when p_pred rounds to 1.
    """
    z = np.asarray(z)
    labels = np.asarray(labels, dtype=np.int64)
    n, c = z.shape
    if pred is None:
        pred = z.argmax(axis=1)
    pred = np.asarray(pred, dtype=np.int64)
    conf = np.empty(n)
    uscore = np.empty(n)
    nll = np.empty(n) if full_distribution else None
    brier = np.empty(n) if full_distribution else None
    for s in range(0, n, CHUNK_ROWS):
        e = min(n, s + CHUNK_ROWS)
        zc = np.asarray(z[s:e], dtype=np.float64)
        rows = np.arange(e - s)
        lse = _logsumexp_rows(zc)
        zp = zc[rows, pred[s:e]]
        masked = zc.copy()
        masked[rows, pred[s:e]] = -np.inf
        lse_rest = _logsumexp_rows(masked)
        conf[s:e] = np.exp(zp - lse)
        uscore[s:e] = lse_rest - lse
        if full_distribution:
            logp = zc - lse[:, None]
            p = np.exp(logp)
            p_y = p[rows, labels[s:e]]
            nll[s:e] = -logp[rows, labels[s:e]]
            brier[s:e] = ((p * p).sum(axis=1) - 2.0 * p_y + 1.0) / c  # [GAP G4] mean over classes
    return SampleStats(pred, pred == labels, conf, uscore, nll, brier)


# ----------------------------------------------------------------------------------------------
# Simple averages


def _weights(n: int, w) -> np.ndarray:
    return np.ones(n) if w is None else np.asarray(w, dtype=np.float64)


def accuracy(correct: np.ndarray, w=None) -> float:
    wt = _weights(len(correct), w)
    return float((wt * correct).sum() / wt.sum())


def weighted_mean(values: np.ndarray | None, w=None) -> float:
    if values is None:
        return float("nan")
    wt = _weights(len(values), w)
    return float((wt * values).sum() / wt.sum())


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = ECE_BINS, w=None) -> float:
    """Expected calibration error with `n_bins` equal-width confidence bins [GAP G3].

    Bins are right-closed, (b/B, (b+1)/B]; a confidence of exactly 0 goes to the first bin.
    """
    wt = _weights(len(conf), w)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, n_bins - 1)
    gap = np.bincount(idx, weights=wt * (correct.astype(np.float64) - conf), minlength=n_bins)
    return float(np.abs(gap).sum() / wt.sum())


# ----------------------------------------------------------------------------------------------
# Ranking metrics


class Ranking:
    """Samples sorted by increasing uncertainty (most confident first).

    Ties in the score keep the sample order (stable sort) [GAP G5]; AUROC gives tied pairs half
    credit, as the Mann-Whitney statistic does.
    """

    def __init__(self, uscore: np.ndarray, correct: np.ndarray):
        uscore = np.asarray(uscore, dtype=np.float64)
        if np.isnan(uscore).any():
            raise ValueError("uncertainty scores contain NaN")
        self.n = len(uscore)
        self.order = np.argsort(uscore, kind="stable")
        s = uscore[self.order]
        self.err = (~np.asarray(correct, dtype=bool))[self.order].astype(np.float64)
        new_group = np.empty(self.n, dtype=bool)
        if self.n:
            new_group[0] = True
            new_group[1:] = s[1:] != s[:-1]
        self.group = np.cumsum(new_group) - 1
        self.n_groups = int(self.group[-1]) + 1 if self.n else 0

    def _counts(self, w) -> np.ndarray:
        if w is None:
            return np.ones(self.n)
        w = np.asarray(w)
        if np.any(w < 0) or np.any(w != np.round(w)):
            raise ValueError("ranking metrics accept non-negative integer counts only")
        return w[self.order].astype(np.float64)

    def auroc(self, w=None) -> float:
        """Area under the ROC curve for separating wrong (positive) from correct predictions by
        the uncertainty score: P(u_wrong > u_correct) + 0.5 P(tie) [P §5.2]."""
        wo = self._counts(w)
        wrong_g = np.bincount(self.group, weights=wo * self.err, minlength=self.n_groups)
        right_g = np.bincount(self.group, weights=wo * (1.0 - self.err), minlength=self.n_groups)
        n_wrong, n_right = wrong_g.sum(), right_g.sum()
        if n_wrong == 0 or n_right == 0:
            return float("nan")
        right_before = np.cumsum(right_g) - right_g
        return float((wrong_g * (right_before + 0.5 * right_g)).sum() / (n_wrong * n_right))

    def aurc(self, w=None) -> float:
        """Area under the risk-coverage curve: the mean, over the coverages k/n, k = 1..n, of the
        error rate among the k most confident samples [P §5.3][GAP G5]."""
        wo = self._counts(w)
        keep = wo > 0
        wb, e = wo[keep], self.err[keep]
        b = np.cumsum(wb)  # block ends
        a = b - wb  # block starts
        total = b[-1]
        harmonic = _harmonic(int(total))
        e_end = np.cumsum(wb * e)
        e_a = e_end - wb * e
        ai, bi = a.astype(np.int64), b.astype(np.int64)
        # sum_{k=a+1}^{b} (E_a + e (k - a)) / k = (E_a - e a)(H_b - H_a) + e (b - a)
        block = (e_a - e * a) * (harmonic[bi] - harmonic[ai]) + e * (b - a)
        return float(block.sum() / total)

    def sac(self, threshold: float = SAC_THRESHOLD, w=None) -> float:
        """Selective accuracy constraint: the largest coverage k/n at which the k most confident
        samples have accuracy >= threshold; 0 if there is none [P §5.4][GAP G6]."""
        frac = Fraction(threshold).limit_denominator(10**6)
        p, q = frac.numerator, frac.denominator
        wo = self._counts(w)
        keep = wo > 0
        wb, e = wo[keep].astype(np.int64), self.err[keep].astype(np.int64)
        b = np.cumsum(wb)
        a = b - wb
        right_end = np.cumsum(wb * (1 - e))
        right_a = right_end - wb * (1 - e)
        total = int(b[-1])
        # Correct block: accuracy rises within the block, so test its end.
        ok_right = (e == 0) & (q * right_end >= p * b)
        best_right = b[ok_right].max() if ok_right.any() else 0
        # Wrong block: correct count fixed at right_a; largest k <= b with q*right_a >= p*k.
        kmax = np.minimum(b, (q * right_a) // p)
        ok_wrong = (e == 1) & (kmax > a)
        best_wrong = kmax[ok_wrong].max() if ok_wrong.any() else 0
        return float(max(best_right, best_wrong) / total)


_HARMONIC_CACHE = np.zeros(1)


def _harmonic(n: int) -> np.ndarray:
    global _HARMONIC_CACHE
    if len(_HARMONIC_CACHE) <= n:
        k = np.arange(1, n + 1, dtype=np.float64)
        _HARMONIC_CACHE = np.concatenate([[0.0], np.cumsum(1.0 / k)])
    return _HARMONIC_CACHE


def auroc(uscore, correct, w=None) -> float:
    return Ranking(uscore, correct).auroc(w)


def aurc(uscore, correct, w=None) -> float:
    return Ranking(uscore, correct).aurc(w)


def sac(uscore, correct, threshold: float = SAC_THRESHOLD, w=None) -> float:
    return Ranking(uscore, correct).sac(threshold, w)


def risk_coverage_curve(uscore, correct) -> tuple[np.ndarray, np.ndarray]:
    """Coverage k/n and selective risk of the k most confident samples, k = 1..n."""
    r = Ranking(uscore, correct)
    k = np.arange(1, r.n + 1)
    return k / r.n, np.cumsum(r.err) / k


# ----------------------------------------------------------------------------------------------
# All metrics of one predictor

PRIMARY = ("acc", "auroc", "aurc", "sac98")  # [USER 2026-12-02] primary metrics
SECONDARY = ("nll", "brier", "ece")  # [USER 2026-12-02] secondary metrics
ALL_METRICS = PRIMARY + SECONDARY


def evaluate(stats: SampleStats, w=None, ranking: Ranking | None = None, n_bins: int = ECE_BINS,
             threshold: float = SAC_THRESHOLD) -> dict[str, float]:
    """All metrics as fractions (not percentages); NLL and Brier are NaN without a distribution."""
    r = ranking if ranking is not None else Ranking(stats.uscore, stats.correct)
    return {
        "acc": accuracy(stats.correct, w),
        "auroc": r.auroc(w),
        "aurc": r.aurc(w),
        "sac98": r.sac(threshold, w),
        "nll": weighted_mean(stats.nll, w),
        "brier": weighted_mean(stats.brier, w),
        "ece": ece(stats.conf, stats.correct, n_bins, w),
    }


# ----------------------------------------------------------------------------------------------
# Variants for the sensitivity analysis (unweighted)


def float32_uncertainty(z: np.ndarray, pred: np.ndarray | None = None) -> np.ndarray:
    """1 - p_pred from a float32 softmax: the usual score, which ties at 0 when p_pred rounds to 1
    (G5 sensitivity)."""
    z = np.asarray(z, dtype=np.float32)
    if pred is None:
        pred = z.argmax(axis=1)
    out = np.empty(len(z), dtype=np.float32)
    for s in range(0, len(z), CHUNK_ROWS):
        e = min(len(z), s + CHUNK_ROWS)
        zc = z[s:e] - z[s:e].max(axis=1, keepdims=True)
        p = np.exp(zc)
        p /= p.sum(axis=1, keepdims=True)
        out[s:e] = np.float32(1.0) - p[np.arange(e - s), pred[s:e]]
    return out


def aurc_tie_boundaries(uscore, correct) -> float:
    """AURC where a group of tied scores enters as a whole: every coverage inside the group gets
    the risk at the group's end (G5 sensitivity)."""
    r = Ranking(uscore, correct)
    k = np.arange(1, r.n + 1)
    cum_err = np.cumsum(r.err)
    group_end = np.searchsorted(r.group, r.group, side="right") - 1
    return float((cum_err[group_end] / (group_end + 1)).mean())


def random_tie_order(uscore, seed: int) -> np.ndarray:
    """Score perturbed by a random tie-breaker rank, for random tie-breaking (G5 sensitivity)."""
    uscore = np.asarray(uscore, dtype=np.float64)
    perm = np.random.default_rng(seed).permutation(len(uscore))
    order = np.lexsort((perm, uscore))
    ranks = np.empty(len(uscore))
    ranks[order] = np.arange(len(uscore))
    return ranks


def sac_first_crossing(uscore, correct, threshold: float = SAC_THRESHOLD) -> float:
    """SAC requiring the accuracy at every lower coverage too (G6 sensitivity)."""
    r = Ranking(uscore, correct)
    frac = Fraction(threshold).limit_denominator(10**6)
    k = np.arange(1, r.n + 1)
    right = np.cumsum(1 - r.err.astype(np.int64))
    ok = frac.denominator * right >= frac.numerator * k
    if ok.all():
        return 1.0
    first_fail = int(np.argmin(ok))
    return first_fail / r.n


def sac_grid(uscore, correct, threshold: float = SAC_THRESHOLD, step: float = 0.01) -> float:
    """SAC on a coverage grid of `step` (G6 sensitivity)."""
    r = Ranking(uscore, correct)
    frac = Fraction(threshold).limit_denominator(10**6)
    right = np.cumsum(1 - r.err.astype(np.int64))
    best = 0.0
    for cov in np.arange(step, 1.0 + 1e-9, step):
        k = int(np.ceil(round(cov * r.n, 9)))
        k = min(max(k, 1), r.n)
        if frac.denominator * right[k - 1] >= frac.numerator * k:
            best = max(best, float(round(cov, 6)))
    return best
