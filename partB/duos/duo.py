"""Single-model predictors and the Duo methods [P §3.1].

Every method is a function of held-out (validation) logits, which fix its parameters, and of the
logits it is applied to. The four compared methods [USER 2026-12-02]:

- `base_ts`: the base model with temperature scaling [P §4].
- `duo_unweighted`: f = 0.5 f_large + 0.5 f_small on raw logits [P §3.1][GAP G2].
- `duo`: f = T_large f_large + T_small f_small with weights fitted on validation NLL [P §3.1].
- `duo_uq`: the base model's prediction, with the uncertainty of the learned Duo:
  1 - softmax(f_duo)[y_hat_large] [P §3.1].
"""

from __future__ import annotations

import numpy as np

from .calibration import FitResult, fit_duo_weights, fit_temperature
from .metrics import SampleStats, stats_from_logits

METHODS = ("base_ts", "duo_unweighted", "duo", "duo_uq")
METHOD_LABELS = {
    "base": "Base (raw)",
    "base_ts": "Base + temperature scaling",
    "duo_unweighted": "Unweighted Duo",
    "duo": "Asymmetric Duo (learned weights)",
    "duo_uq": "UQ-only Duo",
}


def single_raw(z: np.ndarray, labels: np.ndarray) -> SampleStats:
    return stats_from_logits(z, labels)


def single_ts(z: np.ndarray, labels: np.ndarray, temperature: float) -> SampleStats:
    return stats_from_logits(np.asarray(z, dtype=np.float64) / temperature, labels)  # [GAP G1] z / T


def combine(z_large: np.ndarray, z_small: np.ndarray, t_large: float, t_small: float) -> np.ndarray:
    """f_duo = T_large f_large + T_small f_small [P §3.1]."""
    return t_large * np.asarray(z_large, dtype=np.float64) + t_small * np.asarray(z_small, dtype=np.float64)


def duo_unweighted(z_large, z_small, labels) -> SampleStats:
    return stats_from_logits(combine(z_large, z_small, 0.5, 0.5), labels)  # [P §3.1][GAP G2]


def duo_learned(z_large, z_small, labels, t_large: float, t_small: float) -> SampleStats:
    return stats_from_logits(combine(z_large, z_small, t_large, t_small), labels)  # [P §3.1]


def duo_uq_only(z_large, z_small, labels, t_large: float, t_small: float) -> SampleStats:
    """Prediction argmax f_large; uncertainty from the learned Duo at that class [P §3.1][GAP G26]."""
    pred_large = np.asarray(z_large).argmax(axis=1)
    return stats_from_logits(combine(z_large, z_small, t_large, t_small), labels, pred=pred_large,
                             full_distribution=False)


def fit_pair(val_large, val_small, val_labels, method: str = "lbfgs",
             init: tuple[float, float] = (1.0, 1.0)) -> FitResult:
    return fit_duo_weights(val_large, val_small, val_labels, method=method, init=init)


def fit_single(val_logits, val_labels, method: str = "lbfgs") -> FitResult:
    return fit_temperature(val_logits, val_labels, method=method)


def pair_predictions(z_large, z_small, labels, temperature_large: float, weights: tuple[float, float]) -> dict:
    """SampleStats of the four methods of one (base, sidekick) pair on one split."""
    t_l, t_s = weights
    return {
        "base_ts": single_ts(z_large, labels, temperature_large),
        "duo_unweighted": duo_unweighted(z_large, z_small, labels),
        "duo": duo_learned(z_large, z_small, labels, t_l, t_s),
        "duo_uq": duo_uq_only(z_large, z_small, labels, t_l, t_s),
    }
