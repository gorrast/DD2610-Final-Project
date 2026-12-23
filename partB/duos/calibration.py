"""Temperature scaling and Duo weight fitting on held-out logits [P §3.1, §4].

Both fits minimise the mean negative log-likelihood on the validation (calibration) logits with
torch L-BFGS and a strong-Wolfe line search in float64 [GAP G1]. Only the logits passed in are
used, so test logits can never influence a fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

LBFGS_OPTIONS = dict(  # [GAP G1] [LIB torch==2.14.1: optim.LBFGS]
    lr=1.0,
    max_iter=500,
    tolerance_grad=1e-10,
    tolerance_change=1e-14,
    history_size=100,
    line_search_fn="strong_wolfe",
)


@dataclass
class FitResult:
    params: tuple[float, ...]
    nll: float  # validation NLL at the optimum
    nll_init: float  # validation NLL at the initial point
    iterations: int
    converged: bool
    grad_norm: float


def _to64(x) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=torch.float64)


def _minimise(objective, init: list[float], method: str = "lbfgs", adam_steps: int = 5000,
              adam_lr: float = 0.01) -> FitResult:
    theta = torch.tensor(init, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        nll_init = float(objective(theta))
    iterations = 0
    if method == "lbfgs":
        opt = torch.optim.LBFGS([theta], **LBFGS_OPTIONS)

        def closure():
            nonlocal iterations
            iterations += 1
            opt.zero_grad()
            loss = objective(theta)
            loss.backward()
            return loss

        for _ in range(20):  # restarts in case max_iter stopped the run early
            opt.step(closure)
            if theta.grad is not None and float(theta.grad.abs().max()) <= LBFGS_OPTIONS["tolerance_grad"]:
                break
    elif method == "adam":  # G1 sensitivity
        opt = torch.optim.Adam([theta], lr=adam_lr)
        for _ in range(adam_steps):
            opt.zero_grad()
            loss = objective(theta)
            loss.backward()
            opt.step()
            iterations += 1
    else:
        raise ValueError(f"unknown method {method!r}")
    theta.grad = None
    loss = objective(theta)
    loss.backward()
    grad_norm = float(theta.grad.norm())
    return FitResult(tuple(float(v) for v in theta.detach()), float(loss.detach()), nll_init,
                     iterations, grad_norm < 1e-6, grad_norm)


def fit_temperature(logits, labels, method: str = "lbfgs", init_temperature: float = 1.0) -> FitResult:
    """Single-model temperature scaling: p = softmax(z / T) [P §4: temperature scaling with L-BFGS].

    T is optimised through log T so it stays positive [GAP G1]. Returns params = (T,).
    """
    z, y = _to64(logits), torch.as_tensor(np.asarray(labels), dtype=torch.long)

    def objective(theta):
        return F.cross_entropy(z / torch.exp(theta[0]), y)

    res = _minimise(objective, [float(np.log(init_temperature))], method)
    return FitResult((float(np.exp(res.params[0])),), res.nll, res.nll_init, res.iterations,
                     res.converged, res.grad_norm)


def fit_duo_weights(logits_large, logits_small, labels, method: str = "lbfgs",
                    init: tuple[float, float] = (1.0, 1.0)) -> FitResult:
    """Learned Duo weights: f_duo = T_large * f_large + T_small * f_small, fitted by minimising the
    validation NLL [P §3.1]. Unconstrained, initialised at (1, 1) [GAP G1].
    Returns params = (T_large, T_small)."""
    zl, zs = _to64(logits_large), _to64(logits_small)
    y = torch.as_tensor(np.asarray(labels), dtype=torch.long)

    def objective(theta):
        return F.cross_entropy(theta[0] * zl + theta[1] * zs, y)

    return _minimise(objective, list(init), method)
