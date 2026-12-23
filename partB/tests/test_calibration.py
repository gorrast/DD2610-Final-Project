import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import log_softmax

from duos import calibration as C
from duos import duo as Duo
from duos import metrics as Mx


def sample_labels(z, rng):
    p = np.exp(log_softmax(z, axis=1))
    u = rng.random((len(z), 1))
    return (p.cumsum(1) < u).sum(1).clip(max=z.shape[1] - 1)


def nll(theta_fn, labels):
    def f(theta):
        lp = log_softmax(theta_fn(theta), axis=1)
        return -lp[np.arange(len(labels)), labels].mean()
    return f


def test_temperature_recovered():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(20000, 10)) * 2
    y = sample_labels(z / 2.0, rng)  # true temperature 2
    res = C.fit_temperature(z, y)
    assert res.params[0] == pytest.approx(2.0, rel=0.05)
    assert res.converged and res.nll < res.nll_init


def test_duo_weights_recovered_and_match_scipy():
    rng = np.random.default_rng(1)
    zl, zs = rng.normal(size=(20000, 10)) * 2, rng.normal(size=(20000, 10)) * 2
    y = sample_labels(1.5 * zl + 0.5 * zs, rng)
    res = C.fit_duo_weights(zl, zs, y)
    assert res.params[0] == pytest.approx(1.5, rel=0.05)
    assert res.params[1] == pytest.approx(0.5, rel=0.1)
    ref = minimize(nll(lambda t: t[0] * zl + t[1] * zs, y), x0=[1.0, 1.0], method="L-BFGS-B",
                   options={"ftol": 1e-15, "gtol": 1e-10})
    assert np.allclose(res.params, ref.x, atol=1e-4)
    assert res.nll == pytest.approx(ref.fun, abs=1e-9)


def test_noise_sidekick_gets_near_zero_weight():
    rng = np.random.default_rng(2)
    zl, noise = rng.normal(size=(20000, 10)) * 2, rng.normal(size=(20000, 10)) * 2
    y = sample_labels(zl, rng)
    t_l, t_s = C.fit_duo_weights(zl, noise, y).params
    assert t_l == pytest.approx(1.0, rel=0.05)
    assert abs(t_s) < 0.03


def test_temperature_with_adam_agrees():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(5000, 5)) * 3
    y = sample_labels(z / 1.5, rng)
    a = C.fit_temperature(z, y).params[0]
    b = C.fit_temperature(z, y, method="adam").params[0]
    assert a == pytest.approx(b, rel=1e-3)


def test_duo_methods():
    rng = np.random.default_rng(4)
    zl, zs = rng.normal(size=(100, 6)), rng.normal(size=(100, 6))
    y = rng.integers(0, 6, 100)
    preds = Duo.pair_predictions(zl, zs, y, temperature_large=2.0, weights=(1.2, 0.3))
    assert set(preds) == set(Duo.METHODS)
    ref = Mx.stats_from_logits(0.5 * zl + 0.5 * zs, y)
    assert np.allclose(preds["duo_unweighted"].uscore, ref.uscore)
    assert np.allclose(preds["duo"].nll, Mx.stats_from_logits(1.2 * zl + 0.3 * zs, y).nll)
    assert np.allclose(preds["base_ts"].conf, Mx.stats_from_logits(zl / 2.0, y).conf)
    uq = preds["duo_uq"]
    assert np.array_equal(uq.pred, zl.argmax(1))
    assert uq.nll is None and uq.brier is None
    p_duo = np.exp(log_softmax(1.2 * zl + 0.3 * zs, axis=1))
    assert np.allclose(uq.conf, p_duo[np.arange(100), zl.argmax(1)])
    # the UQ-only Duo keeps the base model's accuracy
    assert np.array_equal(uq.correct, preds["base_ts"].correct)
