import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from duos import metrics as Mx


def brute_aurc(u, correct):
    order = np.argsort(u, kind="stable")
    err = ~np.asarray(correct)[order]
    k = np.arange(1, len(u) + 1)
    return float(np.mean(np.cumsum(err) / k))


def brute_sac(u, correct, num=49, den=50):  # 0.98 = 49/50, integer arithmetic
    order = np.argsort(u, kind="stable")
    c = np.asarray(correct)[order].astype(int)
    best = 0
    for k in range(1, len(u) + 1):
        if den * c[:k].sum() >= num * k:
            best = k
    return best / len(u)


def random_case(seed, n=500, ties=False):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=n)
    if ties:
        u = np.round(u, 1)
    correct = rng.random(n) < 1 / (1 + np.exp(2 * u))  # more uncertain -> more often wrong
    return u, correct


def test_stats_match_direct_softmax():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(300, 7)) * 3
    y = rng.integers(0, 7, 300)
    s = Mx.stats_from_logits(z, y)
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    onehot = np.eye(7)[y]
    assert np.array_equal(s.pred, z.argmax(1))
    assert np.allclose(s.conf, p.max(1))
    assert np.allclose(s.nll, -np.log(p[np.arange(300), y]))
    assert np.allclose(s.brier, ((p - onehot) ** 2).mean(1))
    assert np.allclose(np.exp(s.uscore), 1 - p.max(1))


def test_uncertainty_score_keeps_order_when_softmax_saturates():
    z = np.array([[0.0, 40.0, 0.0], [0.0, 50.0, 0.0], [0.0, 45.0, 1.0]])
    s = Mx.stats_from_logits(z, np.array([1, 1, 1]))
    assert np.all(s.conf == 1.0)  # float64 softmax rounds to 1 ...
    assert s.uscore[1] < s.uscore[2] < s.uscore[0]  # ... the score still ranks them
    assert np.allclose(s.uscore, [np.log(2) - 40, np.log(2) - 50, np.log(1 + np.e) - 45])


def test_uq_only_has_no_distribution_metrics():
    z = np.array([[1.0, 2.0], [3.0, 0.0]])
    s = Mx.stats_from_logits(z, np.array([0, 0]), pred=np.array([0, 0]), full_distribution=False)
    assert s.nll is None and s.brier is None
    assert np.array_equal(s.correct, [True, True])
    m = Mx.evaluate(s)
    assert np.isnan(m["nll"]) and np.isnan(m["brier"])


@pytest.mark.parametrize("ties", [False, True])
def test_auroc_matches_sklearn(ties):
    u, correct = random_case(1, ties=ties)
    assert Mx.auroc(u, correct) == pytest.approx(roc_auc_score(~correct, u), abs=1e-12)
    w = np.random.default_rng(2).integers(0, 4, len(u))
    assert Mx.Ranking(u, correct).auroc(w) == pytest.approx(roc_auc_score(~correct, u, sample_weight=w), abs=1e-12)


def test_auroc_undefined_without_errors():
    assert np.isnan(Mx.auroc(np.array([0.1, 0.2]), np.array([True, True])))


def test_aurc_hand_example():
    u = np.array([0.1, 0.2, 0.3, 0.4])
    correct = np.array([True, False, True, False])
    assert Mx.aurc(u, correct) == pytest.approx((0 + 1 / 2 + 1 / 3 + 2 / 4) / 4)


@pytest.mark.parametrize("ties", [False, True])
def test_aurc_and_sac_match_brute_force(ties):
    u, correct = random_case(3, ties=ties)
    assert Mx.aurc(u, correct) == pytest.approx(brute_aurc(u, correct), abs=1e-12)
    assert Mx.sac(u, correct) == brute_sac(u, correct)


@pytest.mark.parametrize("seed", [4, 5, 6])
def test_weighted_ranking_metrics_equal_explicit_resample(seed):
    u, correct = random_case(seed, n=300, ties=seed == 6)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(u), np.ones(len(u)) / len(u))
    idx = np.repeat(np.arange(len(u)), w)  # the resample, in original order
    r = Mx.Ranking(u, correct)
    assert r.aurc(w) == pytest.approx(brute_aurc(u[idx], correct[idx]), abs=1e-10)
    assert r.sac(0.98, w) == brute_sac(u[idx], correct[idx])
    assert r.auroc(w) == pytest.approx(roc_auc_score(~correct[idx], u[idx]), abs=1e-12)


def test_sac_cases():
    u = np.arange(100, dtype=float)
    assert Mx.sac(u, np.array([True] * 98 + [False] * 2)) == 1.0
    assert Mx.sac(u, np.array([True] * 49 + [False] + [True] * 50)) == 1.0
    u11 = np.arange(11, dtype=float)
    assert Mx.sac(u11, np.array([False] + [True] * 10)) == 0.0  # 98% never reached
    c = np.array([True] * 60 + [False] * 40)
    assert Mx.sac(u, c) == 0.61  # 60/61 = 0.9836 >= 0.98; 60/62 < 0.98


def test_sac_variants():
    u = np.arange(100, dtype=float)
    c = np.array([True] * 40 + [False] + [True] * 59)
    # 40/41 = 0.9756 < 0.98 at k=41, later recovers: 99/100 >= 0.98
    assert Mx.sac(u, c) == 1.0
    assert Mx.sac_first_crossing(u, c) == 0.40
    assert Mx.sac_grid(u, c) == 1.0


def test_ece_hand_example_and_edges():
    conf = np.array([0.95, 0.95, 0.55, 0.55])
    correct = np.array([1, 0, 1, 1], dtype=bool)
    assert Mx.ece(conf, correct) == pytest.approx(0.45)
    # confidence exactly 0 and 1 fall into the first and the last bin
    assert Mx.ece(np.array([0.0, 1.0]), np.array([False, True])) == 0.0
    assert Mx.ece(conf, correct, w=np.array([1, 1, 0, 0])) == pytest.approx(0.45)


def test_tie_boundary_aurc():
    u = np.array([0.0, 0.0, 1.0])
    c = np.array([False, True, True])
    # stable order: risk 1/1, 1/2, 1/3 ; boundary: group {0,1} enters at once -> 1/2, 1/2, 1/3
    assert Mx.aurc(u, c) == pytest.approx((1 + 0.5 + 1 / 3) / 3)
    assert Mx.aurc_tie_boundaries(u, c) == pytest.approx((0.5 + 0.5 + 1 / 3) / 3)
    no_ties, cc = random_case(7)
    assert Mx.aurc_tie_boundaries(no_ties, cc) == pytest.approx(Mx.aurc(no_ties, cc))


def test_float32_uncertainty_ties_at_saturation():
    z = np.array([[0.0, 40.0], [0.0, 50.0], [0.0, 1.0]])
    u32 = Mx.float32_uncertainty(z)
    assert u32[0] == u32[1] == 0.0 and u32[2] > 0


def test_evaluate_returns_all_metrics():
    rng = np.random.default_rng(8)
    z = rng.normal(size=(200, 5))
    y = rng.integers(0, 5, 200)
    m = Mx.evaluate(Mx.stats_from_logits(z, y))
    assert set(m) == set(Mx.ALL_METRICS)
    assert all(np.isfinite(v) for v in m.values())
