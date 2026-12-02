import numpy as np
import pytest

from duos import analysis as A
from duos import claims as C
from tests.test_analysis import BASES, FLOPS, SIDEKICKS, write_synthetic


def cmp(metric="acc", diff=0.01, lo=0.005, hi=0.015, method="duo", balance=0.2, side="s", value=None, base_value=0.5):
    value = base_value + diff if value is None else value
    return C.Cmp("b", side, balance, method, metric, value, base_value, diff, lo, hi)


def test_direction_and_significance():
    assert cmp("acc", 0.01, 0.001, 0.02).sig_better and cmp("acc", 0.01, 0.001, 0.02).better
    assert not cmp("acc", 0.01, -0.001, 0.02).sig_better
    assert cmp("aurc", -0.01, -0.02, -0.001).sig_better
    assert cmp("aurc", 0.01, 0.001, 0.02).sig_worse and not cmp("aurc", 0.01, 0.001, 0.02).better
    assert cmp("nll", -0.1, -0.2, -0.05).better
    assert cmp("sac98", 0.0, 0.0, 0.0, value=0.0, base_value=0.0).no_information
    assert not cmp("sac98", 0.1, 0.05, 0.2, value=0.1, base_value=0.0).no_information


def test_verdict_thresholds():
    assert C._verdict(10, 10, 10, 10) == "holds"
    assert C._verdict(10, 8, 8, 10) == "mostly"
    assert C._verdict(10, 7, 7, 10) == "fails"
    assert C._verdict(12, 11, 11, 11) == "holds"
    assert C._verdict(0, 0, 0, 0) == "n/a"
    assert C.overall(["holds", "holds", "holds"]) == "holds"
    assert C.overall(["holds", "mostly", "n/a"]) == "mostly"
    assert C.overall(["holds", "fails", "fails"]) == "partly"
    assert C.overall(["fails", "fails"]) == "fails"
    assert C.overall(["differs (significant gain)", "differs (drop > 1 pp)"]) == "differs"


def test_rank_correlations():
    assert C.spearman([1, 2, 3, 4], [10, 20, 25, 100]) == pytest.approx(1.0)
    assert C.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert C.spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(np.corrcoef([1, 2.5, 2.5, 4], [1, 2, 3, 4])[0, 1])
    assert C.pearson([1, 2, 3], [2, 4, 6.5]) > 0.99


def test_small_duo_and_unweighted_checks():
    cmps = [
        cmp("acc", -0.002, -0.006, 0.001, balance=0.05, side="tiny"),  # small Duo: no gain, minor drop
        cmp("acc", -0.03, -0.04, -0.02, method="duo_unweighted", balance=0.05, side="tiny"),
        cmp("acc", 0.004, 0.001, 0.007, balance=0.2, side="small"),
        cmp("acc", 0.001, -0.002, 0.004, method="duo_unweighted", balance=0.2, side="small"),
    ]
    rows = {r["claim"]: r for r in C.check_dataset("caltech256", cmps)}
    assert rows["C1"]["verdict"] == "holds" and rows["C1"]["n"] == 1
    assert rows["C2"]["verdict"] == "holds"
    assert rows["C3"]["verdict"] == "holds" and rows["C3"]["n"] == 1  # only the smallest-balance pair
    cmps[0] = cmp("acc", 0.01, 0.002, 0.02, balance=0.05, side="tiny")
    assert {r["claim"]: r for r in C.check_dataset("caltech256", cmps)}["C2"]["verdict"].startswith("differs")


def test_run_on_synthetic_results(isolated_dirs):
    write_synthetic()
    A.fit("caltech256", BASES, SIDEKICKS)
    A.evaluate_dataset("caltech256", require_committed=False, bases=BASES, sidekicks=SIDEKICKS, flops=FLOPS,
                       n_bootstrap=50)
    rows = C.run(["caltech256"])
    claims = {r["claim"] for r in rows}
    assert {"C1", "C4", "C5", "C14", "C15"} <= claims
    c4 = next(r for r in rows if r["claim"] == "C4")
    assert c4["n"] == 1 and "ratio at smallest balance" in c4["detail"]
    text = (isolated_dirs / "results" / "claims.md").read_text(encoding="utf-8")
    assert text.startswith("| Claim | Caltech 256 | Overall |")
    assert (isolated_dirs / "results" / "base_reference.csv").exists()
