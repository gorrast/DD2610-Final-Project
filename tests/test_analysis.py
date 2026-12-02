import numpy as np
import pytest

from duos import analysis as A
from duos.env import read_json
from duos.inference import load_logits, logits_path, save_logits

BASES, SIDEKICKS = ["big"], ["small", "tiny"]
FLOPS = {"big": 10.0, "small": 2.0, "tiny": 0.5}


def write_synthetic(dataset="caltech256", n_val=600, n_test=800, classes=12, seed=0):
    rng = np.random.default_rng(seed)
    for part, n, offset in (("val", n_val, 0), ("test", n_test, n_val)):
        y = rng.integers(0, classes, n)
        onehot = np.eye(classes)[y]
        rel = [f"c/{offset + i:05d}.jpg" for i in range(n)]
        for key, signal in (("big", 3.0), ("small", 1.5), ("tiny", 0.7)):
            z = signal * onehot + rng.normal(size=(n, classes))
            save_logits(logits_path(dataset, key, part), z.astype(np.float32), y, rel, {"model": key})


def test_fit_ignores_test_logits(isolated_dirs):
    write_synthetic()
    a = A.fit("caltech256", BASES, SIDEKICKS)
    test = logits_path("caltech256", "big", "test")
    ls = load_logits(test)
    save_logits(test, np.full_like(ls.logits, np.nan), ls.labels, ls.relpaths, {})
    b = A.fit("caltech256", BASES, SIDEKICKS)
    assert a["temperatures"] == b["temperatures"] and a["duo_weights"] == b["duo_weights"]
    w = a["duo_weights"]["big+small"]
    assert w["T_large"] > w["T_small"] > 0 and w["converged"]


def test_evaluate_requires_frozen_fits(isolated_dirs):
    write_synthetic()
    A.fit("caltech256", BASES, SIDEKICKS)
    with pytest.raises(RuntimeError, match="not committed"):
        A.evaluate_dataset("caltech256", require_committed=True, bases=BASES, sidekicks=SIDEKICKS, flops=FLOPS,
                           n_bootstrap=0)


def test_evaluate_writes_metrics_and_bootstrap(isolated_dirs):
    write_synthetic()
    A.fit("caltech256", BASES, SIDEKICKS)
    out = A.evaluate_dataset("caltech256", require_committed=False, bases=BASES, sidekicks=SIDEKICKS, flops=FLOPS,
                             n_bootstrap=30)
    rows = out["rows"]
    assert len(rows) == 3 * 2 + 2 * 4  # single raw + ts per model; four methods per pair
    duo = next(r for r in rows if r["method"] == "duo" and r["sidekick"] == "small")
    base_ts = next(r for r in rows if r["kind"] == "single" and r["base"] == "big" and r["method"] == "ts")
    uq = next(r for r in rows if r["method"] == "duo_uq" and r["sidekick"] == "small")
    assert duo["balance"] == pytest.approx(0.2)
    assert uq["acc"] == base_ts["acc"] and np.isnan(uq["nll"])
    assert duo["nll"] < base_ts["nll"]  # a useful sidekick lowers the test NLL here
    boot = out["bootstrap"]
    assert {b["method"] for b in boot} == set(A.DUO_METHODS)
    assert all(b["ci_low"] <= b["ci_high"] for b in boot)
    assert not any(b["metric"] in ("nll", "brier") and b["method"] == "duo_uq" for b in boot)
    info = read_json(isolated_dirs / "results" / "caltech256" / "evaluation.json")
    assert info["n_test"] == 800 and info["fits"]["committed"] is False


def test_test_images_must_not_overlap_the_fit_split(isolated_dirs):
    write_synthetic()
    A.fit("caltech256", BASES, SIDEKICKS)
    for key in ("big", "small", "tiny"):
        val, test = load_logits(logits_path("caltech256", key, "val")), load_logits(logits_path("caltech256", key, "test"))
        rel = test.relpaths.copy()
        rel[0] = val.relpaths[0]
        save_logits(logits_path("caltech256", key, "test"), test.logits, test.labels, rel, {})
    with pytest.raises(RuntimeError, match="overlap"):
        A.evaluate_dataset("caltech256", require_committed=False, bases=BASES, sidekicks=SIDEKICKS, flops=FLOPS,
                           n_bootstrap=0)


def test_sensitivity_runs(isolated_dirs):
    write_synthetic()
    A.fit("caltech256", BASES, SIDEKICKS)
    rows = A.sensitivity("caltech256", require_committed=False, bases=BASES, sidekicks=SIDEKICKS)
    gaps = {r["gap"] for r in rows}
    assert gaps == {"G1", "G2", "G3", "G4", "G5", "G6"}
    g1 = [r for r in rows if r["gap"] == "G1" and r["metric"] == "T_large"]
    assert all(abs(r["diff"]) < 1e-3 for r in g1 if r["variant"].startswith("init"))


def test_figures_from_synthetic_results(isolated_dirs):
    from duos import models as M
    from duos import plots

    keys = list(M.BASES) + list(M.SIDEKICKS)
    flops = {k: 20.0 / (i + 1) for i, k in enumerate(keys)}
    rng = np.random.default_rng(5)
    for dataset in ("imagenet", "caltech256"):
        parts = {"imagenet": ("calib", "test"), "caltech256": ("val", "test")}[dataset]
        for part, offset in zip(parts, (0, 1000)):
            y = rng.integers(0, 10, 300)
            rel = [f"c/{offset + i:05d}.jpg" for i in range(300)]
            for i, key in enumerate(keys):
                z = (3.0 - 0.3 * i) * np.eye(10)[y] + rng.normal(size=(300, 10))
                save_logits(logits_path(dataset, key, part), z.astype(np.float32), y, rel, {})
        A.fit(dataset)
        A.evaluate_dataset(dataset, require_committed=False, flops=flops, n_bootstrap=10)
    outs = plots.make_figures("caltech256")
    assert all(p.exists() and p.stat().st_size > 10_000 for p in outs)


def test_lpft_curves_from_synthetic_trials(isolated_dirs):
    import csv

    from duos import plots

    for key, best_lr in (("resnet18", 5.9e-05), ("convnext_base", 3.22e-06)):
        d = isolated_dirs / "results" / "caltech256" / "lpft" / key
        d.mkdir(parents=True)
        rows = [{"phase": "lp", "lr": 1e-3, "epoch": e, "val_acc": 0.7 + 0.01 * e, "trial_status": "finished",
                 "best_epoch_of_trial": e == 8, "selected": e == 8} for e in range(1, 9)]
        for lr in (3.7e-05, best_lr, 1.5e-04):
            for e in range(1, 17):
                rows.append({"phase": "ft", "lr": lr, "epoch": e, "val_acc": 0.75 + 0.005 * e * (2 if lr == best_lr else 1),
                             "trial_status": "finished", "best_epoch_of_trial": e == 16,
                             "selected": lr == best_lr and e == 16})
        rows.append({"phase": "ft", "lr": 9e-04, "trial_status": "diverged"})  # trial without history
        with open(d / "trials.csv", "w", newline="", encoding="utf-8") as f:
            # the columns stage_lpft writes (checked against a smoke run's trials.csv)
            w = csv.DictWriter(f, fieldnames=["phase", "lr", "epoch", "train_loss", "val_acc", "val_nll", "val_correct",
                                              "val_n", "lr_last", "seconds", "trial_status", "best_epoch_of_trial",
                                              "selected"])
            w.writeheader()
            w.writerows(rows)
    out = plots.lpft_curves()
    assert out is not None and out.exists() and out.stat().st_size > 10_000
