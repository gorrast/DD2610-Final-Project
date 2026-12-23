"""The analysis of a subset of the models (MODELS in 03_analysis): only some models have logits."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from duos import analysis as A
from duos import export as E
from duos import models as M
from duos.env import read_json
from duos.inference import logits_path, save_logits

SUBSET = ["convnext_base", "resnet10t", "resnet18", "resnet152"]


def _write_logits(dataset, keys, parts, seed=3):
    rng = np.random.default_rng(seed)
    order = list(M.BASES) + list(M.SIDEKICKS)
    for part, offset in zip(parts, (0, 1000)):
        y = rng.integers(0, 10, 300)
        rel = [f"c/{offset + i:05d}.jpg" for i in range(300)]
        for key in keys:
            z = (3.0 - 0.3 * order.index(key)) * np.eye(10)[y] + rng.normal(size=(300, 10))
            save_logits(logits_path(dataset, key, part), z.astype(np.float32), y, rel, {})


def test_roles():
    assert A.roles("all") == (list(M.BASES), list(M.SIDEKICKS))
    assert A.roles(["resnet152", "resnet10t", "convnext_base"]) == (["convnext_base"], ["resnet10t", "resnet152"])
    with pytest.raises(ValueError, match="at least one base"):
        A.roles(["resnet18", "resnet50"])
    with pytest.raises(ValueError, match="unknown"):
        A.roles(["convnext_base", "resnet34"])


def test_all_steps_on_a_subset(isolated_dirs):
    repo = Path(__file__).resolve().parent.parent
    for f in ("g9_choice.json", "batch_plan.json"):  # read by the model specs
        shutil.copy(repo / "configs" / f, isolated_dirs / "configs" / f)
    (isolated_dirs / "results" / "setup").mkdir(parents=True, exist_ok=True)
    shutil.copy(repo / "results" / "setup" / "flops.csv", isolated_dirs / "results" / "setup" / "flops.csv")
    _write_logits("caltech256", SUBSET, ("val", "test"))  # the other four models have no logits

    with pytest.raises(FileNotFoundError, match="missing logits"):
        A.run("caltech256", "fit")  # all 8: fails as before
    fits = A.run("caltech256", "fit", models=SUBSET)
    assert sorted(fits["temperatures"]) == sorted(SUBSET)
    assert sorted(fits["duo_weights"]) == [f"convnext_base+{s}" for s in ("resnet10t", "resnet152", "resnet18")]

    with pytest.raises(ValueError, match="no fit for"):
        A.run("caltech256", "evaluate", require_committed=False, models=SUBSET + ["resnet50"])
    # "all" after the fit means the fitted models
    out = A.run("caltech256", "evaluate", require_committed=False)
    assert {r["base"] for r in out["rows"] if r["kind"] == "pair"} == {"convnext_base"}
    assert len(out["rows"]) == 4 * 2 + 3 * 4  # raw and ts per model; four methods per pair
    assert {r["sidekick"] for r in out["bootstrap"]} == {"resnet10t", "resnet18", "resnet152"}
    rows = A.run("caltech256", "sensitivity", require_committed=False, models=SUBSET)
    assert {r["base"] for r in rows} == {"convnext_base"}
    figures = A.run("caltech256", "figures")
    assert all(p.exists() for p in figures)
    assert (isolated_dirs / "results" / "figures" / "appendix_convnext_base.png").exists()
    assert not (isolated_dirs / "results" / "figures" / "appendix_vit_b16_clip.png").exists()
    claims = A.run("caltech256", "claims")
    assert {r["dataset"] for r in claims} == {"caltech256"}

    written = E.export_evaluation()
    ev = isolated_dirs / "export" / "evaluation"
    assert ev / "evaluation" / "figures" / "duos_caltech256.png" in written
    assert len(pd.read_csv(ev / "evaluation" / "eval_res" / "evaluation_duo_caltech256.csv")) == 3 * 4
    pp = pd.read_csv(ev / "y-prediction" / "caltech256" / "test" / "point_prediction.csv")
    assert "convnext_base+resnet18:duo:pred" in pp and "vit_b16_clip:pred" not in pp
    assert len(pp.filter(like=":pred").columns) == 4 + 3 * 3
    assert read_json(isolated_dirs / "results" / "caltech256" / "fits.json")["n"] == 300

    from duos import report as R

    tables = R.tables()  # the report tables list the analysed models only
    assert "ResNet-152" in tables["pairs_caltech256_convnext_base"]
    assert tables["pairs_caltech256_vit_b16_clip"] == R.NOT_ANALYSED
    assert tables["values_caltech256_vit_b16_clip"] == R.NOT_ANALYSED
    singles = tables["singles_caltech256"]
    assert "ResNet-10T" in singles and "ResNet-50" not in singles and "Not available" not in singles
