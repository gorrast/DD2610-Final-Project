"""End-to-end smoke runs of the notebooks on fake data, in a subprocess without a GPU (`-m slow`).

The shared cells of every environment are run; the environment cells of Kaggle and Colab are skipped
(they need those platforms) and replaced by the environment variables set here.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.slow


def run_notebook(path, env, *sets, skip_environment=False):
    cmd = [sys.executable, str(REPO / "tools" / "run_notebook.py"), str(path)]
    for s in sets:
        cmd += ["--set", s]
    if skip_environment:
        cmd.append("--skip-environment")
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800, cwd=str(path.parent))
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    return res


@pytest.fixture
def fake_env(tmp_path):
    """Isolated artifacts/configs/splits/results, the repository's committed configs, no GPU."""
    env = dict(os.environ)
    for name in ("ARTIFACTS", "CONFIGS", "SPLITS", "RESULTS", "EXPORT"):
        d = tmp_path / name.lower()
        d.mkdir()
        env[f"DUOS_{name}"] = str(d)
    for f in ("batch_plan.json", "g9_choice.json"):
        shutil.copy(REPO / "configs" / f, tmp_path / "configs" / f)
    (tmp_path / "results" / "setup").mkdir(parents=True)
    shutil.copy(REPO / "results" / "setup" / "flops.csv", tmp_path / "results" / "setup" / "flops.csv")
    env["CUDA_VISIBLE_DEVICES"] = "-1"  # an empty value does not hide the GPU on Windows
    env["DUOS_NUM_WORKERS"] = "0"
    env["DUOS_DATA"] = str(tmp_path / "data")
    # Reuse the downloaded weights instead of fetching them again
    for var in ("HF_HOME", "TORCH_HOME"):
        env[var] = os.environ.get(var) or str(REPO / "artifacts" / "cache" / var.lower().split("_")[0])
    return tmp_path, env


def make_caltech(root: Path, per_class=2):
    rng = np.random.default_rng(0)
    for c in range(1, 258):
        folder = root / f"{c:03d}.class{c}"
        folder.mkdir(parents=True)
        for i in range(per_class):
            Image.fromarray(rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)).save(folder / f"{i}.jpg")


@pytest.mark.parametrize("env_name", ["local_rtx3080", "kaggle", "colab"])
def test_lpft_notebook_smoke(fake_env, env_name):
    tmp, env = fake_env
    caltech = tmp / "data" / "caltech256" / "256_ObjectCategories"
    make_caltech(caltech, per_class=2)
    sys.path.insert(0, str(REPO))
    from duos import data as D

    D.write_splits(None, D.list_images("caltech256", caltech), tmp / "splits")
    nb = REPO / "notebooks" / env_name / "01_lpft.ipynb"
    run_notebook(nb, env, "SMOKE=True", "MODELS=['resnet10t']", skip_environment=env_name != "local_rtx3080")
    assert (tmp / "artifacts" / "smoke" / "runs" / "resnet10t" / "results" / "summary.json").exists()
    assert (tmp / "artifacts" / "smoke" / "lpft_curves.png").exists()  # the summary cell's figure
    assert not (tmp / "results" / "caltech256").exists()  # a smoke run writes nothing to results/
    exported = tmp / "artifacts" / "smoke" / "partB" / "models" / "resnet10t"  # the export cell
    assert {p.name for p in exported.iterdir()} == {"lp.pth", "ff.pth", "compute_time.txt"}
    assert not any((tmp / "export").iterdir())  # smoke exports stay under artifacts/smoke


def test_analysis_notebook_smoke(fake_env):
    tmp, env = fake_env
    env["DUOS_DATA"] = str(tmp)  # not read by the analysis
    sys.path.insert(0, str(REPO))
    os.environ["DUOS_ARTIFACTS"] = env["DUOS_ARTIFACTS"]
    try:
        from duos import models as M
        from duos.inference import logits_path, save_logits

        rng = np.random.default_rng(1)
        keys = ["convnext_base", "resnet10t", "resnet18", "resnet152"]  # a subset: the others have no logits
        for part, offset in (("val", 0), ("test", 1000)):
            y = rng.integers(0, 20, 400)
            rel = [f"c/{offset + i:05d}.jpg" for i in range(400)]
            for i, key in enumerate(keys):
                z = (3.0 - 0.3 * i) * np.eye(20)[y] + rng.normal(size=(400, 20))
                save_logits(logits_path("caltech256", key, part), z.astype(np.float32), y, rel, {})
    finally:
        del os.environ["DUOS_ARTIFACTS"]
    nb = REPO / "notebooks" / "local_rtx3080" / "03_analysis.ipynb"
    run_notebook(nb, env, "DATASET='caltech256'", f"MODELS={keys!r}", "STEPS=['fit', 'evaluate', 'sensitivity', 'figures']",
                 "REQUIRE_COMMITTED_FITS=False")
    for f in ("fits.json", "metrics.csv", "bootstrap.csv", "sensitivity.csv"):
        assert (tmp / "results" / "caltech256" / f).exists(), f
    assert (tmp / "results" / "figures" / "fig_auroc_vs_balance.png").exists()
    ev = tmp / "export" / "evaluation"  # the export cell
    for f in ("checkpoints/caltech256/temperature_duo.csv", "evaluation/eval_res/evaluation_duo_caltech256.csv",
              "evaluation/figures/SAC@98.pdf", "evaluation/figures/duos_caltech256.png",
              "y-prediction/caltech256/test/point_prediction.csv"):
        assert (ev / f).exists(), f
