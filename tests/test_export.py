import csv
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from duos import export as E
from duos import models as M
from duos.env import write_json
from duos.inference import load_logits, logits_path

from test_report import synthetic_results


def _write_flops(results):
    (results / "setup").mkdir(parents=True, exist_ok=True)
    with open(results / "setup" / "flops.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "num_classes", "gflops", "params"])
        for i, k in enumerate(E.EXPORT_MODELS):
            for heads in (1000, 257):
                w.writerow([k, heads, 20.0 / (i + 1), 1000 * (i + 1)])


def test_export_evaluation_and_logits_layout(isolated_dirs):
    repo = Path(__file__).resolve().parent.parent
    for f in ("g9_choice.json", "batch_plan.json"):  # read by the model specs
        shutil.copy(repo / "configs" / f, isolated_dirs / "configs" / f)
    synthetic_results()  # imagenet (calib/test) and caltech256 (val/test), 10 classes
    _write_flops(isolated_dirs / "results")
    out = isolated_dirs / "export"
    E.export_evaluation()
    ev = out / "evaluation"
    for ds in ("caltech256", "imagenet"):
        t = pd.read_csv(ev / "checkpoints" / ds / "temperature_single_model.csv")
        assert sorted(t["model"]) == sorted(E.EXPORT_MODELS)
        assert len(pd.read_csv(ev / "checkpoints" / ds / "temperature_duo.csv")) == 12
        assert len(pd.read_csv(ev / "evaluation" / "eval_res" / f"evaluation_duo_{ds}.csv")) == 12 * 4
        assert (ev / "evaluation" / "figures" / f"duos_{ds}.png").exists()
    assert not (ev / "evaluation" / "eval_res" / "evaluation_duo_imagenet_ood.csv").exists()  # V2 not evaluated
    for name in ("Accuracy", "AUROC", "AURC", "SAC@98"):
        assert (ev / "evaluation" / "figures" / f"{name}.pdf").exists()
        assert (ev / "evaluation" / "figures" / f"{name}.png").exists()
    assert len(pd.read_csv(ev / "configs" / "backbones.csv")) == 8
    assert len(pd.read_csv(ev / "configs" / "duos.csv")) == 12

    # point predictions: singles equal argmax of the logits; UQ-only keeps the base prediction
    pp = pd.read_csv(ev / "y-prediction" / "imagenet" / "test" / "point_prediction.csv")
    z = load_logits(logits_path("imagenet", "resnet18", "test"))
    assert np.array_equal(pp["resnet18:pred"], z.logits.argmax(1))
    pair = f"convnext_base+resnet18"
    assert np.array_equal(pp[f"{pair}:duo_uq:pred"], pp["convnext_base:pred"])
    assert ((pp.filter(like="confidence") > 0) & (pp.filter(like="confidence") <= 1)).all().all()
    for sub in ("imagenet/val", "caltech256/val", "caltech256/test"):
        assert (ev / "y-prediction" / sub / "point_prediction.csv").exists()

    written = E.export_logits("imagenet")
    assert len(written) == 16  # 8 models x (val, test)
    df = pd.read_csv(out / "logits" / "resnet18" / "imagenet_test.csv")
    assert list(df.columns[:3]) == ["image", "label", "logit_0"]
    np.testing.assert_allclose(df.filter(like="logit_").to_numpy(np.float32), z.logits, rtol=1e-6)
    assert E.export_logits("imagenet") == []  # up to date: nothing rewritten


def test_export_model_and_compute_time(isolated_dirs):
    key = "resnet18"
    spec = M.get_spec(key)
    run = isolated_dirs / "run" / key
    model = M.build_model(spec, num_classes=257, pretrained=False)
    head = {k: torch.randn_like(v) for k, v in M.get_head(model, spec).state_dict().items()}
    (run / "lp" / "lr_0.0014").mkdir(parents=True)
    torch.save(head, run / "lp" / "lr_0.0014" / "head.pt")
    write_json(run / "lp" / "lr_0.0014" / "result.json", {"history": [{"seconds": 1800.0}, {"seconds": 1800.0}]})
    (run / "ft" / "lr_3.7e-05").mkdir(parents=True)
    torch.save(model.state_dict(), run / "ft" / "lr_3.7e-05" / "best.pt")
    write_json(run / "ft" / "lr_3.7e-05" / "result.json", {"history": [{"seconds": 7200.0}]})
    (run / "features").mkdir()
    torch.save({"n": 1, "seconds": 360.0}, run / "features" / "train.pt")
    torch.save({"n": 1}, run / "features" / "val.pt")  # an older cache without timing
    write_json(run / "selected.json", {"lp": {"lr": 0.0014}, "ft": {"checkpoint": "ft/lr_3.7e-05/best.pt"}})
    res = isolated_dirs / "res"
    write_json(res / "summary.json", {"metadata": {"gpu": ["Test GPU"]}})

    dest = E.export_model(key, run_root=run, results_root=res, pretrained=False)
    assert dest == isolated_dirs / "export" / "models" / key
    lp = torch.load(dest / "lp.pth", weights_only=True)
    model.load_state_dict(lp)  # loads into the same architecture
    for k, v in head.items():
        assert torch.equal(M.get_head(model, spec).state_dict()[k], v)
    ff = torch.load(dest / "ff.pth", weights_only=True)
    assert ff.keys() == lp.keys()
    text = (dest / "compute_time.txt").read_text(encoding="utf-8")
    assert "device: Test GPU" in text and "lp_hours: 1.100" in text and "ff_hours: 2.000" in text
    assert "not recorded for: val" in text
