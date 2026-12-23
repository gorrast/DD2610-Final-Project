import numpy as np

from duos import analysis as A
from duos import claims as C
from duos import models as M
from duos import report as R
from duos.inference import logits_path, save_logits


def synthetic_results():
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
        A.evaluate_dataset(dataset, require_committed=False, flops=flops, n_bootstrap=20)
    C.run()


def test_refresh_fills_blocks_from_results(isolated_dirs, tmp_path):
    synthetic_results()
    doc = tmp_path / "report.md"
    doc.write_text("Intro\n<!-- BEGIN pairs_caltech256_convnext_base -->\nSTALE_TEXT\n"
                   "<!-- END pairs_caltech256_convnext_base -->\n"
                   "Middle\n<!-- BEGIN claims -->\nSTALE_TEXT\n<!-- END claims -->\n<!-- BEGIN unknown -->\nkeep\n"
                   "<!-- END unknown -->\n", encoding="utf-8")
    used = R.refresh(doc)
    text = doc.read_text(encoding="utf-8")
    assert used == ["pairs_caltech256_convnext_base", "claims"]
    assert "| Sidekick | Balance |" in text and "ResNet-10T" in text
    assert "| Claim | ImageNet | Caltech 256 | Overall |" in text
    assert "keep" in text and "STALE_TEXT" not in text
    again = text
    R.refresh(doc)
    assert doc.read_text(encoding="utf-8") == again  # idempotent


def test_tables_report_missing_inputs(isolated_dirs):
    t = R.tables()
    assert t["lpft"].startswith("| Model |")  # every model listed as not run
    assert t["claims"].startswith("_Not available yet")


def test_refresh_fills_empty_blocks(isolated_dirs, tmp_path):
    doc = tmp_path / "report.md"
    doc.write_text("A\n<!-- BEGIN lpft -->\n<!-- END lpft -->\nB\n", encoding="utf-8")
    assert R.refresh(doc) == ["lpft"]
    text = doc.read_text(encoding="utf-8")
    assert text.startswith("A\n<!-- BEGIN lpft -->\n| Model |") and text.endswith("<!-- END lpft -->\nB\n")
