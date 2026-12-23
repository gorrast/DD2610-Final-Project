"""Generate the stage notebooks for every environment from shared cells.

    python tools/build_notebooks.py            # (re)write notebooks/<env>/<stage>.ipynb
    python tools/build_notebooks.py --check    # exit 1 if a committed notebook differs

Each notebook is: a title, one environment cell (tagged `environment`), a parameters cell (tagged
`parameters`), then the cells of its stage. The stage cells are identical in the three environments;
only the environment cell differs. All logic lives in the `duos` package.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "notebooks"
ENVIRONMENTS = ("local_rtx3080", "kaggle", "colab")

ENV_TITLES = {
    "local_rtx3080": "local Windows 11 machine with the RTX 3080",
    "kaggle": "Kaggle (one GPU, Internet on)",
    "colab": "Google Colab (one GPU, Google Drive)",
}

# ----------------------------------------------------------------------------------------------
# Environment cells

LOCAL_ENV = '''\
# Environment: local Windows 11 machine with the RTX 3080, kernel = the repository's .venv.
# Dataset root: DUOS_DATA (or one DUOS_<DATASET>_DIR per dataset); if unset it is read from the
# untracked tools/env.local.sh written for this machine.
import os
import re
import sys
from pathlib import Path

REPO = Path.cwd().resolve()
while not (REPO / "pyproject.toml").exists() and REPO != REPO.parent:
    REPO = REPO.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DUOS_ARTIFACTS", str(REPO / "artifacts"))
if not any(os.environ.get(k) for k in ("DUOS_DATA", "DUOS_CALTECH256_DIR", "DUOS_IMAGENET_DIR")):
    local = REPO / "tools" / "env.local.sh"
    match = re.search(r'DUOS_DATA="([^"]+)"', local.read_text()) if local.exists() else None
    if match is None:
        raise RuntimeError("Set DUOS_DATA to the dataset root <data> (see README)")
    os.environ["DUOS_DATA"] = match.group(1)
WAIT_FOR_GPU = True  # another job may be using the GPU: wait until it is idle

import duos  # points HF_HOME, TORCH_HOME and the other caches into artifacts/ before any download
'''

KAGGLE_ENV = '''\
# Environment: Kaggle notebook with one GPU accelerator and Internet switched on.
# Before running:
#   1. Add this repository's code as an input (a Kaggle dataset made from the repository folder),
#      or fill in REPO_URL to clone it.
#   2. Add the data as inputs and fill in the folders below (only the ones this notebook uses).
#   3. To continue an earlier run, add that notebook version's output as an input and set RESUME_FROM.
import os
import shutil
import subprocess
import sys
from pathlib import Path

CODE_INPUT = Path("/kaggle/input/<code-dataset>")  # folder that contains pyproject.toml
REPO_URL = ""  # or: "<repo-url>" to clone instead
DATA = {
    "DUOS_CALTECH256_DIR": "/kaggle/input/<caltech-dataset>/256_ObjectCategories",
    "DUOS_IMAGENET_DIR": "/kaggle/input/<imagenet-val-dataset>/val",
    "DUOS_IMAGENETV2_DIR": "/kaggle/input/<imagenetv2-dataset>/imagenetv2-matched-frequency-format-val",
}
RESUME_FROM = None  # e.g. Path("/kaggle/input/<previous-output>/artifacts")

WORK = Path("/kaggle/working")
REPO = WORK / "repo"
if not REPO.exists():
    if REPO_URL:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO)], check=True)
    else:
        shutil.copytree(CODE_INPUT, REPO, ignore=shutil.ignore_patterns("artifacts", ".venv", ".git"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / "requirements-cloud.txt")], check=True)
sys.path.insert(0, str(REPO))
os.environ["DUOS_ARTIFACTS"] = str(WORK / "artifacts")
for key, folder in DATA.items():
    if Path(folder).is_dir():
        os.environ[key] = folder
if RESUME_FROM is not None and Path(RESUME_FROM).is_dir():
    shutil.copytree(RESUME_FROM, WORK / "artifacts", dirs_exist_ok=True)  # finished work is skipped
WAIT_FOR_GPU = False  # the Kaggle GPU is not shared

import duos  # points HF_HOME, TORCH_HOME and the other caches into artifacts/ before any download
'''

COLAB_ENV = '''\
# Environment: Google Colab with a GPU runtime. The repository, the data archives and all outputs
# live on Google Drive, so an interrupted run continues in the next session.
# Before running: put the repository folder at DRIVE/repo and the data archives at DRIVE/data/.
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

from google.colab import drive

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/dd2610-duos")
REPO = DRIVE / "repo"
ARCHIVES = {  # archive on Drive -> environment variable of the extracted folder
    "DUOS_CALTECH256_DIR": (DRIVE / "data" / "caltech256.tar", "256_ObjectCategories"),
    "DUOS_IMAGENET_DIR": (DRIVE / "data" / "imagenet_val.tar", "val"),
    "DUOS_IMAGENETV2_DIR": (DRIVE / "data" / "imagenetv2.tar", "imagenetv2-matched-frequency-format-val"),
}
LOCAL_DATA = Path("/content/data")  # extracted to the fast local disk once per session

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / "requirements-cloud.txt")], check=True)
sys.path.insert(0, str(REPO))
os.environ["DUOS_ARTIFACTS"] = str(DRIVE / "artifacts")
for key, (archive, folder) in ARCHIVES.items():
    target = LOCAL_DATA / folder
    if not target.is_dir() and archive.exists():
        LOCAL_DATA.mkdir(parents=True, exist_ok=True)
        opener = zipfile.ZipFile if archive.suffix == ".zip" else tarfile.open
        with opener(archive) as f:
            f.extractall(LOCAL_DATA)
    if target.is_dir():
        os.environ[key] = str(target)
WAIT_FOR_GPU = False  # the Colab GPU is not shared

import duos  # points HF_HOME, TORCH_HOME and the other caches into artifacts/ before any download
'''

ENV_CELLS = {"local_rtx3080": LOCAL_ENV, "kaggle": KAGGLE_ENV, "colab": COLAB_ENV}

COMMON_SETUP = '''\
import torch

from duos import models as M
from duos import pipeline as P
from duos.env import artifacts_dir, configs_dir, environment_name, setup_logging, splits_dir

log = setup_logging(artifacts_dir() / "logs" / f"{NOTEBOOK}.log")
print("environment:", environment_name(), "| torch", torch.__version__,
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
'''

# ----------------------------------------------------------------------------------------------
# Stage cells

LPFT_INTRO = """\
# 01 · Caltech 256: linear probing, then fine-tuning ({env})

Clean-room reproduction of *Asymmetric Duos* (DD2610 Group 18, Part B). This notebook trains the
models of the 2026-12-02 scope on Caltech 256 **one at a time**, with the protocol in
`docs/plans/LLM_RECREATION_PLAN.md`: LP for 8 epochs on cached features of the frozen backbone
(4 learning rates), then FT for 16 epochs from the best LP head (2 warm-up epochs, cosine annealing,
AdamW with weight decay 1e-6, RandAugment), each learning rate of the model's grid tried once with
seed 0, and the trial with the best validation accuracy kept.

Every trial checkpoints after each epoch. Rerunning the notebook skips finished trials and continues
an interrupted one from its last completed epoch. Only validation numbers are shown here; test
images are first used in `02_inference` and evaluated in `03_analysis`.
"""

LPFT_PARAMS = '''\
NOTEBOOK = "01_lpft"
MODELS = ["resnet18"]  # one or more of: convnext_base, vit_b16_clip, resnet10t, resnet18, resnet50,
                       # resnet101, resnet152, resnet200d (run in this order: they are queued)
SMOKE = False  # True: a tiny run (2 steps per epoch, 2 LP + 2 FT epochs) into artifacts/smoke
NUM_WORKERS = None  # data-loading processes; None = automatic
'''

LPFT_CHECK = '''\
# Committed decisions this stage depends on: the Caltech split, the batch plan and the G9 choice.
import json

assert (splits_dir() / "caltech256.csv").exists(), "run `python -m duos splits` first"
plan = json.loads((configs_dir() / "batch_plan.json").read_text())
for key in MODELS:
    spec = M.get_spec(key)
    print(f"{key:14s} weights={spec.weights} batch={spec.batch} micro-batch={M.micro_batch(spec)} "
          f"precision={spec.precision} LP grid={spec.lp_lrs} FT grid={spec.ft_lrs}")
    # An earlier run in the model's folder is reused: finished trials are skipped, interrupted ones resumed.
    # Move the folder away first if that earlier run should not count.
    existing = P.lpft_existing(key, smoke=SMOKE)
    print("    earlier run: " + ("; ".join(existing) if existing else "none, starts from scratch"))
'''

LPFT_RUN = '''\
device = P.gpu_setup(wait=WAIT_FOR_GPU)
summaries = {}
for key in MODELS:
    summaries[key] = P.stage_lpft(key, device, num_workers=NUM_WORKERS, smoke=SMOKE)
'''

LPFT_SUMMARY = '''\
# Validation results of the search (the committed copy is results/caltech256/lpft/<model>/)
import pandas as pd

for key, s in summaries.items():
    print(f"{key}: LP lr {s['lp']['lr']:.3g} (epoch {s['lp']['epoch']}, val acc {s['lp']['val_acc']:.4f}); "
          f"FT lr {s['ft']['lr']:.3g} (epoch {s['ft']['epoch']}, val acc {s['ft']['val_acc']:.4f}); "
          f"precision {s['autocast_dtype']}{' [DEV] ' + s['precision_note'] if s.get('precision_note') else ''}")
    root = P.artifacts_dir() / "smoke" / "runs" / key / "results" if SMOKE else P.results_dir() / "caltech256" / "lpft" / key
    trials = pd.read_csv(root / "trials.csv")
    display(trials.pivot_table(index=["phase", "lr"], values=["val_acc", "val_nll"], aggfunc="max"))

# Validation accuracy per FT epoch: every trial in grey, the selected one in blue, the best LP dashed
from IPython.display import Image
from duos import plots

if SMOKE:
    tables = {key: P.artifacts_dir() / "smoke" / "runs" / key / "results" / "trials.csv" for key in summaries}
    curves = plots.lpft_curves(trial_tables=tables, out=P.artifacts_dir() / "smoke" / "lpft_curves.png")
else:
    curves = plots.lpft_curves()  # every model searched so far -> results/caltech256/figures/lpft_curves.png
if curves is not None:
    display(Image(filename=str(curves)))
'''

INFER_INTRO = """\
# 02 · Logits ({env})

Computes fp32 logits at 224 x 224 and stores them under `artifacts/logits/<dataset>/<model>/`:

* **ImageNet** (pretrained heads): the 2,500-image calibration split and the 47,500-image test split.
* **ImageNet V2** (pretrained heads): all 10,000 images are test images.
* **Caltech 256** (the selected LP-FT checkpoints from `01_lpft`): validation and test splits.

Models whose logits exist are skipped. Only calibration and validation accuracies are printed; test
metrics are computed in `03_analysis` after the fits are frozen.
"""

INFER_PARAMS = '''\
NOTEBOOK = "02_inference"
DATASETS = ["imagenet", "imagenetv2"]  # and/or "caltech256" once 01_lpft has finished
MODELS = "all"  # "all" or a list of model keys
INCLUDE_G9_RUNNER_UP = True  # also the runner-up ViT checkpoint (ImageNet and V2 only; G9 sensitivity)
LIMIT = None  # e.g. 256 for a smoke run on the first images of each split (written to artifacts/smoke)
NUM_WORKERS = None
'''

INFER_RUN = '''\
device = P.gpu_setup(wait=WAIT_FOR_GPU)
keys = list(M.ALL_MODELS) if MODELS == "all" else list(MODELS)
out_root = artifacts_dir() / "smoke" if LIMIT else None
summaries = []
for dataset in DATASETS:
    ds_keys = keys + ([M.VIT_RUNNER_UP_KEY] if INCLUDE_G9_RUNNER_UP and dataset != "caltech256" else [])
    summaries += P.stage_infer(dataset, ds_keys, device, num_workers=NUM_WORKERS, limit=LIMIT, out_root=out_root)
'''

INFER_SUMMARY = '''\
import pandas as pd

pd.DataFrame(summaries)  # accuracy is shown for calibration and validation parts only
'''

ANALYSIS_INTRO = """\
# 03 · Analysis ({env})

CPU only. For each dataset, in this order:

1. **Fit** on held-out data only: temperatures of all models and Duo weights of the 12 pairs (ImageNet
   calibration split; Caltech validation split; ImageNet V2 reuses the ImageNet fits). The fits are
   written to `results/<dataset>/fits.json`; **commit that file before step 2** (the freeze).
2. **Evaluate** on the test split: accuracy, AUROC, AURC and SAC@98 (primary), NLL, Brier and ECE
   (secondary) for the base models and the four methods, with paired-bootstrap intervals.
3. **Sensitivity** analyses of the paper gaps.
4. **Figures** comparable with the paper's.
5. **Claims**: the checks fixed in `docs/claim-checks.md`, over every dataset evaluated so far.
"""

ANALYSIS_PARAMS = '''\
NOTEBOOK = "03_analysis"
DATASET = "imagenet"  # "imagenet", "imagenetv2" or "caltech256"
MODELS = "all"  # "all" or a list of model keys with at least one base (convnext_base, vit_b16_clip) and one
                # sidekick (resnet10t, resnet18, resnet50, resnet101, resnet152, resnet200d); every base-sidekick
                # pair among them is analysed. "fit" fits exactly these models; the later steps use them, or with
                # "all" every model in the committed fits.
STEPS = ["fit"]  # then, after committing results/<dataset>/fits.json: ["evaluate", "sensitivity", "figures", "claims"]
REQUIRE_COMMITTED_FITS = True  # evaluate refuses to run unless the fits are committed and unchanged
'''

ANALYSIS_RUN = '''\
from duos import analysis as A

outputs = {}
for step in STEPS:
    outputs[step] = A.run(DATASET, step, require_committed=REQUIRE_COMMITTED_FITS, models=MODELS)
'''

ANALYSIS_SUMMARY = '''\
import pandas as pd

if "fit" in outputs:
    display(A.fits_table(DATASET))
if "evaluate" in outputs:
    display(A.metrics_table(DATASET))
if "claims" in outputs:
    print((A.results_dir() / "claims.md").read_text(encoding="utf-8"))
'''

# The group's deliverable layout, partB/ [USER 2026-12-03]; folder: $DUOS_EXPORT or <repo>/partB
LPFT_EXPORT = '''# Copy the selected checkpoints into partB/models/<model>/: lp.pth, ff.pth, compute_time.txt
from duos import export as E

for key in summaries:
    print(E.export_model(key, smoke=SMOKE))
'''

INFER_EXPORT = '''# Copy the logits into partB/logits/<model>/<dataset>_<split>.csv (large: about 0.5 GB per model for ImageNet test)
from duos import export as E

for dataset in DATASETS:
    for path in E.export_logits(dataset, [k for k in keys if k in E.EXPORT_MODELS], smoke=bool(LIMIT),
                                logits_root=out_root / "logits" if out_root else None):
        print(path)
'''

ANALYSIS_EXPORT = '''# Write partB/evaluation/ from every dataset analysed so far (temperatures, configs, metrics, figures,
# point predictions)
from duos import export as E

print(f"{len(E.export_evaluation())} files under {E.export_root() / 'evaluation'}")
'''

STAGES = {
    "01_lpft": (LPFT_INTRO, LPFT_PARAMS, [LPFT_CHECK, LPFT_RUN, LPFT_SUMMARY, LPFT_EXPORT]),
    "02_inference": (INFER_INTRO, INFER_PARAMS, [INFER_RUN, INFER_SUMMARY, INFER_EXPORT]),
    "03_analysis": (ANALYSIS_INTRO, ANALYSIS_PARAMS, [ANALYSIS_RUN, ANALYSIS_SUMMARY, ANALYSIS_EXPORT]),
}


def build(env: str, stage: str) -> nbformat.NotebookNode:
    intro, params, cells = STAGES[stage]
    nb = new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    nb.cells = [
        new_markdown_cell(intro.format(env=ENV_TITLES[env])),
        new_code_cell(params, metadata={"tags": ["parameters"]}),
        new_code_cell(ENV_CELLS[env], metadata={"tags": ["environment"]}),
        new_code_cell(COMMON_SETUP),
    ] + [new_code_cell(c) for c in cells]
    for i, cell in enumerate(nb.cells):  # stable ids, so regeneration is byte-identical
        cell["id"] = f"{stage}-{i:02d}"
    return nb


def render(nb: nbformat.NotebookNode) -> str:
    return nbformat.writes(nb) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    stale = []
    for env in ENVIRONMENTS:
        for stage in STAGES:
            nb = build(env, stage)
            nbformat.validate(nb)
            path = args.out / env / f"{stage}.ipynb"
            text = render(nb)
            if args.check:
                if not path.exists() or path.read_text(encoding="utf-8") != text:
                    stale.append(path)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8", newline="\n")
    if stale:
        print("out of date:", *[p.relative_to(REPO).as_posix() for p in stale], sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
