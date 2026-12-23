# Part B · Reproduction by an LLM from the paper alone

Part B reproduces *Asymmetric Duos: Sidekicks Improve Uncertainty* with code written by an LLM that only had access to
the paper and its appendix, not to the authors' code. The results and the claim-by-claim comparison with the paper are in
[`docs/reproduction-report.md`](docs/reproduction-report.md) and [`docs/results-review.md`](docs/results-review.md).

How the LLM was isolated, and what it used:

| Document | Contents |
|---|---|
| [`docs/isolation-rules.md`](docs/isolation-rules.md) | The rules the LLM worked under, and the tags used in the code comments |
| [`docs/plans/LLM_RECREATION_PLAN.md`](docs/plans/LLM_RECREATION_PLAN.md) | The plan: scope, decisions, milestones |
| [`docs/SOURCES.md`](docs/SOURCES.md) | Every source the LLM used |
| [`docs/paper-gaps.md`](docs/paper-gaps.md) | What the paper leaves unspecified, and what we chose |
| [`docs/llm-log.md`](docs/llm-log.md) | The prompts and what was done in each session |

Run all commands below from this folder (`partB/`).

## Layout

| Path | Contents |
|---|---|
| `duos/` | All logic: data and splits, models, FLOPs, LP-FT training, inference, fits, Duo methods, metrics, analysis, figures |
| `tests/` | Unit tests (`pytest`); notebook smoke tests are marked `slow` |
| `notebooks/local_rtx3080/` | `01_lpft`, `02_inference`, `03_analysis`: the notebooks that produced our results, with the outputs of their last run (local paths replaced with `<repo>`). All eight models were trained on the RTX 3080 |
| `splits/` | Committed splits: ImageNet calibration list, Caltech 256 train/val/test |
| `configs/` | Committed decisions measured on the local GPU: batch plan, G9 checkpoint choice |
| `results/` | Committed outputs: setup checks, LP-FT search tables, fits, metrics, bootstrap, sensitivity, figures |
| `artifacts/` | Not committed: caches, features, checkpoints, logits, logs |
| `partB/` | Not committed: the group's deliverable layout (`models/`, `logits/`, `evaluation/`), written by `python -m duos export` and by the last cell of each notebook; see below |

## Data

The code reads three folders below a data root, written `<data>` in this repository:

| Dataset | Folder below `<data>` | Environment variable to override |
|---|---|---|
| Caltech 256 | `caltech256/256_ObjectCategories` | `DUOS_CALTECH256_DIR` |
| ImageNet-1K validation (class folders `000`...`999`) | `imagenet/val` | `DUOS_IMAGENET_DIR` |
| ImageNet V2 matched-frequency (class folders `0`...`999`) | `imagenetv2-matched-frequency-format-val` | `DUOS_IMAGENETV2_DIR` |

Set `DUOS_DATA=<data>`, or one override per dataset.

## Local machine (Windows 11, RTX 3080)

```bash
python -m venv .venv
source tools/env.sh        # Git Bash; PowerShell: . tools/env.ps1  (caches and temp files go to artifacts/)
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt && pip install -e . --no-deps
echo 'export DUOS_DATA="<data>"' > tools/env.local.sh   # untracked; read by tools/env.sh
python -m pytest -q        # unit tests (CPU)
```

Stages, in order (each one skips finished work, so it can be rerun after an interruption):

```bash
python -m duos splits                          # splits/ (already committed)
python -m duos g9                              # configs/g9_choice.json, results/setup/g9_candidates.csv
python -m duos memfit                          # configs/batch_plan.json, results/setup/memfit.csv
python -m duos flops                           # results/setup/flops.csv
python -m duos infer --dataset imagenet        # fp32 logits, all models
python -m duos infer --dataset imagenetv2
python -m duos check                           # results/setup/check.json
python -m duos lpft --models resnet18 --smoke  # tiny test run into artifacts/smoke
python -m duos infer --dataset caltech256      # after the LP-FT runs (01_lpft notebook)
python -m duos analyze --dataset imagenet --analysis-step fit       # then commit results/imagenet/fits.json
python -m duos analyze --dataset imagenet --analysis-step evaluate  # test metrics, bootstrap
python -m duos analyze --dataset imagenet --analysis-step sensitivity
python -m duos analyze --dataset imagenet --analysis-step figures
python -m duos analyze --dataset imagenet --analysis-step claims    # docs/claim-checks.md
python -m duos analyze --dataset caltech256 --analysis-step fit --models convnext_base,resnet18  # a subset
python -m duos report                          # refresh the tables of docs/reproduction-report.md
```

The analysis can run on a subset of the models (`MODELS` in `03_analysis`, `--models` on the
command line), for example while some Caltech 256 runs are unfinished. The subset needs at least
one base and one sidekick; every base-sidekick pair in it is analysed. The fit step fits exactly the
chosen models. The later steps use the chosen models; with `"all"` they use every model in the
committed fits. Adding models later means fitting again with the larger set, committing the new
`fits.json` and rerunning the later steps. The fits of the earlier models stay the same, because
each temperature and each pair's weights are fitted on their own.

The full Caltech 256 LP-FT runs are done by the group in `notebooks/local_rtx3080/01_lpft.ipynb`, one model
at a time [USER 2026-12-02]. From the command line they need `python -m duos lpft --models <key>
--final`. A run resumes from the last finished epoch of an interrupted trial and skips finished
trials, so a model's folder `artifacts/runs/caltech256/<key>/` must not hold runs that should not
count.

### The `partB/` deliverable

The pipeline works in `artifacts/` and `results/`; `duos/export.py` copies its outputs into the
group's layout under `partB/` (or `$DUOS_EXPORT`) [USER 2026-12-03]. Each notebook's last cell writes
its part, and `python -m duos export [--part models|logits|evaluation] [--out DIR]` writes all
that exists so far:

| Path below `partB/` | Written from | Contents |
|---|---|---|
| `models/<model>/lp.pth`, `ff.pth` | `01_lpft` | state_dicts of the 257-class model: pretrained backbone + selected LP head; selected FT checkpoint |
| `models/<model>/compute_time.txt` | `01_lpft` | device; LP hours (feature extraction + all LP trials); FT hours (all FT trials) |
| `logits/<model>/<dataset>_<split>.csv` | `02_inference` | `image, label, logit_0 ...`; `imagenet_val` is the 2,500-image calibration split, `imagenet_ood_test` is ImageNet V2 |
| `evaluation/checkpoints/<dataset>/temperature_*.csv` | `03_analysis` | fitted temperatures and Duo weights (caltech256, imagenet; V2 uses imagenet) |
| `evaluation/configs/backbones.csv`, `duos.csv` | `03_analysis` | the 8 models with weights and GFLOPs; the 12 pairs with their FLOPs balance |
| `evaluation/evaluation/eval_res/evaluation_{single_model,duo}_<dataset>.csv` | `03_analysis` | test metrics; Duo files add the paired-bootstrap difference to the base and its 95% interval |
| `evaluation/evaluation/figures/` | `03_analysis` | `Accuracy`, `AUROC`, `AURC`, `SAC@98` (png, pdf) against FLOPs balance; `duos_<dataset>.png`: differences to the base |
| `evaluation/y-prediction/<dataset>/<split>/point_prediction.csv` | `03_analysis` | per image: label, predicted class and confidence of every model and every Duo method |

Logits CSVs are large (about 0.5 GB per model for ImageNet test). Smoke runs export to
`artifacts/smoke/partB/`.

GPU stages wait until `nvidia-smi` reports the GPU idle (another job may be using it). Logs are
written to `artifacts/logs/`.

## The original branch

The LLM worked on the branch `partB-LLM`, which keeps the isolated setup as it was. The logs and the plan describe that
branch, so they mention some files that are not here:

| Mentioned as | Now |
|---|---|
| `CLAUDE.md`, `.claude/settings.json` | [`docs/isolation-rules.md`](docs/isolation-rules.md) |
| `docs/asymmetrics_duos.pdf` | [`assets/asymmetric-duos-paper.pdf`](../assets/asymmetric-duos-paper.pdf), the same file |
| `notebooks/kaggle/`, `notebooks/colab/`, `requirements-cloud.txt` | Only on `partB-LLM`; never used for our results |
| `docs/status.md`, `docs/project-proposal.md`, proposal feedback form | Working files, not included |
