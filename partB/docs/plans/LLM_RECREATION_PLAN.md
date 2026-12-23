# Plan: LLM reproduction of "Asymmetric Duos" (Part B, branch `partB-LLM`)

## Context

DD2610 final project, Group 18. Part B of the grading criteria requires reproducing the paper's main
experiments **with an LLM that has access only to the paper and its appendix**, with isolation
enforced by prompt and by jailing, and then discussing what the paper left unspecified. All code is
written in a fresh single-branch clone of `partB-LLM`. The authors' code (branch `original_code`,
and the repository linked in the paper's abstract) must never be read.

Outcome: a PyTorch package and notebooks that (1) linear-probe and fine-tune the models on Caltech 256,
(2) save logits for every model on every dataset, (3) build Duos and all metrics from saved logits on
CPU, (4) reproduce the analogues of the paper's Figures 2-6 and 10 and the App. G panels for two base
models, and (5) produce a categorised list of paper gaps with their measured effect.

## Revision history

| Date | Change |
|---|---|
| 2026-11-15 | Session 1: first plan and bootstrap (see "Step 0" at the end). |
| 2026-12-02 | Session 2: the group narrowed the experiments. The "Scope" section below replaces the 2026-11-15 scope. Superseded decisions are listed under "Decisions". |

## Scope (2026-12-02, `[USER 2026-12-02]`)

### Datasets

| Dataset | Use | Split |
|---|---|---|
| ImageNet-1K validation set (50,000 images, class folders `000`...`999` in standard label order) | Inference only | 2,500 images (5%) for calibration, 47,500 for test |
| ImageNet V2 matched-frequency (10,000 images, class folders `0`...`999` named by label index) | Inference only | Everything is test; temperatures and Duo weights come from ImageNet |
| Caltech 256 (`256_ObjectCategories`, 30,607 images, 257 classes) | LP then FT | 70 / 15 / 15 train / validation / test; validation serves model selection and calibration |

All three are read from local folders under `<data>` (environment variable `DUOS_DATA`, or one
override per dataset). ImageNet V2 is no longer read from a Hugging Face dataset.

### Models (the same eight on every dataset)

| Role | Model | Weights |
|---|---|---|
| Base | ConvNeXt-Base | torchvision `IMAGENET1K_V1` |
| Base | CLIP ViT-B/16 (LAION-2B) | timm; chosen with the G9 rule |
| Sidekick | ResNet-10T | timm `resnet10t.c3_in1k` |
| Sidekick | ResNet-18, 50, 101, 152 | torchvision `IMAGENET1K_V1` |
| Sidekick | ResNet-200D | timm `resnet200d.ra2_in1k` |

**G9 rule:** among the LAION-2B-pretrained CLIP ViT-B/16 classifiers timm lists with an ImageNet-1K
head, choose the one whose ImageNet accuracy is closest to the paper's App. G base line. The candidates
and the choice are recorded.

**Pairs:** 2 bases x 6 sidekicks = 12 Duos per dataset.

### Methods and metrics

- **Methods compared:** temperature-scaled base, Unweighted Duo, learned-weight Duo, UQ-only Duo.
- **Primary metrics:** accuracy, AUROC of correctness, AURC and SAC@98 against FLOPs balance (the
  analogues of `[P Fig. 3-6]`).
- **Secondary diagnostics:** NLL, Brier, ECE.
- **FLOPs:** `fvcore.nn.FlopCountAnalysis` on one 224 x 224 image in eval mode, one multiply-add
  counted as one operation, timm's fused attention disabled, unsupported operators recorded. `fvcore`
  is an approved extra dependency. This settles G10.

### Caltech 256 training protocol

Every model is tuned separately, with one seed per trial. Fixed settings:

- LP for 8 epochs, then FT for 16 epochs from the best LP checkpoint.
- FT: AdamW, weight decay fixed at 1e-6, 2 warm-up epochs, then cosine annealing.
- Batch size 128 unless stated otherwise below.
- The FT trial with the best validation accuracy is kept.

| Models | LP learning rates (4 trials) | FT learning rates |
|---|---|---|
| ResNet-10T, ResNet-18 (batch 128) | 1.4e-3, 1.8e-3, 2.5e-3, 3.4e-3 | 3.7e-5, 5.9e-5, 9.4e-5, 1.5e-4 |
| ResNet-152, ResNet-200D (batch 32, grids x 1/2) | 7e-4, 9e-4, 1.25e-3, 1.7e-3 | 1.85e-5, 2.95e-5, 4.7e-5, 7.5e-5 |
| ResNet-50, ResNet-101 | batch 128 and the batch-128 grids if a full fp32 FT step at 128 fits on the 3080; otherwise batch 32 and the halved grids | as for LP |
| ConvNeXt-Base (batch 128) | 1.4e-3, 1.8e-3, 2.5e-3, 3.4e-3 | 1.26e-6, 3.22e-6, 5.23e-6, 1.08e-5, 2.25e-5, 2.70e-5 |
| CLIP ViT-B/16 (batch 128) | 1.4e-3, 1.8e-3, 2.5e-3, 3.4e-3 | 1.18e-6, 3.21e-6, 1.03e-5, 2.96e-5, 1.11e-4, 2.59e-4 |

The ResNet points are a fixed grid the group chose; the base-model points are random log-uniform draws
over the paper's range [1e-6, 3e-4].

**Batch size and precision on 10 GB:**

- Base models: bf16 autocast with gradient accumulation to an effective batch of 128, micro-batches of
  32 (ConvNeXt-Base) and 64 (ViT).
- ResNets: fp32 and real batches, no accumulation, because accumulation would not reproduce
  BatchNorm's batch-128 statistics.

### Removed

iWildCam; SwinV2-B and EfficientNetV2-L; every non-ResNet sidekick; Tables 1-2, deep ensembles and
the ResNet-50 pool (G23 and G24 withdrawn); model soups; throughput; per-family hyperparameter reuse;
the 3-seed reruns. The Dynamic Duos extension starts only after this reproduction is frozen.

### Environments

The compute is split between a local Windows 11 machine with an RTX 3080 (10 GB), Kaggle and Colab.
The code is one shared Python package (`duos/`); each environment gets its own thin notebooks as
entry points. The LLM runs the setup and inference GPU jobs on the local 3080. The final Caltech 256
LP-FT runs are done by the group in the `01_lpft` notebooks `[USER 2026-12-02, second message]`; the
LLM builds and tests them. Jobs are resumable and skip finished work, so artifacts copied in from the
cloud are reused.

## Decisions

| Topic | Decision | Date |
|---|---|---|
| Datasets | ImageNet + ImageNet V2 (inference only) and Caltech 256 (LP-FT). No iWildCam. | 2026-11-15, confirmed 2026-12-02 |
| Sources | Paper only. No web, no other git branches. Library facts via **offline introspection** of installed packages. | 2026-11-15 |
| Jail | Fresh single-branch clone of `partB-LLM`; all code is written in a new session there. | 2026-11-15 |
| Hardware | Local RTX 3080 (10 GB, native Windows); Kaggle and Colab as offload. | 2026-12-02 |
| Base models | ConvNeXt-Base and CLIP ViT-B/16 on every dataset. | 2026-12-02 (supersedes "all 4 on ImageNet, ConvNeXt-B on Caltech") |
| Sidekicks | ResNet-10T, ResNet-18/50/101/152, ResNet-200D on every dataset. | 2026-12-02 (supersedes the family enumeration and the Caltech list) |
| Extras | None. Tables 1-2, soups and throughput are out of scope. | 2026-12-02 (supersedes "Tables 1-2") |
| HP search | Every model tuned separately with the fixed grids above. | 2026-12-02 (supersedes per-family reuse) |
| Seeds | One seed per trial; no reruns. | 2026-12-02 (supersedes "3 seeds for the final setting") |
| RN50 pool | Withdrawn. | 2026-12-02 |
| timm base | G9 rule above. | 2026-11-15, restated 2026-12-02 |
| FLOPs | fvcore at 224 x 224 (G10 settled). | 2026-12-02 |
| Gaps | Flagged default per gap; CPU sensitivity analysis for the post-processing gaps. | 2026-11-15 |
| Saved outputs | Logits + labels only (float32), plus the selected Caltech checkpoints. | 2026-11-15 |
| Data access | All three datasets from local folders under `<data>`. | 2026-12-02 (supersedes the HF Hub ID for V2) |
| Code layout | Shared Python package plus per-environment notebooks for LP-FT, inference and analysis. | 2026-12-02 |
| LLM log | Curated `docs/llm-log.md` in the repo; raw transcripts stay private. | 2026-11-15 |
| Commits | The LLM makes local milestone commits on `partB-LLM`; the group reviews and pushes. | 2026-11-15 |
| Dependencies | torch, torchvision, timm, fvcore, numpy, scipy, scikit-learn, pandas, matplotlib, pillow; pytest, nbformat and ipykernel for tests and notebooks. `datasets` and seaborn are no longer needed. | 2026-12-02 |

## Isolation and source protocol

The living copy of these rules is `CLAUDE.md`. Every non-trivial line of method code carries one tag,
and every lookup is appended to `docs/SOURCES.md`:

- `[P §3.1]`, `[P App. A.2]`, `[P Fig. 3]`, `[P Tab. 1]`: stated in the paper.
- `[LIB pkg==version: object]`: read offline from an installed package (docstring, signature, `weights.meta`).
- `[GAP Gnn]`: not in the paper; default chosen, documented in `docs/paper-gaps.md`.
- `[PRIOR]`: the LLM's background knowledge (never the paper); always paired with a GAP id.
- `[USER date]`: decided by the group.
- `[DEV]`: deviation forced by compute.

Session 2 adds, from the group's message:

- The LLM stays inside the clone, its own `.venv` and the three dataset folders. It never lists the
  dataset root, other folders, home-directory caches, other virtual environments or other sessions'
  transcripts, with any tool.
- `HF_HOME` and `TORCH_HOME` (and the other tool caches) point under `artifacts/` before any download.
- Network use is limited to package installs and pretrained weights. No web pages, searches, model
  cards or sub-agents.
- The group ran these experiments separately; the LLM neither receives nor looks for those results.
- `nvidia-smi` is checked before each GPU job (GPU-level queries only) and the job waits while the GPU
  is busy. No process the LLM did not start is ever stopped.

## What the paper specifies (implementation spec, within scope)

- **Duo** `[P §3.1]`: `f_duo = T_large * f_large + T_small * f_small` on logits; prediction = argmax;
  uncertainty = `1 - max softmax` `[P §2 Eq. 1]`. Both weights minimise NLL on the validation set.
- **Unweighted Duo** `[P §3.1]`: `T_large = T_small = 0.5`. **UQ-only Duo**: prediction from
  `f_large`, uncertainty = `1 - softmax(f_duo)[y_hat_large]`.
- **FLOPs balance** `[P §3.2]` = FLOPs(small) / FLOPs(large).
- **Single models** `[P §4]`: temperature scaling by L-BFGS on validation NLL.
- **Data** `[P App. A.3]`: ImageNet 5% of the official validation set for calibration, the rest is
  test; ImageNet V2 is an OOD test set with temperatures from ImageNet; Caltech 256 has 30,607 images
  in 257 classes with random 15% validation and 15% test, the same validation set serving
  hyperparameter selection and temperature tuning.
- **Training** `[P §4, App. A.2]`: LP (head only) 8 epochs, then FT (all weights) 16 epochs;
  cross-entropy, AdamW, linear warm-up + cosine; LR in [1e-6, 3e-4], WD in [1e-8, 1e-5]; batch 128;
  RandAugment in FT only; best LP checkpoint initialises FT; best FT model by validation is kept.
- **Metrics** `[P §5, App. G]`: accuracy, NLL, Brier, ECE, AUROC of correctness prediction, AURC,
  SAC@98.
- **Reference values** for sanity checks: ConvNeXt-B 89M params / 15 GFLOPs / 84.1% `[P §3.1]`;
  ResNet-50 4.1 GFLOPs `[P Tab. 2]`; base-model lines read off `[P Fig. 11, 14]` (approximate):
  ImageNet accuracy ConvNeXt-B 84.1, ViT-B 86.2; ImageNet V2 accuracy ConvNeXt-B 73.6.

## Paper gaps

The living list, with defaults, bases and measured effects, is `docs/paper-gaps.md` (G1-G26 and
I1-I9). Session 2 updated G7-G24 to the narrowed scope (G23 and G24 are withdrawn), extended G1 and G5,
and added G25 (regularisation inside the pretrained models during FT) and G26 (the UQ-only Duo has no
full predictive distribution).

## Package layout

```
pyproject.toml, requirements.txt, requirements-cloud.txt, README.md
tools/env.sh, tools/env.ps1            cache variables + venv activation (local)
tools/build_notebooks.py               generates the 9 notebooks from shared cells
tools/run_notebook.py                  in-process notebook runner (smoke tests)
duos/
  env.py, gpu.py                       paths, caches, versions; nvidia-smi wait, bf16 check
  data.py                              folder listings, labels, splits, datasets, transforms
  models.py                            registry of the 8 models + G9 candidates, heads, batch plan
  flops.py                             fvcore counting
  train.py                             cached-feature LP, FT, schedules, resumable trials, selection
  inference.py                         fp32 logits + labels + paths + metadata
  calibration.py, duo.py, metrics.py   temperature / Duo fits, the 4 methods, all metrics
  analysis.py, sensitivity.py          fits, test evaluation, bootstrap, gap sensitivity
  plots.py, paper_reference.py         figures; values read off the paper
  pipeline.py, cli.py                  stage functions used by the notebooks and `python -m duos`
configs/                               g9_choice.json, batch_plan.json (committed decisions)
splits/                                ImageNet calibration list, Caltech split (committed)
notebooks/{local_rtx3080,kaggle,colab}/{01_lpft,02_inference,03_analysis}.ipynb
tests/                                 pytest unit tests (+ `slow` notebook smoke tests)
artifacts/                             (gitignored) caches, features, checkpoints, logits, logs
results/                               (committed) tables, figures, setup evidence
```

## Milestones (session 2), one local commit each

- **M1 Docs:** this plan, `docs/paper-gaps.md`, `docs/SOURCES.md`, `docs/llm-log.md`, `docs/status.md`.
- **M0 Environment:** `.venv` with pinned packages; CUDA, bf16, fvcore and weight metadata verified.
- **M2 Core logic:** the `duos` package with unit tests; then the prerequisites on the 3080: splits,
  memory test (ResNet-50/101 batch), FLOPs, G9 choice, accuracy/FLOPs check against `weights.meta`.
- **M3 LP-FT notebooks** for the three environments; smoke-tested.
- **M4 Inference notebooks** for the three environments; smoke-tested.
- **M5 Analysis notebooks** for the three environments: fit on validation, freeze, evaluate on test,
  bootstrap, sensitivity, figures, comparison with the paper.
- **M6 Write-up:** `docs/reproduction-report.md`; gap and source logs completed; implementation frozen.

## GPU jobs (local 3080, background, resumable, logged under `artifacts/logs/`)

1. Prerequisites (minutes).
2. ImageNet + V2 inference for the 8 models and the G9 runner-up (unmeasured estimate: 1-2 h).
3. Caltech LP-FT: run by the group in `notebooks/<env>/01_lpft.ipynb`, one model at a time
   `[USER 2026-12-02, second message]`. The LLM's projection from the measured step times is about
   16 h on the 3080 for all eight models. ResNet-18 took about 52 s per FT epoch, limited by data
   loading.
4. Caltech inference for the selected checkpoints (`02_inference`, about 15 min), then the Caltech
   analysis (`03_analysis`).

## Verification

1. `pytest` passes: metrics agree with scikit-learn and hand-computed toy cases; fits recover known
   optima; labels, splits, heads, schedules, accumulation and resume behave as specified; the notebooks
   run end to end on synthetic data.
2. `python -m duos check`: on the 2,500-image calibration split, every torchvision model's accuracy is
   within 3 standard errors of its `weights.meta` value; fvcore FLOPs agree with `weights.meta` within
   5%; ConvNeXt-B is about 15 GFLOPs and ResNet-50 about 4.1 GFLOPs `[P §3.1, Tab. 2]`.
3. Fits never see test data (a test sets the test logits to NaN and checks the fits do not change);
   fits are committed before test metrics are computed.
4. Base-model metrics are compared with the paper's App. G base lines; differences are logged, not
   tuned away.
5. Claim checklist in the report: accuracy >= base once balance >~ 0.1 while Unweighted drops at low
   balance `[P §5.1]`; AUROC, AURC and SAC@98 improve at all balances with UQ-only comparable
   `[P §5.2-5.4]`; T_large/T_small > 1 at low balance and closer to 1 as it grows `[P App. D]`.
6. Isolation audit: `docs/SOURCES.md` lists every lookup; no absolute paths or emails in committed files.

## Step 0 (session 1, 2026-11-15, done)

Bootstrap in the original clone, on `partB-LLM`: `CLAUDE.md`, `.claude/settings.json` (deny web tools
and git commands that fetch other branches), this plan, `docs/SOURCES.md`, `docs/paper-gaps.md`,
`docs/llm-log.md`, `.gitignore`. The group then made the fresh clone with
`git clone --no-local --single-branch --no-tags --branch partB-LLM`, checked that only `partB-LLM`
exists and that the authors' commit is absent from the object store, and started session 2 there.

## Sources consulted to write this plan

- `docs/asymmetrics_duos.pdf`, all 30 pages (the only method source), read in session 1 and again in
  session 2.
- The group's messages of 2026-11-15 (19 answered questions) and 2026-12-02 (the scope above).
- `docs/project-proposal.md` and, in session 1, the proposal feedback form and the course instructions
  (requirements only, no method content).
- Git metadata of this branch only; the dataset folder counts; the local machine's Python, GPU and
  disk facts. See `docs/SOURCES.md`.
