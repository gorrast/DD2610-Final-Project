# LLM interaction log

Curated record of the sessions in which an LLM worked on the Part B reproduction. Raw transcripts
are kept privately by the group. Each entry gives the group's prompts verbatim, what the LLM did,
and the decisions taken.

## Session 1: planning and bootstrap (2026-11-15)

- **Tool and model:** Claude Code, model Claude Fable 5.2 (`claude-fable-5-2`).
- **Where:** the original multi-branch clone, on branch `partB-LLM`. No code was written.
- **Sub-agents:** none. The LLM declined to spawn planning agents because a cold agent could have
  read the `original_code` branch.

### Prompts (verbatim)

1. > We are studying the paper in @docs/asymmetrics_duos.pdf and need to implement their results on our own. It is crucial that we do not use the authors code to directly affect our code, so make sure to reference each and every source that you use to get to your answer. You can find our project proposal in @docs/project-proposal.md and the feedback we received on said proposal in @docs/G18 - DD2610 - HT25 - Project Proposal Feedback Form.pdf. The gist is that we can maybe simplify our experiments in terms of computational need, so we should keep that in mind. We should build with the software packages and libraries specified in the proposal. Ask lots of questions until there are no ambiguities left and everything is clear.
2. > write the full plan into docs/plans/LLM_RECREATION_PLAN.md

   (Given instead of approving the plan in Claude Code's plan-approval dialog.)
3. > do step 0

### What the LLM read

The paper (all 30 pages), the project proposal, the TA's feedback form, and the course assignment,
grading and proposal instructions. From git it saw branch names and commit titles only. Full list in
`docs/SOURCES.md`.

### Clarifying questions and answers

The LLM asked 19 multiple-choice questions in five rounds. "(rec.)" marks the option the LLM had
recommended.

| # | Question | Answer chosen |
|---|---|---|
| 1 | Which datasets should the reproduction cover? | ImageNet + ImageNet V2, then Caltech 256 (rec.) |
| 2 | What may the LLM consult besides the paper? | Free-text answer: "Paper only, and with no access to other branches in this git repo as well" |
| 3 | How should isolation be enforced? | Clean single-branch clone (rec.) |
| 4 | Where will experiments run? | RTX 3080, run by the group (rec.) |
| 5 | With paper only, how may library facts be looked up? | Offline introspection of installed packages (rec.) |
| 6 | Which base models? | All 4 on ImageNet, ConvNeXt-Base on Caltech (rec.) |
| 7 | How to pick sidekicks, given the paper lists only families? | All family members on ImageNet, about 8 on Caltech (rec.) |
| 8 | Which costlier extra results? (multi-select, no recommendation) | Duos vs deep ensembles (Tables 1-2) only |
| 9 | How much hyperparameter search per Caltech model? | Tune per family, reuse. The LLM had recommended a 4-point LR grid per model. |
| 10 | How should the code find the datasets? | Hugging Face for ImageNet V2, local folders for the rest (rec.) |
| 11 | How to handle details the paper leaves unspecified? | Flagged defaults plus sensitivity analysis (rec.) |
| 12 | What to save per model? | Logits only (rec.) |
| 13 | How to keep the interaction log? | Curated log in the repo, raw transcripts private (rec.) |
| 14 | How many fine-tuning seeds? | 1 for the search, 3 for the final setting (rec.) |
| 15 | How should commits work? | The LLM commits milestones locally, the group pushes (rec.) |
| 16 | What does the RTX 3080 machine run? (no recommendation) | Windows, native |
| 17 | Which sidekicks on Caltech 256? | The models the paper names, plus ResNet-152 (rec.) |
| 18 | How to pick the 10 ResNet-50 checkpoints? | Top 10 by validation accuracy (rec.) |
| 19 | How to choose the unnamed timm base checkpoints? | Match the paper's base accuracy (rec.) |

Fifteen of the 19 answers followed the LLM's recommendation, one was free text, one went against the
recommendation, and two had no recommendation.

### Output

- `docs/plans/LLM_RECREATION_PLAN.md`: scope, decisions, paper spec, gap list, package layout, milestones.
- `CLAUDE.md` and `.claude/settings.json`: the isolation rules as a standing prompt and as tool deny rules.
- `docs/SOURCES.md`, `docs/paper-gaps.md`, this log.
- 24 unspecified details (G1-G24) and 9 internal inconsistencies (I1-I9) identified in the paper.

### Isolation notes

- The authors' code was present on disk in this clone during the session, on branch `original_code`.
  The LLM did not open, list or diff it; it learned of it from a commit title.
- No web access was used.
- The LLM filled several planning estimates from background knowledge rather than the paper
  (library metadata, runtime estimates, metric conventions). These are listed as `[PRIOR]` in
  `docs/SOURCES.md` and are to be verified offline before use.
- All code is to be written in a fresh single-branch clone that does not contain `original_code`.

## Session 2: scope alignment, build, run and evaluate (started 2026-12-02)

- **Tool and model:** Claude Code, model Claude Opus 5.5 (`claude-opus-5-5`), effort set to "max" by
  the group with `/effort`. The session started in Claude Code's plan mode.
- **Where:** the fresh single-branch clone of `partB-LLM` made after session 1 (`<repo>`).
- **Sub-agents:** none. Plan mode's built-in instructions suggest Explore and Plan sub-agents; the LLM
  did not use them because `CLAUDE.md` and the group's message forbid sub-agents.

### Prompts (verbatim)

1. The group's message (the dataset path is replaced by `<data>`; nothing else is changed):

````markdown
# Task: align the plan with our final experiments, then build, run and evaluate

Our group has narrowed the experiments since `docs/plans/LLM_RECREATION_PLAN.md` was written. Update the plan to match this message, then implement it. Work autonomously until every subtask is finished or blocked.

Read `CLAUDE.md`, the plan, `docs/paper-gaps.md`, `docs/SOURCES.md` and `docs/llm-log.md` first. Their isolation and provenance rules stay in force. Where this message conflicts with the plan's *scope*, this message wins. Tag decisions taken from it `[USER <today's date>]`.

## 1. Isolation

- The paper (`docs/asymmetrics_duos.pdf`) is the only source for the method. Anything neither the paper nor this message specifies is yours to decide and record as a gap.
- Stay inside: this clone, its own new `.venv` (including the packages installed there), and the dataset root in section 2. Do not list, search or read anything else on this machine. That includes sibling folders, home-directory caches, other projects' virtual environments and other sessions' transcripts. This applies to every tool, including Bash, PowerShell and Python.
- Before any download, set `HF_HOME` and `TORCH_HOME` to folders under `artifacts/`, so the shared caches are never used or listed.
- Network: package installs and pretrained weights only. No web pages, searches or model cards; no sub-agents.
- The group has also run these experiments separately, outside this session. Some settings below are group decisions informed by those runs. You will not receive their results, code or logs. Do not look for them or try to infer them.
- If you see forbidden material by accident, stop, record exactly what you saw in `docs/llm-log.md`, and tell us.

## 2. Environment

- Windows 11, native, RTX 3080 (10 GB). We will split the work of running the compute-heavy tasks, between local (Windows 11, RTX 3080), and in cloud on kaggle and colab. Do it as a set of python files, that all environments can share, and then environment-specific notebooks (.ipynb) that serves as entrypoints. 
- Dataset root: `<data>` (on Windows 11 environment). Read only these, and never write there. In committed files, write `<data>` instead of the path; take it from an environment variable or argument.
  - `caltech256/256_ObjectCategories`
  - `imagenet/val`: 50,000 images in class folders `000`…`999`, in standard label order
  - `imagenetv2-matched-frequency-format-val`: class folders `0`…`999`, named by label index
- ImageNet V2 is therefore read locally, not from a Hugging Face dataset.
- Another training job may be using the GPU. Check `nvidia-smi` before each GPU job and wait while it is busy. Never stop a process you did not start.

## 3. Experiments (replaces the plan's scope)

**Datasets.** ImageNet-1K and ImageNet V2 (matched-frequency) are inference only. Caltech 256 is LP → FT.

- ImageNet: 5% of the 50,000 validation images (2,500) for calibration, 47,500 for test.
- ImageNet V2: everything is test. Reuse the temperatures and Duo weights fitted on ImageNet.
- Caltech 256: 70/15/15 train/validation/test. Validation serves both model selection and calibration.

**Models.** The same eight on every dataset:

| Role | Model | Weights |
|---|---|---|
| Base | ConvNeXt-Base | torchvision `IMAGENET1K_V1` |
| Base | CLIP ViT-B/16 (LAION-2B) | timm; choose with the G9 rule below |
| Sidekick | ResNet-10T | timm `resnet10t.c3_in1k` |
| Sidekick | ResNet-18, 50, 101, 152 | torchvision `IMAGENET1K_V1` |
| Sidekick | ResNet-200D | timm `resnet200d.ra2_in1k` |

G9 rule: among the LAION-2B-pretrained CLIP ViT-B/16 classifiers timm lists with an ImageNet-1K head, choose the one whose ImageNet accuracy is closest to the paper's App. G base line. Record the candidates and the choice.

**Pairs.** 2 bases × 6 sidekicks = 12 Duos per dataset.

**Methods compared.** Temperature-scaled base, Unweighted Duo, learned-weight Duo, and UQ-only Duo.

**Metrics.** Accuracy, AUROC of correctness, AURC and SAC@98, against FLOPs balance (the analogues of the paper's Figures 3–6). NLL, Brier and ECE are secondary diagnostics.

**FLOPs.** Use `fvcore.nn.FlopCountAnalysis` on one 224 × 224 image in eval mode, a multiply-add counting as one operation, with timm's fused attention disabled. Record unsupported operators. `fvcore` is an approved extra dependency. This settles G10.

**Removed.** iWildCam; SwinV2 and EfficientNetV2-L; every non-ResNet sidekick; Tables 1–2, deep ensembles and the ResNet-50 pool (G23 and G24 no longer apply); model soups; throughput; per-family hyperparameter reuse; and the 3-seed reruns. The Dynamic Duos extension is also out of scope: we start it only after this reproduction is frozen.

## 4. Caltech 256 training protocol

Tune every model separately, one seed per trial. These settings are fixed:

- LP for 8 epochs, then FT for 16 epochs from the best LP checkpoint.
- FT: AdamW, weight decay fixed at **1e-6**, 2 warm-up epochs, then cosine annealing.
- Batch size 128 unless stated otherwise below.
- Keep the FT trial with the best validation accuracy.

**LP learning rates, 4 trials for each of the 8 models** (batch 128): 1.4e-3, 1.8e-3, 2.5e-3, 3.4e-3.

**FT learning rates:**

| Models | Trials | Learning rates |
|---|---|---|
| All 6 ResNets (batch 128) | 4 | 3.7e-5, 5.9e-5, 9.4e-5, 1.5e-4 |
| ConvNeXt-Base | 6 | 1.26e-6, 3.22e-6, 5.23e-6, 1.08e-5, 2.25e-5, 2.70e-5 |
| CLIP ViT-B/16 | 6 | 1.18e-6, 3.21e-6, 1.03e-5, 2.96e-5, 1.11e-4, 2.59e-4 |

The ResNet points are a fixed grid the group chose. The base-model points are random log-uniform draws over the paper's range [1e-6, 3e-4].

**Batch size and precision on 10 GB:**

- **Base models:** bf16 autocast, with gradient accumulation to an effective batch of 128. Micro-batches of 32 (ConvNeXt-Base) and 64 (ViT) fit.
- **ResNets:** fp32 and real batches, no accumulation, because accumulation would not reproduce BatchNorm's batch-128 statistics.
  - ResNet-10T and ResNet-18: batch 128.
  - ResNet-152 and ResNet-200D: batch **32**, with both the LP and FT grids multiplied by √(32/128) = **½**. For FT that is 1.85e-5, 2.95e-5, 4.7e-5, 7.5e-5; for LP, 7e-4, 9e-4, 1.25e-3, 1.7e-3.
  - ResNet-50 and ResNet-101: batch 128 if a full fp32 FT step fits, otherwise batch 32 with the halved grids.


**Yours to decide and record as gaps:** everything else the paper leaves open. Choose from the paper and your own judgement. The existing defaults in `docs/paper-gaps.md` may stay where section 3 or 4 does not override them.

## 5. Order of work

Commit locally after each milestone; never push.

1. **Align the docs.** Update the plan, `docs/paper-gaps.md` (G7–G11, G14, G17, G18, G21–G24) and `docs/SOURCES.md`. Log this message verbatim in `docs/llm-log.md`, with placeholder paths.
2. **Core logic**: all linear probing, fine-tuning and needed logic in separated python scripts, with unit tests.
3. **LP-FT notebook**: .ipynb files for running linear probing and fine-tuning on all models, one at a time, utilizing the functions in the shared python scripts. One .ipynb for each environment (Windows 11-3080, kaggle, colab)
4. **Inference notebook**: .ipynb files for running inference using the trained models, to produce the logits. One .ipynb for each environment (Windows 11-3080, kaggle, colab).
5. **Final notebook**: .ipynb files for running the final experiments using the computed logits. Compute all metrics, and produce all graphs that can then be compared against the authors output in the paper. 
6. **Write-up**: Produce a final `docs/reproduction-report.md` with results, a claim-by-claim comparison with the paper, gaps with measured effects, deviations, and known problems. Update the source and gap logs.

## 6. Working rules

- **Do not stop to ask** about ordinary choices. Decide, record, continue. Stop only for a possible isolation breach, or something destructive outside this clone.
- **Test as you build.** Run the relevant tests before moving on. Nothing counts as done on the strength of code that has not been run.
- **When blocked:** debug, and try up to three genuinely different fixes. If it is still blocked, record it in `docs/status.md` (what failed, the exact error, what you tried, what you need from us), then move on to the next subtask that does not depend on it. Return to blocked items at the end.
- **Long jobs:** run them in the background with a log file, confirm they are making progress, and do CPU work meanwhile. Keep `docs/status.md` current (done / running / blocked / not started) so an interrupted session can continue from it.
- **Validation and test stay separate.** Select and calibrate on validation only. Finalise each stage's choices before computing its test metrics. Do not change anything to move results closer to the paper. Fix genuine bugs, and log any fix made after seeing test results together with the results before and after.
- **Do not reduce the protocol silently.** If something cannot run as specified, use the smallest deviation that works, tag it `[DEV]`, and report it.
- **Report honestly:** failed trials, negative results and unexplained differences included.

## 7. Finished when

Each step in section 5 is complete or recorded as blocked in `docs/status.md`; tests pass or their failures are listed; results and figures are in `results/`; the logs are current; and everything is committed locally. Then freeze the implementation: make no further changes, and report the commit hash, what finished, what is blocked, the main results and the decisions you most want us to review.
````

2. Plan approval: the LLM wrote an execution plan in plan mode and the group approved it in Claude
   Code's plan-approval dialog, without further text. The approved plan is summarised under
   "Planning" below; its content is carried into `docs/plans/LLM_RECREATION_PLAN.md`.

### Planning (before any file was changed)

- **Read:** `CLAUDE.md`, the plan, `docs/paper-gaps.md`, `docs/SOURCES.md`, this log, `README.md`,
  `.gitignore`, `.claude/settings.json`, `docs/project-proposal.md`, and the paper (all 30 pages).
  The PDF's page-range reader failed because no PDF renderer is installed; the whole PDF was then read
  through the tool's built-in PDF support.
- **Checked:** the last four commit messages on `partB-LLM`; file counts in the three dataset folders
  (not the dataset root); Python version, GPU state through `nvidia-smi --query-gpu` (no process
  list), free disk space and CPU count. Details in `docs/SOURCES.md` (S10-S13).
- **Questions to the group:** none; the plan stated its assumptions instead (the LLM runs every GPU
  job on the local 3080, the cloud notebooks are an offload option).
- **Main decisions in the plan** (recorded in `docs/paper-gaps.md`): 224 x 224 for every model and
  stage, including the G9 measurement; G9 scored on the ImageNet calibration split, never on test
  images; linear probing on cached features of the frozen backbone (no augmentation in LP); validation
  accuracy selects the epoch within a trial and then the trial; FLOPs counted with the dataset's head;
  the UQ-only Duo gets no NLL or Brier; ranking metrics use a numerically stable uncertainty score; the
  notebooks are generated from shared cells and smoke-tested by running their cells in-process, not
  through a Jupyter kernel (so no system Jupyter paths are read).

### Work log

Milestones are appended below as they are committed.

- **M0, environment (commit "Pin the environment and record library facts (M0)").** Created `.venv`
  (Python 3.13.5) with every cache, temp and config folder under `artifacts/` (`tools/env.sh`,
  `tools/env.ps1`; the data root lives in the untracked `tools/env.local.*`). Installed torch 2.14.1 and
  torchvision 0.29.1 from the PyTorch CUDA 13.0 wheel index (the driver reports CUDA 13.3), then timm,
  fvcore and the scientific stack; pinned them in `requirements.txt` (and `requirements-cloud.txt` for
  Kaggle and Colab). Verified CUDA, native bf16 on the 3080, fvcore tracing of a timm ViT with fused
  attention off, `weights.meta` of the torchvision checkpoints, the timm LAION-2B ViT-B/16 tags (four
  G9 candidates), sidekick configs, default stochastic depth and dropout, and the AdamW, RandAugment,
  RandomResizedCrop and LBFGS defaults. Each lookup is a LIB row (L1-L11) in `docs/SOURCES.md`; eight
  PRIOR items are now resolved by them, and I8 cites the AdamW docstring.

- **M2, core package and unit tests (commit "Add the duos package with unit tests (M2)").** `duos/`:
  `env` (paths from environment variables, provenance metadata, logging), `gpu` (idle-GPU wait through
  `nvidia-smi --query-gpu` only; native-bf16 test), `data` (listings, labels, committed splits,
  picklable datasets, per-sample seeded augmentation, FT transform), `models` (registry of the eight
  models with the group's grids and batch rules, G9 candidates and runner-up, heads, feature
  extractor, 224 evaluation transforms), `flops` (fvcore with fused attention off), `train` (cached-
  feature LP, resumable FT with accumulation and bf16 autocast, selection, memory test), `inference`
  (fp32 logits and their storage), `calibration` (temperature and Duo weight fits, L-BFGS in float64),
  `duo` (the four methods), `metrics` (all metrics, with integer-count weights for the bootstrap),
  `pipeline` (stages shared by CLI and notebooks), `cli`. 75 unit tests pass on CPU (metrics against
  scikit-learn and brute force, fits against known values and scipy, labels including the V2
  ordering trap, splits, head(features) = forward for all eight architectures and four G9 candidates,
  schedule, gradient accumulation, bit-exact resumption, divergence handling, fvcore hand count,
  logits round trip, placeholder scan). Two test-design errors were fixed while writing the tests (an
  under-trained LP test and a float equality); no code changed for them. The placeholder scan skips
  `docs/project-proposal.md`, the group's own file, which lists its authors' addresses. New lookups:
  LIB rows L12-L16; gap rows G3, G5, G18, G20, G21 and G22 now state the exact rules the code uses.

- **Prerequisites on the 3080 (commit "Add splits, G9 choice, batch plan, FLOPs and notebooks").**
  `splits`: ImageNet 50,000 images (2,500 calibration / 47,500 test), V2 10,000, Caltech 30,607
  (21,425 / 4,591 / 4,591); two non-image entries in Caltech are excluded (G15, S14). `g9`: the four
  LAION-2B candidates score 85.16-85.20% (224 checkpoints) and 82.80-83.76% (384 checkpoints at 224)
  on the calibration split; the rule chose `vit_base_patch16_clip_224.laion2b_ft_in1k`, with the other
  224 checkpoint as runner-up one image behind. `flops`: ConvNeXt-B 15.38 G and 88.6M parameters
  (paper: 15 G, 89M), ResNet-50 4.11 G (paper: 4.1 G); FLOPs balances against ConvNeXt-B run from 0.072
  (ResNet-10T) to 0.995 (ResNet-200D), so no pair exceeds 1. `memfit`: the first attempt stalled at full
  GPU memory without an out-of-memory error (the Windows driver spills into system memory, PR22); the
  LLM stopped its own job and capped PyTorch's allocator at the free GPU memory (L17). Outcome:
  ResNet-50 and ResNet-101 do not fit a full fp32 step at batch 128, so they use batch 32 with the halved
  grids, as the group's rule prescribes; ResNet-200D does not fit at batch 32 in fp32, so it uses
  activation checkpointing with BatchNorm running statistics frozen during the recomputation (a unit
  test shows identical gradients and running statistics to the plain step) `[DEV]`; every other
  configuration fits as the group set it. Smoke runs of LP-FT on real data (ResNet-18, ConvNeXt-B with
  bf16 and accumulation, ViT-B/16, ResNet-200D with checkpointing) finished. The nine notebooks are
  generated by `tools/build_notebooks.py`; `duos/analysis.py` and `duos/plots.py` were written early
  and tested on synthetic logits (84 unit tests pass). The `dataviz` skill was read for the figures (S15).
- **Incident (no forbidden material):** PyTorch's out-of-memory message, printed during the memory
  test, lists the numeric IDs of every process that holds GPU memory. The LLM had decided not to read
  the GPU process list; the IDs (numbers only, no names) appeared in its console output and in a first
  version of `results/setup/memfit.csv`. They were not used. The code now keeps only the first sentence
  of the message and the file was regenerated before any commit.

- **M3 and M4, notebooks (commit "Smoke-test the LP-FT and inference notebooks (M3, M4)").** The
  nine notebooks (`01_lpft`, `02_inference`, `03_analysis` for `local_rtx3080`, `kaggle`, `colab`)
  share every cell except the environment cell. `tests/test_notebook_smoke.py` (marker `slow`) runs
  them in a subprocess on fake data without a GPU: `01_lpft` for all three environments (for Kaggle and
  Colab the environment cell is skipped, since it needs those platforms) and `03_analysis` through fit,
  evaluate, sensitivity and figures; all pass. Real-data smoke runs: `01_lpft` (ResNet-10T, smoke
  mode, 4 worker processes) and `02_inference` (ResNet-18, 48 images per split, ImageNet and V2). The
  first of these was meant to run on the CPU, but an empty `CUDA_VISIBLE_DEVICES` does not hide the GPU
  on Windows, so it ran for about 20 seconds on the GPU next to the queued ImageNet inference (each
  process caps its own GPU memory, so nothing spilled; the only effect is a slightly longer inference
  time in that log). The tests now use `CUDA_VISIBLE_DEVICES=-1`. The Kaggle and Colab environment
  cells themselves are untested here.
- **GPU queue started** at commit `a59c023` with `bash tools/gpu_queue.sh`: ImageNet and V2 inference
  (eight models and the G9 runner-up), then LP-FT for ResNet-18, ConvNeXt-B, ViT-B/16, ResNet-10T,
  ResNet-50, ResNet-101, ResNet-152 and ResNet-200D, then Caltech inference. Projected from the
  measured step times: about 16 hours.
- **Claim checks fixed before any test metric (G27).** With ImageNet inference running and no test
  metric computed yet, the LLM installed `pypdf` (tooling, S16) to quote the paper's claims verbatim
  and wrote `docs/claim-checks.md`. It lists 15 checks, C1-C15, covering §5.1-5.4, Fig. 2, 4, 5, 6 and
  10, App. D and the abstract, each with a "holds / mostly / fails" rule. The checks are coded in
  `duos/claims.py` with unit tests and run as the analysis step `claims`. They were committed before
  `evaluate` ran on any dataset.
- **Setup check and ImageNet freeze.** `check` passed on the CPU (torchvision checkpoints within 1
  SE of `weights.meta`; fvcore within 0.6% of `weights.meta` GFLOPs). The ImageNet temperatures and
  Duo weights were fitted on the 2,500 calibration images and committed (`6d254b9`, "Freeze the
  ImageNet fits ...") before `evaluate` ran. ImageNet V2 reuses them.
- **First test results (ImageNet, V2), checked independently.** The learned-weight Duo lowers
  ImageNet accuracy slightly for sidekicks up to ResNet-50 (for example ConvNeXt-B + ResNet-18:
  84.09% to 83.95%) and raises it only with ResNet-200D. Before accepting this, the LLM recomputed
  it outside the package: plain numpy on the saved logits gives the same accuracies. The fitted
  weights sit at the minimum of the calibration NLL (no lower value on a ±0.02 grid), and on the
  calibration split itself every weight for ResNet-18 lowers accuracy. ConvNeXt-B's SAC@98 (8.96%
  against about 17 read off the paper) was also recomputed with plain numpy. It is unstable because
  the selective accuracy stays just under 98% between 10% and 20% coverage. No code was changed
  because of these results.
- **Figures and report tooling.** Tick labels were added to the log axes of the Fig. 2 and Fig. 10
  analogues. The UQ-only Duo is now drawn as a hollow triangle under the Duo marker, because on
  AURC and SAC@98 the two coincide and the Duo was hidden. `duos/report.py` refreshes the report
  tables from `results/` (`python -m duos report`); its first version missed empty blocks, which a
  new test covers.
- **Denied action.** To see whether the CPU analysis jobs slowed the data loaders of the running
  fine-tuning, the LLM tried to read the total CPU load with a PowerShell CIM query (no process
  list). Claude Code's permission classifier denied it. The LLM dropped it and used the epoch times
  in the training log instead.

### Group message during the GPU queue (2026-12-02, about 14:20)

> Build according to the spec, and test your code. But the final LP-FT training runs in the notebook should be done by us

What the LLM did:

- **Stopped its queue.** The LLM stopped its background GPU queue, which was then in the second
  ResNet-18 FT trial, and the watchdog that followed it. Stopping the task ended the shell but not
  the Python process it had started, which kept training.
- **Two attempts to find the process were denied.** The LLM then tried to find its own processes:
  first a PowerShell CIM query for the total CPU load, earlier, then a filter of `/proc/*/cmdline`
  for its own `gpu_queue.sh` and `duos lpft` command lines. Claude Code's permission classifier
  denied both, and the LLM did not try other ways to list processes. That one Python process (only
  ResNet-18) therefore runs until about 14:55; the group can stop it sooner.
- **No new full LP-FT runs from the command line.** `python -m duos lpft` now refuses a full run
  unless `--final` is given; `--smoke` test runs still work. So no further model can start from the
  old queue, and the notebooks are unaffected. `tools/gpu_queue.sh` no longer has an LP-FT stage;
  its default is the ImageNet and V2 inference. The README and the plan say the final LP-FT runs are
  the group's.
- **The partial run is moved aside.** Because LP-FT resumes finished trials, the LLM's partial
  ResNet-18 run was moved to `artifacts/llm_partial_runs/caltech256/resnet18/` at 15:12, after
  the session's usage limit had paused it. By then the process had written nothing since 14:22, so
  the group's notebook run starts from scratch. It is not used for any result.
- **ImageNet and V2 are kept.** Their inference and analysis, already done, are not LP-FT and stay
  as they are.

### Wrap-up after the hand-over (2026-12-02, 14:25-15:40)

No new group prompt arrived. Two interruptions happened:

- **Context summary.** At about 14:20 the conversation context was summarized automatically. The
  LLM continued from that summary and from the files in the clone. It did not read the session
  transcript, which lies outside the clone.
- **Usage-limit pause.** At about 14:30 the session paused at a usage limit. It resumed at 15:11
  with an automatic continuation message, not a group prompt.

What the LLM did:

- **Earlier runs are visible in the LP-FT notebook.** `pipeline.lpft_existing` lists what a new
  LP-FT call would reuse from a model's run folder: cached features, finished trials (skipped),
  interrupted trials (resumed) and an earlier selection. The `01_lpft` check cell prints it for
  every model, and a unit test covers it.
- **LP-FT curves.** `plots.lpft_curves` draws, for each model, the validation accuracy per FT epoch
  of every trial (grey), the selected trial (blue) and the best LP accuracy (dashed). The Caltech
  `figures` step draws it, and so does the `01_lpft` summary cell; smoke runs write it under
  `artifacts/smoke/`. It was tested on a synthetic table with the real column layout and on the
  real smoke-run tables. The first drawing showed fractional epoch ticks, which were fixed.
- **First commit, amended once.** The first commit (`4516a90`) contained the clone's absolute
  path. The report generator had put exception messages into the report's "not available yet"
  placeholders, and those messages included the path. The placeholder test caught it after the
  commit. The generator now prints only the exception type, and the commit was amended to
  `a2ab00b` before any push. The replaced commit is on no branch; it remains only in the local
  reflog until Git prunes it.
- **The leftover ResNet-18 process.** It wrote nothing after 14:22: FT trial 3 never logged an
  epoch. The 14:55 estimate above was therefore wrong, and whether the process is still alive is
  unknown. Its run was moved aside at 15:12 (see above).
- **Sensitivity results.** Both sensitivity runs finished: V2 by 14:57 and ImageNet at 15:20 (5,467
  rows). Their effects fill the "Measured effect" column of `docs/paper-gaps.md`. G16, G17 and G22
  remain unmeasured, and their rows say why.
- **Report written.** The summary, the ImageNet and V2 results, and the notes on claims, base
  models, gaps, known problems and decisions are now in `docs/reproduction-report.md`.
  - The LLM wrote the first draft of the prose after the context summary. It then checked every
    number against the generated tables and every quotation against the paper's text.
  - That check corrected the draft in six places:
    - "only ResNet-200D raises accuracy" became "raises accuracy significantly", since two
      non-significant gains also exist.
    - The UQ-only AURC wording was corrected.
    - The claim ids attached to the UQ-only Duo were corrected; it has no NLL, so C12 does not
      apply.
    - A misquoted definition of the Unweighted Duo was fixed.
    - "The paper reports" became "the paper's figures show", since those values were read off
      figures by eye.
    - The G13 spread ranges were corrected.
  - No number in `results/` changed.
- **Independent recheck.** Plain numpy on the saved logits gives the same ConvNeXt-B SAC@98 on
  ImageNet as the package: 8.96%, with the first crossing at 0.52%, 97.94% at 10% coverage and
  84.09% accuracy.
- **G9 finding, choice kept.** On the test split, the G9 runner-up (`laion2b_ft_in12k_in1k`)
  reaches 86.25% on ImageNet and 76.37% on V2, matching the paper's figures. The chosen checkpoint
  reaches 85.51% and 75.72%. The LLM kept the rule's choice, because switching after seeing test
  data would be selection on test data. The report flags it for the group (decision 1).
- **Tests.** The full suite, unit tests plus the slow notebook smoke runs, passed at 15:16. The
  notebook tests passed again after the last changes.

### Group message: output layout (2026-12-03)

> please adjust the structure of the outputs to align with this structure:

followed by this pasted layout (verbatim):

```
partB/
│   ├── models/
│   │   └── <model_name>/                 # one folder per model (8 total)
│   │       ├── lp.pth                    # linear-probe weights (state_dict)
│   │       ├── ff.pth                    # final full-fine-tune weights (state_dict)
│   │       └── compute_time.txt          # device + LP and FF time in hours
│   ├── logits/
│   │   └── <model_name>/                 # one folder per model (8 total)
│   │       ├── caltech256_val.csv
│   │       ├── caltech256_test.csv
│   │       ├── imagenet_val.csv
│   │       ├── imagenet_test.csv
│   │       └── imagenet_ood_test.csv     # ImageNetV2
│   └── evaluation/                       # mirrors original_code's relative output paths
│       ├── checkpoints/
│       │   └── <dataset>/                # caltech256, imagenet
│       │       ├── temperature_single_model.csv
│       │       └── temperature_duo.csv
│       ├── configs/
│       │   ├── backbones.csv
│       │   └── duos.csv
│       ├── evaluation/
│       │   ├── eval_res/
│       │   │   ├── evaluation_single_model_<dataset>.csv   # caltech256, imagenet, imagenet_ood
│       │   │   └── evaluation_duo_<dataset>.csv            # caltech256, imagenet, imagenet_ood
│       │   └── figures/
│       │       ├── <metric>.pdf / <metric>.png             # Accuracy, AUROC, AURC, SAC@98
│       │       └── duos_<dataset>.png                      # caltech256, imagenet, imagenet_ood
│       └── y-prediction/
│           └── <dataset>/<split>/point_prediction.csv      # caltech256: val, test; imagenet: val, test, ood_test
```

What the LLM did:

- **Source of the layout.** The folders and file names come from this message `[USER 2026-12-03]`.
  The comment says `evaluation/` mirrors the original code's output paths. The LLM did not open
  the original code to learn what those files contain; their columns are its own choice (G28).
- **An export step, not a new working layout.** The pipeline keeps its resumable working folders
  (`artifacts/`) and the committed record (`results/`). The new `duos/export.py` writes the group's
  layout from them, under `partB/` (gitignored: several GB) or `$DUOS_EXPORT`. The CLI gains
  `python -m duos export`, and each notebook gains a last cell that exports its part. Feature
  extraction now stores its time in the feature cache, for `compute_time.txt`.
- **Tests.** Two unit tests cover the layout, the logits round trip, `lp.pth` loading into the
  model and `compute_time.txt`. The notebook smoke tests check each export cell; the inference
  cell's code was run on the real-data smoke logits.
- **Exported now.** `evaluation/` for ImageNet and V2, and the logits of the 8 models for
  ImageNet and V2. Check: accuracies recomputed from the exported point predictions equal all 48
  ImageNet test accuracies in the metrics. `models/` and the Caltech files follow the group's
  LP-FT runs.

### Group message: analysis of a subset of the models (2026-12-04)

> Nice, I have done LP-FT on 3 sidekicks and one base model, and ran the
> notebooks/local_rtx3080/02_inference.ipynb notebook on those models for all datasets to produce
> logits. I now want to do the full analysis for those models only (mainly on caltech256), but the
> 03_analysis.ipynb notebook failed as I did not have all the logits. Fix the notebook so it supports
> me choosing which MODELS it should use like it does for the other notebooks

What the LLM did:

- **Cause.** The fit step always loaded the logits of all 8 models. The failure was
  `missing logits caltech256/vit_b16_clip/val`.
- **The `MODELS` parameter.** `03_analysis` gets a `MODELS` parameter (`"all"` or a list of
  keys); the CLI's `analyze` stage accepts `--models`. `analysis.run` splits the list into bases
  and sidekicks and analyses every pair between them. A subset without a base or without a
  sidekick is refused.
  - The fit step fits exactly the chosen models.
  - The test-data steps (evaluate, sensitivity) use the chosen models. With `"all"` they use
    every model in the frozen fits. They refuse models that the fits do not cover.
- **Other code that assumed all models.** The figures now draw only the bases that were
  analysed. The `partB` point predictions cover the models in the fits. The report tables list
  only the analysed models, and say so for a base that was not analysed. No method or metric
  changed.
- **The group's notebook.** The local notebooks hold the group's run outputs and are not
  committed. The LLM did not regenerate them. Instead, it patched the parameter and run cells of
  the group's `local_rtx3080/03_analysis.ipynb` in place:
  - `MODELS` is preset to the four trained models.
  - Its `DATASET = "caltech256"` is kept.
  - The old traceback output is cleared.

  The committed copy is the clean generated notebook, staged without touching the working copy.
- **Tests.** A new test, `tests/test_model_subset.py`, runs every step and the export on 4 of
  the 8 models. A dry run on the group's real Caltech logits ran every step into a scratch
  folder:
  - Only the validation fits were printed.
  - The test-split outputs were deleted unread.
  - `results/` was not written.

### Group message: review of the accuracy figure (2026-12-04)

> I commited everything, then ran the full notebook as it looks now. I look at the figures produced
> in partB/evaluation/evaluation/figures/Accuracy.png for instance, and notice that the results dont
> look very good. I can also see that models are included there that we havent trained yet? How is
> that possible? Review, both how those models got in there, and compare the results we have gotten
> to the paper

What the LLM did (review only, no code change):

- **Why untrained models appear.** The notebook ran `STEPS = ["fit"]` for Caltech, so no Caltech
  metrics exist yet. `Accuracy.png` shows only the ImageNet and ImageNet V2 rows evaluated in the
  previous session. Those use the 8 pretrained ImageNet models as they are, with no training
  (`[P App. A.3]`: "we don't need to fine-tune models on ImageNet").
- **Comparison with the paper.** The LLM rendered pages 6, 20 and 26 of the paper with `pymupdf`
  (S17) and compared the App. G accuracy panels by eye.
  - The paper's Duo gains on ImageNet are also small, mostly 0.1 to 0.5 points.
  - Ours are smaller: they turn clearly positive only with ResNet-200D.
  - Our Unweighted Duo is much further below the base than the paper's at the same balance. This
    points to sidekicks that are weaker per FLOP than the paper's: torchvision `IMAGENET1K_V1`
    ResNets, which the group chose (G7). The LLM did not change that decision.
- **Caltech.** Only the LP-FT validation accuracies and the fits exist yet. The fitted weight ratios
  T_large / T_small (4.6, 3.4, 2.5) fall as the balance grows, as App. D describes. The selected
  learning rates sit at the edge of their grid for ConvNeXt-B (FT, top value), ResNet-10T (LP, top
  value) and ResNet-152 (LP, bottom value).

### Group message: review of the final results (2026-12-06)

> I have now run everything. Please review the results. Compare them against the paper, and write a
> .md report of your conclusions.

What the LLM did (review only, no code or result changed):

- **Integrity checks.** Each Caltech fit was committed before its evaluation. The four-model fit is
  identical inside the eight-model fit. The group's ImageNet re-run changed only the metadata of
  `fits.json` and `evaluation.json`.
- **Comparison with the paper.** The LLM rendered App. G pages 20, 21, 26 and 27 (S17) and read the
  Caltech, ImageNet and V2 panels for ViT-B and ConvNeXt-B by eye. It compared them with
  `results/<dataset>/{metrics,bootstrap,sensitivity}.csv`, the claim verdicts and the LP-FT
  summaries.
- **The report.** `docs/results-review.md` gives the conclusions, the claim table, per-metric
  comparisons with the paper, the LP-FT grid-edge analysis, limitations and suggested next steps.
  Three numbers were corrected against the tables before committing: ViT accuracy turns positive
  from ResNet-101, not ResNet-50; the Unweighted drop at balance 0.25-0.5 is 1.1-1.3 points. The
  previous message's "1.3 to 1.9" included the balance-0.10 pair.
- **Not changed.** `docs/reproduction-report.md` was not refreshed; that is left to the group
  (`python -m duos report`, step 3 of the review's next steps).

### Group message: figures like the paper's (2026-12-15)

> The chart images generated should look like the ones in the paper. Redo them so they look as
> similar as you can get it.

What the LLM did:

- **Reference.** It rendered the pages with Figs 2-6, 10 and 11-14 (S18) and copied their look by
  eye (G29): serif type, boxed panels, a linear 0-1 balance axis with dotted guides, salmon / lavender
  / mint dots without connecting lines, a red dashed base line, the base name in a corner,
  "<Dataset> <Metric> <arrow>" titles and framed legends. As in the paper, Acc/NLL/ECE/Brier are
  shown against the Unweighted Duo and AUROC/AURC/SAC against UQ-only.
- **Layout changes.** The App. G grids are now one figure per base (`results/figures/appendix_<base>.png`,
  rows = metrics, columns = datasets) and replace `results/<dataset>/figures/grid_<base>.png`.
  Fig. 10 now has the paper's two panels on Caltech (and an ImageNet copy); its colour scale needed a
  definition (G30). Fig. 2 is coloured by family and sized by parameter count.
- **Not changed.** No metric, fit or table; the figures are redrawn from the committed CSVs. The
  `partB/evaluation/evaluation/figures/` export was regenerated (without point predictions).
