# Source log

Every source consulted for the Part B reproduction, in the order it was first used. A row is added in
the same change that uses the source. Tags are defined in `CLAUDE.md`.

## Method source

| ID | Date | Source | Used for | Tag |
|---|---|---|---|---|
| S1 | 2026-11-15, re-read 2026-12-02 | `docs/asymmetrics_duos.pdf`, pages 1-30 (main text, references, appendices A-G, checklist). In session 2 the page-range reader failed (a PDF renderer is not installed), so the whole file was read at once through the tool's built-in PDF support | The whole method, the experiment spec, the reference numbers and the gap list | `[P ...]` |

## Requirement sources (scope only, no method content)

| ID | Date | Source | Used for |
|---|---|---|---|
| S2 | 2026-11-15 | `docs/project-proposal.md` (read again 2026-12-02) | Datasets, software packages, compute budget, success criteria |
| S3 | 2026-11-15 | Proposal feedback form from the TA | "Doable for one or two datasets", "show the trend in one configuration", smaller-dataset fallback |
| S4 | 2026-11-15 | Course assignment text, grading guidelines and proposal instructions (kept outside the repository) | The Part B isolation requirement and the best-practice criteria |
| S5 | 2026-11-15 | The group's answers to 19 clarifying questions (listed in `docs/llm-log.md`) | Every `[USER 2026-11-15]` decision |
| S9 | 2026-12-02 | The group's message of 2026-12-02 (verbatim in `docs/llm-log.md`, session 2) | Every `[USER 2026-12-02]` decision: scope, models, G9 rule, FLOPs rule, Caltech protocol and grids, batch and precision rules, environments, isolation rules |

## Environment and tooling

| ID | Date | Source | Used for |
|---|---|---|---|
| S6 | 2026-11-15 | Git metadata of the original clone: branch names, commit titles, and file names on `partB-LLM` | Learning that the authors' code sits on `original_code` (commit title "copy code from authors"). No file on that branch was opened, listed or diffed. |
| S7 | 2026-11-15 | Claude Code's bundled `update-config` skill text | Permission-rule syntax for `.claude/settings.json` |
| S8 | 2026-11-15 | The group's `writing-for-agents` skill text | Structure and wording of `CLAUDE.md` |
| S10 | 2026-12-02 | File counts in the three dataset folders the group named (the dataset root itself was not listed): class folders, files and file extensions | Caltech 256: 257 class folders, 30,607 `.jpg` files and 1 file without an extension; ImageNet val: 1,000 folders, 50,000 `.JPEG`; ImageNet V2: 1,000 folders, 10,000 `.jpeg`. Used for G14, G15 and the loaders |
| S11 | 2026-12-02 | Local machine facts: `python --version` (3.13.5); `nvidia-smi --query-gpu` and the first header line (GeForce RTX 3080, 10,240 MiB, about 1,470 MiB in use at idle, driver 610.88, CUDA user-mode driver 13.3); free disk space (283 GB on C:); logical CPU count (20). No process list was read | Venv creation, CUDA wheel choice, GPU-idle thresholds, DataLoader workers |
| S12 | 2026-12-02 | `git log -n 4` on `partB-LLM` (this clone has no other branch) | The commit-message convention of session 1, including its `Co-Authored-By` line |
| S13 | 2026-12-02 | Claude Code's plan-mode instructions | They suggest Explore and Plan sub-agents; none were used, because `CLAUDE.md` and the group forbid sub-agents |

## LLM background knowledge (`[PRIOR]`)

None of this comes from the paper. Each item stays unverified until the listed check replaces it with
a `[LIB]` row or a measurement.

| ID | Recalled item | Where it was used | Check that replaces it | Status |
|---|---|---|---|---|
| PR1 | Per-model GFLOPS, parameter counts and accuracies in torchvision's weight metadata | Planning estimates; the observation that the paper's §3.1 numbers look like torchvision's published values (G8) | Read `weights.meta` offline | open |
| PR2 | timm checkpoint naming and the existence of several CLIP ViT-B/16 LAION-2B variants (224 and 384 px, with and without an ImageNet-12k stage) | G9 candidate filter | `timm.list_pretrained()` and `pretrained_cfg` offline | open |
| PR3 | AdamW applies weight decay decoupled from the gradient, scaled by the learning rate | I8 | `torch.optim.AdamW` docstring | open |
| PR4 | PyTorch ships a FLOP counter under `torch.utils.flop_counter` | G10 (session 1) | Superseded: FLOPs are counted with fvcore `[USER 2026-12-02]` | withdrawn |
| PR5 | ImageNet class indices follow sorted WordNet ids in torchvision and timm | Label mapping | Superseded: the group states the folders `000`...`999` are in standard label order `[USER 2026-12-02]`; still checked by the accuracy check | superseded |
| PR6 | ImageNet V2 has three variants; matched-frequency costs roughly ten accuracy points | G14 | Superseded: matched-frequency is the group's choice `[USER 2026-12-02]` | superseded |
| PR7 | Conventional definitions of ECE (15 bins), AURC, selective accuracy and Brier score | G3-G6 | None possible from the paper; the sensitivity analysis reports the alternatives | open |
| PR8 | Common fine-tuning conventions: warm-up shape, RandAugment, random-resized-crop and flip, feature caching for linear probing, best-epoch selection | G16, G18-G21 | Library defaults via `[LIB]`; the rest remain flagged assumptions | open |
| PR9 | `git clone --no-local --single-branch` transfers only the requested branch's objects | Handoff instructions in the plan | The group's check in the new clone | done by the group |
| PR10 | Training and inference throughput of an RTX 3080 | Runtime estimates in the plan | The timings logged by each GPU job | open |
| PR11 | Common on-disk layouts of ImageNet validation data and Caltech 256 | Loader design (session 1) | Superseded: the group gave the layouts and S10 counted them | superseded |
| PR12 | Softmax cross-entropy is convex in the logits, hence in the multiplicative weights (T_large, T_small) | G1 | Sensitivity analysis: different initialisations reach the same optimum | open |
| PR13 | Some timm checkpoints have native train/test resolutions other than 224 (for example the ResNet-10T and ResNet-200D tags, and the 384 px CLIP variants) | G9, G12 | `pretrained_cfg` offline | open |
| PR14 | torchvision's ConvNeXt constructors set a non-zero stochastic-depth probability by default | G25 | `inspect.getsource` of the constructor | open |
| PR15 | fvcore counts one fused multiply-add as one flop and traces the model with TorchScript, which may break on recent torch versions | G10, environment | fvcore docstring and running it on the installed torch | open |
| PR16 | timm has a global switch for fused attention (`timm.layers.set_fused_attn`, environment variable `TIMM_FUSED_ATTN`) | G10 | `inspect` of `timm.layers` | open |
| PR17 | Pre-Ampere GPUs (P100, T4) have no native bf16 support | Cloud fallback for the base models (G21) | `torch.cuda.is_bf16_supported()` at run time | open |
| PR18 | Kaggle and Colab filesystem conventions (`/kaggle/input`, `/kaggle/working`, Drive mounted at `/content/drive`) and Kaggle's session time limit | Cloud notebooks | Cannot be checked here; the group runs those notebooks | open |
| PR19 | On Windows, DataLoader workers are spawned, so datasets and transforms must be importable and picklable | `duos/data.py` design | Running the loaders on Windows | open |
| PR20 | The cache and config locations of pip, Hugging Face Hub, torch hub, matplotlib, IPython and Jupyter can be redirected with `PIP_CACHE_DIR`, `PIP_CONFIG_FILE`, `HF_HOME`, `TORCH_HOME`, `MPLCONFIGDIR`, `IPYTHONDIR` and `JUPYTER_*` | Isolation setup (`tools/env.sh`, `duos/__init__.py`) | The caches appear under `artifacts/cache/` | open |
| PR21 | PyTorch CUDA wheels are served from per-CUDA-version package indexes | Installing torch | The install succeeds and CUDA is available | open |

## Offline library lookups (`[LIB]`)

One row per lookup:

| ID | Date | Package and version | Object inspected | What was read | Used in |
|---|---|---|---|---|---|

## Not consulted

No web page, no search result, no model card, no paper from the reference list, and no file from any
branch other than `partB-LLM`. The authors' repository linked in the paper's abstract was not opened.
In session 2 nothing outside this clone, its `.venv` and the three named dataset folders was read; the
GPU was queried only for its own state.
