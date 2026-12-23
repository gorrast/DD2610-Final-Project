# Source log

Every source consulted for the Part B reproduction, in the order it was first used. A row is added in
the same change that uses the source. Tags are defined in `docs/isolation-rules.md`.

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
| S14 | 2026-12-02 | Listing of the three dataset folders by `python -m duos splits` | Caltech 256 holds 30,607 images directly inside its class folders plus two other entries, `056.dog/greg` (a subfolder) and `198.spider/RENAME2` (a file without extension), both excluded (G15); ImageNet 50,000 and V2 10,000 images, nothing skipped. S10 counted one extensionless entry; the listing shows the two entries above |
| S15 | 2026-12-02 | The `dataviz` skill bundled with Claude Code: its instructions and its `references/palette.md` (default palette, chart chrome) | Colours, marker and line specs of `duos/plots.py` (tooling for figures only; no method content). Read as the approved plan foresaw |
| S16 | 2026-12-02 | `pypdf==7.2.0`, installed into `.venv` with pip (tooling only; not in `requirements.txt`) | Extracts the text of `docs/asymmetrics_duos.pdf` into `artifacts/paper.txt` (not committed), so the report can quote the paper's claims (§5.1-5.4, App. D, Fig. 2 and 10 captions) verbatim. Same source as S1; no other file was read with it |
| S17 | 2026-12-04 | `pymupdf==2.2`, installed into `.venv` with pip (tooling only; not in `requirements.txt`) | Renders pages 6, 20 and 26 of `docs/asymmetrics_duos.pdf` (Fig. 3; App. G grids for ViT-B and ConvNeXt-B) to `artifacts/paper_pages/` (not committed), to compare the group's question about the accuracy figure with the paper's panels by eye. Same source as S1; no other file was read with it |
| S18 | 2026-12-15 | Pages 5, 7, 8, 17, 20, 21, 26 and 27 of `docs/asymmetrics_duos.pdf` rendered with `pymupdf==2.2` (S17) to `artifacts/paper_pages/` (not committed) | The look of Figs 2-6, 10 and 11-14, copied by eye into `duos/plots.py` (G29, G30). Same source as S1. Library facts: matplotlib 3.11.2's installed font list (DejaVu Serif, Times New Roman and STIX present) and `Figure.subfigures` |

## LLM background knowledge (`[PRIOR]`)

None of this comes from the paper. Each item stays unverified until the listed check replaces it with
a `[LIB]` row or a measurement.

| ID | Recalled item | Where it was used | Check that replaces it | Status |
|---|---|---|---|---|
| PR1 | Per-model GFLOPS, parameter counts and accuracies in torchvision's weight metadata | Planning estimates; the observation that the paper's §3.1 numbers look like torchvision's published values (G8) | Read `weights.meta` offline | replaced by L4 |
| PR2 | timm checkpoint naming and the existence of several CLIP ViT-B/16 LAION-2B variants (224 and 384 px, with and without an ImageNet-12k stage) | G9 candidate filter | `timm.list_pretrained()` and `pretrained_cfg` offline | replaced by L5 |
| PR3 | AdamW applies weight decay decoupled from the gradient, scaled by the learning rate | I8 | `torch.optim.AdamW` docstring | replaced by L8 |
| PR4 | PyTorch ships a FLOP counter under `torch.utils.flop_counter` | G10 (session 1) | Superseded: FLOPs are counted with fvcore `[USER 2026-12-02]` | withdrawn |
| PR5 | ImageNet class indices follow sorted WordNet ids in torchvision and timm | Label mapping | Superseded: the group states the folders `000`...`999` are in standard label order `[USER 2026-12-02]`; still checked by the accuracy check | superseded |
| PR6 | ImageNet V2 has three variants; matched-frequency costs roughly ten accuracy points | G14 | Superseded: matched-frequency is the group's choice `[USER 2026-12-02]` | superseded |
| PR7 | Conventional definitions of ECE (15 bins), AURC, selective accuracy and Brier score | G3-G6 | None possible from the paper; the sensitivity analysis reports the alternatives | open |
| PR8 | Common fine-tuning conventions: warm-up shape, RandAugment, random-resized-crop and flip, feature caching for linear probing, best-epoch selection | G16, G18-G21 | Library defaults via `[LIB]`; the rest remain flagged assumptions | open |
| PR9 | `git clone --no-local --single-branch` transfers only the requested branch's objects | Handoff instructions in the plan | The group's check in the new clone | done by the group |
| PR10 | Training and inference throughput of an RTX 3080 | Runtime estimates in the plan | The timings logged by each GPU job | open |
| PR11 | Common on-disk layouts of ImageNet validation data and Caltech 256 | Loader design (session 1) | Superseded: the group gave the layouts and S10 counted them | superseded |
| PR12 | Softmax cross-entropy is convex in the logits, hence in the multiplicative weights (T_large, T_small) | G1 | Sensitivity analysis: different initialisations reach the same optimum | open |
| PR13 | Some timm checkpoints have native train/test resolutions other than 224 (for example the ResNet-10T and ResNet-200D tags, and the 384 px CLIP variants) | G9, G12 | `pretrained_cfg` offline | replaced by L5 |
| PR14 | torchvision's ConvNeXt constructors set a non-zero stochastic-depth probability by default | G25 | `inspect.getsource` of the constructor | replaced by L6 |
| PR15 | fvcore counts one fused multiply-add as one flop and traces the model with TorchScript, which may break on recent torch versions | G10, environment | fvcore docstring and running it on the installed torch | replaced by L2 |
| PR16 | timm has a global switch for fused attention (`timm.layers.set_fused_attn`, environment variable `TIMM_FUSED_ATTN`) | G10 | `inspect` of `timm.layers` | replaced by L3 |
| PR17 | Pre-Ampere GPUs (P100, T4) have no native bf16 support | Cloud fallback for the base models (G21) | `torch.cuda.is_bf16_supported()` at run time | open |
| PR18 | Kaggle and Colab filesystem conventions (`/kaggle/input`, `/kaggle/working`, Drive mounted at `/content/drive`) and Kaggle's session time limit | Cloud notebooks | Cannot be checked here; the group runs those notebooks | open |
| PR19 | On Windows, DataLoader workers are spawned, so datasets and transforms must be importable and picklable | `duos/data.py` design | Running the loaders on Windows | open |
| PR20 | The cache and config locations of pip, Hugging Face Hub, torch hub, matplotlib, IPython and Jupyter can be redirected with `PIP_CACHE_DIR`, `PIP_CONFIG_FILE`, `HF_HOME`, `TORCH_HOME`, `MPLCONFIGDIR`, `IPYTHONDIR` and `JUPYTER_*` | Isolation setup (`tools/env.sh`, `duos/__init__.py`) | The caches appear under `artifacts/cache/` | open |
| PR21 | PyTorch CUDA wheels are served from per-CUDA-version package indexes | Installing torch | The install succeeds and CUDA is available | confirmed (L1; cu130 index) |
| PR22 | NVIDIA's Windows driver can serve CUDA allocations beyond the physical memory from shared system memory, so an over-size job slows down instead of failing | GPU memory cap in `duos/gpu.py` | Observed in this session: the first memory test stalled at full GPU memory and 100% load without an out-of-memory error, and ran normally with the cap | confirmed by observation |

## Offline library lookups (`[LIB]`)

One row per lookup. Session 2 environment: Python 3.13.5 in `.venv`; full pins in `requirements.txt`.

| ID | Date | Package and version | Object inspected | What was read | Used in |
|---|---|---|---|---|---|
| L1 | 2026-12-02 | torch==2.14.1+cu130 | `torch.cuda` device queries, `is_bf16_supported`, `backends.cuda.matmul.allow_tf32`, `backends.cudnn.allow_tf32`, `get_float32_matmul_precision` | CUDA runtime 13.0, cuDNN 9.24, compute capability 8.6, bf16 supported; TF32 off for matmuls and on for cuDNN convolutions by default; float32 matmul precision "highest" | G21, M0 |
| L2 | 2026-12-02 | fvcore==0.1.5.post20221221 | `FlopCountAnalysis` docstring; a run on torchvision `resnet18` and timm `vit_base_patch16_clip_224` (no weights) at 1x3x224x224 | "We count one fused multiply-add as one flop"; tracing works on torch 2.14 with deprecation warnings only; ResNet-18 1.819 G (`weights.meta` 1.814 G); ViT-B/16 CLIP 17.58 G with unsupported `aten::add`, `aten::mul`, `aten::softmax`, `aten::gelu` | G10, PR15 |
| L3 | 2026-12-02 | timm==1.0.31 | Source of `timm.layers.set_fused_attn`, `use_fused_attn`, `vision_transformer.Attention.__init__` and `.forward` | `set_fused_attn(False)` sets a global flag that `Attention` reads once at construction (`self.fused_attn = use_fused_attn()`); the non-fused path computes attention with explicit matmul and softmax | G10, PR16 |
| L4 | 2026-12-02 | torchvision==0.29.1+cu130 | `.meta` and `.transforms()` of `ConvNeXt_Base_Weights`, `ResNet18/50/101/152_Weights` `.IMAGENET1K_V1` | acc@1 84.062 / 69.758 / 76.13 / 77.374 / 78.312; GFLOPS 15.355 / 1.814 / 4.089 / 7.801 / 11.514; parameters 88,591,464 / 11,689,512 / 25,557,032 / 44,549,160 / 60,192,808; eval transform: resize 232 (ConvNeXt) or 256 (ResNets), centre crop 224, bilinear, ImageNet mean and std | G8, G12, accuracy check, PR1 |
| L5 | 2026-12-02 | timm==1.0.31 | `timm.list_pretrained("vit_base_patch16_clip_*")`; `get_pretrained_cfg` of the LAION-2B tags, `resnet10t.c3_in1k` and `resnet200d.ra2_in1k` | 20 tags. LAION-2B tags with a 1000-class head: `vit_base_patch16_clip_224.laion2b_ft_in1k` (224, crop 1.0), `vit_base_patch16_clip_224.laion2b_ft_in12k_in1k` (224, crop 0.95), `vit_base_patch16_clip_384.laion2b_ft_in1k` and `vit_base_patch16_clip_384.laion2b_ft_in12k_in1k` (384, crop 1.0, "squash"); excluded: `.laion2b` (512 outputs) and `.laion2b_ft_in12k` (11,821 classes); all bicubic with the CLIP mean and std. `resnet10t.c3_in1k`: input 176 (crop 0.875), test input 224 (crop 0.95). `resnet200d.ra2_in1k`: input 256 (crop 0.95), test input 320 (crop 1.0). Both bicubic with the ImageNet mean and std | G9, G12, PR2, PR13 |
| L6 | 2026-12-02 | torchvision==0.29.1 | Source of `convnext_base`; module scan of `convnext_base` and `resnet50` | `stochastic_depth_prob` defaults to 0.5, rising linearly from 0 to 0.5 over the 36 blocks; ConvNeXt head = LayerNorm2d, Flatten, Linear(1024, 1000); torchvision ResNets have no dropout or stochastic depth; their head is `fc` | G25, PR14, model heads |
| L7 | 2026-12-02 | timm==1.0.31 | Module scan of `resnet10t`, `resnet200d`, `vit_base_patch16_clip_224` and `_384` (no weights) | No DropPath and no Dropout with p > 0 by default; heads Linear(512 / 2048 / 768, 1000) | G25, model heads |
| L8 | 2026-12-02 | torch==2.14.1 | `torch.optim.AdamW` signature and docstring | Defaults lr 1e-3, betas (0.9, 0.999), eps 1e-8, weight_decay 0.01; the decay is applied as theta <- theta - lr * lambda * theta, outside the moment estimates | G21, PR3, I8 |
| L9 | 2026-12-02 | torchvision==0.29.1 | Signatures of `RandAugment`, `RandomResizedCrop`, `RandomHorizontalFlip` | RandAugment: 2 ops, magnitude 9, 31 bins, nearest interpolation; RandomResizedCrop: scale (0.08, 1.0), ratio (3/4, 4/3), bilinear, antialias; flip p = 0.5 | G19 |
| L10 | 2026-12-02 | torch==2.14.1 | `torch.optim.LBFGS` signature | lr 1, max_iter 20, tolerance_grad 1e-7, tolerance_change 1e-9, history 100, no line search by default | G1 |
| L11 | 2026-12-02 | torch==2.14.1 | Source of `nn.Linear.reset_parameters` | Kaiming-uniform with a = sqrt(5), i.e. U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for weights and bias | G21 |
| L12 | 2026-12-02 | torch==2.14.1 | Source of `torch.cuda.is_bf16_supported` | Defaults to `including_emulation=True`: returns True for compute capability >= 8, otherwise tries to create a bf16 tensor, so emulated bf16 also counts; the code therefore tests compute capability >= 8 for native bf16 | G21 (`duos/gpu.py`) |
| L13 | 2026-12-02 | scikit-learn==1.9.1 | `metrics.roc_auc_score` signature and docstring | Binary AUROC with optional `sample_weight`; used as the reference in the unit tests of the AUROC implementation | G5 tests |
| L14 | 2026-12-02 | scipy==1.18.1 | `optimize.minimize` signature | Used in the unit tests as an independent L-BFGS-B reference for the Duo weight fit | G1 tests |
| L15 | 2026-12-02 | torchvision==0.29.1 | Keys of `ResNet50_Weights.IMAGENET1K_V1.meta` | `_metrics["ImageNet-1K"]["acc@1"]`, `_ops` (GFLOPS), `num_params`, `min_size`, `categories`, `recipe`, `_docs`, `_file_size` | `check` stage |
| L16 | 2026-12-02 | timm==1.0.31 | Names in `timm.layers.config`; source of `set_fused_attn` | Module global `_USE_FUSED_ATTN` (0 off, 1 on, 2 experimental) next to `_HAS_FUSED_ATTN`; `set_fused_attn(False)` sets it to 0 | G10 (`duos/flops.py`) |
| L17 | 2026-12-02 | torch==2.14.1 | Docstrings of `cuda.set_per_process_memory_fraction` and `cuda.mem_get_info` | The fraction caps the caching allocator at total memory x fraction and raises an out-of-memory error beyond it; `mem_get_info` returns free and total device memory | G21 (`duos/gpu.py`: memory cap) |
| L18 | 2026-12-02 | timm==1.0.31 | Source of `ResNet.set_grad_checkpointing`, `ResNet.forward_features` and `checkpoint_seq` | Checkpointing re-runs every residual block of `layer1`-`layer4` in the backward pass (stem not checkpointed) | G21, ResNet-200D `[DEV]` |
| L19 | 2026-12-02 | torch==2.14.1 | Source of `nn.modules.batchnorm._BatchNorm.forward` | In training mode the running statistics are updated with factor `momentum`; momentum 0 leaves them unchanged while batch statistics still normalise | G21 (`bn_running_stats_frozen`) |

## Not consulted

No web page, no search result, no model card, no paper from the reference list, and no file from any
branch other than `partB-LLM`. The authors' repository linked in the paper's abstract was not opened.
In session 2 nothing outside this clone, its `.venv` and the three named dataset folders was read; the
GPU was queried only for its own state.
