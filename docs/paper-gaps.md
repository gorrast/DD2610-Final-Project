# Paper gaps and inconsistencies

Details the paper leaves unspecified or states inconsistently, found while reproducing it from the
text alone. Each gap has a default (what the code does), the basis for that default, and the
alternative the CPU sensitivity analysis evaluates. "Measured effect" is filled in once logits exist.

Tags are defined in `CLAUDE.md`; `[P ...]` locations refer to `docs/asymmetrics_duos.pdf`.
`[USER 2026-12-02]` marks details the group fixed in its message of 2026-12-02; those rows are no
longer open gaps but are kept so the record shows what the paper left out.

## Method

| ID | Missing detail | Default | Basis | Sensitivity | Measured effect |
|---|---|---|---|---|---|
| G1 | Optimiser, initial values and constraints for (T_large, T_small); the paper says "any standard optimizer" `[P §3.1]`. Also the parametrisation of single-model temperature scaling `[P §4]` | torch L-BFGS (strong Wolfe line search) in float64, init (1, 1), unconstrained. Single models: the logits are divided by T, fitted through log T so T stays positive. Duo weights multiply the logits as written in `[P §3.1]` | L-BFGS is what the paper uses for single-model temperature scaling `[P §4]`; both objectives are convex in the multiplicative weights, so the optimum should not depend on these choices `[PRIOR]` | Other initialisations; Adam | not yet measured |
| G2 | Whether the Unweighted Duo averages raw logits or individually temperature-scaled logits `[P §3.1]` | Raw logits | Literal reading of "T_large = T_small = 0.5" in the Duo formula; matches the logit average of `[P §2.1]` | Calibrated inputs | not yet measured |

## Metrics

| ID | Missing detail | Default | Basis | Sensitivity | Measured effect |
|---|---|---|---|---|---|
| G3 | ECE bin count and binning scheme `[P §5.2, App. G]` | 15 equal-width bins on the confidence, right-closed ((b/15, (b+1)/15]; a confidence of exactly 0 goes to the first bin) | `[PRIOR]` | 10 and 20 bins | not yet measured |
| G4 | Brier score normalisation `[P App. G, Tab. 1]` | Mean over samples and classes | The reported magnitudes (about 20-24 after the stated x1e5 scaling on ImageNet, `[P Fig. 11, 14]`) only fit a mean over the 1000 classes `[PRIOR]` | Sum over classes | not yet measured |
| G5 | AURC estimator and tie handling; only a citation is given `[P §5.3]`. Also how samples are ranked for AUROC, AURC and SAC | Mean selective risk over all n coverage levels. Samples are ranked by the score log(1 - p_max) = LSE(z without the predicted class) - LSE(z), computed in float64. It orders samples exactly like 1 - p_max but does not saturate at p_max = 1 in floating point, so ties are rare; remaining ties keep the sample order. AUROC uses the same score and counts tied (correct, wrong) pairs as one half, as the Mann-Whitney statistic does | `[PRIOR]`; float32 softmax returns p_max = 1 for many confident samples, which would create large tie groups | Ranking by float32 1 - p_max with tie groups evaluated at their boundaries, and with random tie-breaking | not yet measured |
| G6 | Exact SAC@98 rule and its value when 98% is never reached `[P §5.4]` | Largest coverage whose selective accuracy is at least 0.98, with the G5 ranking; 0 if none | Wording of `[P §5.4]`; `[P Fig. 6]` shows values at 0 on ImageNet V2 | Requiring the accuracy at every lower coverage too; coverage on a 1% grid | not yet measured |
| G26 | The UQ-only Duo keeps the base model's prediction and takes its uncertainty from the Duo `[P §3.1]`, so it has no full predictive distribution | NLL and Brier are not reported for the UQ-only Duo. Its ECE uses the Duo probability of the base model's predicted class as the confidence | The paper reports UQ-only only for AUROC, AURC and SAC `[P Fig. 4-6]` | n/a | n/a |

## Models

| ID | Missing detail | Default | Basis | Sensitivity | Measured effect |
|---|---|---|---|---|---|
| G7 | The exact sidekick list; `[P §4]` promises one in App. A, `[P App. A.1]` names families only | ResNet-10T (timm `resnet10t.c3_in1k`), ResNet-18/50/101/152 (torchvision `IMAGENET1K_V1`), ResNet-200D (timm `resnet200d.ra2_in1k`) | `[USER 2026-12-02]` | n/a | n/a |
| G8 | Which pretrained weight version per architecture `[P App. A.1]` | torchvision `IMAGENET1K_V1` for ConvNeXt-Base and the four torchvision ResNets; the timm tags above | `[USER 2026-12-02]`; ConvNeXt-B's `weights.meta` is checked against 84.1% / 15 GFLOPs / 89M parameters `[P §3.1]` `[LIB]` | n/a | n/a |
| G9 | Exact timm checkpoint and input resolution for CLIP ViT-B/16 `[P §4, App. A.1]` | Candidates: every pretrained tag of a `vit_base_patch16_clip_*` architecture whose tag contains `laion2b` and whose head has 1000 classes (`timm.list_pretrained`, `pretrained_cfg`). Each is scored by its accuracy on the 2,500-image ImageNet calibration split at the operating resolution of 224 (G12); its accuracy at its native resolution is tabulated alongside. The candidate closest to the ViT-B ImageNet base line read off `[P Fig. 11]` (about 86.2) is chosen. Candidates, scores and choice are recorded in `results/setup/g9_candidates.csv` and `configs/g9_choice.json`. Outcome: `vit_base_patch16_clip_224.laion2b_ft_in1k` chosen (85.20% on the calibration split at 224); runner-up `vit_base_patch16_clip_224.laion2b_ft_in12k_in1k` (85.16%, one image fewer); the two 384 checkpoints score 83.76% and 82.80% at 224 (85.88% and 85.60% at 384). All four are about 1 point or more below the target | Rule `[USER 2026-12-02]`; calibration split instead of test images and the resolution are the LLM's choices | Runner-up candidate (ImageNet and V2 only) | not yet measured |
| G10 | FLOPs counting tool and input resolution `[P §3.2]` | `fvcore.nn.FlopCountAnalysis` on one 224 x 224 image in eval mode, one multiply-add counted as one operation, timm's fused attention disabled, unsupported operators recorded. The model is counted with the head of the dataset it is used on (1000 or 257 classes) | `[USER 2026-12-02]`; the head detail is the LLM's choice | n/a | n/a |
| G11 | Whether sidekicks larger than the base model are used | All 12 pairs are kept with the roles the group assigned; a FLOPs balance above 1 is plotted as measured | `[USER 2026-12-02]` | n/a | n/a |
| G12 | Evaluation preprocessing and input resolution | 224 x 224 for every model in every stage (ImageNet, V2 and Caltech). Each checkpoint's own normalisation, interpolation and crop ratio (torchvision: the weights' `transforms()`; timm: `pretrained_cfg` with the input size set to 224) | FLOPs are counted at 224 (G10), so running at 224 keeps the FLOPs-balance axis equal to the compute actually used; some timm checkpoints have other native sizes `[PRIOR]`, read from `pretrained_cfg` `[LIB]` | n/a | n/a |
| G25 | Regularisation inside the pretrained architectures during FT (stochastic depth, dropout) `[P App. A.2]` | The library defaults of each model constructor, read with `inspect` and recorded | The paper fine-tunes "out-of-the-box" model-zoo models `[P §4]` and names no regularisation | n/a | n/a |

## Data

| ID | Missing detail | Default | Basis | Sensitivity | Measured effect |
|---|---|---|---|---|---|
| G13 | ImageNet validation/test split: random or stratified, and the seed `[P App. A.3]` | 2,500 calibration / 47,500 test, uniform random, seed 0; the calibration list is committed as relative paths | Sizes `[USER 2026-12-02]` (5% as in `[P App. A.3]`); randomisation and seed are the LLM's choice | 10 seeds; stratified; 1% and 10% calibration sets | not yet measured |
| G14 | Which ImageNet V2 variant `[P App. A.3]` | Matched-frequency, read from local class folders named by label index; label = integer value of the folder name | `[USER 2026-12-02]` | n/a | n/a |
| G15 | Caltech 256 split seed and stratification `[P App. A.3]` | 70 / 15 / 15 train / validation / test, uniform random, seed 0 (21,425 / 4,591 / 4,591 images). Images are the 30,607 `.jpg` files in the class folders, matching `[P App. A.3]`; the file `198.spider/RENAME2` (no extension) and the subfolder `056.dog/greg` are excluded (only image files directly inside the class folders are used). The split is committed as relative paths | Fractions `[USER 2026-12-02]`; randomisation and seed are the LLM's choice | n/a | n/a |

## Training

| ID | Missing detail | Default | Basis | Sensitivity | Measured effect |
|---|---|---|---|---|---|
| G16 | Linear-probe schedule, weight decay, augmentation and precision; what "best LP checkpoint" is judged by `[P App. A.2]` | The backbone is frozen in eval mode and the evaluation transform is used without augmentation, so the backbone's features are computed once (fp32) and cached, which is equivalent to running the frozen backbone every step. A fresh `nn.Linear` head is trained with AdamW, weight decay 1e-6, the group's LR grid and batch size, a per-step cosine schedule to 0 without warm-up, for 8 epochs. The best (trial, epoch) by validation accuracy, ties by validation NLL, initialises FT | RandAugment is stated for the FT phase only `[P App. A.2]`; LR grid and batch `[USER 2026-12-02]`; the rest is the LLM's choice | Validation accuracy per LR is reported | not yet measured |
| G17 | Number of hyperparameter trials and how they are sampled `[P App. A.2]` | LP: 4 learning rates per model. FT: 4 (ResNets) or 6 (bases) learning rates per model, weight decay fixed at 1e-6. Grids as in the plan; halved for the batch-32 ResNets | `[USER 2026-12-02]` | Validation accuracy per learning rate is reported | not yet measured |
| G18 | Warm-up length, final learning rate, per-step or per-epoch schedule `[P §4, App. A.2]` | 2 warm-up epochs `[USER 2026-12-02]`; linear warm-up from 0, then cosine annealing to 0, updated at every optimizer step: with W warm-up steps and S steps in all, step s (0-based) uses lr (s + 1) / W while s < W, then lr (1 + cos(pi (s - W) / (S - W))) / 2 | Warm-up length `[USER 2026-12-02]`; shape and granularity `[PRIOR]` | n/a | n/a |
| G19 | RandAugment strength, other augmentations, input resolution `[P App. A.2]` | FT training transform: `RandomResizedCrop(224)` and horizontal flip with torchvision defaults, then torchvision `RandAugment` with its defaults, then each checkpoint's normalisation | `[PRIOR]`, defaults read from torchvision `[LIB]`; resolution from G12 | n/a | n/a |
| G20 | What "validation score" selects the model `[P App. A.2]` | Validation accuracy, ties broken by validation NLL. It selects the epoch within each trial (the checkpoint of the best epoch is kept) and then the trial. Validation during training runs at the training precision; all saved logits are recomputed in fp32. A trial whose training loss becomes non-finite is stopped and recorded as diverged; its epochs before that remain eligible | Trial selection by accuracy `[USER 2026-12-02]`; epoch selection and ties `[PRIOR]` | n/a | n/a |
| G21 | AdamW betas and epsilon, numeric precision, gradient clipping, initialisation of the new 257-class head, batch handling `[P App. A.2]` | Base models: bf16 autocast with micro-batches of 32 (ConvNeXt-B) or 64 (ViT) accumulated to 128. ResNets: fp32 with real batches (ResNet-50/101 batch size from a measured fp32 step at 128 on the 3080). AdamW betas and epsilon at their PyTorch defaults, weight decay on all parameters, no clipping, incomplete batches dropped, cuDNN's TF32 setting left at its default, the head initialised with PyTorch's default `nn.Linear` initialisation under a fixed seed. Memory layout (channels-last or not, CNNs only) and cuDNN autotuning are speed settings picked by the memory test; they change results only through floating-point rounding. Measured on the 3080 (`configs/batch_plan.json`, `results/setup/memfit.csv`): a full fp32 FT step at batch 128 does not fit for ResNet-50 and ResNet-101, so both use batch 32 with the halved grids (the group's rule). ResNet-200D does not fit at batch 32 in fp32 in either memory layout; it uses activation checkpointing, with BatchNorm running statistics frozen during the recomputation so they are updated once per step `[DEV]`. PyTorch's allocator is capped at the GPU memory free when a job starts, so a configuration that does not fit fails instead of spilling into shared system memory | Precision and batching `[USER 2026-12-02]`; the rest `[LIB]` defaults. On cloud GPUs without bf16 support, base models fall back to fp16 autocast with gradient scaling `[DEV]` | n/a | n/a |
| G22 | Number of runs and seeds; the scatter plots are single runs `[P checklist item 7]` | One run per trial with seed 0 (data order, augmentation, head initialisation) `[USER 2026-12-02]`; paired bootstrap over test images (1,000 resamples) for Duo-minus-base differences. Augmentation is seeded per (epoch, image), so it does not depend on the data-loading workers, and a trial resumed from its last epoch checkpoint repeats the uninterrupted run | One seed per trial `[USER 2026-12-02]`; the bootstrap is the LLM's choice | Bootstrap intervals | not yet measured |

## Deep-ensemble comparison (withdrawn)

| ID | Missing detail | Status |
|---|---|---|
| G23 | Which 10 ResNet-50 checkpoints, and what the +/- in Tables 1-2 is taken over `[P App. A.5, Tab. 1-2]` | Withdrawn: deep ensembles and Tables 1-2 were removed from the scope `[USER 2026-12-02]` |
| G24 | Which model pairs make up AD[m, m+1) in Table 2 `[P App. E]` | Withdrawn for the same reason `[USER 2026-12-02]` |

## Inconsistencies in the paper

| ID | Location | Inconsistency |
|---|---|---|
| I1 | `[P §4, App. A.1]` vs `[P App. G]` | The text says EfficientNetV2-L is pretrained on ImageNet-21k and CLIP ViT-B on LAION-2B; the App. G headings swap the two. |
| I2 | `[P §4]` vs `[P App. A.1, Fig. 2, Fig. 8]` | §4 promises "a complete list" of sidekicks in App. A, which names families only. ViT appears as a family in Fig. 2 and Fig. 8 but not in A.1. Swin is cited as [62], the ShuffleNet paper. |
| I3 | `[P Fig. 7]` | The axis label reads SAC@99; the caption and text say SAC@98. |
| I4 | `[P App. G footers]` vs `[P Tab. 1-3]` | Figures state NLL x10 and Brier x1e5. Table values imply NLL x100 and Brier x1e4, and the tables do not state their scaling. |
| I5 | `[P App. A.3]` | The ImageNet validation set is called the "official test split". |
| I6 | `[P App. B]` vs `[P Fig. 8]` | The text gives R^2 = 0.795 for Duos, the figure shows 0.826. The caption says ConvNeXt-Large-based Duos, the annotation says ConvNeXt-Base. |
| I7 | `[P Tab. 1]` vs `[P Tab. 2, App. E]` | DE(m=2) and DE(m=5) report slightly different numbers in the two tables for what is described as the same setup. App. E says the ensemble setup is "identical to Table 2", the table it sits under. |
| I8 | `[P App. A.2]` | The weight-decay range [1e-8, 1e-5] is negligible under AdamW's decoupled decay (theta <- theta - lr * lambda * theta, so at most 3e-4 x 1e-5 = 3e-9 of each weight per step), so that search dimension cannot matter `[LIB torch==2.14.1: optim.AdamW]`. |
| I9 | `[P §3.1]` | The example sidekick is named "RegNeXt-1.6GF"; the citation [46] and the quoted size point to RegNetX-1.6GF `[PRIOR]`. |
