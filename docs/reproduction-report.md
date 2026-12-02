# Reproduction report: Asymmetric Duos (clean-room, branch `partB-LLM`)

An LLM (Claude Opus 5.5, in Claude Code) wrote this reproduction from the paper alone
(`docs/asymmetrics_duos.pdf`), under the isolation rules in `CLAUDE.md`. The scope is the group's
message of 2026-12-02 (`docs/llm-log.md`, session 2). The tables between `<!-- BEGIN ... -->` and
`<!-- END ... -->` are generated from `results/` by `python -m duos report`; numbers outside these
tables are quoted from them.

<!-- STATUS -->

## 1. Summary

_To be written when all results are in._

## 2. Scope

| Item | In scope | Out of scope `[USER 2026-12-02]` |
|---|---|---|
| Datasets | ImageNet (inference only; 2,500 calibration / 47,500 test), ImageNet V2 matched-frequency (inference only, all 10,000 images as test, ImageNet fits reused), Caltech 256 (LP then FT; 70/15/15 train/val/test) | iWildCam |
| Base models | ConvNeXt-Base (torchvision `IMAGENET1K_V1`), CLIP ViT-B/16 LAION-2B (timm, chosen by the G9 rule) | SwinV2, EfficientNetV2-L |
| Sidekicks | ResNet-10T, ResNet-18, ResNet-50, ResNet-101, ResNet-152, ResNet-200D | other families |
| Methods | Temperature-scaled base, Unweighted Duo, learned-weight Duo, UQ-only Duo | deep ensembles, soups, Dynamic Duos |
| Metrics | Accuracy, AUROC, AURC, SAC@98 against FLOPs balance; NLL, Brier, ECE | F1, throughput, Tables 1-2 |

## 3. Setup

### 3.1 Environment

Local machine: Windows 11, one GeForce RTX 3080 (10 GB), Python 3.13.5, torch 2.14.1+cu130,
torchvision 0.29.1, timm 1.0.31, fvcore 0.1.5.post20221221, numpy 2.5.4, scipy 1.18.1
(`requirements.txt`; every run records its versions and git commit in its JSON output). The
Kaggle and Colab notebooks share every cell except their environment cell; those environment cells
could not be run here.

### 3.2 Models, FLOPs and the setup check

FLOPs are counted with fvcore at 224 × 224 in eval mode, one multiply-add = 1, timm fused
attention off (G10). The balance is FLOPs(sidekick) / FLOPs(base) `[P §3.2]`. The ImageNet
accuracies come from the 2,500-image calibration split. The setup check (`results/setup/check.json`)
passes: every torchvision checkpoint is within 1 standard error of its `weights.meta` accuracy, and
fvcore is within 0.6% of `weights.meta` GFLOPs. ConvNeXt-B has 15.38 GFLOPs and 88.6M parameters
(paper: 15 G, 89M `[P §3.1]`); ResNet-50 has 4.11 GFLOPs (paper: 4.1 `[P Tab. 2]`).

<!-- BEGIN models -->
| Model | Checkpoint | GFLOPs (224, 1000 classes) | ImageNet calib. acc % | weights.meta acc % | Balance vs ConvNeXt-B | Balance vs ViT-B/16 CLIP |
|---|---|---|---|---|---|---|
| ConvNeXt-B | `ConvNeXt_Base_Weights.IMAGENET1K_V1` | 15.38 | 83.44 | 84.06 | - | - |
| ViT-B/16 CLIP | `vit_base_patch16_clip_224.laion2b_ft_in1k` | 17.58 | 85.20 | - | - | - |
| ResNet-10T | `resnet10t.c3_in1k` | 1.10 | 68.52 | - | 0.072 | 0.063 |
| ResNet-18 | `ResNet18_Weights.IMAGENET1K_V1` | 1.82 | 69.56 | 69.76 | 0.118 | 0.103 |
| ResNet-50 | `ResNet50_Weights.IMAGENET1K_V1` | 4.11 | 76.72 | 76.13 | 0.267 | 0.234 |
| ResNet-101 | `ResNet101_Weights.IMAGENET1K_V1` | 7.83 | 77.52 | 77.37 | 0.509 | 0.446 |
| ResNet-152 | `ResNet152_Weights.IMAGENET1K_V1` | 11.56 | 78.00 | 78.31 | 0.751 | 0.657 |
| ResNet-200D | `resnet200d.ra2_in1k` | 15.31 | 82.60 | - | 0.995 | 0.871 |
| ViT-B/16 CLIP (G9 runner-up) | `vit_base_patch16_clip_224.laion2b_ft_in12k_in1k` | 17.58 | 85.16 | - | - | - |
<!-- END models -->

### 3.3 Methods and metrics

- **Duo** `[P §3.1]`: f_duo = T_large · f_large + T_small · f_small on the logits. The two weights
  minimise the held-out NLL by L-BFGS in float64 from (1, 1), unconstrained (G1).
- **Single models**: temperature scaling z / T, fitted the same way.
- **Unweighted Duo**: 0.5 / 0.5 on raw logits (G2).
- **UQ-only Duo**: prediction of the base, confidence from the Duo (G26).
- **Fitting data**: the ImageNet calibration split, used for ImageNet and V2, and the Caltech
  validation split. Every fit was committed before test metrics were computed (`results/*/fits.json`).
- **Ranking metrics** (G5): samples are ranked by log(1 − p_max), computed stably.
  - AUROC: wrong predictions are the positives.
  - AURC: mean selective risk over all coverages.
  - SAC@98: the largest coverage with selective accuracy ≥ 98%, or 0 if none (G6).
- **Calibration metrics**: ECE with 15 bins (G3); Brier as the mean over classes (G4).
- **Intervals**: a paired bootstrap over test images (1,000 resamples) gives 95% intervals for
  every method minus the temperature-scaled base (G22).

### 3.4 Caltech 256 fine-tuning

Protocol `[USER 2026-12-02]`:

- **LP**: 8 epochs on frozen features, over the LP grid.
- **FT**: 16 epochs from the best LP head, AdamW with weight decay 1e-6, 2 warm-up epochs, then
  cosine decay, over each model's FT grid.
- **Selection**: one seed per trial; the trial and epoch with the best validation accuracy are
  kept (G20).
- **Precision**: bases in bf16 with accumulation to batch 128; ResNets in fp32 with real batches.

<!-- BEGIN lpft -->
| Model | Batch / micro-batch | Precision | LP lr (epoch) | LP val acc % | FT lr (epoch) | FT val acc % | FT val NLL | Unfinished trials |
|---|---|---|---|---|---|---|---|---|
| ConvNeXt-B | not run |  |  |  |  |  |  |  |
| ViT-B/16 CLIP | not run |  |  |  |  |  |  |  |
| ResNet-10T | not run |  |  |  |  |  |  |  |
| ResNet-18 | not run |  |  |  |  |  |  |  |
| ResNet-50 | not run |  |  |  |  |  |  |  |
| ResNet-101 | not run |  |  |  |  |  |  |  |
| ResNet-152 | not run |  |  |  |  |  |  |  |
| ResNet-200D | not run |  |  |  |  |  |  |  |
<!-- END lpft -->

All trials:

<!-- BEGIN lpft_grid -->
| Model | Phase | lr: best val acc % (selected in bold) |
|---|---|---|
<!-- END lpft_grid -->

## 4. Results

Differences are method minus the temperature-scaled base, in percentage points (AURC × 100, NLL
as is). A `*` marks a paired-bootstrap 95% interval that excludes 0. The figures are in
`results/figures/` (one row per dataset, one column per base, as in `[P Fig. 3-6]`) and in
`results/<dataset>/figures/` (all metrics per base, as in `[P App. G]`).

### 4.1 ImageNet (47,500 test images)

Single models (temperature-scaled unless marked raw):

<!-- BEGIN singles_imagenet -->
| Model | GFLOPs | T | Acc % | AUROC % | AURC x100 | SAC@98 % | NLL | Brier x1e5 | ECE % | ECE % (raw) | NLL (raw) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ConvNeXt-B | 15.38 | 0.763 | 84.09 | 85.24 | 4.73 | 9.0 | 0.661 | 24.0 | 3.73 | 18.79 | 0.860 |
| ViT-B/16 CLIP | 17.58 | 0.867 | 85.51 | 86.60 | 3.86 | 50.0 | 0.560 | 21.4 | 2.40 | 4.82 | 0.603 |
| ResNet-10T | 1.10 | 0.765 | 68.35 | 85.37 | 11.04 | 22.8 | 1.320 | 43.0 | 2.02 | 11.06 | 1.399 |
| ResNet-18 | 1.82 | 1.096 | 69.77 | 85.63 | 10.18 | 24.0 | 1.239 | 41.1 | 1.98 | 2.63 | 1.246 |
| ResNet-50 | 4.11 | 1.129 | 76.11 | 86.33 | 7.00 | 34.2 | 0.948 | 33.4 | 2.08 | 3.69 | 0.961 |
| ResNet-101 | 7.83 | 1.203 | 77.36 | 86.65 | 6.43 | 36.5 | 0.886 | 31.7 | 1.70 | 4.91 | 0.911 |
| ResNet-152 | 11.56 | 1.215 | 78.34 | 86.65 | 5.99 | 38.3 | 0.847 | 30.6 | 1.93 | 4.98 | 0.875 |
| ResNet-200D | 15.31 | 1.027 | 82.71 | 86.13 | 4.84 | 29.9 | 0.718 | 25.6 | 4.01 | 4.90 | 0.720 |
<!-- END singles_imagenet -->

Base ConvNeXt-B:

<!-- BEGIN pairs_imagenet_convnext_base -->
| Sidekick | Balance | T_large / T_small | Duo dAcc | Duo dAUROC | Duo dAURC | Duo dSAC | Duo dNLL | Duo dECE | Unweighted dAcc | UQ-only dAUROC | UQ-only dAURC | UQ-only dSAC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-10T | 0.072 | 1.048 / 0.255 | -0.18* | +1.10* | -0.50* | +33.7* | -0.026* | -0.46* | -1.50* | +0.82* | -0.51* | +33.7* |
| ResNet-18 | 0.118 | 1.022 / 0.191 | -0.14* | +1.26* | -0.59* | +36.2* | -0.033* | -0.62* | -2.05* | +1.04* | -0.59* | +36.2* |
| ResNet-50 | 0.267 | 0.913 / 0.253 | -0.16* | +1.64* | -0.70* | +37.4* | -0.041* | -0.77* | -1.29* | +1.42* | -0.71* | +37.4* |
| ResNet-101 | 0.509 | 0.885 / 0.254 | -0.06 | +1.76* | -0.75* | +40.9* | -0.047* | -0.91* | -1.11* | +1.69* | -0.76* | +40.8* |
| ResNet-152 | 0.751 | 0.875 / 0.258 | -0.05 | +1.98* | -0.83* | +41.4* | -0.050* | -0.81* | -0.84* | +1.90* | -0.83* | +41.4* |
| ResNet-200D | 0.995 | 0.742 / 0.438 | +0.50* | +1.59* | -0.72* | +39.6* | -0.040* | -0.09 | +0.33* | +2.34* | -0.70* | +39.6* |
<!-- END pairs_imagenet_convnext_base -->

Base ViT-B/16 CLIP:

<!-- BEGIN pairs_imagenet_vit_b16_clip -->
| Sidekick | Balance | T_large / T_small | Duo dAcc | Duo dAUROC | Duo dAURC | Duo dSAC | Duo dNLL | Duo dECE | Unweighted dAcc | UQ-only dAUROC | UQ-only dAURC | UQ-only dSAC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-10T | 0.063 | 0.955 / 0.220 | -0.12* | +0.58* | -0.30* | +1.4 | -0.013* | -0.35* | -1.29* | +0.39* | -0.31* | +1.4 |
| ResNet-18 | 0.103 | 0.945 / 0.157 | -0.11* | +0.65* | -0.35* | +3.1* | -0.016* | -0.52* | -1.92* | +0.48* | -0.35* | +3.1* |
| ResNet-50 | 0.234 | 0.861 / 0.214 | -0.01 | +0.78* | -0.46* | +3.6* | -0.022* | -0.55* | -1.34* | +0.78* | -0.46* | +3.6* |
| ResNet-101 | 0.446 | 0.844 / 0.215 | +0.04 | +0.82* | -0.46* | +4.7* | -0.025* | -0.46* | -1.28* | +0.90* | -0.46* | +4.7* |
| ResNet-152 | 0.657 | 0.836 / 0.219 | +0.07 | +0.95* | -0.52* | +4.8* | -0.026* | -0.55* | -1.06* | +1.07* | -0.52* | +4.8* |
| ResNet-200D | 0.871 | 0.795 / 0.317 | +0.41* | +0.61* | -0.37* | +5.3* | -0.020* | +0.27* | -0.01 | +1.24* | -0.35* | +5.3* |
<!-- END pairs_imagenet_vit_b16_clip -->

### 4.2 ImageNet V2 (10,000 test images, ImageNet fits)

<!-- BEGIN singles_imagenetv2 -->
| Model | GFLOPs | T | Acc % | AUROC % | AURC x100 | SAC@98 % | NLL | Brier x1e5 | ECE % | ECE % (raw) | NLL (raw) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ConvNeXt-B | 15.38 | 0.763 | 73.58 | 82.55 | 10.75 | 0.1 | 1.227 | 39.2 | 9.60 | 13.87 | 1.351 |
| ViT-B/16 CLIP | 17.58 | 0.867 | 75.72 | 84.39 | 8.68 | 0.1 | 1.045 | 35.3 | 7.33 | 2.72 | 1.054 |
| ResNet-10T | 1.10 | 0.765 | 55.16 | 84.15 | 20.05 | 4.9 | 2.009 | 57.9 | 4.44 | 7.44 | 2.032 |
| ResNet-18 | 1.82 | 1.096 | 57.28 | 84.09 | 18.47 | 12.0 | 1.892 | 55.7 | 3.49 | 6.65 | 1.925 |
| ResNet-50 | 4.11 | 1.129 | 63.14 | 85.31 | 14.01 | 18.7 | 1.571 | 48.7 | 5.17 | 8.97 | 1.618 |
| ResNet-101 | 7.83 | 1.203 | 65.56 | 84.72 | 12.91 | 16.1 | 1.495 | 46.7 | 4.67 | 10.36 | 1.581 |
| ResNet-152 | 11.56 | 1.215 | 66.98 | 85.11 | 11.96 | 18.1 | 1.408 | 44.9 | 4.05 | 9.61 | 1.488 |
| ResNet-200D | 15.31 | 1.027 | 72.11 | 84.62 | 10.09 | 0.1 | 1.284 | 40.4 | 9.42 | 10.47 | 1.295 |
<!-- END singles_imagenetv2 -->

Base ConvNeXt-B:

<!-- BEGIN pairs_imagenetv2_convnext_base -->
| Sidekick | Balance | T_large / T_small | Duo dAcc | Duo dAUROC | Duo dAURC | Duo dSAC | Duo dNLL | Duo dECE | Unweighted dAcc | UQ-only dAUROC | UQ-only dAURC | UQ-only dSAC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-10T | 0.072 | 1.048 / 0.255 | -0.11 | +1.26* | -1.30* | +9.2* | -0.059* | -1.69* | -1.70* | +1.12* | -1.31* | +9.2* |
| ResNet-18 | 0.118 | 1.022 / 0.191 | +0.04 | +1.46* | -1.60* | +12.1* | -0.073* | -1.91* | -2.44* | +1.54* | -1.61* | +12.1* |
| ResNet-50 | 0.267 | 0.913 / 0.253 | -0.16 | +2.23* | -1.86* | +16.6* | -0.086* | -2.18* | -1.70* | +2.03* | -1.88* | +16.6* |
| ResNet-101 | 0.509 | 0.885 / 0.254 | -0.12 | +2.27* | -1.88* | +14.9* | -0.093* | -2.20* | -1.26* | +2.16* | -1.90* | +14.9* |
| ResNet-152 | 0.751 | 0.875 / 0.258 | +0.33* | +2.00* | -2.06* | +17.7* | -0.105* | -2.40* | -0.77* | +2.51* | -2.05* | +17.7* |
| ResNet-200D | 0.995 | 0.742 / 0.438 | +0.81* | +1.92* | -1.61* | +0.1 | -0.081* | -0.89* | +0.65* | +2.90* | -1.53* | +0.1 |
<!-- END pairs_imagenetv2_convnext_base -->

Base ViT-B/16 CLIP:

<!-- BEGIN pairs_imagenetv2_vit_b16_clip -->
| Sidekick | Balance | T_large / T_small | Duo dAcc | Duo dAUROC | Duo dAURC | Duo dSAC | Duo dNLL | Duo dECE | Unweighted dAcc | UQ-only dAUROC | UQ-only dAURC | UQ-only dSAC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-10T | 0.063 | 0.955 / 0.220 | -0.05 | +0.38 | -0.65* | +18.2* | -0.030* | -1.34* | -2.05* | +0.26 | -0.64* | +18.2* |
| ResNet-18 | 0.103 | 0.945 / 0.157 | -0.04 | +0.60* | -0.82* | +21.9* | -0.036* | -1.63* | -2.72* | +0.50* | -0.81* | +21.9* |
| ResNet-50 | 0.234 | 0.861 / 0.214 | -0.13 | +0.97* | -1.01* | +25.5* | -0.044* | -1.65* | -2.03* | +0.76* | -1.01* | +25.5* |
| ResNet-101 | 0.446 | 0.844 / 0.215 | -0.15 | +1.15* | -1.02* | +25.2* | -0.047* | -1.60* | -1.76* | +0.93* | -1.03* | +25.2* |
| ResNet-152 | 0.657 | 0.836 / 0.219 | +0.11 | +0.92* | -1.14* | +22.8* | -0.052* | -1.64* | -1.38* | +1.08* | -1.13* | +22.8* |
| ResNet-200D | 0.871 | 0.795 / 0.317 | +0.65* | +0.54 | -0.77* | +1.1 | -0.035* | -0.44 | -0.13 | +1.26* | -0.70* | +1.1 |
<!-- END pairs_imagenetv2_vit_b16_clip -->

### 4.3 Caltech 256 (4,591 test images)

<!-- BEGIN singles_caltech256 -->
_Not available yet (FileNotFoundError)._
<!-- END singles_caltech256 -->

Base ConvNeXt-B:

<!-- BEGIN pairs_caltech256_convnext_base -->
_Not available yet (FileNotFoundError)._
<!-- END pairs_caltech256_convnext_base -->

Base ViT-B/16 CLIP:

<!-- BEGIN pairs_caltech256_vit_b16_clip -->
_Not available yet (FileNotFoundError)._
<!-- END pairs_caltech256_vit_b16_clip -->

## 5. Claim-by-claim comparison

The checks and their thresholds were fixed in `docs/claim-checks.md` (commit `b880911`) before any
test metric existed.

<!-- BEGIN claims -->
| Claim | ImageNet | ImageNet V2 | Overall |
|---|---|---|---|
| C1 | fails | fails | fails |
| C2 | holds | holds | holds |
| C3 | holds | holds | holds |
| C4 | holds | (same fits as ImageNet) | holds |
| C5 | holds | holds | holds |
| C6 | holds | holds | holds |
| C7 | holds | fails | partly |
| C8 | holds | holds | holds |
| C9 | holds | holds | holds |
| C10 | mostly | mostly | mostly |
| C11 | holds | holds | holds |
| C12 | holds | holds | holds |
| C13 | fails | fails | fails |
| C14 | mostly | holds | mostly |
| C15 | holds | holds | holds |
<!-- END claims -->

Details:

<!-- BEGIN claims_details -->
- C1 ImageNet: fails. 4/10 better, 2 significantly; median diff -0.03 pp
- C1 ImageNet V2: fails. 5/10 better, 3 significantly; median diff +0.00 pp
- C2 ImageNet: holds. convnext_base+resnet10t -0.18 pp [-0.28, -0.08]; vit_b16_clip+resnet10t -0.12 pp [-0.22, -0.02]
- C2 ImageNet V2: holds. convnext_base+resnet10t -0.11 pp [-0.36, +0.15]; vit_b16_clip+resnet10t -0.05 pp [-0.32, +0.22]
- C3 ImageNet: holds. convnext_base+resnet10t -1.50 pp [-1.68, -1.31]; vit_b16_clip+resnet10t -1.29 pp [-1.49, -1.11]
- C3 ImageNet V2: holds. convnext_base+resnet10t -1.70 pp [-2.17, -1.24]; vit_b16_clip+resnet10t -2.05 pp [-2.50, -1.57]
- C4 ImageNet: holds. convnext_base: ratio at smallest balance 4.11, Spearman rho -0.94, ratios 4.11, 5.34, 3.62, 3.48, 3.39, 1.69; vit_b16_clip: ratio at smallest balance 4.35, Spearman rho -0.94, ratios 4.35, 6.03, 4.02, 3.92, 3.82, 2.51
- C5 ImageNet: holds. 12/12 better, 12 significantly
- C5 ImageNet V2: holds. 12/12 better, 10 significantly
- C6 ImageNet: holds. 12/12 significantly better, 12 better; median UQ-only/Duo AUROC gain 0.96
- C6 ImageNet V2: holds. 11/12 significantly better, 12 better; median UQ-only/Duo AUROC gain 0.93
- C7 ImageNet: holds. median abs diff 0.53 pp; base ECE convnext_base 3.73%, vit_b16_clip 2.40%
- C7 ImageNet V2: fails. median abs diff 1.65 pp; base ECE convnext_base 9.60%, vit_b16_clip 7.33%
- C8 ImageNet: holds. 10/10 significantly better, 10 better
- C8 ImageNet V2: holds. 10/10 significantly better, 10 better
- C9 ImageNet: holds. 10/10 significantly better, 10 better
- C9 ImageNet V2: holds. 10/10 significantly better, 10 better
- C10 ImageNet: mostly. 11/12 significantly better, 12 better; 0 n/a (both 0)
- C10 ImageNet V2: mostly. 10/12 significantly better, 12 better; 0 n/a (both 0)
- C11 ImageNet: holds. 12/12 within 1 pp; UQ-only minus Duo from -0.00 to +0.00 pp
- C11 ImageNet V2: holds. 12/12 within 1 pp; UQ-only minus Duo from +0.00 to +0.00 pp
- C12 ImageNet: holds. 10/10 better on both; NLL better 10, Brier better 10
- C12 ImageNet V2: holds. 10/10 better on both; NLL better 10, Brier better 10
- C13 ImageNet: fails. 12/16 pair-metric cases significantly better (4 pairs in [0.10, 0.30])
- C13 ImageNet V2: fails. 12/16 pair-metric cases significantly better (4 pairs in [0.10, 0.30])
- C14 ImageNet: mostly. 5/72 significantly worse (6.9%): convnext_base+resnet10t acc, convnext_base+resnet18 acc, convnext_base+resnet50 acc, vit_b16_clip+resnet10t acc, vit_b16_clip+resnet18 acc
- C14 ImageNet V2: holds. 0/72 significantly worse (0.0%)
- C15 ImageNet: holds. Pearson r +0.97, Spearman rho +1.00 over 8 models
- C15 ImageNet V2: holds. Pearson r +0.97, Spearman rho +1.00 over 8 models
<!-- END claims_details -->

## 6. Base models against the paper's figures

The paper values were read off `[P Fig. 11, 14]` by eye (about ± 1 in the last digit shown), in
the paper's display units.

<!-- BEGIN base_reference -->
| Dataset | Base | Metric | Paper's scale | Ours | Paper (read off the figure) | Ours - paper |
|---|---|---|---|---|---|---|
| ImageNet | ConvNeXt-B | acc | x100 | 84.09 | 84.1 | -0.01 |
| ImageNet | ConvNeXt-B | nll | x10 | 6.61 | 6.6 | +0.01 |
| ImageNet | ConvNeXt-B | ece | x100 | 3.73 | 3.9 | -0.17 |
| ImageNet | ConvNeXt-B | brier | x1e5 | 23.96 | 24 | -0.04 |
| ImageNet | ConvNeXt-B | auroc | x100 | 85.24 | 85.4 | -0.16 |
| ImageNet | ConvNeXt-B | aurc | x100 | 4.73 | 4.75 | -0.02 |
| ImageNet | ConvNeXt-B | sac98 | x100 | 8.96 | 17 | -8.04 |
| ImageNet | ViT-B/16 CLIP | acc | x100 | 85.51 | 86.2 | -0.69 |
| ImageNet | ViT-B/16 CLIP | nll | x10 | 5.60 | 5.45 | +0.15 |
| ImageNet | ViT-B/16 CLIP | ece | x100 | 2.40 | 3.3 | -0.90 |
| ImageNet | ViT-B/16 CLIP | brier | x1e5 | 21.43 | 20.6 | +0.83 |
| ImageNet | ViT-B/16 CLIP | auroc | x100 | 86.60 | 86.4 | +0.20 |
| ImageNet | ViT-B/16 CLIP | aurc | x100 | 3.86 | 3.77 | +0.09 |
| ImageNet | ViT-B/16 CLIP | sac98 | x100 | 50.01 | 52.5 | -2.49 |
| ImageNet V2 | ConvNeXt-B | acc | x100 | 73.58 | 73.6 | -0.02 |
| ImageNet V2 | ConvNeXt-B | nll | x10 | 12.27 | 12.3 | -0.03 |
| ImageNet V2 | ConvNeXt-B | ece | x100 | 9.60 | 9.8 | -0.20 |
| ImageNet V2 | ConvNeXt-B | brier | x1e5 | 39.20 | 39.2 | -0.00 |
| ImageNet V2 | ConvNeXt-B | auroc | x100 | 82.55 | 82.6 | -0.05 |
| ImageNet V2 | ConvNeXt-B | aurc | x100 | 10.75 | 10.7 | +0.05 |
| ImageNet V2 | ConvNeXt-B | sac98 | x100 | 0.12 | 0 | +0.12 |
| ImageNet V2 | ViT-B/16 CLIP | acc | x100 | 75.72 | 76.3 | -0.58 |
| ImageNet V2 | ViT-B/16 CLIP | nll | x10 | 10.45 | 10.45 | -0.00 |
| ImageNet V2 | ViT-B/16 CLIP | ece | x100 | 7.33 | 8.2 | -0.87 |
| ImageNet V2 | ViT-B/16 CLIP | brier | x1e5 | 35.27 | 35 | +0.27 |
| ImageNet V2 | ViT-B/16 CLIP | auroc | x100 | 84.39 | 84.3 | +0.09 |
| ImageNet V2 | ViT-B/16 CLIP | aurc | x100 | 8.68 | 8.5 | +0.18 |
| ImageNet V2 | ViT-B/16 CLIP | sac98 | x100 | 0.06 | 0 | +0.06 |
<!-- END base_reference -->

## 7. Gaps and their measured effects

The largest change of each test metric over the 12 pairs and the methods, when a gap default is
replaced by its alternative (`docs/paper-gaps.md`):

ImageNet:

<!-- BEGIN sensitivity_imagenet -->
_Not available yet (FileNotFoundError)._
<!-- END sensitivity_imagenet -->

ImageNet V2:

<!-- BEGIN sensitivity_imagenetv2 -->
_Not available yet (FileNotFoundError)._
<!-- END sensitivity_imagenetv2 -->

Caltech 256:

<!-- BEGIN sensitivity_caltech256 -->
_Not available yet (FileNotFoundError)._
<!-- END sensitivity_caltech256 -->

G13, the choice of the 2,500 ImageNet calibration images: spread over 10 other uniform splits,
each fitted on its own calibration images and evaluated on the rest:

<!-- BEGIN g13 -->
_Not available yet (FileNotFoundError)._
<!-- END g13 -->

G9, the runner-up ViT checkpoint:

<!-- BEGIN g9_imagenet -->
_Not available yet (FileNotFoundError)._
<!-- END g9_imagenet -->

<!-- BEGIN g9_imagenetv2 -->
_Not available yet (FileNotFoundError)._
<!-- END g9_imagenetv2 -->

## 8. Deviations (`[DEV]`)

| Deviation | Where | Why | Effect on the method |
|---|---|---|---|
| ResNet-200D is fine-tuned with activation checkpointing (timm `set_grad_checkpointing`). BatchNorm running statistics are frozen while the backward pass recomputes each block | `duos/train.py`, `configs/batch_plan.json` | A full fp32 step at the group's batch of 32 ran out of memory in both memory layouts. The process was capped at 8.8 GB (the free memory at start minus 256 MiB) and had about 8.4 GB allocated when the next allocation failed | None up to rounding: same batch, precision and BatchNorm updates. A unit test checks identical gradients and running statistics against a plain step. The cost is extra compute (0.34 s per step) |
| On a GPU without native bf16 (Kaggle P100/T4, Colab T4), the bases would use fp16 autocast with a gradient scaler | `duos/gpu.py` | No bf16 on those GPUs | Not used: every run in this report ran on the local RTX 3080 in bf16 |
| A smaller micro-batch can be set for the bases on smaller GPUs (`micro_batch_override`), keeping the effective batch of 128 | `duos/models.py` | Memory on cloud GPUs | Not used here |

No other deviation from the group's protocol was needed. ResNet-50 and ResNet-101 use batch 32
with the halved grids, but that is the group's own rule for a full fp32 step at 128 that does not
fit, so it is not a deviation.

## 9. Known problems

- **Cloud notebooks untested on their platforms.** The Kaggle and Colab environment cells (paths,
  Drive mount, pip installs) were never run. Every shared cell was run locally on fake and real
  data. The notebooks were run cell by cell in-process by `tools/run_notebook.py`, not in a Jupyter
  kernel.
- **Paper values read by eye.** The comparison values in section 6 come from reading the App. G
  figures by eye; they are approximate.
- **One seed.** Every fine-tuning trial ran once, with seed 0 (G22). The bootstrap intervals cover
  test-set sampling, not training randomness, and they do not cover the choice of calibration images.
  G13 measures that choice on ImageNet.
- **SAC@98 is unstable.** It depends on where the selective-accuracy curve last crosses 98%, so
  small changes in ranking can move it by several points (G5, G6 and G13 in section 7).
- **Process IDs seen during the memory test.** PyTorch's out-of-memory message lists the IDs of the
  processes that hold GPU memory. They appeared in a console output and in a first version of
  `results/setup/memfit.csv`, which was regenerated before any commit. Details are in
  `docs/llm-log.md`.
- **A CPU smoke run that used the GPU.** One real-data smoke run meant for the CPU ran on the GPU
  for about 20 seconds, next to the ImageNet inference: an empty `CUDA_VISIBLE_DEVICES` does not
  hide the GPU on Windows. Each process capped its own memory, so neither result was affected.

## 10. Isolation statement

- **Method sources.** Every method decision comes from the paper (S1). Its text was extracted with
  `pypdf` for quoting (S16).
- **Scope decisions.** They come from the group's messages (S2-S5, S9).
- **Library facts.** They were read offline from the installed packages with `inspect`,
  docstrings, `weights.meta` and `pretrained_cfg` (L1-L19).
- **Recorded gaps.** Every remaining choice is a gap in `docs/paper-gaps.md`. Background knowledge
  is used only through `[PRIOR]` rows, each paired with a gap (`docs/SOURCES.md`).
- **Not consulted.** The authors' code, the `original_code` branch, every other branch, the paper's
  GitHub repository and every web page. No sub-agents were used.
- **Network use.** Only for pip installs (PyPI and the PyTorch wheel index) and for pretrained
  weights (torchvision and the Hugging Face Hub). All caches live under `artifacts/cache`.
- **Data read.** Only the three dataset folders the group named; the dataset root itself was never
  listed.
- **GPU queries.** `nvidia-smi` was queried only with `--query-gpu`. The one exposure to process
  information is the out-of-memory message described in section 9.

## 11. Decisions to review

Choices the paper leaves open that most affect the results; each has a row in
`docs/paper-gaps.md`.

1. **G9, the ViT checkpoint.** The rule chose `vit_base_patch16_clip_224.laion2b_ft_in1k`: 85.20%
   on the calibration split, against the paper's 86.2. The runner-up, `laion2b_ft_in12k_in1k`, is
   one image behind. Every LAION-2B candidate is at least 1 point below the paper's value at 224.
   Section 7 compares the two.
2. **G12, resolution.** 224 × 224 everywhere, including the G9 measurement.
3. **ImageNet sidekicks.** They are the torchvision `IMAGENET1K_V1` ResNets (69.8-78.3%), older
   and weaker recipes than the timm ResNet-10T and ResNet-200D.
4. **G16-G18, LP.** LP on cached features (eval transform, no augmentation), with cosine decay
   without warm-up and weight decay 1e-6.
5. **G20, selection.** The best epoch within each trial, chosen by validation accuracy with ties
   broken by NLL. The same validation split then fits the temperatures and Duo weights `[USER
   2026-12-02]`.
6. **G25, regularisation inside the models.** Stochastic depth and dropout are the library
   defaults of each model.
7. **G10, FLOPs.** FLOPs are counted with each dataset's head (1000 or 257 classes).
8. **G5 and G6, ranking metrics.** The stable ranking score log(1 − p_max) and the
   "largest coverage" rule for SAC@98.
9. **G26, UQ-only Duo.** NLL and Brier are not reported for it.
10. **G27, claim verdicts.** The thresholds for "holds" and "mostly" in `docs/claim-checks.md`.
11. **G13, calibration split.** Temperatures and weights are fitted on 2,500 ImageNet images.
    Section 7 shows how much other splits move the test metrics.
12. **ResNet-200D.** Fine-tuning uses activation checkpointing `[DEV]` (section 8).
