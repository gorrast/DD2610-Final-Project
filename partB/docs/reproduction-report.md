# Reproduction report: Asymmetric Duos (clean-room, branch `partB-LLM`)

An LLM (Claude Opus 5.5, in Claude Code) wrote this reproduction from the paper alone
(`docs/asymmetrics_duos.pdf`), under the isolation rules in `docs/isolation-rules.md`. The scope is the group's
message of 2026-12-02 (`docs/llm-log.md`, session 2). The tables between `<!-- BEGIN ... -->` and
`<!-- END ... -->` are generated from `results/` by `python -m duos report`; numbers outside these
tables are quoted from them.

> **Update of 2026-12-23.** The LLM wrote this report before the Caltech 256 runs were finished. After
> they were, `python -m duos report` filled in the Caltech tables, and the text about Caltech 256 was
> added (sections 1, 4.3, 5, 6, 7 and 9). This update was also written with an LLM, but outside the isolation. It
> only uses Part B's own results and changes no code, method or result.

<!-- STATUS -->

## 1. Summary

**Status.** ImageNet, ImageNet V2 and Caltech 256 are complete. A more detailed comparison with the
paper is in `docs/results-review.md`.

**ImageNet and ImageNet V2 (24 Duos, 57,500 test images).**

- **The uncertainty claims reproduce.**
  - The learned-weight Duo improves AUROC, AURC and NLL for every sidekick, even ResNet-10T at
    6-7% extra FLOPs. Every one of these gains is significant except the AUROC gain of two ViT
    pairs on V2 (C5, C8, C12).
  - SAC@98 improves in all 24 pairs, significantly in 21 (C10).
  - The UQ-only Duo keeps the base model's prediction. It still delivers most of the AUROC gain
    (median ratio 0.96 on ImageNet, 0.93 on V2) and about the same AURC and SAC@98 gains (C6, C9,
    C11). So the uncertainty gains do not depend on the Duo changing the base's predictions.
- **The accuracy claims do not reproduce** with these sidekicks.
  - Up to ResNet-101, the Duo's accuracy stays between -0.2 and +0.1 points of the base. Five of
    these 16 changes, all on ImageNet, are significant drops.
  - Accuracy rises significantly only with ResNet-200D (+0.4 to +0.8), and on V2 with ResNet-152
    for ConvNeXt-B (+0.33).
  - So the §5.1 statement that, once the balance reaches 10%, Duos "provide consistent accuracy
    improvements" fails (C1). So does the abstract's "significantly improve accuracy ... with
    only ∼10 − 20% more computation" (C13).
  - On ImageNet, an independent numpy recomputation gives the same accuracies, and the fitted
    weights are the NLL optimum on the calibration split.
- **The paper's other observations hold.**
  - Equal weighting costs 0.8 to 2.7 points of accuracy, except with ResNet-200D (C3).
  - The learned weight ratio T_large / T_small falls as the balance grows: from 4-6 with the two
    smallest sidekicks to 1.7-2.5 with ResNet-200D (C4).
  - On ImageNet V2, the Duo also lowers ECE, by up to 2.4 points. That is more than the "little
    improvement" in ECE that §5.2 reports, so C7 fails on V2, in the Duo's favour.
- **The base models match the paper's figures** (values read off App. G by eye).
  - ConvNeXt-B is within 0.2 of the paper on every metric except SAC@98 on ImageNet: 8.96%
    against about 17. That metric is unstable for this model: over ten other calibration splits
    it ranges from 9.0% to 16.1% (section 6).
  - The ViT is 0.6-0.7 points below in accuracy. The G9 runner-up checkpoint matches the
    paper's accuracy (86.25% and 76.37%), so the checkpoint choice probably explains the gap
    (section 6).

**Caltech 256 (12 Duos, 4,591 test images).**

- **The uncertainty claims reproduce partly.**
  - AURC and NLL improve in all 12 pairs, significantly in 9 and 11 (C8, C12).
  - AUROC improves in only 8 pairs, significantly in 3 (C5), and SAC@98 in 9, significantly in 3 (C10).
  - The UQ-only Duo improves AUROC in all 12 pairs, significantly in 9 (C6).
- **Accuracy depends on the base model.** With ConvNeXt-B it rises significantly with every
  sidekick (+0.39 to +1.05). With the ViT it does not change significantly (-0.11 to +0.15), so C1
  fails here too.
- **Our base models are less accurate than the paper's:** by about 1.2 points for ConvNeXt-B and 0.4 for the
  ViT (section 6). Our fine-tuning search may explain part of this (section 9).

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
Kaggle and Colab notebooks (only on the branch `partB-LLM`) share every cell except their environment cell; those environment cells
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
| ConvNeXt-B | 128 / 32 | bf16 | 0.0018 (ep. 7) | 91.53 | 2.7e-05 (ep. 9) | 93.07 | 0.269 | none |
| ViT-B/16 CLIP | 128 / 64 | bf16 | 0.0014 (ep. 8) | 93.64 | 1.03e-05 (ep. 13) | 94.92 | 0.194 | none |
| ResNet-10T | 128 / 128 | fp32 | 0.0034 (ep. 8) | 81.20 | 5.9e-05 (ep. 15) | 81.20 | 0.796 | none |
| ResNet-18 | 128 / 128 | fp32 | 0.0018 (ep. 8) | 81.99 | 9.4e-05 (ep. 15) | 84.06 | 0.641 | none |
| ResNet-50 | 32 / 32 | fp32 | 0.0007 (ep. 8) | 85.86 | 1.85e-05 (ep. 15) | 87.89 | 0.494 | none |
| ResNet-101 | 32 / 32 | fp32 | 0.0007 (ep. 8) | 86.91 | 1.85e-05 (ep. 15) | 88.52 | 0.446 | none |
| ResNet-152 | 32 / 32 | fp32 | 0.0007 (ep. 8) | 87.98 | 2.95e-05 (ep. 16) | 89.37 | 0.435 | none |
| ResNet-200D | 32 / 32 | fp32 (checkpointing) | 0.0017 (ep. 5) | 90.70 | 2.95e-05 (ep. 14) | 91.79 | 0.330 | none |
<!-- END lpft -->

All trials:

<!-- BEGIN lpft_grid -->
| Model | Phase | lr: best val acc % (selected in bold) |
|---|---|---|
| ConvNeXt-B | LP | 0.0014: 91.35; **0.0018: 91.53**; 0.0025: 91.42; 0.0034: 91.51 |
| ConvNeXt-B | FT | 1.26e-06: 91.77; 3.22e-06: 92.05; 5.23e-06: 92.35; 1.08e-05: 92.70; 2.25e-05: 93.07; **2.7e-05: 93.07** |
| ViT-B/16 CLIP | LP | **0.0014: 93.64**; 0.0018: 93.60; 0.0025: 93.55; 0.0034: 93.55 |
| ViT-B/16 CLIP | FT | 1.18e-06: 93.99; 3.21e-06: 94.49; **1.03e-05: 94.92**; 2.96e-05: 94.60; 0.000111: 91.55; 0.000259: 86.39 |
| ResNet-10T | LP | 0.0014: 80.35; 0.0018: 80.59; 0.0025: 81.03; **0.0034: 81.20** |
| ResNet-10T | FT | 3.7e-05: 80.90; **5.9e-05: 81.20**; 9.4e-05: 81.14; 0.00015: 81.12 |
| ResNet-18 | LP | 0.0014: 81.96; **0.0018: 81.99**; 0.0025: 81.88; 0.0034: 81.70 |
| ResNet-18 | FT | 3.7e-05: 83.79; 5.9e-05: 83.60; **9.4e-05: 84.06**; 0.00015: 83.77 |
| ResNet-50 | LP | **0.0007: 85.86**; 0.0009: 85.47; 0.00125: 85.21; 0.0017: 85.01 |
| ResNet-50 | FT | **1.85e-05: 87.89**; 2.95e-05: 87.87; 4.7e-05: 87.45; 7.5e-05: 86.97 |
| ResNet-101 | LP | **0.0007: 86.91**; 0.0009: 86.78; 0.00125: 86.58; 0.0017: 86.28 |
| ResNet-101 | FT | **1.85e-05: 88.52**; 2.95e-05: 88.28; 4.7e-05: 88.11; 7.5e-05: 87.45 |
| ResNet-152 | LP | **0.0007: 87.98**; 0.0009: 87.80; 0.00125: 87.65; 0.0017: 87.37 |
| ResNet-152 | FT | 1.85e-05: 89.35; **2.95e-05: 89.37**; 4.7e-05: 88.93; 7.5e-05: 88.39 |
| ResNet-200D | LP | 0.0007: 90.59; 0.0009: 90.66; 0.00125: 90.66; **0.0017: 90.70** |
| ResNet-200D | FT | 1.85e-05: 91.59; **2.95e-05: 91.79**; 4.7e-05: 91.53; 7.5e-05: 91.40 |
<!-- END lpft_grid -->

## 4. Results

Differences are method minus the temperature-scaled base, in percentage points (AURC × 100, NLL
as is). A `*` marks a paired-bootstrap 95% interval that excludes 0. The figures are in
`results/figures/` (one column per dataset, one row per base, as in `[P Fig. 3-6]`; all metrics per
base in `appendix_<base>.png`, as in `[P App. G]`) and in `results/<dataset>/figures/` (differences to the base).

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

On ImageNet, the learned-weight Duo improves every uncertainty and selective-classification metric
at every balance, while its accuracy barely moves:

- **AUROC and AURC.** AUROC rises by 1.10 to 1.98 points with ConvNeXt-B and by 0.58 to 0.95
  with the ViT. AURC (× 100) falls by 0.30 to 0.83. All 24 intervals exclude 0.
- **SAC@98.** With ConvNeXt-B it rises by 33.7 to 41.4 points, from a base of only 8.96% (section
  6). With the ViT it rises by 1.4 to 5.3 points, from a base of 50.0%; the ResNet-10T pair is not
  significant.
- **Calibration.** NLL falls significantly in every pair. ECE falls in 11 of 12 pairs,
  significantly in 10; with ViT + ResNet-200D it rises significantly, by 0.27.
- **Accuracy.**
  - Up to ResNet-50, accuracy falls slightly (-0.18 to -0.01 points). The drop is significant for
    the three smallest sidekicks with ConvNeXt-B and the two smallest with the ViT.
  - With ResNet-101 and ResNet-152 the change is below 0.1 point and not significant.
  - Only ResNet-200D raises accuracy significantly, by +0.50 and +0.41.
- **Unweighted Duo.** Except with ResNet-200D, it loses 0.8 to 2.1 points of accuracy. With
  ResNet-200D it gains +0.33 for ConvNeXt-B and changes by -0.01 for the ViT.
- **UQ-only Duo.** It keeps the base prediction, yet its AUROC gain is a median 0.96 of the Duo's.
  Its AURC and SAC@98 gains match the Duo's to within 0.03 and 0.01 points.
- **Learned weights.** T_large / T_small is 4.1-6.0 for ResNet-10T and ResNet-18 and falls to 1.7
  (ConvNeXt-B) and 2.5 (ViT) with ResNet-200D (`results/figures/fig10_weight_ratio.png`).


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

ImageNet V2, evaluated with the ImageNet fits, shows the same pattern with larger uncertainty gains:

- **AUROC and AURC.** AUROC rises by 0.38 to 2.27 points, significantly in 10 of 12 pairs. AURC
  falls by 0.65 to 2.06, all significant.
- **SAC@98.** Both bases reach 98% selective accuracy on only about 0.1% of V2. The Duos raise this
  to 9-26% for every sidekick except ResNet-200D (+0.1 and +1.1, not significant); ResNet-200D's
  own SAC@98 on V2 is also 0.1%.
- **Calibration.** ECE falls by 0.4 to 2.4 points, significantly in 11 of 12 pairs, more than on
  ImageNet. Under the shift, the ImageNet temperatures leave the bases miscalibrated (ECE 9.6% and
  7.3%), and the Duo corrects part of it. For the ViT, the ImageNet temperature raises ECE on V2
  from 2.7% (raw logits) to 7.3%.
- **Accuracy.** Changes stay within ±0.16 points and are not significant, except +0.33 with
  ResNet-152 (ConvNeXt-B) and +0.81 and +0.65 with ResNet-200D.
- **Unweighted Duo.** It loses 0.8 to 2.7 points, except with ResNet-200D (+0.65 and -0.13).


### 4.3 Caltech 256 (4,591 test images)

<!-- BEGIN singles_caltech256 -->
| Model | GFLOPs | T | Acc % | AUROC % | AURC x100 | SAC@98 % | NLL | Brier x1e5 | ECE % | ECE % (raw) | NLL (raw) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ConvNeXt-B | 15.38 | 1.035 | 92.31 | 94.26 | 0.79 | 87.4 | 0.269 | 42.3 | 1.28 | 1.22 | 0.269 |
| ViT-B/16 CLIP | 17.58 | 1.012 | 94.88 | 95.13 | 0.40 | 93.0 | 0.195 | 30.2 | 1.04 | 1.04 | 0.195 |
| ResNet-10T | 1.10 | 1.176 | 79.92 | 90.62 | 4.23 | 59.4 | 0.807 | 107.4 | 1.37 | 3.38 | 0.827 |
| ResNet-18 | 1.82 | 0.986 | 83.47 | 91.27 | 3.03 | 65.0 | 0.650 | 90.7 | 1.11 | 1.07 | 0.650 |
| ResNet-50 | 4.11 | 1.092 | 86.93 | 92.32 | 2.00 | 72.4 | 0.493 | 72.1 | 1.34 | 2.01 | 0.497 |
| ResNet-101 | 7.83 | 1.082 | 87.91 | 92.90 | 1.70 | 76.6 | 0.457 | 66.4 | 1.11 | 2.28 | 0.462 |
| ResNet-152 | 11.56 | 1.105 | 88.83 | 92.95 | 1.51 | 77.2 | 0.418 | 62.1 | 0.80 | 1.98 | 0.422 |
| ResNet-200D | 15.31 | 1.165 | 91.00 | 93.86 | 1.02 | 84.1 | 0.336 | 50.3 | 1.39 | 2.80 | 0.348 |
<!-- END singles_caltech256 -->

Base ConvNeXt-B:

<!-- BEGIN pairs_caltech256_convnext_base -->
| Sidekick | Balance | T_large / T_small | Duo dAcc | Duo dAUROC | Duo dAURC | Duo dSAC | Duo dNLL | Duo dECE | Unweighted dAcc | UQ-only dAUROC | UQ-only dAURC | UQ-only dSAC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-10T | 0.072 | 0.822 / 0.178 | +0.39* | -0.36 | -0.03 | +0.0 | -0.007* | -0.11 | -0.98* | +0.20 | -0.02 | +0.0 |
| ResNet-18 | 0.118 | 0.794 / 0.233 | +0.39* | -0.01 | -0.05* | +0.9 | -0.016* | -0.35 | +0.04 | +0.53* | -0.04* | +0.9 |
| ResNet-50 | 0.267 | 0.750 / 0.244 | +0.41* | +0.00 | -0.06* | +0.3 | -0.016* | -0.05 | +0.33 | +0.50* | -0.04* | +0.3 |
| ResNet-101 | 0.509 | 0.711 / 0.298 | +0.50* | +0.27 | -0.09* | +0.4 | -0.020* | +0.20 | +0.20 | +0.81* | -0.07* | +0.3 |
| ResNet-152 | 0.751 | 0.707 / 0.283 | +0.98* | -0.24 | -0.12* | +1.2* | -0.028* | +0.11 | +0.61* | +1.00* | -0.09* | +1.2* |
| ResNet-200D | 0.995 | 0.609 / 0.345 | +1.05* | -0.05 | -0.14* | +1.2* | -0.029* | -0.06 | +1.09* | +1.26* | -0.11* | +1.2* |
<!-- END pairs_caltech256_convnext_base -->

Base ViT-B/16 CLIP:

<!-- BEGIN pairs_caltech256_vit_b16_clip -->
| Sidekick | Balance | T_large / T_small | Duo dAcc | Duo dAUROC | Duo dAURC | Duo dSAC | Duo dNLL | Duo dECE | Unweighted dAcc | UQ-only dAUROC | UQ-only dAURC | UQ-only dSAC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-10T | 0.063 | 0.837 / 0.189 | -0.07 | +0.12 | -0.00 | -0.2 | -0.004 | +0.09 | -1.42* | +0.03 | -0.00 | -0.3 |
| ResNet-18 | 0.103 | 0.812 / 0.257 | -0.07 | +0.43 | -0.02 | +0.1 | -0.012* | +0.10 | -0.96* | +0.34 | -0.02* | +0.2 |
| ResNet-50 | 0.234 | 0.771 / 0.268 | -0.11 | +0.61* | -0.03* | -0.3 | -0.015* | +0.18 | -0.52* | +0.51* | -0.03* | -0.4 |
| ResNet-101 | 0.445 | 0.748 / 0.303 | -0.02 | +0.48 | -0.03* | -0.0 | -0.015* | +0.25 | -0.52* | +0.48* | -0.03* | -0.1 |
| ResNet-152 | 0.657 | 0.756 / 0.272 | +0.02 | +0.64* | -0.04* | +0.3 | -0.020* | -0.11 | -0.28 | +0.67* | -0.04* | +0.2 |
| ResNet-200D | 0.871 | 0.707 / 0.285 | +0.15 | +0.67* | -0.05* | +1.1* | -0.022* | -0.18 | -0.30 | +0.82* | -0.05* | +0.9* |
<!-- END pairs_caltech256_vit_b16_clip -->

On Caltech 256 the two base models behave differently:

- **Accuracy.** With ConvNeXt-B, it rises significantly with every sidekick, by 0.39 to 1.05 points.
  With the ViT, it changes by -0.11 to +0.15, never significantly.
- **AURC.** It falls in all 12 pairs, by up to 0.14, significantly in 9.
- **AUROC.** With ConvNeXt-B, the Duo changes it by -0.36 to +0.27, never significantly, while the
  UQ-only Duo raises it by 0.20 to 1.26. With the ViT, the Duo raises it by 0.12 to 0.67,
  significantly in 3 of 6 pairs.
- **SAC@98.** It changes by -0.3 to +1.2 points, significantly only with ResNet-200D (both bases) and
  with ResNet-152 (ConvNeXt-B).
- **Calibration.** NLL falls in all 12 pairs, significantly in 11. ECE changes by at most 0.35
  points, never significantly.
- **Unweighted Duo.** With ResNet-10T it loses 0.98 (ConvNeXt-B) and 1.42 points (ViT) of accuracy. With
  ConvNeXt-B it gains significantly with ResNet-152 and ResNet-200D.


## 5. Claim-by-claim comparison

The checks and their thresholds were fixed in `docs/claim-checks.md` (commit `b880911`) before any
test metric existed.

<!-- BEGIN claims -->
| Claim | ImageNet | ImageNet V2 | Caltech 256 | Overall |
|---|---|---|---|---|
| C1 | fails | fails | fails | fails |
| C2 | holds | holds | differs (significant gain) | partly |
| C3 | holds | holds | holds | holds |
| C4 | holds | (same fits as ImageNet) | holds | holds |
| C5 | holds | holds | fails | partly |
| C6 | holds | holds | mostly | mostly |
| C7 | holds | fails | holds | partly |
| C8 | holds | holds | mostly | mostly |
| C9 | holds | holds | holds | holds |
| C10 | mostly | mostly | fails | partly |
| C11 | holds | holds | holds | holds |
| C12 | holds | holds | holds | holds |
| C13 | fails | fails | fails | fails |
| C14 | mostly | holds | holds | mostly |
| C15 | holds | holds | holds | holds |
<!-- END claims -->

Details:

<!-- BEGIN claims_details -->
- C1 ImageNet: fails. 4/10 better, 2 significantly; median diff -0.03 pp
- C1 ImageNet V2: fails. 5/10 better, 3 significantly; median diff +0.00 pp
- C1 Caltech 256: fails. 7/10 better, 5 significantly; median diff +0.27 pp
- C2 ImageNet: holds. convnext_base+resnet10t -0.18 pp [-0.28, -0.08]; vit_b16_clip+resnet10t -0.12 pp [-0.22, -0.02]
- C2 ImageNet V2: holds. convnext_base+resnet10t -0.11 pp [-0.36, +0.15]; vit_b16_clip+resnet10t -0.05 pp [-0.32, +0.22]
- C2 Caltech 256: differs (significant gain). convnext_base+resnet10t +0.39 pp [+0.07, +0.72]; vit_b16_clip+resnet10t -0.07 pp [-0.37, +0.22]
- C3 ImageNet: holds. convnext_base+resnet10t -1.50 pp [-1.68, -1.31]; vit_b16_clip+resnet10t -1.29 pp [-1.49, -1.11]
- C3 ImageNet V2: holds. convnext_base+resnet10t -1.70 pp [-2.17, -1.24]; vit_b16_clip+resnet10t -2.05 pp [-2.50, -1.57]
- C3 Caltech 256: holds. convnext_base+resnet10t -0.98 pp [-1.59, -0.35]; vit_b16_clip+resnet10t -1.42 pp [-1.96, -0.89]
- C4 ImageNet: holds. convnext_base: ratio at smallest balance 4.11, Spearman rho -0.94, ratios 4.11, 5.34, 3.62, 3.48, 3.39, 1.69; vit_b16_clip: ratio at smallest balance 4.35, Spearman rho -0.94, ratios 4.35, 6.03, 4.02, 3.92, 3.82, 2.51
- C4 Caltech 256: holds. convnext_base: ratio at smallest balance 4.63, Spearman rho -0.94, ratios 4.63, 3.40, 3.07, 2.39, 2.49, 1.76; vit_b16_clip: ratio at smallest balance 4.44, Spearman rho -0.83, ratios 4.44, 3.16, 2.88, 2.47, 2.77, 2.49; largest ratio 4.63 (paper, Caltech: up to 7x)
- C5 ImageNet: holds. 12/12 better, 12 significantly
- C5 ImageNet V2: holds. 12/12 better, 10 significantly
- C5 Caltech 256: fails. 8/12 better, 3 significantly
- C6 ImageNet: holds. 12/12 significantly better, 12 better; median UQ-only/Duo AUROC gain 0.96
- C6 ImageNet V2: holds. 11/12 significantly better, 12 better; median UQ-only/Duo AUROC gain 0.93
- C6 Caltech 256: mostly. 9/12 significantly better, 12 better; median UQ-only/Duo AUROC gain 1.03
- C7 ImageNet: holds. median abs diff 0.53 pp; base ECE convnext_base 3.73%, vit_b16_clip 2.40%
- C7 ImageNet V2: fails. median abs diff 1.65 pp; base ECE convnext_base 9.60%, vit_b16_clip 7.33%
- C7 Caltech 256: holds. median abs diff 0.11 pp; base ECE convnext_base 1.28%, vit_b16_clip 1.04%
- C8 ImageNet: holds. 10/10 significantly better, 10 better
- C8 ImageNet V2: holds. 10/10 significantly better, 10 better
- C8 Caltech 256: mostly. 9/10 significantly better, 10 better
- C9 ImageNet: holds. 10/10 significantly better, 10 better
- C9 ImageNet V2: holds. 10/10 significantly better, 10 better
- C9 Caltech 256: holds. 10/10 significantly better, 10 better
- C10 ImageNet: mostly. 11/12 significantly better, 12 better; 0 n/a (both 0)
- C10 ImageNet V2: mostly. 10/12 significantly better, 12 better; 0 n/a (both 0)
- C10 Caltech 256: fails. 3/12 significantly better, 9 better; 0 n/a (both 0)
- C11 ImageNet: holds. 12/12 within 1 pp; UQ-only minus Duo from -0.00 to +0.00 pp
- C11 ImageNet V2: holds. 12/12 within 1 pp; UQ-only minus Duo from +0.00 to +0.00 pp
- C11 Caltech 256: holds. 12/12 within 1 pp; UQ-only minus Duo from -0.20 to +0.09 pp
- C12 ImageNet: holds. 10/10 better on both; NLL better 10, Brier better 10
- C12 ImageNet V2: holds. 10/10 better on both; NLL better 10, Brier better 10
- C12 Caltech 256: holds. 10/10 better on both; NLL better 10, Brier better 10
- C13 ImageNet: fails. 12/16 pair-metric cases significantly better (4 pairs in [0.10, 0.30])
- C13 ImageNet V2: fails. 12/16 pair-metric cases significantly better (4 pairs in [0.10, 0.30])
- C13 Caltech 256: fails. 6/16 pair-metric cases significantly better (4 pairs in [0.10, 0.30])
- C14 ImageNet: mostly. 5/72 significantly worse (6.9%): convnext_base+resnet10t acc, convnext_base+resnet18 acc, convnext_base+resnet50 acc, vit_b16_clip+resnet10t acc, vit_b16_clip+resnet18 acc
- C14 ImageNet V2: holds. 0/72 significantly worse (0.0%)
- C14 Caltech 256: holds. 0/72 significantly worse (0.0%)
- C15 ImageNet: holds. Pearson r +0.97, Spearman rho +1.00 over 8 models
- C15 ImageNet V2: holds. Pearson r +0.97, Spearman rho +1.00 over 8 models
- C15 Caltech 256: holds. Pearson r +0.96, Spearman rho +1.00 over 8 models
<!-- END claims_details -->

Caltech 256 changes five overall verdicts compared with ImageNet and V2 alone: C2, C5 and C10 become
"partly", and C6 and C8 become "mostly". C2 differs in the Duo's favour: ConvNeXt-B + ResNet-10T gains
accuracy where the paper reports none.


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
| Caltech 256 | ConvNeXt-B | acc | x100 | 92.31 | 93.5 | -1.19 |
| Caltech 256 | ConvNeXt-B | nll | x10 | 2.69 | 2.55 | +0.14 |
| Caltech 256 | ConvNeXt-B | ece | x100 | 1.28 | 1 | +0.28 |
| Caltech 256 | ConvNeXt-B | brier | x1e5 | 42.29 | 37.5 | +4.79 |
| Caltech 256 | ConvNeXt-B | auroc | x100 | 94.26 | 93.8 | +0.46 |
| Caltech 256 | ConvNeXt-B | aurc | x100 | 0.79 | 0.7 | +0.09 |
| Caltech 256 | ConvNeXt-B | sac98 | x100 | 87.43 | 88.9 | -1.47 |
| Caltech 256 | ViT-B/16 CLIP | acc | x100 | 94.88 | 95.3 | -0.42 |
| Caltech 256 | ViT-B/16 CLIP | nll | x10 | 1.95 | 2.07 | -0.12 |
| Caltech 256 | ViT-B/16 CLIP | ece | x100 | 1.04 | 1.15 | -0.11 |
| Caltech 256 | ViT-B/16 CLIP | brier | x1e5 | 30.20 | 27.3 | +2.90 |
| Caltech 256 | ViT-B/16 CLIP | auroc | x100 | 95.13 | 93.1 | +2.03 |
| Caltech 256 | ViT-B/16 CLIP | aurc | x100 | 0.40 | 0.54 | -0.14 |
| Caltech 256 | ViT-B/16 CLIP | sac98 | x100 | 92.99 | 94.8 | -1.81 |
<!-- END base_reference -->

ConvNeXt-B matches the paper within 0.2 on every metric except SAC@98 on ImageNet: 8.96 here
against about 17. Its temperature-scaled selective accuracy hovers around 98% at low coverage:

- It first drops below 98% at 0.52% coverage.
- It is back at 98.0% at 8.96%.
- From there it stays just below 98% (97.94% at 10%, 97.75% at 20%).

A plain numpy recomputation from the saved logits gives the same values. So for this model,
SAC@98 moves with small changes in ranking. Over the ten other calibration splits of G13 (each
evaluated on its own complement), the base's SAC@98 ranges from 9.0% to 16.1% (SD 2.7 points). The
ViT's stays at 49-50%. The rule matters as well (G6, section 7).

The ViT is 0.6-0.7 points lower in accuracy. Every LAION-2B candidate was at least 1 point below the
paper's 86.2 on the calibration split, but the runner-up reaches the paper's value on the test
split (G9 in section 7).

On Caltech 256, both bases are less accurate than the paper's (-1.19 and -0.42), and the ViT has a
clearly higher AUROC (+2.03). These models were fine-tuned by us, on another random split.

**Correction (2026-12-23).** The paper's AURC of 0.70 for ConvNeXt-B on Caltech 256 was misread. The axis labels
of that plot are rounded to one decimal, and measuring the plot in the PDF gives about 0.65, so the
difference is about +0.13 instead of +0.09. For the ViT, the rounded labels allow either 0.54 or 0.47.


## 7. Gaps and their measured effects

The largest change of each test metric over the 12 pairs and the methods, when a gap default is
replaced by its alternative (`docs/paper-gaps.md`):

ImageNet:

<!-- BEGIN sensitivity_imagenet -->
| Gap | Variant | Metric | Largest abs. change | Mean change | Cases |
|---|---|---|---|---|---|
| G1 | Adam | T_large | 0.000 | -0.000 | 12 |
| G1 | Adam | T_small | 0.000 | +0.000 | 12 |
| G1 | Adam | Acc % | 0.000 | +0.000 | 12 |
| G1 | Adam | AURC x100 | 0.000 | +0.000 | 12 |
| G1 | Adam | AUROC % | 0.000 | -0.000 | 12 |
| G1 | Adam | Brier x1e5 | 0.000 | +0.000 | 12 |
| G1 | Adam | ECE % | 0.000 | +0.000 | 12 |
| G1 | Adam | NLL | 0.000 | -0.000 | 12 |
| G1 | Adam | SAC@98 % | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | T_large | 0.000 | -0.000 | 12 |
| G1 | init (0.5, 0.5) | T_small | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | Acc % | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | AURC x100 | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | AUROC % | 0.000 | -0.000 | 12 |
| G1 | init (0.5, 0.5) | Brier x1e5 | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | ECE % | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | NLL | 0.000 | -0.000 | 12 |
| G1 | init (0.5, 0.5) | SAC@98 % | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | T_large | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | T_small | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | Acc % | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | AURC x100 | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | AUROC % | 0.000 | -0.000 | 12 |
| G1 | init (2, 0) | Brier x1e5 | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | ECE % | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | NLL | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | SAC@98 % | 0.000 | +0.000 | 12 |
| G2 | calibrated inputs | Acc % | 0.760 | +0.371 | 12 |
| G2 | calibrated inputs | AURC x100 | 0.709 | -0.286 | 12 |
| G2 | calibrated inputs | AUROC % | 2.905 | +0.683 | 12 |
| G2 | calibrated inputs | Brier x1e5 | 3.927 | -1.103 | 12 |
| G2 | calibrated inputs | ECE % | 12.825 | -2.018 | 12 |
| G2 | calibrated inputs | NLL | 0.153 | -0.044 | 12 |
| G2 | calibrated inputs | SAC@98 % | 10.568 | +3.736 | 12 |
| G3 | 10 bins | ECE % | 0.258 | -0.018 | 48 |
| G3 | 20 bins | ECE % | 0.082 | +0.008 | 48 |
| G5 | float32 1-p, random tie-breaking (5 seeds) | AURC x100 | 0.000 | +0.000 | 48 |
| G5 | float32 1-p, random tie-breaking (5 seeds) | SAC@98 % | 0.000 | +0.000 | 48 |
| G5 | float32 1-p, tie groups at boundaries | AURC x100 | 0.000 | +0.000 | 48 |
| G5 | float32 1-p, ties in sample order | AURC x100 | 0.000 | +0.000 | 48 |
| G5 | float32 1-p, ties in sample order | AUROC % | 0.000 | -0.000 | 48 |
| G5 | float32 1-p, ties in sample order | SAC@98 % | 0.000 | +0.000 | 48 |
| G6 | 1% coverage grid | SAC@98 % | 0.958 | -0.484 | 48 |
| G6 | accuracy required at every lower coverage | SAC@98 % | 49.893 | -8.108 | 48 |
<!-- END sensitivity_imagenet -->

ImageNet V2:

<!-- BEGIN sensitivity_imagenetv2 -->
| Gap | Variant | Metric | Largest abs. change | Mean change | Cases |
|---|---|---|---|---|---|
| G1 | Adam | T_large | 0.000 | -0.000 | 12 |
| G1 | Adam | T_small | 0.000 | +0.000 | 12 |
| G1 | Adam | Acc % | 0.000 | +0.000 | 12 |
| G1 | Adam | AURC x100 | 0.000 | +0.000 | 12 |
| G1 | Adam | AUROC % | 0.000 | +0.000 | 12 |
| G1 | Adam | Brier x1e5 | 0.000 | +0.000 | 12 |
| G1 | Adam | ECE % | 0.000 | +0.000 | 12 |
| G1 | Adam | NLL | 0.000 | +0.000 | 12 |
| G1 | Adam | SAC@98 % | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | T_large | 0.000 | -0.000 | 12 |
| G1 | init (0.5, 0.5) | T_small | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | Acc % | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | AURC x100 | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | AUROC % | 0.000 | -0.000 | 12 |
| G1 | init (0.5, 0.5) | Brier x1e5 | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | ECE % | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | NLL | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | SAC@98 % | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | T_large | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | T_small | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | Acc % | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | AURC x100 | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | AUROC % | 0.000 | -0.000 | 12 |
| G1 | init (2, 0) | Brier x1e5 | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | ECE % | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | NLL | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | SAC@98 % | 0.000 | +0.000 | 12 |
| G2 | calibrated inputs | Acc % | 1.080 | +0.485 | 12 |
| G2 | calibrated inputs | AURC x100 | 0.861 | -0.429 | 12 |
| G2 | calibrated inputs | AUROC % | 2.153 | +0.516 | 12 |
| G2 | calibrated inputs | Brier x1e5 | 3.093 | -0.905 | 12 |
| G2 | calibrated inputs | ECE % | 9.947 | -0.432 | 12 |
| G2 | calibrated inputs | NLL | 0.139 | -0.043 | 12 |
| G2 | calibrated inputs | SAC@98 % | 8.940 | +1.413 | 12 |
| G3 | 10 bins | ECE % | 0.251 | -0.027 | 48 |
| G3 | 20 bins | ECE % | 0.423 | +0.035 | 48 |
| G5 | float32 1-p, random tie-breaking (5 seeds) | AURC x100 | 0.000 | -0.000 | 48 |
| G5 | float32 1-p, random tie-breaking (5 seeds) | SAC@98 % | 0.000 | +0.000 | 48 |
| G5 | float32 1-p, tie groups at boundaries | AURC x100 | 0.000 | -0.000 | 48 |
| G5 | float32 1-p, ties in sample order | AURC x100 | 0.000 | -0.000 | 48 |
| G5 | float32 1-p, ties in sample order | AUROC % | 0.000 | +0.000 | 48 |
| G5 | float32 1-p, ties in sample order | SAC@98 % | 0.000 | +0.000 | 48 |
| G6 | 1% coverage grid | SAC@98 % | 1.570 | -0.341 | 48 |
| G6 | accuracy required at every lower coverage | SAC@98 % | 18.590 | -2.711 | 48 |
<!-- END sensitivity_imagenetv2 -->

Caltech 256:

<!-- BEGIN sensitivity_caltech256 -->
| Gap | Variant | Metric | Largest abs. change | Mean change | Cases |
|---|---|---|---|---|---|
| G1 | Adam | T_large | 0.000 | -0.000 | 12 |
| G1 | Adam | T_small | 0.000 | +0.000 | 12 |
| G1 | Adam | Acc % | 0.000 | +0.000 | 12 |
| G1 | Adam | AURC x100 | 0.000 | +0.000 | 12 |
| G1 | Adam | AUROC % | 0.000 | +0.000 | 12 |
| G1 | Adam | Brier x1e5 | 0.000 | +0.000 | 12 |
| G1 | Adam | ECE % | 0.000 | +0.000 | 12 |
| G1 | Adam | NLL | 0.000 | +0.000 | 12 |
| G1 | Adam | SAC@98 % | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | T_large | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | T_small | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | Acc % | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | AURC x100 | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | AUROC % | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | Brier x1e5 | 0.000 | -0.000 | 12 |
| G1 | init (0.5, 0.5) | ECE % | 0.000 | +0.000 | 12 |
| G1 | init (0.5, 0.5) | NLL | 0.000 | -0.000 | 12 |
| G1 | init (0.5, 0.5) | SAC@98 % | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | T_large | 0.000 | -0.000 | 12 |
| G1 | init (2, 0) | T_small | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | Acc % | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | AURC x100 | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | AUROC % | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | Brier x1e5 | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | ECE % | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | NLL | 0.000 | +0.000 | 12 |
| G1 | init (2, 0) | SAC@98 % | 0.000 | +0.000 | 12 |
| G2 | calibrated inputs | Acc % | 0.196 | +0.038 | 12 |
| G2 | calibrated inputs | AURC x100 | 0.041 | -0.008 | 12 |
| G2 | calibrated inputs | AUROC % | 0.219 | +0.046 | 12 |
| G2 | calibrated inputs | Brier x1e5 | 1.312 | -0.347 | 12 |
| G2 | calibrated inputs | ECE % | 0.537 | -0.132 | 12 |
| G2 | calibrated inputs | NLL | 0.009 | -0.002 | 12 |
| G2 | calibrated inputs | SAC@98 % | 0.327 | +0.069 | 12 |
| G3 | 10 bins | ECE % | 0.469 | -0.126 | 48 |
| G3 | 20 bins | ECE % | 0.455 | +0.077 | 48 |
| G5 | float32 1-p, random tie-breaking (5 seeds) | AURC x100 | 0.000 | -0.000 | 48 |
| G5 | float32 1-p, random tie-breaking (5 seeds) | SAC@98 % | 0.000 | -0.000 | 48 |
| G5 | float32 1-p, tie groups at boundaries | AURC x100 | 0.000 | -0.000 | 48 |
| G5 | float32 1-p, ties in sample order | AURC x100 | 0.000 | -0.000 | 48 |
| G5 | float32 1-p, ties in sample order | AUROC % | 0.000 | +0.000 | 48 |
| G5 | float32 1-p, ties in sample order | SAC@98 % | 0.000 | +0.000 | 48 |
| G6 | 1% coverage grid | SAC@98 % | 0.986 | -0.581 | 48 |
| G6 | accuracy required at every lower coverage | SAC@98 % | 0.000 | +0.000 | 48 |
<!-- END sensitivity_caltech256 -->

What the gaps change, on the three datasets:

- **No measurable effect.**
  - **G1, fitting the Duo weights.** Other starting points and Adam reach the same weights to
    three decimals.
  - **G5, tie handling.** Ranking by float32 1 − p_max, under every tie rule, gives the same
    AUROC, AURC and SAC@98 as the stable score.
- **Small effect.**
  - **G3, ECE bins.** 10 or 20 bins change ECE by at most 0.47 point.
- **Large effect, so G2 and G6 matter.**
  - **G2, the Unweighted Duo's inputs.** Averaging temperature-scaled logits instead of raw ones
    changes its accuracy by up to about 1 point and its ECE by up to 13 points. The paper defines
    the Unweighted Duo only as T_large = T_small = 0.5 [P §3.1] and does not say whether the
    members are temperature-scaled first.
  - **G6, the SAC@98 rule.** Requiring 98% accuracy at every lower coverage (the first crossing)
    instead of taking the largest coverage that reaches 98% lowers SAC@98 by up to 50 points on
    ImageNet and 19 on V2, and changes nothing on Caltech 256. A 1% coverage grid changes it by at most 1.6 points.

G13, the choice of the 2,500 ImageNet calibration images: spread over 10 other uniform splits,
each fitted on its own calibration images and evaluated on the rest:

<!-- BEGIN g13 -->
| Method | Metric | Median SD over 10 splits | Largest SD | Pairs |
|---|---|---|---|---|
| duo | Acc % | 0.035 | 0.055 | 12 |
| duo | AUROC % | 0.037 | 0.055 | 12 |
| duo | AURC x100 | 0.013 | 0.018 | 12 |
| duo | SAC@98 % | 0.329 | 0.825 | 12 |
| duo_uq | Acc % | 0.027 | 0.027 | 12 |
| duo_uq | AUROC % | 0.048 | 0.083 | 12 |
| duo_uq | AURC x100 | 0.013 | 0.017 | 12 |
| duo_uq | SAC@98 % | 0.329 | 0.825 | 12 |
| duo_unweighted | Acc % | 0.030 | 0.034 | 12 |
| duo_unweighted | AUROC % | 0.043 | 0.051 | 12 |
| duo_unweighted | AURC x100 | 0.020 | 0.023 | 12 |
| duo_unweighted | SAC@98 % | 0.377 | 1.622 | 12 |
| base_ts | Acc % | 0.027 | 0.027 | 12 |
| base_ts | AUROC % | 0.030 | 0.033 | 12 |
| base_ts | AURC x100 | 0.012 | 0.014 | 12 |
| base_ts | SAC@98 % | 1.524 | 2.707 | 12 |
<!-- END g13 -->

The choice of calibration images hardly matters, except for SAC@98. Over ten other uniform splits
of 2,500 images:

- Accuracy and AUROC vary with a median standard deviation of 0.03-0.05 points, and AURC (× 100)
  with 0.01-0.02.
- SAC@98 has a median SD of 0.3-0.4 points for the Duos (largest 1.6).
- The ConvNeXt-B base's SAC@98 ranges from 9.0% to 16.1% (SD 2.7 points); the ViT's SD is 0.3.

Each split is evaluated on its own complement, so these spreads include test-set variation. The
stratified split and the 1% and 10% splits are in `results/imagenet/sensitivity.csv`.


G9, the runner-up ViT checkpoint:

<!-- BEGIN g9_imagenet -->
| Metric | Chosen base | Runner-up base | Mean Duo gain (chosen) | Mean Duo gain (runner-up) |
|---|---|---|---|---|
| Acc % | 85.51 | 86.25 | +0.048 | +0.048 |
| AUROC % | 86.60 | 86.38 | +0.733 | +0.793 |
| AURC x100 | 3.86 | 3.75 | -0.410 | -0.490 |
| SAC@98 % | 50.0 | 50.8 | +3.814 | +4.686 |
<!-- END g9_imagenet -->

<!-- BEGIN g9_imagenetv2 -->
| Metric | Chosen base | Runner-up base | Mean Duo gain (chosen) | Mean Duo gain (runner-up) |
|---|---|---|---|---|
| Acc % | 75.72 | 76.37 | +0.065 | +0.003 |
| AUROC % | 84.39 | 84.08 | +0.761 | +1.060 |
| AURC x100 | 8.68 | 8.58 | -0.902 | -1.054 |
| SAC@98 % | 0.1 | 0.0 | +19.128 | +18.917 |
<!-- END g9_imagenetv2 -->

**The G9 runner-up is closer to the paper.** On the test split, the runner-up checkpoint
`vit_base_patch16_clip_224.laion2b_ft_in12k_in1k` reaches 86.25% on ImageNet and 76.37% on V2. The
paper's figures show about 86.2 and 76.3. The chosen `laion2b_ft_in1k` reaches 85.51% and 75.72%.

- **On the other metrics**, the runner-up is also closer on ImageNet AUROC and AURC (86.38 and
  3.75, against about 86.4 and 3.77). It is not closer on V2 AUROC (84.08 against about 84.3;
  chosen 84.39).
- **Why the rule picked the other one.** The G9 rule compared the two on the 2,500 calibration
  images, where they were one image apart (85.20% and 85.16%, standard error 0.7 points). So the
  rule could not separate them. The test results hint, without proving it, that the paper used
  the in12k variant.
- **The choice was not changed**, since that would mean choosing on test data after the fact.
  The Duo gains are similar with both checkpoints. Averaged over its six ImageNet pairs, the
  runner-up's Duo gains are +0.05 points of accuracy (the same as the chosen checkpoint), +0.79
  AUROC (chosen +0.73) and −0.49 AURC (chosen −0.41). Section 11 lists this for the group.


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

- **Caltech 256 may be under-tuned.** In 9 of 16 searches, the best learning rate is the lowest or highest
  value of its grid, so a better one may lie outside it (`docs/results-review.md`, section 4). The
  effect of G16 and G17 on the results was not measured.
- **A partial LP-FT run by the LLM.** Before that message, the LLM's GPU queue had started the full
  ResNet-18 search. Its Python process could not be stopped from this session (section 10). The
  partial run was moved to `artifacts/llm_partial_runs/` and is used for nothing.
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
- **Denied queries.** Two queries that would have read system information were denied by Claude
  Code's permission classifier before they ran: a CPU-load query, and a search of process command
  lines for the LLM's own leftover training process. Nothing was read, and no other way was tried
  (`docs/llm-log.md`).

## 11. Decisions to review

Choices the paper leaves open that most affect the results; each has a row in
`docs/paper-gaps.md`.

1. **G9, the ViT checkpoint.** The rule chose `vit_base_patch16_clip_224.laion2b_ft_in1k`: 85.20%
   on the calibration split, against the paper's 86.2. The runner-up, `laion2b_ft_in12k_in1k`, was
   one image behind. On the test split, the runner-up matches the paper's accuracy (86.25% on
   ImageNet, 76.37% on V2), while the chosen checkpoint is 0.6-0.7 points lower. The Duo gains are
   similar with both (section 7). Switching now would be a choice made on test data, so the LLM
   kept the rule's choice. The group may decide otherwise: the runner-up's ImageNet and V2 logits
   already exist, but on Caltech it would need its own LP-FT run.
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
