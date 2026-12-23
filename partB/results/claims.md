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

Details:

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
