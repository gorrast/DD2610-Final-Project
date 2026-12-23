# Results review: the clean-room reproduction against the paper

Written by the LLM (Claude Opus 5.5) on 2026-12-06. It covers the final results committed by the group,
up to `0b624c7`:

- **Caltech 256.** The group ran all 8 LP-FT runs, the inference and the analysis.
- **ImageNet and ImageNet V2.** The group re-ran the fit and the evaluation.

The paper's values are read by eye off `[P Fig. 3]` and App. G (`[P Fig. 11]` for ViT-B, `[P Fig. 14]`
for ConvNeXt-B). They are accurate to about one grid step, and the pages were rendered with
`pymupdf` (SOURCES S17). Our numbers come from `results/<dataset>/{metrics,bootstrap}.csv`. A difference
is called **significant** when its paired-bootstrap 95% interval (1,000 resamples) excludes 0.
AURC is shown ×100, as in the paper.

> **Later changes (2026-12-23), made outside the isolation.** The paper's AURC for ConvNeXt-B on Caltech 256 is corrected
> from 0.70 to 0.65 in section 3; the reason is in `docs/reproduction-report.md`, section 6. Steps 3 and 4 of
> section 6 (refresh the report, clean the notebooks) are done.

## 1. Conclusions

1. **The uncertainty claims reproduce well on ImageNet and ImageNet V2.**
   - The Duo improves AUROC, AURC and SAC@98 for every sidekick, nearly always significantly.
   - The gains are about the size the paper shows for the same base models.
   - The UQ-only Duo keeps the base model's predictions and still gets almost all of the gain.
2. **The accuracy claims do not reproduce on ImageNet and V2.**
   - With balance up to 0.5 the Duo stays within about ±0.2 points of the base. Clear gains appear
     only with ResNet-152 and ResNet-200D.
   - The paper shows small but mostly positive gains (+0.1 to +0.5) from balance 0.1. For ViT-B
     they are positive even at balance 0.
3. **Caltech 256 is mixed, and partly the reverse of ImageNet.**
   - **ConvNeXt-B base.** Accuracy improves significantly with every sidekick (+0.39 to +1.05),
     more than in the paper. The learned-weight Duo's AUROC does not improve, but the paper's
     own ConvNeXt-B Caltech panel shows the same.
   - **ViT-B base.** The Duo brings no accuracy gain (−0.11 to +0.15, none significant). AUROC,
     AURC and SAC@98 gains are small, where the paper shows clear gains on all four.
   - **Base models.** Ours are weaker than the paper's in accuracy (−1.19 and −0.42) but stronger
     in AUROC for ViT-B (+2.0). That makes some differences hard to compare directly.
4. **The paper's other observations hold on every dataset.**
   - **Learned weights are needed.** Unweighted averaging hurts at small balance.
   - **The weight ratio** T_large/T_small falls as the balance grows.
   - **ECE** changes little (except on V2, where it improves).
   - **NLL and Brier** improve.
   - **Model size** correlates with accuracy.
   - **The Duo almost never harms:** 5 significant losses in 216 comparisons, all accuracy on
     ImageNet at low balance.
5. **The most likely cause of the weaker accuracy results is the sidekicks, not the method.**
   - Our 6 sidekicks are all ResNets: torchvision `IMAGENET1K_V1` weights plus two timm
     checkpoints (G7, a group decision). They are much weaker per FLOP than the many families the
     paper used (EfficientNet, RegNet, MNASNet, ShuffleNet, ConvNeXt, Swin and others,
     `[P App. A.1]`).
   - The clearest sign is the Unweighted Duo. On ImageNet it drops 1.1–1.3 points below the base at
     balance 0.25–0.5 (both bases), where the paper's drops only about 0.2–0.4. Equal weighting
     exposes the sidekick's weakness directly.
   - On Caltech, fine-tuning narrows the gap between sidekick and base for ConvNeXt-B (ResNet-200D:
     91.0% against 92.3%). That is the one setting where accuracy gains appear.
6. **The process held.** The method decisions are unchanged since the analysis was set up:
   - Each Caltech fit was committed before its evaluation (`be21487` → `4ef7e49`, `9c4ab93` → `8f3b32d`).
   - The fits of the first four models are identical inside the later 8-model fit.
   - The group's ImageNet re-run changed only metadata; every fitted value and metric is identical.
   - The sensitivity analyses barely move on Caltech: other initialisations and Adam give the same
     weights, and ECE bins, ties and SAC rules move metrics by under 1 point.

## 2. Claim verdicts

From `results/claims.md`. The thresholds were fixed in `docs/claim-checks.md` before any test metric
existed.

| Claim (paper) | ImageNet | ImageNet V2 | Caltech 256 | Overall |
|---|---|---|---|---|
| C1 accuracy gains once balance ≥ 0.10 (§5.1) | fails | fails | fails | fails |
| C2 smallest Duos: no gain, at most a minor drop (§5.1) | holds | holds | differs (significant gain) | partly |
| C3 Unweighted Duo below the base at the smallest balance (§5.1) | holds | holds | holds | holds |
| C4 T_large/T_small falls with balance (App. D) | holds | same fits | holds | holds |
| C5 Duo AUROC better for almost all pairs (§5.2) | holds | holds | fails | partly |
| C6 UQ-only Duo AUROC better (§5.2) | holds | holds | mostly | mostly |
| C7 little change in ECE (§5.2) | holds | fails | holds | partly |
| C8 Duo AURC better once balance ≥ 0.10 (§5.3) | holds | holds | mostly | mostly |
| C9 UQ-only Duo AURC better (§5.3) | holds | holds | holds | holds |
| C10 Duo SAC@98 better (§5.4) | mostly | mostly | fails | partly |
| C11 UQ-only SAC@98 matches the Duo (§5.4) | holds | holds | holds | holds |
| C12 NLL and Brier better (App. G) | holds | holds | holds | holds |
| C13 all four headline metrics significantly better at 10–30% extra FLOPs (Abstract) | fails | fails | fails | fails |
| C14 Duos almost never harm | mostly | holds | holds | mostly |
| C15 accuracy rises with model size (Fig. 2) | holds | holds | holds | holds |

What some verdicts mean:

- **C1 on Caltech** fails only because of the ViT-B pairs. All 6 ConvNeXt-B pairs improve
  significantly; 5 of the 10 pairs at balance ≥ 0.10 are significant.
- **C2 on Caltech** "differs" in the Duo's favour: ConvNeXt-B + ResNet-10T gains +0.39 points.
- **C7 on V2** fails in the Duo's favour: ECE falls by up to 2.4 points.
- **C10 on Caltech** fails because the intervals are wide. With 4,591 test images, 9 of 12 pairs
  improve but only 3 significantly.

## 3. Comparison with the paper's figures

Each cell gives the base value, then the range of Duo − base over our 6 sidekicks. The paper's range
covers its many more sidekicks, at all balances. "sig" counts our pairs whose interval excludes 0.

### ImageNet (47,500 test images; paper: 5% of the validation set for fitting)

| Base, metric | Paper: base → Duo − base | Ours: base → Duo − base |
|---|---|---|
| ConvNeXt-B accuracy | 84.1 → about −0.5 to +0.7, mixed below 0.1, mostly positive above | 84.09 → −0.18 to +0.50 (positive only with R200D; 4/6 sig, 3 of them drops) |
| ConvNeXt-B AUROC | 85.4 → about +0.6 to +1.7 | 85.24 → +1.10 to +1.98 (6/6 sig) |
| ConvNeXt-B AURC | 4.75 → about −0.35 to −0.8 | 4.73 → −0.50 to −0.83 (6/6 sig) |
| ConvNeXt-B SAC@98 | ≈17 → about +10 to +32 | 8.96 → +33.7 to +41.4 (6/6 sig) |
| ViT-B accuracy | 86.2 → about 0 to +0.4, nearly all positive | 85.51 → −0.12 to +0.41 (positive from R101; 3/6 sig, 2 of them drops) |
| ViT-B AUROC | 86.4 → about +0.4 to +1.0 | 86.60 → +0.58 to +0.95 (6/6 sig) |
| ViT-B AURC | 3.77 → about −0.2 to −0.5 | 3.86 → −0.30 to −0.52 (6/6 sig) |
| ViT-B SAC@98 | 52.5 → about +1 to +6 | 50.01 → +1.4 to +5.3 (5/6 sig) |
| Unweighted, balance 0.25–0.5 | about 0.2 to 0.4 below the base | 1.11 to 1.34 below the base (R50, R101) |

The uncertainty gains match the paper closely; accuracy and the Unweighted Duo do not.

ConvNeXt-B's base SAC@98 (8.96 against ≈17) is unstable: over ten other calibration splits it
ranges from 9.0 to 16.1 (`docs/reproduction-report.md` §6). Its large Duo gain partly reflects that
low starting point.

The ViT-B base is 0.7 points below the paper. The checkpoint chosen under G9 differs; the runner-up
checkpoint matches the paper's accuracy.

### ImageNet V2 (10,000 images; ImageNet fits)

| Base, metric | Paper | Ours |
|---|---|---|
| ConvNeXt-B accuracy | 73.6 → about −0.6 to +1.2 | 73.58 → −0.16 to +0.81 (2/6 sig) |
| ViT-B accuracy | 76.3 → about 0 to +1.0 | 75.72 → −0.15 to +0.65 (1/6 sig) |
| ConvNeXt-B AUROC | 82.6 → about +0.5 to +2.2 | 82.55 → +1.26 to +2.27 (6/6 sig) |
| ViT-B AUROC | 84.3 → about +0.3 to +1.0 | 84.39 → +0.38 to +1.15 (4/6 sig) |
| AURC, both bases | all below the base | ConvNeXt-B −1.30 to −2.06, ViT-B −0.65 to −1.14 (12/12 sig) |

V2 behaves like ImageNet, as in the paper.

### Caltech 256 (4,591 test images; fits on the 4,591-image validation split)

| Base, metric | Paper: base → Duo − base | Ours: base → Duo − base |
|---|---|---|
| ConvNeXt-B accuracy | 93.5 → about −0.1 to +0.8 | 92.31 → **+0.39 to +1.05 (6/6 sig)** |
| ConvNeXt-B AUROC, Duo | 93.8 → about −0.3 to +0.5, mixed | 94.26 → −0.36 to +0.27 (0/6 sig) |
| ConvNeXt-B AUROC, UQ-only | above the Duo, up to about +1.5 | +0.20 to +1.26 (5/6 sig) |
| ConvNeXt-B AURC | 0.65 (corrected) → about −0.02 to −0.13 | 0.79 → −0.03 to −0.14 (5/6 sig) |
| ConvNeXt-B SAC@98 | 88.9 → about +0.2 to +2.6, all positive | 87.43 → +0.02 to +1.22 (2/6 sig) |
| ViT-B accuracy | 95.3 → about +0.1 to +0.8, all positive | 94.88 → **−0.11 to +0.15 (0/6 sig)** |
| ViT-B AUROC | 93.1 → about +0.1 to +1.9 | 95.13 → +0.12 to +0.67 (3/6 sig) |
| ViT-B AURC | 0.54 → about −0.03 to −0.17 | 0.40 → −0.00 to −0.05 (4/6 sig) |
| ViT-B SAC@98 | 94.8 → about +0.2 to +1.3, all positive | 92.99 → −0.30 to +1.09 (1/6 sig) |
| T_large/T_small | up to about 7 (`[P App. D]`) | at most 4.63 (smallest sidekick, ResNet-10T) |

Three points matter on Caltech:

1. **The pattern for ConvNeXt-B matches the paper's.**
   - In both, the learned-weight Duo's AUROC is mixed around the base while the UQ-only Duo's is
     clearly higher.
   - When the Duo changes predictions, it fixes the easier errors. The errors left are harder to
     separate from correct predictions, so the ranking measure does not rise. The UQ-only Duo keeps
     the base's errors and only re-ranks them.
   - So our C5 failure for ConvNeXt-B on Caltech also shows in the paper's own figure. The paper's
     "almost all" wording in §5.2 does not cover this panel.
2. **ViT-B is where our Caltech results fall short of the paper.** Our ViT-B base already has much
   better uncertainty than the paper's (AUROC 95.13 against about 93.1; AURC 0.40 against 0.54). It
   leaves less to gain. Its accuracy (94.88%) is also 3.9 points above the best sidekick (ResNet-200D,
   91.00%), so the sidekicks have little to add.
3. **The base accuracies are below the paper's, by 1.19 (ConvNeXt-B) and 0.42 (ViT-B).** The tuning
   may explain part of this (section 4). Our split is also a different random 15%, and with 4,591
   images one standard error of accuracy is about 0.4 points.

## 4. Caltech fine-tuning: possible under-tuning

Best LP and FT learning rate per model, where each sits in its grid (`[USER 2026-12-02]`, G17), and
the epoch picked by validation accuracy:

| Model | LP lr (position) | LP val acc | FT lr (position) | FT epoch | FT val acc |
|---|---|---|---|---|---|
| ConvNeXt-B | 0.0018 (inside) | 91.53 | 2.7e-05 (**top**) | 9/16 | 93.07 |
| ViT-B/16 | 0.0014 (**bottom**) | 93.64 | 1.03e-05 (inside) | 13/16 | 94.92 |
| ResNet-10T | 0.0034 (**top**) | 81.20 | 5.9e-05 (inside) | 15/16 | 81.20 |
| ResNet-18 | 0.0018 (inside) | 81.99 | 9.4e-05 (inside) | 15/16 | 84.06 |
| ResNet-50 | 0.0007 (**bottom**) | 85.86 | 1.85e-05 (**bottom**) | 15/16 | 87.89 |
| ResNet-101 | 0.0007 (**bottom**) | 86.91 | 1.85e-05 (**bottom**) | 15/16 | 88.52 |
| ResNet-152 | 0.0007 (**bottom**) | 87.98 | 2.95e-05 (inside) | 16/16 | 89.37 |
| ResNet-200D | 0.0017 (**top**) | 90.70 | 2.95e-05 (inside) | 14/16 | 91.79 |

- **Grid edges.** In 9 of 16 searches the best rate is the top or bottom value of its grid. The
  optimum may lie outside it.
- **Late best epochs.** Most ResNets pick their best epoch at 14–16 of 16, so they may still be
  improving.
- **Weight decay.** The paper also searched weight decay over [1e-8, 1e-5] (`[P App. A.2]`); we
  fixed it at 1e-6.
- **ResNet-10T.** Fine-tuning gave no gain over the linear probe (both 81.20%, 3,728 of 4,591
  images).

None of this breaks the comparison: every pair uses the same models. But stronger sidekicks would
probably help the accuracy results (conclusion 5). ConvNeXt-B's base accuracy (−1.19 against the
paper) is the most likely to improve with a wider FT grid.

## 5. Limitations of this comparison

- **The paper's values are read by eye.** Its panels have no numeric labels; the ranges above are
  about ±1 grid step.
- **Far fewer sidekicks.** We have 6 ResNets per base where the paper has dozens from many families.
  So our 12 pairs per dataset cover fewer balances, and only one architecture family.
- **Different checkpoints.** The ViT-B checkpoint differs from the paper's (G9). ConvNeXt-B and the
  torchvision ResNets use the same weights the paper names or implies.
- **One run each.** One training seed per model and one random split. The bootstrap intervals cover
  test-set noise only, not training noise. On Caltech, a different seed could plausibly move a base
  model by a few tenths of a point.
- **Swin-V2-B and EfficientNet-V2-L** (two of the paper's four bases) and iWildCam were out of
  scope (`[USER 2026-12-02]`).

## 6. Suggested next steps for the group

1. **Stronger sidekicks.** To test whether the sidekicks explain the accuracy gap, rerun ImageNet
   and V2 with torchvision's `IMAGENET1K_V2` ResNet weights (ResNet-50 80.9%, ResNet-101 81.9%,
   ResNet-152 82.3%). That needs only inference and the analysis; no training. Report it as a
   sensitivity analysis, since the main sidekick list is a fixed group decision.
2. **Caltech tuning.** If time allows, widen the FT grid for ConvNeXt-B upwards and the grids of
   ResNet-50 and -101 downwards.
3. **Refresh the main report.** Run `python -m duos report` so `docs/reproduction-report.md` fills its
   Caltech tables, and update its summary, which still says Caltech is pending.
4. **Clean the notebooks.** The committed notebooks in `notebooks/local_rtx3080/` hold outputs with
   absolute paths, against the placeholder rule in `CLAUDE.md`. `tests/test_placeholders.py` fails on
   them. Clear their outputs before pushing.
