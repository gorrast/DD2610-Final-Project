# Claim checks, fixed before any test metric

Written on 2026-12-02 and committed before `evaluate` ran on any dataset. At that point no test
metric existed: only calibration-split accuracies (G9, `check`) and Caltech validation scores.
The checks are coded in `duos/claims.py`, which reads `results/<dataset>/metrics.csv`,
`bootstrap.csv` and `fits.json` and writes `results/claims.csv` and `results/claims.md`. The
thresholds are gap G27: the paper reports single runs and no statistical test, so it gives no rule
for when a claim counts as reproduced. If these rules change after test metrics exist, the change is
logged with the verdicts before and after.

## Definitions

- **Difference.** For a pair (base b, sidekick s) and a method m, Δ = metric(m) − metric(b with
  temperature scaling), on the same test images. The interval is the paired-bootstrap 95% percentile
  interval (1,000 resamples, seed 0; G22).
- **Better / worse.** Higher is better for accuracy, AUROC and SAC@98. Lower is better for AURC,
  NLL, Brier and ECE. "Significantly better" means the whole interval is on the better side of 0;
  "significantly worse" means it is on the worse side.
- **Units.** Accuracy, AUROC, SAC@98 and ECE in percentage points (pp); AURC × 100.
- **Pairs.** Each dataset has 12 pairs: 2 bases × 6 sidekicks. The FLOPs balance is computed with
  fvcore at 224 × 224, using the dataset's head (G10).
- **Windows.**
  - "Balance ≥ 0.10": every pair except the two ResNet-10T pairs (`[P §5.1]` "after the FLOPs balance
    reaches 10%").
  - "Efficient window" 0.10 ≤ balance ≤ 0.30: the ResNet-18 and ResNet-50 pairs (`[P Abstract]` "∼10−20%
    more computation"; `[P App. F.2]` "0.1 < FB < 0.3").
- **Per-dataset verdicts.**
  - **holds**: the condition is met by the stated number of pairs.
  - **mostly**: it is met by at least 80% of the applicable pairs.
  - **fails**: otherwise.
- **Overall verdict.**
  - **holds**: every dataset holds.
  - **mostly**: every dataset holds or mostly holds.
  - **partly**: at least one dataset holds or mostly holds.
  - **fails**: no dataset does.
- **No-information rule.** A SAC@98 comparison where the base and the method both have 0 coverage
  carries no information. It is reported as n/a and left out of the counts.

## Checks

| ID | Claim (quote, location) | Pairs | Holds if | Mostly if |
|---|---|---|---|---|
| C1 | "after the FLOPs balance reaches 10% ... Duos provide consistent accuracy improvements across all datasets" `[P §5.1]` | balance ≥ 0.10 (10 per dataset) | Δacc(Duo) > 0 for every pair | ≥ 80% of pairs |
| C2 | "the smallest Duos do not provide an accuracy advantage, and occasionally produce minor performance drops" `[P §5.1]` | balance < 0.10 (2 per dataset) | for every pair, no significant gain and Δacc(Duo) ≥ −1 pp | — (otherwise reported as "differs", with the direction) |
| C3 | "Duos that equally average the flarge and fsmall predictions (Duo: Unweighted) significantly underperform flarge when the balance is near zero" `[P §5.1]` | the smallest-balance pair of each base (2 per dataset) | Δacc(Unweighted) significantly < 0 for both | Δacc(Unweighted) < 0 for both |
| C4 | "finding larger flarge weights when fsmall is smaller, with more even weights as balance increases" `[P §5.1]`; "With small FLOPs balances, flarge is weighted up to 7× more than fsmall. As the FLOPs balance increases, the weighting becomes more even." `[P Fig. 10]` | the 6 pairs of each base, on the fitted weights (ImageNet calibration, Caltech validation; V2 reuses ImageNet) | for both bases, T_large/T_small > 1 at the smallest balance and Spearman ρ(balance, T_large/T_small) < 0 | one of the two bases meets both conditions. The largest ratio on Caltech is reported against "up to 7×" with no threshold |
| C5 | "In almost all cases, Asymmetric Duos achieve higher AUROC than corresponding flarge models in isolation, even when using a negligible amount of additional computation" `[P Fig. 4]` | all 12 | ΔAUROC(Duo) > 0 for ≥ 11 of 12 | ≥ 80% (10 of 12) |
| C6 | "UQ Only Duos obtain significantly better AUROC score compared to their base models" `[P §5.2]`; "produces a comparable AUROC increase" `[P Fig. 4]` | all 12 | ΔAUROC(UQ-only) significantly > 0 for ≥ 11 of 12 | ΔAUROC(UQ-only) > 0 for ≥ 80%. Also reported: the median of ΔAUROC(UQ-only) / ΔAUROC(Duo) over pairs with ΔAUROC(Duo) > 0 |
| C7 | "Because we apply temperature scaling ..., the flarge models are largely calibrated to begin with, and so Asymmetric Duos provide little improvement" (ECE) `[P §5.2]` | all 12 | median of abs(ΔECE(Duo)) over the 12 pairs ≤ 1 pp | — (the base model's ECE is reported next to it) |
| C8 | "Duos significantly improve this metric [AURC] while adding as little as 10% additional computation" `[P Fig. 5]` | balance ≥ 0.10 | ΔAURC(Duo) significantly < 0 for every pair | ΔAURC(Duo) < 0 for ≥ 80% |
| C9 | "our UQ Only ablation confirms that these improvements cannot be solely attributed to increases in accuracy" (AURC) `[P Fig. 5]` | balance ≥ 0.10 | ΔAURC(UQ-only) significantly < 0 for ≥ 80% | ΔAURC(UQ-only) < 0 for ≥ 80% |
| C10 | "Duos achieve significantly higher coverages at all levels of computation" `[P Fig. 6]` | all 12, minus n/a | ΔSAC@98(Duo) significantly > 0 for every pair | ΔSAC@98(Duo) > 0 for ≥ 80% |
| C11 | "the UQ Only ablation almost always match our proposed method" (SAC@98) `[P §5.4]` | all 12, minus n/a | abs(SAC@98(UQ-only) − SAC@98(Duo)) ≤ 1 pp for ≥ 11 of 12 | ≥ 80% |
| C12 | "probabilistic measures of accuracy; namely Brier Score and negative log likelihood ... follow similar trends" `[P §5.1]` | balance ≥ 0.10 | ΔNLL(Duo) < 0 and ΔBrier(Duo) < 0 for every pair | both < 0 for ≥ 80% |
| C13 | "Asymmetric Duos significantly improve accuracy, uncertainty quantification, and selective classification metrics with only ∼10−20% more computation" `[P Abstract]` | efficient window (4 per dataset) | Duo significantly better on accuracy, AUROC, AURC and SAC@98 in all 16 pair × metric cases (minus n/a) | ≥ 80% of the cases |
| C14 | "the sidekick model almost never harms the performance of the larger model" `[P Abstract]` | all 12 | Duo significantly worse in ≤ 5% of the 72 pair × metric cases (accuracy, AUROC, AURC, SAC@98, NLL, Brier; minus n/a) | ≤ 10% |
| C15 | "Model Size Correlates with Accuracy. Performance improves with higher FLOPs" `[P Fig. 2]` | the 8 single models (raw logits) | Pearson r(log GFLOPs, accuracy) > 0 | — (r and Spearman ρ reported) |

## Not judged

- **Base-model numbers.** Our temperature-scaled bases are tabulated against the values read off
  `[P Fig. 11, Fig. 14]` (`duos/paper_reference.py`). These figure readings are approximate, and the
  numbers depend on G9 and on our fine-tuning, so no verdict is given.
- **Out of scope** `[USER 2026-12-02]`: claims about iWildCam, F1, soups, deep ensembles and
  throughput.
