# Learning-rate and weight-decay patterns (ResNet-18 · Caltech-256 · local RTX 3080)

A guide for choosing learning-rate (LR) and weight-decay (WD) ranges in later experiments. It is based on the first local sweep in `local_3080.ipynb` (section 4, `train/hp_tune.py`). All numbers come from `outputs/ray_results/*/progress.csv` and `params.json`, plus `outputs/checkpoints/caltech256/optimal_hyperparams_{lp,ff}.csv`.

## TL;DR

| Stage | Sweet spot | Starts to deteriorate | Suggested search range |
| --- | --- | --- | --- |
| Linear probe (LP), 8 epochs, constant LR | **2e-3 – 3e-3** | ~**3.8e-3** (mild: −0.85 pp) | `loguniform(1e-3, 5e-3)` |
| Full fine-tune (FT), 16 epochs, warmup + cosine | **8e-5 – 1.2e-4** | **between 1.2e-4 and 1.85e-4** | `loguniform(3e-5, 1.5e-4)` |
| Weight decay (FT) | no measurable effect in `1.7e-8 – 3e-6` | none seen | see [Weight decay](#weight-decay) |

**Rule of thumb:** if val accuracy at the epoch-3 report is *lower* than at epoch 0, the LR is too high for this backbone.

## Setup that produced these numbers

* Model: `resnet18` (torchvision `IMAGENET1K_V1`), 1 seed, batch size 128, AdamW, cross-entropy.
* LP: head only, **no scheduler**, 8 epochs, WD = 0, LR ~ `loguniform(1e-4, 1e-2)`, 4 trials.
* FT: starts from the best LP checkpoint. LinearLR warmup from 0.1×LR over 2 epochs, then cosine to 0 over 14 epochs. 16 epochs, LR ~ `loguniform(1e-6, 3e-4)`, WD ~ `loguniform(1e-8, 1e-5)`, 12 trials, ASHA (`grace_period=4`).
* Metric: top-1 val accuracy (4,591 images). `hp_tune.py` reports only at epoch indices 0, 3, 6, 9, 12, 15, so the curves below are coarse. Train loss is not logged because W&B is disabled.

## Linear probe

| LR | e0 | e3 | e6 | e7 (final) |
| --- | --- | --- | --- | --- |
| 1.36e-4 | 17.32 | 64.47 | 74.08 | 75.60 |
| **2.13e-3** (selected) | 74.86 | 79.42 | 79.53 | **79.68** |
| 2.90e-3 | 76.28 | 78.94 | 79.50 | 79.68 |
| 3.79e-3 | 74.28 | 78.54 | 78.85 | 78.83 |

* **Too low (≈1e-4):** the run is far from converged after 8 epochs and still climbing. Below ~1e-3 a trial is wasted.
* **Plateau at 2e-3 – 3e-3:** both reach the same final accuracy (79.68%).
* **Mild deterioration at 3.8e-3:** about 0.85 pp worse, flat from e6 to e7. Since there is no LR decay in LP, a large constant LR keeps the head noisy at the end.
* The range 4e-3 – 1e-2 was never sampled. We expect it to get worse, but we have not measured it.

## Full fine-tune

Trials sorted by LR. **Bold** marks the dip right after warmup reaches peak LR. "—" means ASHA stopped the trial.

| LR | WD | e0 | e3 | e6 | e9 | e12 | e15 (final) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.29e-6 | 1.7e-6 | 79.98 | 81.07 | 81.62 | — | — | — |
| 5.05e-6 | 4.8e-7 | 80.03 | 82.03 | 82.34 | 82.49 | 82.68 | 82.79 |
| 1.24e-5 | 3.0e-6 | 80.51 | 82.47 | 82.75 | — | — | — |
| 2.96e-5 | 2.1e-8 | 81.12 | 82.99 | 83.45 | 83.66 | 83.51 | 83.79 |
| 8.29e-5 | 7.1e-7 | 81.57 | 83.49 | 83.90 | 84.08 | 84.27 | 84.25 |
| 8.91e-5 | 4.3e-8 | 81.99 | 83.75 | 83.99 | 84.47 | 84.34 | 84.38 |
| 1.15e-4 | 1.8e-8 | 81.92 | 83.45 | 84.34 | 84.23 | 84.34 | 84.23 |
| **1.18e-4** (selected) | 5.9e-7 | 82.01 | 83.36 | 83.97 | 84.43 | 84.25 | **84.40** |
| 1.85e-4 | 4.0e-8 | 81.88 | **79.66** | 83.21 | 83.49 | 83.45 | 83.49 |
| 2.02e-4 | 1.7e-8 | 82.64 | **78.78** | 83.18 | — | — | — |
| 2.39e-4 | 2.0e-8 | 82.27 | **77.54** | 82.53 | — | — | — |
| 2.50e-4 | 1.3e-6 | 82.62 | **77.54** | 82.75 | — | — | — |

The LP starting point is 79.68% val accuracy.

### Where deterioration starts

* **≤ 1.18e-4:** accuracy rises steadily from e0 to e3 (+1.3 to +2.0 pp) and keeps climbing.
* **≥ 1.85e-4:** accuracy *drops* from e0 to e3, and the drop grows with LR:

  | LR | e0 → e3 change |
  | --- | --- |
  | 1.85e-4 | −2.2 pp |
  | 2.02e-4 | −3.9 pp |
  | 2.39e-4 | −4.7 pp |
  | 2.50e-4 | −5.1 pp |

  From 2.0e-4 upward, accuracy at e3 falls *below the LP starting point*: fine-tuning has damaged the pretrained features.
* **Timing:** the dip lines up with the end of warmup. LR is 0.1× peak in epoch 0, 0.55× in epoch 1, and full peak in epochs 2–3. Epoch 0 still looks good for high LRs (82.6%) because the LR is low there. **Do not judge a trial by its first report.**
* **Recovery is partial:** cosine decay brings these runs back to about 83%, but they never catch up. 1.85e-4, the only high-LR trial ASHA let finish, ends 0.9 pp below the best. ASHA stopped the other three at the e6 rung.
* **Threshold:** deterioration starts **between 1.2e-4 and 1.85e-4**. We have no samples in that gap; ~1.5e-4 is a reasonable safe ceiling.

### The low end

* Below ~1e-5 the model barely moves from the LP solution within 16 epochs (final 82.8% at 5e-6). ASHA stops most of these early anyway.
* 3e-5 is usable (83.8%) but about 0.6 pp below the sweet spot.
* The authors' range `loguniform(1e-6, 3e-4)` spends about 40% of its log-space below 1e-5 and about 10% above 1.5e-4. With 12 samples, that leaves only about 4 trials in the useful band, which matches what we saw.

## Weight decay

* The sampled WD values (1.7e-8 – 3e-6) show **no measurable effect**. Inside the good LR band, WD spans 1.8e-8 → 7.1e-7 (40×) while the final accuracy stays within 84.23 – 84.40%, which is within noise. Among the high-LR trials, the highest WD (1.3e-6 at 2.5e-4) behaves the same as the lowest.
* The reason: AdamW decays weights by `lr × wd` per step. Here that is about 1e-4 × 1e-6 = 1e-10 per step, roughly 1e-7 in total over 16 epochs (~2,700 steps). That is effectively no regularization.
* **Practical choice:**
  * For a faithful reproduction, keep the authors' range, knowing it is effectively WD ≈ 0 and only adds noise to the search.
  * For a smaller search, fix WD (for example to 0 or 1e-6) and spend all trials on LR.
  * To actually test WD, use typical AdamW values such as `loguniform(1e-4, 5e-2)`. **This is untested here.**

## Recommendations for future sweeps

1. **ResNet-18 / Caltech-256 FT:** LR `loguniform(3e-5, 1.5e-4)`. With a fixed budget, 6–8 trials in this band should be enough.
2. **LP:** LR `loguniform(1e-3, 5e-3)`. It is cheap; 3–4 trials are enough.
3. **Larger backbones (ResNet-50+, ConvNeXt-B, ViT-B):** we have **no data yet**. Larger and pretrained-transformer models usually tolerate lower peak LRs, so we expect the safe ceiling to move *down*. Start with a broad first sweep (for example `loguniform(5e-6, 2e-4)`) and use the epoch-3 dip as the diagnostic before narrowing.
4. **Batch size:** these numbers assume batch size 128. If the batch size changes (for example to fit VRAM on larger models), rescale the LR range, roughly linearly or with the square root, and re-check the threshold.
5. **Logging:** report every epoch, and log train loss, so the dip and its onset epoch can be located exactly. `hp_tune.py` currently reports every 3 epochs only and logs train loss only to W&B, which is disabled locally.

## Caveats

* One model, one dataset, **one seed**, 12 FT trials. Differences under about 0.3 pp (for example among the 8e-5 – 1.2e-4 trials) are within noise.
* All accuracies are on the **validation** split, which is also used for selection, so they are optimistic relative to test.
* The deterioration threshold depends on the schedule (2-epoch warmup from 0.1×, cosine over 14 epochs). A longer warmup would probably move it up.
