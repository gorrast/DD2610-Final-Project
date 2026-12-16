# Adaptive temperatures for Dynamic Duos (logit-only)

`dynamic_logit_only.py` learns per-image temperatures for the Asymmetric Duo from Part A's saved logits
(`partA/logits/` on Hugging Face). No forward passes are needed; a run on Caltech-256 takes about 27 minutes on an RTX 3080.

```
python dynamic_logit_only.py caltech256            # results in results/caltech256/
```

## Methods
All are fitted on the validation split only and scored once on test. The static weights are Part A's fitted
Duo temperatures, $w^0 = 1/(2T)$. The learned variants are residual: the head's last layer starts at zero, so
each starts exactly at the static Duo, and a penalty $\lambda\,\overline{h(x)^2}$ (λ by 5-fold CV NLL on validation)
pulls it back towards it.

| Variant | Per image | Meaning |
|---|---|---|
| split | $a(x)$, base share; overall scale fixed | who to trust |
| scale | $s(x)$, one overall temperature; split fixed | how sure |
| both | $T_L(x)$, $T_S(x)$ | two adaptive temperatures |

Inputs: *summary* (top-5 logit gaps, max prob, entropy of each model, agreement, cross-probabilities, KL) or
*full logits* (both scaled logit vectors). Reference: the authors' `original_code/evaluate/3dy_duo_temp_scale.py`
recipe (softplus(Linear) temperatures, LBFGS, no regularisation) with raw logits as input.

## Caltech-256 results (mean over 12 Duos)
Δ against the static Duo scored with its max probability. CI: paired bootstrap (1000 resamples of test images) of the mean Δ.
"sig" counts Duos whose own 95% CI excludes 0.

| Method | NLL | ECE (%) | AURC (%) | ΔAURC [95% CI] | AURC better/worse (sig) |
|---|---|---|---|---|---|
| static (Part A, released conf) | 0.211 | 0.99 | 0.537 | | |
| static (max-prob conf) | 0.211 | 0.99 | 0.535 | ref | ref |
| authors' 3dy recipe, raw logits | 0.221 | 1.25 | 0.538 | +0.003 [−0.066, +0.058] | 5/7 (1/4) |
| split, summary, linear | 0.211 | 1.00 | 0.533 | −0.002 [−0.005, +0.000] | 7/4 (1/0) |
| **scale, summary, linear** | **0.210** | 0.90 | 0.518 | **−0.017 [−0.039, −0.001]** | 8/4 (6/1) |
| **both, summary, linear** | 0.211 | **0.88** | **0.517** | **−0.019 [−0.044, −0.000]** | 7/5 (6/1) |
| both, summary, MLP | 0.211 | 0.97 | 0.535 | −0.001 [−0.002, +0.000] | 7/5 (5/0) |
| scale, full logits, linear | 0.211 | 1.01 | 0.530 | −0.005 [−0.012, +0.001] | 6/6 (1/0) |
| both, full logits, linear (regularised 3dy) | 0.211 | 1.03 | 0.532 | −0.003 [−0.008, +0.001] | 9/3 (1/0) |

Accuracy is 94.77 ± 0.03 for every method.

**Findings**
* Only adapting the overall temperature (scale or both) gives a gain whose CI excludes zero: AURC −3%, mostly on the ViT Duos
  (ViT+R50 0.451 → 0.376, ViT+R101 0.412 → 0.358). On the ConvNeXt Duos it is neutral to slightly worse (ConvNeXt+R50 0.645 → 0.669).
  ECE −0.1 points and NLL changes are within noise.
* Adapting only the split does nothing, as the oracle in `kaggle_dynamic_duo_oracle.ipynb` predicted.
* The authors' recipe overfits: NLL is worse on all 12 Duos (9 significantly) and 37–42% of test images get saturated
  confidence 1.0 on some Duos. It has the best AURC on the ViT Duos (ViT+R200d 0.317) but much worse on ConvNeXt.
* Regularised, the same full-logit input picks λ = 10–100 and falls back to the static Duo. Its AURC gain on ViT does not
  survive NLL-based model selection: NLL and ranking quality pull in different directions here.

**Notes:** the bootstrap uses its own vectorised NLL/ECE/AURC, checked against the authors' `compute_metrics` on the full
test set. They differ only for the unregularised 3dy recipe, where saturated confidences give ties
(AURC sorted differently) and near-zero probabilities (NLL clamped differently); the table's point values come from the authors' code.
