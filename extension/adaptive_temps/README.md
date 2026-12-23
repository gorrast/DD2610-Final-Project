# Extension · Dynamic Duos (adaptive per-image temperatures)

The Asymmetric Duo combines base and sidekick with two fixed temperatures, `z = z_L/(2T_L) + z_S/(2T_S)`. The authors
suggest making this weighting input-dependent ("Dynamic Duos"); their unfinished sketch is
[`original_code/evaluate/3dy_duo_temp_scale.py`](../../original_code/evaluate/3dy_duo_temp_scale.py). This extension asks:

1. **How much could a per-image weighting gain at most?** Oracle bounds that see the test labels.
2. **What does a learned per-image weighting gain in practice**, fitted on validation data only, with error bars?
3. **Does it survive distribution shift?** Fit on ImageNet, test on ImageNet *and* ImageNetV2 without refitting.

Everything runs on the logits Part A saved on Hugging Face (`partA/logits/`): no images, no forward passes. The static
Duo is rebuilt from Part A's fitted Duo temperatures and checked against Part A's metric files, so the baseline is
Part A's result.

## Running

```
cd extension/adaptive_temps
jupyter lab run_dynamic_duos.ipynb      # set RUN / DUOS / N_BOOT in the first cell, then Run All
```

* Python packages: torch, pandas, numpy, scikit-learn (the authors' metrics), matplotlib, huggingface_hub; pyarrow
  optional (faster CSV reading). Pick a kernel that has them: Jupyter's default `python3` kernel may point at another
  Python. To register a virtual environment as a kernel:
  `<venv>\Scripts\python.exe -m ipykernel install --user --name dd2610-venv --display-name "Python (DD2610 .venv)"`.

* Needs read access to `dd2610-asymmetric-duos/DD2610` (`HF_TOKEN` or `huggingface-cli login`). The first ImageNet run
  downloads about 5.2 GB of logits and caches them as `.pt` in `.cache/`.
* GPU strongly recommended. On an RTX 3080: about 45 min for the 12 Duos on Caltech-256 and 1 h on ImageNet with ImageNetV2,
  plus a few minutes for the two checks. Try `DUOS = [...]` first.
* Resumable: each Duo is saved to `results/<setting>/parts/` when it finishes; rerunning loads finished Duos
  (`FORCE = True` recomputes).
* Outputs: `results/<setting>/<test>/` (`summary.csv`, `per_duo.csv`, `per_duo_bootstrap_ci.csv`, `oracle.csv`,
  `groups.csv`, `checks_*.csv`), `results/<setting>/lambda_cv.csv`, `checks_fitted.csv` and `results/figures/*.png`.

| File | What |
|---|---|
| `dynduo.py` | All methods, the oracles, the metrics and the bootstrap (library) |
| `run_dynamic_duos.ipynb` | The experiment: run, tables, figures |
| `make_notebook.py` | Writes the notebook; edit this rather than the notebook's code cells |

## Method

Write the static Duo as *scale × split* (from Erik's [oracle notebook](../../kaggle_dynamic_duo_oracle.ipynb)):
`z = s0 [a0 z_L + (1-a0) z_S]` with `w0 = 1/(2T)`, `s0 = wL0 + wS0` (*how sure*), `a0 = wL0/s0` (*who to trust*).
A Dynamic Duo makes these per image, `z(x) = wL(x) z_L + wS(x) z_S`:

| Kind | Per image | Meaning |
|---|---|---|
| split | `a(x) = sigmoid(logit(a0) + g(x))`, scale fixed | who to trust |
| scale | `s(x) = s0 exp(h(x))`, split fixed | how sure |
| both | `wL(x) = wL0 exp(dL(x))`, `wS(x) = wS0 exp(dS(x))` | two adaptive temperatures |

Inputs: **agree** (whether base and sidekick predict the same class; a lookup table of 2 or 4 numbers),
**summary** (18 numbers: gaps from the top logit to the 2nd–5th, max logit, max probability and entropy of each model;
agreement, cross-probabilities, KL) or **full** (both scaled logit vectors). Heads are linear (one MLP variant) and
*residual*: the last layer starts at zero, so every variant starts exactly at the static Duo, and a penalty `λ·mean(out²)`, with λ chosen by 5-fold CV NLL
on the validation split, pulls it back. Inputs are standardised; inputs wider than 32 dimensions (the full logits) are
also scaled by √(32/d), without which the full-logit heads diverge on ImageNet (2000 inputs). Reference: the authors' 3dy recipe (softplus(Linear) temperatures, LBFGS, no
regularisation) with the raw logits as input, since it was written for penultimate features we did not save.

Evaluation: the authors' `compute_metrics` on each test split (accuracy, NLL, ECE, AURC, CP-AUROC, SAC@98). Confidence
is the Duo's max probability; Part A's released score (the Duo probability at the *base* model's predicted class, see the
project README) is reported as an extra row. Error bars: paired bootstrap over test images (1000 resamples, the same
for every method), for the mean Δ over Duos and per Duo.

## Findings (12 Duos, 1000 bootstrap resamples)

Mean change against the static Duo; AURC and ECE in percentage points, 95% CI in brackets, negative is better.

| | Caltech-256 | ImageNet | ImageNetV2 |
|---|---|---|---|
| Static Duo, AURC (%) | 0.535 | 3.698 | 8.363 |
| Split from summary statistics, ΔAURC | −0.002 [−0.005, 0.000] | −0.037 [−0.047, −0.027] | −0.086 [−0.116, −0.057] |
| **Scale from summary statistics, ΔAURC** | −0.017 [−0.039, −0.001] | **−0.320 [−0.362, −0.277]** | **−0.610 [−0.730, −0.489]** |
| Both, ΔAURC | −0.019 [−0.043, −0.000] | −0.318 [−0.355, −0.280] | −0.619 [−0.739, −0.501] |
| Scale, ΔECE | −0.09 [−0.21, +0.03] | −0.14 [−0.22, −0.10] | +0.55 [+0.42, +0.59] |

* **How sure matters, who to trust hardly does.** A per-image scale lowers AURC on all 12 Duos on ImageNet and
  ImageNetV2 (by about 9% and 7%) without changing a prediction. The split raises accuracy by at most 0.04 points.
* **On Caltech-256 the gain is small** and comes from the ViT Duos; the ConvNeXt Duos are flat or slightly worse.
* **Under shift, ranking improves but calibration gets worse**: AURC falls and ECE rises on ImageNetV2.
* **More complex inputs or heads don't help.** The MLP gains little; agree/disagree alone and the full logits gain almost nothing.
* **The authors' unregularised recipe on raw logits** is much worse on ImageNet (ΔAURC +1.59). It was written for
  penultimate features, so this is not a test of their recipe as intended.

### Two checks on the scale (designed after seeing these results)

| AURC (%) | Caltech-256 | ImageNet | ImageNetV2 |
|---|---|---|---|
| Base alone | 0.590 | 4.250 | 9.664 |
| Base alone + per-image scale | 0.557 | **3.377** | **7.751** |
| Static Duo | 0.535 | 3.698 | 8.363 |
| Static Duo, one retuned scale | 0.522 | 3.492 | 8.107 |
| Duo + per-image scale | **0.518** | **3.379** | **7.752** |

* **Is the sidekick needed for the gain?** Not on ImageNet or ImageNetV2: the base alone with a per-image scale matches the
  Duo with one (difference +0.002 [−0.019, +0.020] and +0.002 [−0.062, +0.068]) and beats the static Duo. The sidekick still
  lowers NLL on all three test sets, and accuracy and AURC are better with it on Caltech-256.
* **Is a per-image scale needed?** On ImageNet and ImageNetV2, yes: one retuned scale gives about 64% and 42% of the gain, and
  the per-image scale is better on all 12 Duos. On Caltech-256 the two can't be told apart (−0.004 [−0.064, +0.033]).
  Retuning one scale for AURC also ruins calibration (ECE 9.9% on ImageNet).

### Limitations

* Heads are trained on NLL, not AURC. The CIs cover the sampling of test images, not of the small validation splits.
* The 12 Duos share 8 models and the same test images, so they are not independent.
* Part A's temperatures were fitted on the same validation split that the cross-validation uses.
* Many methods and metrics are compared without correction, so barely significant results (Caltech-256) are weak evidence.

## Related work

Per-image temperature scaling for *single* models: Tomani et al., *Parameterized Temperature Scaling for Boosting the
Expressive Power in Post-Hoc Uncertainty Calibration*, ECCV 2022; Joy et al., *Sample-dependent Adaptive Temperature
Scaling for Improved Calibration*, AAAI 2023. Here the per-image temperatures act on a *pair* of models, with Duo-specific
inputs (agreement, cross-probabilities). The Dynamic Duo idea itself is the Asymmetric Duos authors' suggestion.
