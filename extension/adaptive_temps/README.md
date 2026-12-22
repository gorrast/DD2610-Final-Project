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
* GPU strongly recommended. On an RTX 3080: about 4 min per Duo on Caltech-256 (≈45 min for 12 Duos); ImageNet with
  ImageNetV2 is estimated at 6-8 min per Duo (≈1.5 h), since ImageNet test has ≈47.5k images. Try `DUOS = [...]` first.
* Resumable: each Duo is saved to `results/<setting>/parts/` when it finishes; rerunning loads finished Duos
  (`FORCE = True` recomputes).
* Outputs: `results/<setting>/<test>/` (`summary.csv`, `per_duo.csv`, `per_duo_bootstrap_ci.csv`, `oracle.csv`,
  `groups.csv`), `results/<setting>/lambda_cv.csv` and `results/figures/*.png`.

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
agreement, cross-probabilities, KL) or **full** (both scaled logit vectors). Heads are linear (one MLP variant) and *residual*: the last layer starts at
zero, so every variant starts exactly at the static Duo, and a penalty `λ·mean(out²)`, with λ chosen by 5-fold CV NLL
on the validation split, pulls it back. Inputs are standardised; inputs wider than 32 dimensions (the full logits) are
also scaled by √(32/d), without which the full-logit heads diverge on ImageNet (2000 inputs). Reference: the authors' 3dy recipe (softplus(Linear) temperatures, LBFGS, no
regularisation) with the raw logits as input, since it was written for penultimate features we did not save.

Evaluation: the authors' `compute_metrics` on each test split (accuracy, NLL, ECE, AURC, CP-AUROC, SAC@98). Confidence
is the Duo's max probability; Part A's released score (the Duo probability at the *base* model's predicted class, see the
project README) is reported as an extra row. Error bars: paired bootstrap over test images (1000 resamples, the same
for every method), for the mean Δ over Duos and per Duo.

## Preliminary findings (Caltech-256, previous run, commit `7ea8848`)

To be replaced by the notebook's full Caltech-256 / ImageNet / ImageNetV2 run.

* Oracle: a perfect per-image split could add at most +1.6 accuracy points (a loose bound that counts lucky flips), and
  a perfect ranking could lower AURC from 0.54% to 0.15%.
* A learned split does nothing (accuracy unchanged, ΔAURC −0.002 pp, CI includes 0).
* A learned per-image *scale* from summary statistics lowers AURC by about 3% (−0.017 pp, CI [−0.039, −0.001]), all of
  it on the ViT Duos; the ConvNeXt Duos get slightly worse. NLL and ECE changes are within noise.
* The authors' unregularised recipe overfits: NLL worse on all 12 Duos, many saturated confidences.
* With the full logit vectors as input, CV picks a large λ and the head falls back to the static Duo.

## Related work

Per-image temperature scaling for *single* models: Tomani et al., *Parameterized Temperature Scaling for Boosting the
Expressive Power in Post-Hoc Uncertainty Calibration*, ECCV 2022; Joy et al., *Sample-dependent Adaptive Temperature
Scaling for Improved Calibration*, AAAI 2023. Here the per-image temperatures act on a *pair* of models, with Duo-specific
inputs (agreement, cross-probabilities). The Dynamic Duo idea itself is the Asymmetric Duos authors' suggestion.
