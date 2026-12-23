# Extension · Dynamic Duos (adaptive per-image temperatures)

The Asymmetric Duo combines a large *base* model and a small *sidekick* with two fixed temperatures:

```math
z = \frac{z_L}{2T_L} + \frac{z_S}{2T_S}
```

Here $z_L$ and $z_S$ are the logits of the base and the sidekick, and $T_L$ and $T_S$ are their temperatures, fitted once
on validation data. Every image therefore gets the same weighting. The authors suggest making the weighting depend on the
image ("Dynamic Duos"), and that is what this extension tests:

1. **How much could a per-image weighting gain at most?** Oracle bounds that see the test labels.
2. **What does a learned per-image weighting gain in practice**, fitted on validation data only, with error bars?
3. **Does it survive distribution shift?** Fit on ImageNet, test on ImageNet *and* ImageNetV2 without refitting.

When we chose this extension, we did not know that the authors had already started on it. We then discovered an unfinished
script in their repository,
[`partA/original_code/evaluate/3dy_duo_temp_scale.py`](../../partA/original_code/evaluate/3dy_duo_temp_scale.py), and decided to include
a basic comparison with it. This is not a full test of their method (see
[Comparison with the authors' script](#comparison-with-the-authors-script)).

Everything runs on the logits Part A saved on Hugging Face (`partA/logits/`): no images, no forward passes. The static
Duo is rebuilt from Part A's fitted Duo temperatures and checked against Part A's metric files, so the baseline is
Part A's result.

## Running

```
cd extension/adaptive_temps
jupyter lab run_dynamic_duos.ipynb      # set RUN / DUOS / N_BOOT in the first cell, then Run All
```

* Python packages: torch, pandas, numpy, scikit-learn (the authors' metrics), matplotlib, huggingface_hub; pyarrow
  optional (faster CSV reading).
* Needs access to the Hugging Face dataset `dd2610-asymmetric-duos/DD2610` (request it on the dataset page, then log in with
  `hf auth login` or set `HF_TOKEN`). The first ImageNet run downloads about 5.2 GB of logits and caches them as `.pt` in
  `.cache/`.
* GPU strongly recommended. On an RTX 3080: about 45 min for the 12 Duos on Caltech-256 and 1 h on ImageNet with ImageNetV2,
  plus a few minutes for the two checks. Try `DUOS = [...]` first.
* Resumable: each Duo is saved to `results/<setting>/parts/` when it finishes; rerunning loads finished Duos
  (`FORCE = True` recomputes).
* To skip the computation, download our raw results first. Run this from the root of the repository; it puts the files in
  `results/<setting>/parts/`, where the notebook finds them (the logits are still needed):

  ```
  hf download dd2610-asymmetric-duos/DD2610 --repo-type dataset --include "extension/*" --local-dir .
  ```
* Outputs: `results/<setting>/<test>/` (`summary.csv`, `per_duo.csv`, `per_duo_bootstrap_ci.csv`, `oracle.csv`,
  `groups.csv`, `checks_*.csv`), `results/<setting>/lambda_cv.csv`, `checks_fitted.csv` and `results/figures/*.png`.

| File | What |
|---|---|
| `dynduo.py` | All methods, the oracles, the metrics and the bootstrap (library) |
| `run_dynamic_duos.ipynb` | The experiment: run, tables, figures |

## Method

### From two temperatures to scale and split

The temperatures only decide how much each model's logits count. We write these fixed weights as $w_L$ and $w_S$:

```math
z = w_L\, z_L + w_S\, z_S, \qquad w_L = \frac{1}{2T_L}, \quad w_S = \frac{1}{2T_S}
```

The same Duo can be written with two other numbers that are easier to interpret, a *scale* $s_0$ and a *split* $a_0$:

```math
z = s_0 \left[ a_0\, z_L + (1 - a_0)\, z_S \right], \qquad s_0 = w_L + w_S, \quad a_0 = \frac{w_L}{w_L + w_S}
```

* **$s_0$, the scale, is how sure the Duo is.** It multiplies all logits by the same number, so it changes the confidence but
  never the predicted class.
* **$a_0$, the split, is who the Duo trusts.** It is the base's share of the total weight, between 0 and 1, and the sidekick
  gets the rest. Changing it can change the predicted class.

For example, $w_L = 0.6$ and $w_S = 0.2$ give $s_0 = 0.8$ and $a_0 = 0.75$: 75% of the weight is on the base. Nothing has
changed yet. This is still the static Duo with Part A's temperatures, and the subscript 0 marks these fixed values.

### Making them depend on the image

A Dynamic Duo gives each image $x$ its own scale $s(x)$ and split $a(x)$:

```math
z(x) = s(x) \left[ a(x)\, z_L + \left(1 - a(x)\right) z_S \right]
```

We start from the fixed values and learn only a correction for each image. We test three versions.

**Scale**: only the confidence is adapted, and the split stays at $a_0$.

```math
s(x) = s_0 \exp\left(h(x)\right)
```

**Split**: only the trust is adapted, and the scale stays at $s_0$.

```math
a(x) = \mathrm{sigmoid}\left(\mathrm{logit}(a_0) + g(x)\right)
```

**Both**: scale and split are adapted together. Here we don't correct $s(x)$ and $a(x)$, but go back to the two weights $w_L$
and $w_S$ and give each its own correction. This is the most direct way to give each model its own per-image temperature.

```math
w_L(x) = w_L \exp\left(d_L(x)\right), \qquad w_S(x) = w_S \exp\left(d_S(x)\right)
```

The Duo is then $z(x) = w_L(x)\, z_L + w_S(x)\, z_S$. This is the same $z(x)$ as above, because every pair of weights
corresponds to one scale and one split:

```math
s(x) = w_L(x) + w_S(x), \qquad a(x) = \frac{w_L(x)}{w_L(x) + w_S(x)}
```

For example, if both weights double, the scale doubles and the split stays the same. If only $w_L(x)$ grows, the split moves
towards the base and the scale grows too.

The corrections $h$, $g$, $d_L$ and $d_S$ are each one number per image, calculated by a small trained function (next section).
We chose these formulas for two reasons:

* **A correction of 0 gives exactly the static Duo**, since $\exp(0) = 1$ and $\mathrm{sigmoid}(\mathrm{logit}(a_0)) = a_0$. Training
  starts there, so the model only moves away from Part A's result if the validation data supports it.
* **The values always stay valid.** The exponential keeps scales and weights positive, and the sigmoid keeps the split
  between 0 and 1, whatever the correction is.

### The correction and its input features

Each correction is a weighted sum of $n$ features of the image, $f_1(x), \dots, f_n(x)$. For the scale:

```math
h(x) = b + \sum_{i=1}^{n} v_i\, f_i(x)
```

The weights $v_i$ and the constant $b$ are what we train, and they are the same for all images. The features are calculated
directly from the two models' logits and are never trained. Our main input, **summary**, has 18 features that describe how
unsure each model is and how much the two differ. Each model's logits are first divided by its temperature, and its
probabilities are the softmax of the result.

*Base model alone:*

* $f_1$ to $f_4$: how far the 2nd, 3rd, 4th and 5th highest logits are below the highest one
* $f_5$: the highest logit
* $f_6$: the highest probability
* $f_7$: the entropy, i.e. how spread out the probabilities are (high = unsure)

*Sidekick alone:*

* $f_8$ to $f_{14}$: the same seven features for the sidekick

*Comparing the two models:*

* $f_{15}$: whether both predict the same class (1 or 0)
* $f_{16}$: the base's probability for the class the sidekick predicts
* $f_{17}$: the sidekick's probability for the class the base predicts
* $f_{18}$: the KL divergence from the base's to the sidekick's probabilities, i.e. how different they are overall

Every feature is standardised with its mean and standard deviation on the validation split, so 0 means "average". Scale and
split each train 19 numbers (18 weights and $b$); "both" trains 38.

We also test two other inputs, for scale and both: **agree** uses only whether the models predict the same class, and **full**
uses all logits of both models (514 on Caltech-256, 2000 on ImageNet). One variant of "both" replaces the weighted sum with a
small neural network (**MLP**, 32 hidden units, scores averaged over 3 random seeds).

### Training

Only the corrections are trained, on the logits of the validation split; the image models are not touched. The loss is the
cross-entropy of the Duo's prediction plus a penalty that pulls the correction towards 0:

```math
\mathrm{loss} = \mathrm{cross\ entropy} + \lambda \cdot \mathrm{mean}\left(h(x)^2\right)
```

The strength $\lambda$ is chosen from six values between 0.001 and 100 by 5-fold cross-validation on the validation split. We
use Adam on the full split for 400 steps with learning rate 0.02. The 514 or 2000 inputs of **full** are also scaled down by
$\sqrt{32/n}$, because training diverged on ImageNet without it.

### Evaluation

We use the authors' `compute_metrics` on each test split (accuracy, NLL, ECE, AURC, CP-AUROC, SAC@98). The confidence is the
Duo's highest probability. Part A's released score (the Duo's probability for the *base* model's predicted class, see
[Part A's README](../../partA/README.md#known-differences-in-the-authors-code-reported-not-changed)) is reported as an extra row.

**Confidence intervals:** A small difference between two methods could be luck, caused by which
images happen to be in the test set. We estimate this with a paired bootstrap:

1. Draw a new test set of the same size at random from the test images, where an image can be drawn more than once.
2. Score both methods on it and take the difference, averaged over the 12 Duos.
3. Repeat 1000 times. The interval runs from the 2.5th to the 97.5th percentile of the 1000 differences.

"Paired" means that all methods are scored on the same draws. If the interval doesn't contain 0, the difference is unlikely
to come only from the choice of test images. The intervals for single Duos are made in the same way.

### Comparison with the authors' script

The authors' script predicts each model's temperature directly, with a softplus of a linear layer, fitted with LBFGS and no
regularisation. It takes the networks' internal (penultimate) features as input. Part A only saved logits, so we gave it
the raw logits instead. The comparison shows how that recipe does with the data we have, not how well the authors'
method works as they intended it.

## Findings (12 Duos, 1000 bootstrap resamples)

Mean change against the static Duo; AURC and ECE in percentage points, 95% CI in brackets, negative is better.

| | Caltech-256 | ImageNet | ImageNetV2 |
|---|---|---|---|
| Static Duo, AURC (%) | 0.535 | 3.698 | 8.363 |
| Split from summary statistics, ΔAURC | −0.002 [−0.005, 0.000] | −0.037 [−0.047, −0.027] | −0.086 [−0.116, −0.057] |
| **Scale from summary statistics, ΔAURC** | −0.017 [−0.039, −0.001] | **−0.320 [−0.362, −0.277]** | **−0.610 [−0.730, −0.489]** |
| Both, ΔAURC | −0.019 [−0.043, −0.000] | −0.318 [−0.355, −0.280] | −0.619 [−0.739, −0.501] |
| Scale, ΔECE | −0.09 [−0.21, +0.03] | −0.14 [−0.22, −0.10] | +0.55 [+0.41, +0.59] |

* **There is room to improve, but no method can reach the bounds.** With the best split for every image, accuracy would rise by
  1.6, 3.0 and 4.3 points (Caltech-256, ImageNet, ImageNetV2). With perfectly ranked confidences, AURC would fall to 0.15%,
  1.17% and 3.43%.
* **Scale showed benefits, split less so:** A per-image scale lowers AURC on all 12 Duos on ImageNet and
  ImageNetV2 (by about 9% and 7%) without changing a prediction. The split raises accuracy by at most 0.04 points.
* **On Caltech-256 the gain is small** and comes from the ViT Duos; the ConvNeXt Duos are flat or slightly worse.
* **Under shift, ranking improves but calibration gets worse**: AURC falls and ECE rises on ImageNetV2.
* **More complex inputs or heads don't help.** The MLP gains little; agree/disagree alone and the full logits gain almost nothing.
* **The authors' recipe, given raw logits,** is much worse than the static Duo on ImageNet (ΔAURC +1.59). This is not a fair test
  of their method, which was designed for penultimate features.

### Two checks on the scale (designed after seeing these results)

**Check 1: is the sidekick needed for the gain?** We give the base model alone a per-image scale. The features that involve
the sidekick ($f_8$ to $f_{18}$) don't exist here, so we don't reuse the Duo's correction. We train a new one that uses only the
base's own seven features, $f_1$ to $f_7$:

```math
z(x) = \frac{1}{T} \exp\left(h(x)\right) z_L, \qquad h(x) = b + \sum_{i=1}^{7} v_i\, f_i(x)
```

It trains 8 numbers instead of 19, with the same loss and the same way of choosing $\lambda$. With $h(x) = 0$ it is the base with
one temperature $T$, fitted on validation ("Base alone" in the table).

**Check 2: is a *per-image* scale needed?** We keep the static Duo but replace $s_0$ with one new value for all images, chosen
for the lowest AURC on validation ("Static Duo, one retuned scale").

| AURC (%) | Caltech-256 | ImageNet | ImageNetV2 |
|---|---|---|---|
| Base alone | 0.590 | 4.250 | 9.664 |
| Base alone + per-image scale | 0.557 | **3.377** | **7.751** |
| Static Duo | 0.535 | 3.698 | 8.363 |
| Static Duo, one retuned scale | 0.522 | 3.492 | 8.107 |
| Duo + per-image scale | **0.518** | **3.379** | **7.752** |

* **The sidekick is not needed for the AURC gain** on ImageNet or ImageNetV2: the base alone with a per-image scale matches the
  Duo with one (difference +0.002 [−0.019, +0.020] and +0.002 [−0.062, +0.068]) and beats the static Duo. The sidekick still
  lowers NLL on all three test sets and ECE on ImageNet and ImageNetV2, and accuracy and AURC are better with it on Caltech-256.
* **A per-image scale is needed** on ImageNet and ImageNetV2: one retuned scale gives about 64% and 42% of the gain, and
  the per-image scale is better on all 12 Duos. On Caltech-256 the two can't be told apart (−0.004 [−0.064, +0.033]).
  Retuning one scale for AURC also ruins calibration (ECE 9.9% on ImageNet).

### Limitations

* Heads are trained on NLL, not AURC. The CIs cover the sampling of test images, not of the small validation splits.
* The 12 Duos share 8 models and the same test images, so they are not independent.
* Part A's temperatures were fitted on the same validation split that the cross-validation uses.
* Many methods and metrics are compared without correction, so barely significant results (Caltech-256) are weak evidence.

## Related work

Per-image temperature scaling for *single* models: Tomani et al., [*Parameterized Temperature Scaling for Boosting the
Expressive Power in Post-Hoc Uncertainty Calibration*](https://arxiv.org/abs/2102.12182), ECCV 2022; Joy et al.,
[*Sample-dependent Adaptive Temperature Scaling for Improved Calibration*](https://arxiv.org/abs/2207.06211), AAAI 2023. Here the per-image temperatures act on a *pair* of models, with Duo-specific
inputs (agreement, cross-probabilities). The Dynamic Duo idea itself is the Asymmetric Duos authors' suggestion.

## Conclusion

Adapting the Duo to each image helps, mainly through the *scale* (how sure the Duo is) and hardly through the *split* (which
model it trusts). A per-image scale makes the Duo better at ranking which of its predictions to trust: AURC falls by about
9% on ImageNet and, without refitting, 7% on ImageNetV2, and it falls for all 12 Duos. On Caltech-256 the gain is small and
uncertain.

This AURC gain does not depend on the sidekick, since the base alone with a per-image scale does equally well on ImageNet and
ImageNetV2. The sidekick is still useful, because it gives better probabilities (lower NLL on all three test sets). The Duo with a
per-image scale is therefore the best all-round choice among the configurations in our two checks. The exception is calibration
under distribution shift, where the static Duo has the lowest ECE.

We only used the logits. Whether the networks' internal features, as in the authors' script, would give more is left for
future work.
